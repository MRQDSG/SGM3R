"""SGM3R (historical AR): Adaptive + P_depth + repeat B."""
from pathlib import Path
import json,hashlib,random,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .runtime import bootstrap
from .service import SharedSfM,dump,sha
from .scheduler import QueryScheduler,LKTracker
from .preprocessing import image_input, rgb_path
from .pointer import WriteTracker,correct_written_positions,writeback_delta
from .b_holdout import MODES,assess_writeback
from .storage import save_map
from .native import StockStepper
from .runtime import load_point3r_checkpoint

def native_pose(value):
    from scipy.spatial.transform import Rotation
    x=np.asarray(value,float);T=np.eye(4);T[:3,:3]=Rotation.from_quat(x[3:7][[1,2,3,0]]).as_matrix();T[:3,3]=x[:3];return T

def predict_scene(run_root,scene,*,b_holdout_start=0,frame_timing=False):
    bootstrap()
    import torch,cv2
    from dust3r.point3r import Point3R
    root=Path(run_root).resolve();d=root/'workspaces'/scene;cfg=json.loads((d/'config.json').read_text());p=root/'predictions'/scene;p.mkdir(parents=True,exist_ok=True);(p/'maps').mkdir(exist_ok=True)
    b_holdout=cfg.get('b_holdout','off')
    if b_holdout not in MODES or b_holdout_start < 0:
        raise ValueError('invalid B holdout mode or start frame')
    if (p/'seal.json').exists():return
    if (p/'frame_events.jsonl').exists():raise RuntimeError('unsealed partial run: preserve it and use a fresh output_root')
    torch.set_num_threads(8);cv2.setNumThreads(8);torch.manual_seed(0);np.random.seed(0);random.seed(0);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    model=load_point3r_checkpoint(Point3R, cfg['checkpoint']).cuda().eval();model.requires_grad_(False);model.memory_mass_attention=False;model.elide_all_valid_memory_mask=True
    step=StockStepper(model);tracker=WriteTracker();model._memory_write_observer=tracker.observe;service=SharedSfM(d,cfg)
    if cfg.get('schedule') in ('map4_query4', 'map8_query4'):
        scheduler=QueryScheduler('Fixed40', cfg['M'], fixed_interval=cfg.get('query_interval', 4))
    else:
        scheduler=QueryScheduler('Adaptive', cfg['M'])
    flow=LKTracker(**cfg['LK']);maps=[];native_hash=[];tensor_hash=[];queries=[];events=[];tic=time.perf_counter()
    dataset=cfg.get('data_format','nrgbd')
    frame_times=[] if frame_timing else None
    with service,ThreadPoolExecutor(max_workers=1) as pool,(p/'frame_events.jsonl').open('x') as log,torch.no_grad(),torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=False,enable_mem_efficient=True):
        for t,raw in enumerate(cfg['raw_frame_ids']):
            if frame_timing:frame_start=time.perf_counter()
            tensor,shape,gray,_,_=image_input(rgb_path(Path(cfg['data_root']),scene,raw,dataset),dataset);tensor_hash.append(hashlib.sha256(tensor.numpy().tobytes()).hexdigest());tracked=flow.advance(gray)
            if service.ready_at is not None:scheduler.ready(service.ready_at)
            due,reason=scheduler.decide(t,tracked);q=None
            mode=b_holdout if t>=b_holdout_start else 'off'
            if due and mode!='off':
                future=pool.submit(service.query,t,gray,b_holdout=mode)
            else:
                future=pool.submit(service.query,t,gray) if due else None
            shape=torch.as_tensor(shape,device='cuda');fe,pos,_=model._encode_image(tensor.cuda(),shape);tracker.begin(t);pr=step.step(t,(shape,fe[-1],pos));writes=tracker.finish(step.state);native=pr['pts3d_in_other_view'][0].cpu().numpy();Tnative=native_pose(pr['camera_pose'][0].cpu().numpy());native_hash.append(hashlib.sha256(native.tobytes()).hexdigest())
            if future is not None:
                q,cached=future.result();assert q.map_max_frame<t;scheduler.accept(q)
                if q.success:flow.reset(gray,q.inlier_pixels)
                queries.append(dict(frame=t,map_version=q.map_version,map_max_frame=q.map_max_frame,success=q.success,T_P_depth=q.T_P_depth,inlier_pixels=q.inlier_pixels,seconds=q.seconds,reason=q.reason,reference_images=q.reference_images,reference_fallback=q.reference_fallback))
                if mode!='off':queries[-1]['holdout']=q.holdout_metadata()
            # Output BEFORE correction. Query success affects output; repeat B affects memory.
            if q is not None and q.success:
                local=pr['pts3d_in_self_view'][0].cpu().numpy();output=(local@q.T_P_depth[:3,:3].T+q.T_P_depth[:3,3]).astype(np.float32)
            else:output=native
            maps.append(save_map(p/'maps',output));event=None
            gate=None
            if q is not None and q.success:
                delta=None
                if mode=='selective':
                    gate_start=time.perf_counter()
                    if not writes or q.held_out is None:
                        gate=dict(accepted=False,reason=q.holdout_reason if writes else 'no_writes')
                    else:
                        delta=writeback_delta(q.T_P_depth,Tnative)
                        gate=assess_writeback(q.held_out,native,tracker.written_patch_count,delta)
                    gate['seconds']=q.align_seconds+time.perf_counter()-gate_start
                if writes and (gate is None or gate['accepted']):
                    audit=cfg.get('audit_B',True)
                    if delta is None:
                        correction=correct_written_positions(step.state,writes,q.T_P_depth,Tnative,audit=audit)
                    else:
                        correction=correct_written_positions(step.state,writes,q.T_P_depth,Tnative,audit=audit,delta=delta)
                    event=dict(frame=t,raw_frame_id=raw,map_version=q.map_version,T_native=Tnative,T_P_depth=q.T_P_depth,**correction)
                    events.append(event)
            if service.ref is None:
                assert not events;service.update(t,Tnative,pr['pts3d_in_self_view'][0].cpu().numpy())
            else:service.update(t,None,None)
            row=dict(frame=t,raw_frame_id=raw,map_version=service.version,tracking_count=tracked,query_reason=reason,query_attempted=due,query_success=q.success if q else None,native_global_sha256=native_hash[-1],output_sha256=maps[-1],B_event=event,B_count=len(events))
            if gate is not None:row['B_gate']=gate
            log.write(json.dumps(row,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a)+'\n');log.flush()
            if t%25==0 or event:print('AR',scene,t,'B',len(events),flush=True)
            if frame_timing:frame_times.append(time.perf_counter()-frame_start)
    dump(p/'index.json',dict(scene=scene,frames=cfg['frames'],raw_frame_ids=cfg['raw_frame_ids'],maps=maps,native_global_hashes=native_hash,input_tensor_hashes=tensor_hash));dump(p/'query_stream.json',queries);dump(p/'B_events.json',events);dump(p/'seal.json',dict(index_sha256=sha(p/'index.json'),query_sha256=sha(p/'query_stream.json'),B_sha256=sha(p/'B_events.json'),all_outputs_before_evaluation=True,GT_predictive_reads=0,wall_seconds=time.perf_counter()-tic,method='SGM3R'))
    if frame_timing:dump(p/'frame_seconds.json',frame_times)

def predict(run_root):
    root=Path(run_root)
    for plan in json.loads((root/'protocol/sequences.json').read_text()):predict_scene(root,plan['scene'])
    dump(root/'protocol/all_predictions_sealed.json',dict(complete=True))
