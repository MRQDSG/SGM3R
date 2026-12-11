"""SGM3R (historical AR): Adaptive + P_depth + repeat B."""
from pathlib import Path
import json,hashlib,os,random,time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
from .runtime import bootstrap
from .service import SharedSfM,dump,sha
from .scheduler import QueryScheduler,LKTracker
from .preprocessing import image_input, rgb_path
from .pointer import (MEMORY_MODES, WriteTracker, correct_written_positions,
                      rigid_transform_points, writeback_delta)
from .anchored_memory import AnchoredMemory
from .writeback_arming import WritebackArming
from .native_scale import NativeScale
from .damped_write import ContinuousTranslation, damped_pose
from .cross_anchor_pruning import prune_relocated
from .b_holdout import MODES,assess_writeback
from .storage import save_map
from .native import StockStepper
from .runtime import load_point3r_checkpoint

ENCODER_BATCH_SIZE = 100

def native_pose(value):
    from scipy.spatial.transform import Rotation
    x=np.asarray(value,float);T=np.eye(4);T[:3,:3]=Rotation.from_quat(x[3:7][[1,2,3,0]]).as_matrix();T[:3,3]=x[:3];return T

def predict_scene(run_root,scene,*,b_holdout_start=0,frame_timing=False,amp_dtype=None,compact_logs=False,amp_cache=False):
    bootstrap()
    import torch,cv2
    from dust3r.point3r import Point3R
    root=Path(run_root).resolve();d=root/'workspaces'/scene;cfg=json.loads((d/'config.json').read_text());p=root/'predictions'/scene;p.mkdir(parents=True,exist_ok=True);(p/'maps').mkdir(exist_ok=True)
    b_holdout=cfg.get('b_holdout','off')
    memory_mode = cfg.get('memory_correction', 'current')
    arming = WritebackArming(cfg.get('writeback_arm_min_inliers', 0), memory_mode)
    pruning = cfg.get('cross_anchor_pruning', False)
    if pruning and memory_mode != 'damped100':
        raise ValueError('cross-anchor pruning requires damped100')
    if b_holdout not in MODES or b_holdout_start < 0:
        raise ValueError('invalid B holdout mode or start frame')
    if memory_mode not in MEMORY_MODES:
        raise ValueError(f'unknown memory correction mode: {memory_mode}')
    if (p/'seal.json').exists():return
    if (p/'frame_events.jsonl').exists():raise RuntimeError('unsealed partial run: preserve it and use a fresh output_root')
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    model=load_point3r_checkpoint(Point3R, cfg['checkpoint']).cuda().eval()
    fused_rope = getattr(model.rope3d, 'fused', None)
    if fused_rope is None and os.environ.get('POINT3R_DISABLE_FUSED_ROPE3D') != '1':
        raise RuntimeError(
            'Fused CUDA RoPE3D is unavailable. Build the bundled curope extension '
            'with python setup.py build_ext --inplace as described in the README.'
        )
    if not amp_cache:
        model.requires_grad_(False)
    model.memory_mass_attention=False;model.elide_all_valid_memory_mask=True
    step=StockStepper(model);tracker=WriteTracker();model._memory_write_observer=tracker.observe;service=SharedSfM(d,cfg)
    native_scale = NativeScale() if memory_mode == 'native_scale' else None
    damping = {'damped025': (.25, .25), 'damped050': (.5, .5), 'damped_rotation': (1., .25), 'damped100': (1., 1.)}.get(memory_mode)
    continuous = (ContinuousTranslation(**cfg['translation_damping'], welsch=memory_mode == 'damped_welsch')
                  if memory_mode in ('damped_continuous', 'damped_welsch') else None)
    incremental = damping is not None or continuous is not None
    anchored = (AnchoredMemory(cfg['keyframe_interval'], incremental=incremental)
                if incremental or memory_mode in ('retroactive_se3', 'native_scale') else None)
    align_image = anchored is not None or memory_mode == 'current_aligned'
    reprojections = []
    pruning_events = []
    alignment_events = []
    if cfg.get('schedule') in ('map4_query4', 'map8_query4'):
        scheduler=QueryScheduler('Fixed40', cfg['M'], fixed_interval=cfg.get('query_interval', 4))
    else:
        scheduler=QueryScheduler('Adaptive', cfg['M'])
    flow=LKTracker(**cfg['LK']);maps=[];native_hash=[];tensor_hash=[];queries=[];events=[];tic=time.perf_counter()
    dataset=cfg.get('data_format','nrgbd')
    frame_times=[] if frame_timing else None
    component_times=[] if frame_timing else None
    frame_log = nullcontext(None) if compact_logs else (p/'frame_events.jsonl').open('x')
    # The disabled outer scope retains PyTorch's weight-cast cache while
    # keeping autocast limited to the encoder and recurrent decoder.
    cache_scope = torch.autocast('cuda', dtype=amp_dtype, enabled=False) if amp_cache else nullcontext()
    with service,ThreadPoolExecutor(max_workers=1) as pool,frame_log as log,torch.no_grad(),cache_scope:
        for t,raw in enumerate(cfg['raw_frame_ids']):
            if frame_timing:frame_start=time.perf_counter()
            offset = t % ENCODER_BATCH_SIZE
            encoder_seconds = 0.
            if offset == 0:
                frame_ids = cfg['raw_frame_ids'][t:t + ENCODER_BATCH_SIZE]
                block = [image_input(rgb_path(Path(cfg['data_root']), scene, frame_id, dataset), dataset)[:3]
                         for frame_id in frame_ids]
                images = torch.cat([item[0] for item in block]).cuda()
                shapes = torch.as_tensor(np.concatenate([item[1] for item in block]), device='cuda')
                if frame_timing:
                    torch.cuda.synchronize()
                    encoder_start = time.perf_counter()
                with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                    features, positions, _ = model._encode_image(images, shapes)
                if frame_timing:
                    torch.cuda.synchronize()
                    encoder_seconds = time.perf_counter() - encoder_start
                encoded = features[-1]
                del images, features
            tensor, _, gray = block[offset]
            tensor_hash.append(hashlib.sha256(tensor.numpy().tobytes()).hexdigest())
            tracked = flow.advance(gray)
            if service.ready_at is not None:scheduler.ready(service.ready_at)
            due,reason=scheduler.decide(t,tracked);q=None
            mode=b_holdout if t>=b_holdout_start else 'off'
            if due and mode!='off':
                future=pool.submit(service.query,t,gray,b_holdout=mode)
            else:
                future=pool.submit(service.query,t,gray) if due else None
            before_write = None
            if memory_mode == 'align_before_fuse' and future is not None:
                def before_write(result):
                    query, _ = future.result()
                    if not query.success:
                        return None
                    pose = native_pose(result['camera_pose'][0].cpu().numpy())
                    delta = writeback_delta(query.T_P_depth, pose)

                    def align(candidates):
                        if frame_timing:
                            torch.cuda.synchronize()
                        start = time.perf_counter()
                        aligned = rigid_transform_points(candidates.double(), delta).to(candidates.dtype)
                        if frame_timing:
                            torch.cuda.synchronize()
                        alignment_events.append(dict(frame=t, seconds=time.perf_counter()-start))
                        return aligned

                    return align
            inference_start = time.perf_counter()
            frame_slice = slice(offset, offset + 1)
            tracker.begin(t)
            pr = step.step(t, (shapes[frame_slice], encoded[frame_slice], positions[frame_slice]),
                           before_write=before_write, amp_dtype=amp_dtype)
            writes=tracker.finish(step.state);native=pr['pts3d_in_other_view'][0].cpu().numpy();Tnative=native_pose(pr['camera_pose'][0].cpu().numpy());native_hash.append(hashlib.sha256(native.tobytes()).hexdigest())
            inference_end = time.perf_counter()
            if future is not None:
                q,cached=future.result();assert q.map_max_frame<t;scheduler.accept(q)
                if q.success:flow.reset(gray,q.inlier_pixels)
                queries.append(dict(frame=t,map_version=q.map_version,map_max_frame=q.map_max_frame,success=q.success,T_P_depth=q.T_P_depth,inlier_pixels=q.inlier_pixels,seconds=q.seconds,reason=q.reason,reference_images=q.reference_images,reference_fallback=q.reference_fallback))
                if mode!='off':queries[-1]['holdout']=q.holdout_metadata()
            if arming.observe(t, q) and anchored is not None:
                anchored.seed_sparse_reference(service.anchor_poses())
            # Output BEFORE correction. Query success affects output; repeat B affects memory.
            origin = (np.asarray(service.ref['U_reference_c2w'])[:3, 3]
                      if native_scale is not None and service.ref is not None else None)
            if q is not None and q.success:
                local=pr['pts3d_in_self_view'][0].cpu().numpy();output=(local@q.T_P_depth[:3,:3].T+q.T_P_depth[:3,3]).astype(np.float32)
                target_pose = q.T_P_depth
                if damping is not None:
                    target_pose = damped_pose(Tnative, target_pose, *damping)
                if continuous is not None:
                    residual, translation_weight = continuous.observe(Tnative, target_pose, local[..., 2])
                    target_pose = damped_pose(Tnative, target_pose, 1., translation_weight)
                if origin is not None:
                    output = (local / native_scale.ratio @ target_pose[:3, :3].T + target_pose[:3, 3]).astype(np.float32)
                    target_pose = native_scale.memory_pose(target_pose, origin)
            else:output=native
            if origin is not None and not (q is not None and q.success):
                output = native_scale.output_points(output, origin)
            maps.append(save_map(p/'maps',output));event=None
            gate=None
            relocated = (torch.zeros_like(step.state['pos'][0][:, 0], dtype=torch.bool)
                         if pruning and tracker.threshold is not None else None)
            write_start = time.perf_counter()
            if arming.armed and q is not None and q.success and memory_mode not in ('output_only', 'align_before_fuse'):
                delta=None
                if mode=='selective':
                    gate_start=time.perf_counter()
                    if not writes or q.held_out is None:
                        gate=dict(accepted=False,reason=q.holdout_reason if writes else 'no_writes')
                    else:
                        delta=writeback_delta(target_pose,Tnative)
                        gate=assess_writeback(q.held_out,native,tracker.written_patch_count,delta)
                    gate['seconds']=q.align_seconds+time.perf_counter()-gate_start
                if writes and (gate is None or gate['accepted']):
                    if relocated is not None:
                        positions = step.state['pos'][0]
                        ids = [w['pointer_id'] for w in writes]
                        previous = positions[ids]
                    audit=cfg.get('audit_B',True)
                    if delta is None:
                        correction=correct_written_positions(step.state,writes,target_pose,Tnative,audit=audit)
                    else:
                        correction=correct_written_positions(step.state,writes,target_pose,Tnative,audit=audit,delta=delta)
                    if relocated is not None:
                        relocated[ids] = (previous != positions[ids]).any(dim=1)
                    event=dict(frame=t,raw_frame_id=raw,map_version=q.map_version,T_native=Tnative,T_P_depth=target_pose,**correction)
                    if continuous is not None:
                        event.update(translation_residual=residual, translation_weight=translation_weight)
                    events.append(event)
                    if align_image:
                        image = step.state['imgpos'][0]
                        image.copy_(rigid_transform_points(image.double(), correction['Delta']))
            if anchored is not None:
                # Native ownership is tracked before activation. Sparse ownership
                # starts with the activation snapshot and successful writeback.
                anchored.record_write(step.state, t, Tnative, writes, localized=event is not None)
            scale_changed = False
            if native_scale is not None and q is not None and q.success:
                old_ratio = native_scale.ratio
                native_scale.observe(local, q.inlier_pixels, q.sparse_depth)
                scale_changed = native_scale.ratio != old_ratio
            prior_version = service.version
            if cfg.get('depth_landmark_fallback') and t % cfg['keyframe_interval'] == 0:
                service.record_depth_landmarks(t, pr['pts3d_in_self_view'][0].cpu().numpy(),
                                               pr['conf_self'][0].cpu().numpy())
            if frame_timing:
                torch.cuda.synchronize()
                before_map = time.perf_counter()
            if service.ref is None:
                assert not events;service.update(t,Tnative,pr['pts3d_in_self_view'][0].cpu().numpy())
            else:service.update(t,None,None)
            after_map = time.perf_counter()
            memory_event = None
            if arming.armed and anchored is not None and service.ref is not None and (service.version != prior_version or scale_changed):
                poses = service.anchor_poses()
                if native_scale is not None:
                    anchor_origin = np.asarray(service.ref['U_reference_c2w'])[:3, 3]
                    poses = {k: native_scale.memory_pose(v, anchor_origin) for k, v in poses.items()}
                memory_event = dict(frame=t, map_version=service.version,
                                    **anchored.reproject(step.state, poses, relocated=relocated))
                if native_scale is not None:
                    memory_event['native_scale_ratio'] = native_scale.ratio
                reprojections.append(memory_event)
            if relocated is not None and (event is not None or memory_event is not None):
                torch.cuda.synchronize()
                prune_start = time.perf_counter()
                stats = prune_relocated(step.state, anchored, tracker, relocated, float(tracker.threshold))
                torch.cuda.synchronize()
                pruning_events.append(dict(frame=t, seconds=time.perf_counter()-prune_start,
                                           radius=float(tracker.threshold), **stats))
            if frame_timing:
                torch.cuda.synchronize()
                memory_end = time.perf_counter()
            row=dict(frame=t,raw_frame_id=raw,map_version=service.version,tracking_count=tracked,query_reason=reason,query_attempted=due,query_success=q.success if q else None,native_global_sha256=native_hash[-1],output_sha256=maps[-1],B_event=event,B_count=len(events))
            if arming.min_inliers:
                row.update(armed=arming.armed, writeback_activation_frame=arming.activation_frame)
            if gate is not None:row['B_gate']=gate
            if memory_event is not None:row['memory_reprojection']=memory_event
            if log is not None:
                log.write(json.dumps(row,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a)+'\n');log.flush()
            if not compact_logs and (t%25==0 or event):print('AR',scene,t,'B',len(events),flush=True)
            if frame_timing:
                end = time.perf_counter()
                frame_times.append(end-frame_start)
                component_times.append(dict(frame=t, point3r_seconds=encoder_seconds+inference_end-inference_start,
                                            sfm_replay_seconds=after_map-before_map,
                                            query_archived_seconds=q.seconds if q is not None else 0.,
                                            memory_seconds=before_map-write_start + memory_end-after_map))
    dump(p/'index.json',dict(scene=scene,frames=cfg['frames'],raw_frame_ids=cfg['raw_frame_ids'],maps=maps,native_global_hashes=native_hash,input_tensor_hashes=tensor_hash));dump(p/'query_stream.json',queries);dump(p/'B_events.json',events)
    seal = dict(index_sha256=sha(p/'index.json'),query_sha256=sha(p/'query_stream.json'),B_sha256=sha(p/'B_events.json'),all_outputs_before_evaluation=True,GT_predictive_reads=0,wall_seconds=time.perf_counter()-tic,method='SGM3R')
    seal.update(encoder_batch_size=ENCODER_BATCH_SIZE, tf32=True,
                fused_rope3d_enabled=fused_rope is not None)
    if arming.min_inliers:
        seal.update(writeback_arm_min_inliers=arming.min_inliers, armed=arming.armed,
                    writeback_activation_frame=arming.activation_frame)
    if 'memory_correction' in cfg:
        seal['memory_correction'] = memory_mode
    if amp_dtype is not None or compact_logs:
        seal.update(encoder_decoder_dtype=str(amp_dtype), compact_logs=compact_logs, amp_cache=amp_cache)
    if anchored is not None:
        dump(p/'memory_reprojections.json', reprojections)
        seal['memory_reprojections_sha256'] = sha(p/'memory_reprojections.json')
    if pruning:
        dump(p/'pruning_events.json', pruning_events)
        seal['pruning_events_sha256'] = sha(p/'pruning_events.json')
    if memory_mode == 'align_before_fuse':
        dump(p/'alignment_events.json', alignment_events)
        seal['alignment_events_sha256'] = sha(p/'alignment_events.json')
    dump(p/'seal.json', seal)
    if frame_timing:dump(p/'frame_seconds.json',frame_times)
    if component_times is not None:dump(p/'frame_components.json',component_times)

def predict(run_root):
    root=Path(run_root)
    for plan in json.loads((root/'protocol/sequences.json').read_text()):predict_scene(root,plan['scene'])
    dump(root/'protocol/all_predictions_sealed.json',dict(complete=True))
