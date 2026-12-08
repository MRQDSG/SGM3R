import json,hashlib,shutil,subprocess,sys
from pathlib import Path
from .runtime import ROOT,bootstrap,load_config
from .service import dump,sha
from .preprocessing import image_input, rgb_path

def prepare(config_path):
    config_path=Path(config_path).resolve();cfg=load_config(config_path);data=Path(cfg['data_root']).expanduser().resolve();out=Path(cfg['output_root']).expanduser().resolve()
    point,slot=bootstrap()
    from dust3r.point3r import Point3R # registration only
    from eval.mv_recon.data import build_dataset,DEFAULT_SCENES
    from eval.mv_recon.launch import parse_args
    weights=Path(cfg['checkpoint']).expanduser().resolve();assert sha(weights)==cfg['checkpoint_sha256']
    if out.exists() and any(out.iterdir()):raise FileExistsError('use a new empty output_root')
    out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir();(out/'protocol').mkdir();(out/'predictions').mkdir();(out/'workspaces').mkdir();manifest=[];plans=[]
    dataset=cfg.get('dataset','nrgbd');schedule=cfg.get('schedule','adaptive')
    keyframe_interval=cfg.get('keyframe_interval', 4 if schedule=='map4_query4' else 8)
    pnp_max_error=cfg.get('pnp_max_error', 12.0)
    for scene in cfg.get('scenes',DEFAULT_SCENES[dataset]):
        args=parse_args(['--model','point3r','--weights',str(weights),'--dataset',dataset,'--data_root',str(data),'--kf_every','2','--size','512','--max_frames',str(cfg['max_frames']),'--seed','0','--point3r_repo',str(point)])
        ds=build_dataset(args,scene)
        if dataset=='7scenes':
            count=sum('color' in p.name for p in (data/scene).iterdir())
            ids=list(range(0,count,2))[:cfg['max_frames']]
        else:
            ids=list(map(int,ds.tuple_list[0].split()[1:]))[:cfg['max_frames']]
        assert ids
        _,_,_,_,K=image_input(rgb_path(data,scene,ids[0],dataset),dataset)
        plan=dict(scene=scene,data_format=dataset,schedule=schedule,frames=len(ids),raw_frame_ids=ids,camera_params=[float(K[0,0]),float(K[1,1]),float(K[0,2]),float(K[1,2])],data_root=str(data),checkpoint=str(weights),checkpoint_sha256=cfg['checkpoint_sha256'],M=30,pnp_max_error=pnp_max_error,pnp_min_inlier_ratio=.25,keyframe_interval=keyframe_interval,LK=dict(window=21,levels=3))
        for key in ('query_interval', 'query_reference_limit', 'audit_B', 'b_holdout', 'local_extension', 'memory_correction', 'translation_damping', 'cross_anchor_pruning', 'depth_landmark_fallback', 'writeback_arm_min_inliers'):
            if key in cfg:
                plan[key] = cfg[key]
        d=out/'workspaces'/scene;d.mkdir(parents=True);(d/'images').mkdir();(d/'prefixes').mkdir();(d/'query_features').mkdir()
        for p in (Path(__file__).parent/'sfm/templates').glob('*.py'):shutil.copy2(p,d/p.name)
        dump(d/'sequence.json',plan);dump(d/'config.json',plan);protocol=json.loads((ROOT/'configs/sfm_protocol.json').read_text());protocol['configuration']['camera']['params']=plan['camera_params'];dump(d/'protocol.json',protocol)
        seals={}
        for t in range(0,len(ids),keyframe_interval):
            _,_,_,im,_=image_input(rgb_path(data,scene,ids[t],dataset),dataset);p=d/'images'/f'frame-{t:06d}.color.png';im.save(p);seals[str(p.relative_to(d))]=sha(p)
        dump(d/'SfM_RGB_seal.json',seals)
        for t,raw in enumerate(ids):manifest.append(dict(sequence=scene,input_index=t,raw_frame_id=raw,rgb=str(rgb_path(data,scene,raw,dataset)),rgb_sha256=sha(rgb_path(data,scene,raw,dataset))))
        plans.append(plan)
    # Freeze complete RGB lists before any native forward or map initialization.
    dump(out/'protocol/frame_manifest.json',manifest);dump(out/'protocol/sequences.json',plans);dump(out/'protocol/config.json',cfg)
    for plan in plans:
        scene=plan['scene'];d=out/'workspaces'/scene
        with (out/'logs'/f"{scene.replace('/', '__')}_features.log").open('w') as log:subprocess.run([sys.executable,str(d/'features.py')],cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)
    dump(out/'protocol/prepared.json',dict(complete=True,frame_manifest_sha256=sha(out/'protocol/frame_manifest.json'),GT_values_or_pose_predictive_reads=0))
    return out
