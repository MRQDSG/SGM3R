from pathlib import Path
import json,hashlib,gc
import numpy as np
from .runtime import bootstrap
from .storage import load_map
from .service import dump,sha
from .native_diagnostics import native_frame_diagnostics

def evaluate(run_root,budget=None,*,native_diagnostics=False):
    point,_=bootstrap()
    import torch
    from dust3r.point3r import Point3R # registration, no weight load
    from torch.utils.data._utils.collate import default_collate
    from eval.mv_recon.data import build_dataset
    from eval.mv_recon.launch import parse_args
    from eval.mv_recon.metrics import collect_metric_arrays,compute_open3d_metrics
    root=Path(run_root).resolve()
    if budget is None:
        budget=json.loads((root/'protocol/config.json').read_text())['max_frames']
    assert (root/'protocol/all_predictions_sealed.json').exists();plans=json.loads((root/'protocol/sequences.json').read_text());rows=[]
    for cfg in plans:
        scene=cfg['scene'];p=root/'predictions'/scene;seal=json.loads((p/'seal.json').read_text());assert seal['all_outputs_before_evaluation'] and sha(p/'index.json')==seal['index_sha256'];ix=json.loads((p/'index.json').read_text());N=min(budget or cfg['frames'],cfg['frames']);out=root/'metrics'/f'n{budget or cfg["frames"]}'/scene;out.mkdir(parents=True,exist_ok=True)
        metrics_path = out/'metrics.json'
        diagnostic_path = out/'native_diagnostics.json'
        score_native = native_diagnostics and not diagnostic_path.exists()
        if metrics_path.exists() and not score_native:rows.append(json.loads(metrics_path.read_text()));continue
        torch.set_num_threads(8);torch.manual_seed(0);np.random.seed(0)
        dataset_name=cfg.get('data_format','nrgbd')
        args=parse_args(['--model','point3r','--weights',cfg['checkpoint'],'--dataset',dataset_name,'--data_root',cfg['data_root'],'--kf_every','2','--size','512','--max_frames',str(N),'--max_points','999999','--seed','0','--point3r_repo',str(point),'--device','cpu']);args.center_crop=224;args.icp_thresh=.1
        dataset=build_dataset(args,scene)
        ids=ix['raw_frame_ids'][:N]
        assert ids==cfg['raw_frame_ids'][:N]
        if dataset_name=='7scenes':
            ids=[f'{frame:06d}' for frame in ids]
        else:
            assert list(map(int,dataset.tuple_list[0].split()[1:N+1]))==ids
        dataset.tuple_list=[' '.join([scene,*map(str,ids)])]
        views=dataset[0]
        for t,v in enumerate(views):assert hashlib.sha256(v['img'][None].numpy().tobytes()).hexdigest()==ix['input_tensor_hashes'][t]
        maps = [load_map(p/'maps', h) for h in ix['maps'][:N]]
        if score_native:
            query_path = p/'query_stream.json'
            assert sha(query_path) == seal['query_sha256']
            diagnostic = native_frame_diagnostics(views, maps, json.loads(query_path.read_text()), args.center_crop)
            diagnostic['fit_map_sha256'] = ix['maps'][0]
            dump(diagnostic_path, diagnostic)
        if metrics_path.exists():
            rows.append(json.loads(metrics_path.read_text()));del views,maps;continue
        batch=default_collate([views]);del views;preds=[dict(pts3d_in_other_view=torch.from_numpy(points[None])) for points in maps];del maps
        with torch.no_grad():a,b,masks,colors=collect_metric_arrays(batch,preds,args)
        del preds,batch;gc.collect();m=compute_open3d_metrics(a,b,masks,colors,args);row=dict(sequence=scene,method='SGM3R',budget=budget or N,actual_frames=N,Acc_mm=m['Acc']*1000,Comp_mm=m['Comp']*1000,NC=(m['NC1']+m['NC2'])/2,prediction_seal_sha256=sha(p/'seal.json'));dump(out/'metrics.json',row);rows.append(row);del a,b,masks,colors;gc.collect()
    dest=root/'metrics'/f'n{budget or plans[0]["frames"]}'
    dump(dest/'per_sequence.json',rows)
    summary=dict(method='SGM3R',coverage=len(rows),expected=len(plans),Acc_mm=float(np.mean([x['Acc_mm'] for x in rows])),Comp_mm=float(np.mean([x['Comp_mm'] for x in rows])),NC=float(np.mean([x['NC'] for x in rows])))
    dump(dest/'summary.json',summary)
    return rows
