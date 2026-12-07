from common import *
import sqlite3,shutil,pycolmap as c
start=time.perf_counter();cpu=time.process_time();branch=sys.argv[1];t=int(sys.argv[2]);source=None if sys.argv[3]=='COLD' else Path(sys.argv[3]);do_fill=sys.argv[4]=='FILL';assert not do_fill, 'geometric fill forbidden in main arms';root=R/branch/'prefixes'/f'{t:06d}';root.mkdir(parents=True,exist_ok=False)
assert all(sha(R/n)==h for n,h in read('SfM_RGB_seal.json').items());old=R/'prefixes'/f'{t:06d}';shutil.copyfile(old/'database.db',root/'database.db');assert sha(old/'database.db')==sha(root/'database.db')
con=sqlite3.connect('file:'+str(root/'database.db')+'?mode=ro&immutable=1',uri=True);ids={i:dict(name=n,frame=int(n[6:12])) for i,n in con.execute('SELECT image_id,name FROM images')};assert max(z['frame'] for z in ids.values())<=t
for (pid,) in con.execute('SELECT pair_id FROM two_view_geometries'):
 a,b=divmod(pid,2147483647);assert a in ids and b in ids
assert con.execute('SELECT COUNT(*) FROM pose_priors').fetchone()[0]==0
cfg=read('protocol.json')['configuration'];mp=c.IncrementalPipelineOptions();mp.multiple_models=False;mp.num_threads=8;mp.mapper.num_threads=8;mp.ba_refine_focal_length=False;mp.ba_refine_principal_point=False;mp.ba_refine_extra_params=False;mp.mapper.abs_pose_refine_focal_length=False;mp.mapper.abs_pose_refine_extra_params=False
ba=c.BundleAdjustmentOptions();ba.refine_focal_length=False;ba.refine_principal_point=False;ba.refine_extra_params=False;ba.solver_options.num_threads=8
assert mp.summary()==cfg['options_summaries']['mapping'];assert ba.summary()==cfg['options_summaries']['bundle_adjustment'];c.set_random_seed(0)
oldreg=set();oldpoints=set();oldtracks=set();sourcehash={};fillstats=None;fillres=None
if source:
 sourcehash={p.name:sha(p) for p in source.glob('*.bin')};before=c.Reconstruction(str(source));oldreg=set(before.reg_image_ids());oldpoints=set(before.points3D);oldtracks={(int(pid),int(e.image_id),int(e.point2D_idx)) for pid,p in before.points3D.items() for e in p.track.elements};(root/'input_model').mkdir()
 if not do_fill:
  for p in source.glob('*.bin'):shutil.copyfile(p,root/'input_model'/p.name)

con.close();(root/'raw').mkdir();tt=time.perf_counter();cc=time.process_time();kwargs=dict(options=mp)
if source:kwargs['input_path']=str(root/'input_model')
maps=c.incremental_mapping(str(root/'database.db'),str(old/'images'),str(root/'raw'),**kwargs);mapping=res(tt,cc);status=dict(frame=t,branch=branch,available=False,model_count=len(maps),registered=0,registered_frames=[],points=0,source=str(source) if source else None,source_registered=len(oldreg),source_hashes=sourcehash,fill=fillstats)
explicit=None
if len(maps)==1:
 rec=next(iter(maps.values()));tt=time.perf_counter();cc=time.process_time();c.bundle_adjustment(rec,options=ba);explicit=res(tt,cc);(root/'model').mkdir();rec.write(str(root/'model'));reg=set(rec.reg_image_ids());tracks={(int(pid),int(e.image_id),int(e.point2D_idx)) for pid,p in rec.points3D.items() for e in p.track.elements}
 for i,im in rec.images.items():assert i in ids and im.name==ids[i]['name']
 for p in rec.points3D.values():
  for e in p.track.elements:assert e.image_id in ids
 for ca in rec.cameras.values():assert ca.width==512 and ca.height==384 and np.array_equal(ca.params,CAM)
 status.update(available=True,registered=len(reg),registered_images=len(reg),points=len(rec.points3D),points3D=len(rec.points3D),registered_frames=sorted(ids[i]['frame'] for i in reg),query_registered=any(ids[i]['frame']==t for i in reg),old_cameras_retained=len(oldreg&reg),old_points_retained=len(oldpoints&set(rec.points3D)),old_track_observations_retained=len(oldtracks&tracks),new_cameras=len(reg-oldreg),all_geometry_within_time=True,max_input_frame=max(v['frame'] for v in ids.values()))
if source:assert all(sha(source/n)==h for n,h in sourcehash.items())
save(str((root/'status.json').relative_to(R)),status);save(str((root/'resources.json').relative_to(R)),dict(total=res(start,cpu),mapping_including_internal_BA=mapping,explicit_BA=explicit,fill=fillres));save(str((root/'seal.json').relative_to(R)),{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p.name!='seal.json'});print('STAGE_DONE',status,flush=True)

# Deletion occurs only for this new stage after its seal; stored seal retains hashes of disposable files.
ephemeral=[]
for p in [root/'database.db',root/'raw',root/'input_model']:
 if p.exists():
  ephemeral.append(str(p.relative_to(root)))
  if p.is_dir():shutil.rmtree(p)
  else:p.unlink()
save(str((root/'ephemeral_files.json').relative_to(R)),dict(removed_after_seal=ephemeral,reason='bounded new experiment storage; causal final model retained',old_inputs_deleted=False))
