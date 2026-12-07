from common import *
import re,pycolmap as c
def assess(t,log):
 root=R/'prefixes'/f'{t:06d}';status=json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {};model=None;pp={};reasons=[];direct=None
 text=log.read_text();blocks=text.split('Bundle adjustment report')[1:];reports=[]
 for block in blocks:
  ri=re.search(r'Initial cost\s*:\s*([^\s]+)',block);rf=re.search(r'Final cost\s*:\s*([^\s]+)',block);rt=re.search(r'Termination\s*:\s*([^\n]+)',block)
  if ri and rf and rt:
   try:ic,fc=float(ri[1]),float(rf[1])
   except ValueError:ic=fc=float('nan')
   reports.append(dict(initial_reported_cost_px=ic,final_reported_cost_px=fc,termination=rt[1].strip(),finite=bool(np.isfinite([ic,fc]).all())))
 numerical=bool(re.search(r'(?i)(?<![a-z])(?:nan|infinity|inf)(?![a-z])|numerical failure|linear solver failure|residual.*(?:not finite|non-finite)',text))
 if not status.get('available'):reasons.append('model_unavailable')
 if (root/'model').exists():
  model=c.Reconstruction(str(root/'model'));ids={int(i):int(im.name[6:12]) for i,im in model.images.items()}
  for iid in model.reg_image_ids():
   im=model.images[iid];w=im.cam_from_world.matrix();T=np.eye(4);T[:3,:3]=w[:3,:3].T;T[:3,3]=-T[:3,:3]@w[:3,3];pp[ids[iid]]=T
  if any(not np.isfinite(T).all() for T in pp.values()):reasons.append('nonfinite_camera_pose')
  if any(not np.isfinite(cam.params).all() for cam in model.cameras.values()):reasons.append('nonfinite_camera_intrinsics')
  if any(not np.isfinite(p.xyz).all() for p in model.points3D.values()):reasons.append('nonfinite_points')
  total=0.;n=0;bad=0
  for p in model.points3D.values():
   for e in p.track.elements:
    assert ids[e.image_id]<=t;im=model.images[e.image_id];w=im.cam_from_world.matrix();x=w[:3,:3]@p.xyz+w[:3,3]
    if not np.isfinite(x).all() or x[2]==0:bad+=1;continue
    uv=np.array([CAM[0]*x[0]/x[2]+CAM[2],CAM[1]*x[1]/x[2]+CAM[3]]);er=uv-im.points2D[e.point2D_idx].xy
    if np.isfinite(er).all():total+=float(er@er);n+=1
    else:bad+=1
  direct=dict(SSE_px=total if not bad else None,observations=n,undefined_or_nonfinite=bad,RMS_pixel_norm=float(np.sqrt(total/n)) if n and not bad else None)
  if bad or n==0 or not np.isfinite(total):reasons.append('nonfinite_or_missing_reprojection_cost')
 else:reasons.append('no_model_files')
 if not reports:reasons.append('BA_summary_missing')
 elif any(not v['finite'] or any(s in v['termination'].lower() for s in ['failure','user abort']) for v in reports):reasons.append('BA_numerical_or_solver_failure')
 if numerical:reasons.append('logged_numerical_failure')
 # Iteration limit / No convergence alone is intentionally NOT a failure.
 coordinate_valid=not reasons
 structure_reasons=list(reasons)
 if len(pp)<3:structure_reasons.append('registered_images_below3')
 if model is None or len(model.points3D)==0:structure_reasons.append('no_retained_3D_structure')
 baseline=None;tol=None
 if pp:
  a=min(pp);baseline=max(float(np.linalg.norm(T[:3,3]-pp[a][:3,3])) for T in pp.values());tol=64*np.finfo(float).eps*max(1.,max(np.linalg.norm(T[:3,3]) for T in pp.values()))
 if baseline is None or not np.isfinite(baseline) or baseline<=tol:structure_reasons.append('baseline_numerically_zero')
 return pp,dict(checkpoint=t,initialization_admission_pass=not structure_reasons,coordinate_and_BA_valid=coordinate_valid,reasons=structure_reasons,coordinate_BA_reasons=reasons,registered_frames=sorted(pp),registered_images=len(pp),points3D=len(model.points3D) if model else 0,max_baseline_from_earliest=baseline,baseline_tolerance=tol,BA_reports=reports,iteration_limit_alone_is_failure=False,logged_numerical_failure=numerical,direct_cost=direct,reused192=False,query_model_executed=True,restore_source=None)
