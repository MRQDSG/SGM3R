import numpy as np

def estimate_depth_scale(observations):
 tracks={}
 for v in observations:
  zl=float(v['z_local']);zs=float(v['z_SfM_norm'])
  if np.isfinite([zl,zs]).all() and zl>0 and zs>0:tracks.setdefault(int(v['point3D_id']),[]).append(zl/zs)
 if not tracks:raise ValueError('no finite positive depth support')
 beta=float(np.median([np.median(v) for v in tracks.values()]))
 if not np.isfinite(beta) or beta<=0:raise ValueError('invalid depth scale')
 return beta
