"""Workspace-local utilities for the frozen causal SfM workers."""
from pathlib import Path
import os,sys,time,json,csv,hashlib,resource
import numpy as np
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parent;S=R
CFG=json.loads((R/'sequence.json').read_text());N=CFG['frames'];FR=list(range(0,N,CFG.get('keyframe_interval',8)));CAM=CFG['camera_params']
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return clean(x.item())
 if isinstance(x,float) and not np.isfinite(x):return None
 return x
def save(n,x):
 with (R/n).open('x') as f:json.dump(clean(x),f,indent=2,allow_nan=False)
def read(n):return json.loads((R/n).read_text())
def res(t,c,**kw):return dict(wall_seconds=time.perf_counter()-t,CPU_seconds=time.process_time()-c,RSS_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,**kw)
