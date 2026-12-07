import copy,hashlib
import numpy as np
import torch
from .native import clone

class WriteTracker:
    def __init__(self,meta=None):self.meta=copy.deepcopy(meta or []);self.payload=None
    def begin(self,f):self.frame=f;self.old_count=len(self.meta);self.payload=None
    def observe(self,j,threshold,min_indices,mask_add):
        assert j==0;self.payload=(min_indices.detach().cpu().numpy().copy(),mask_add.detach().cpu().numpy().copy())
    def finish(self,state):
        n=len(state['pos'][0]);groups={}
        if self.frame==0:
            groups={k:[k] for k in range(n)};self.meta=[None]*n
            self.written_patch_count = n
        else:
            nearest,add=self.payload
            for k in np.unique(nearest[~add]):groups[int(k)]=np.flatnonzero((nearest==k)&~add).tolist()
            for j,k in enumerate(np.flatnonzero(add)):groups[self.old_count+j]=[int(k)]
            # The actual write groups partition the row-major patch grid.
            written_patches = sorted(k for v in groups.values() for k in v)
            assert written_patches == list(range(768))
            self.written_patch_count = len(written_patches)
            self.meta.extend([None]*(n-len(self.meta)))
        rows=[]
        for k,patches in sorted(groups.items()):
            old=self.meta[k];record=dict(pointer_id=k,source_frame=self.frame,source_patches=patches,write_version=1 if old is None else old['write_version']+1);self.meta[k]=record;rows.append(record.copy())
        assert n==len(self.meta);return rows

def digest(x):
    h=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):h.update(v.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v):h.update(k.encode());visit(v[k])
        elif isinstance(v,(tuple,list)):
            for w in v:visit(w)
        else:h.update(str(v).encode())
    visit(x);return h.hexdigest()

def writeback_delta(T_P_depth, T_native):
    return T_P_depth @ np.linalg.inv(T_native)


def correct_written_positions(state,writes,T_P_depth,T_native,*,audit=True,delta=None):
    """Existing B formula; invoke only after current output has been captured."""
    before=clone(state) if audit else None
    if delta is None:
        delta = writeback_delta(T_P_depth,T_native)
    ids=torch.tensor([w['pointer_id'] for w in writes],device=state['pos'][0].device,dtype=torch.long);assert len(ids)>0
    p=state['pos'][0][ids].double();state['pos'][0][ids]=(p@torch.as_tensor(delta[:3,:3].T,device=p.device)+torch.as_tensor(delta[:3,3],device=p.device)).float()
    result = dict(Delta=delta,corrected_pointer_count=len(ids),written_pointer_versions=writes)
    if not audit:
        return dict(result,state_audited=False)
    for key in state:
        if key!='pos':assert digest(state[key])==digest(before[key]),key
    other=np.setdiff1d(np.arange(len(state['pos'][0])),ids.cpu().numpy());assert torch.equal(state['pos'][0][other],before['pos'][0][other])
    return dict(result,features_other_state_unchanged=True,unwritten_positions_unchanged=True)
