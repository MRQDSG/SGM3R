"""Native Point3R step expressions from the verified experiment. No training."""
import torch
def clone(x,device=None):
 if torch.is_tensor(x):return x.detach().clone().to(device) if device else x.detach().clone()
 if isinstance(x,dict):return {k:clone(v,device) for k,v in x.items()}
 if isinstance(x,list):return [clone(v,device) for v in x]
 return x

class StockStepper:
 """Same one-iteration expressions as stock _forward_merge, single-image encoding."""
 def __init__(self,model):self.model=model;self.state=None;self.event_kw=None
 def step(self,i,enc,capture=False,memory_weights=None,*,before_write=None,amp_dtype=None):
  m=self.model;shape,feat,pos=enc
  if i==0:
   memory,_=m._init_memory(feat,pos)
   self.state={'memory':memory,'pose':m.pose_retriever.mem.expand(feat.shape[0],-1,-1),'init':memory.clone(),'imgpos':None,'pos':None}
  s=self.state;memory=s['memory'];p=s['pos'];mask=None;mask_all_valid=False
  if i>=2:
   maxlen=max(f.shape[0] for f in memory);mask_all_valid=all(len(f)==maxlen for f in memory);mf=[];mp=[];mm=[]
   for f,v in zip(memory,p):
    pad=maxlen-len(f);mf.append(torch.cat([f,torch.zeros(pad,f.shape[1],device=f.device)]));mp.append(torch.cat([v,torch.zeros(pad,v.shape[1],device=v.device)]));mm.append(torch.cat([torch.ones(len(f),device=f.device),torch.zeros(pad,device=f.device)]))
   memory=torch.stack(mf);p=torch.stack(mp);mask=torch.stack(mm)
  globalfeat=m._get_img_level_feat(feat)
  if amp_dtype is not None:globalfeat=globalfeat.float()
  posefeat=m.pose_token.expand(feat.shape[0],-1,-1) if i==0 else m.pose_retriever.inquire(globalfeat,s['pose'])
  if isinstance(memory_weights,(list,tuple)):
   memory_weights=torch.stack([torch.nn.functional.pad(w,(0,memory.shape[1]-len(w)),value=1) for w in memory_weights])
  if memory_weights is not None and memory_weights.ndim==1:memory_weights=memory_weights[None]
  with torch.autocast(device_type=feat.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
   newmemory,dec=m._recurrent_rollout(i,mask,memory,p,feat,s['imgpos'],posefeat,None,point3r_tag=True,mask_memory_all_valid=mask_all_valid,memory_weights=memory_weights)
   newpose=m.pose_retriever.update_mem(s['pose'],globalfeat,dec[-1][:,:1])
  inputs=[dec[0].float(),dec[m.dec_depth*2//4][:,1:].float(),dec[m.dec_depth*3//4][:,1:].float(),dec[m.dec_depth].float()]
  result=m._downstream_head(inputs,shape,pos=pos)
  um=torch.tensor([False]*memory.shape[0],device=memory.device)[:,None,None].float()
  memory=newmemory*um+memory*(1-um)
  up=torch.tensor([True]*s['pose'].shape[0],device=s['pose'].device)[:,None,None].float()
  s['pose']=newpose*up+s['pose']*(1-up)
  init=s['init']
  if mask is not None:
   memory=[f[k.bool()] for f,k in zip(memory,mask)];p=[v[k.bool()] for v,k in zip(p,mask)];init=[f.clone().detach() for f in memory]
  write_feat, write_dec = (feat.float(), dec[-1].float()) if amp_dtype is not None else (feat, dec[-1])
  kw=dict(pts3d=result['pts3d_in_other_view'].clone().detach(),init_memory_feat=init,memory_feat=memory,memory_pos=clone(p),feat_i=write_feat.clone().detach(),dec_i=write_dec[:,1:].clone().detach(),shape_i=shape)
  if capture:self.event_kw=clone(kw)
  if before_write is not None:
   transform = before_write(result)
   if transform is not None:
    kw['transform_candidates'] = transform
  memory,p,init,imgpos=m._forward_addmemory_merge(i,**kw)
  s.update(memory=memory,pos=p,init=init,imgpos=imgpos)
  return result
