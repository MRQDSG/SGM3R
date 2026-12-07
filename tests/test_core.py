import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from point3r_sfm.scheduler import QueryScheduler,QueryResult
from point3r_sfm.pointer import correct_written_positions
from point3r_sfm.storage import save_map,load_map

class CoreTests(unittest.TestCase):
 def result(self,t,ok):
  return QueryResult(t,1,t-1,ok,np.eye(4) if ok else None,np.zeros((30,2)) if ok else None)
 def test_adaptive_timeline(self):
  q=QueryScheduler('Adaptive',30);q.ready(63);self.assertFalse(q.decide(63)[0]);self.assertTrue(q.decide(64)[0]);q.accept(self.result(64,True));self.assertFalse(q.decide(68,29)[0]);self.assertTrue(q.decide(72,20)[0]);q.accept(self.result(72,False));self.assertFalse(q.decide(79,0)[0]);self.assertTrue(q.decide(80,0)[0])
 def test_map4_query4_startup_and_fixed_cadence(self):
  q=QueryScheduler('Fixed40',30,fixed_interval=4)
  q.ready(8)
  self.assertFalse(q.decide(8)[0])
  self.assertTrue(q.decide(9)[0])
  q.accept(self.result(9,False))
  self.assertFalse(q.decide(16)[0])
  self.assertTrue(q.decide(17)[0])
  q.accept(self.result(17,True))
  self.assertFalse(q.decide(20)[0])
  self.assertTrue(q.decide(21)[0])
  q.accept(self.result(21,False))
  self.assertTrue(q.decide(25)[0])
 def test_actual_written_positions_only(self):
  pos=torch.tensor([[1.,2,3],[4,5,6],[7,8,9]]);features=torch.arange(3*768).reshape(3,768).float();state=dict(pos=[pos.clone()],memory=[features.clone()],init=[features.clone()],pose=torch.zeros(1,1,4),imgpos=torch.ones(1,3,3));native=np.eye(4);native[0,3]=2;target=np.eye(4);target[1,3]=5
  e=correct_written_positions(state,[dict(pointer_id=1,source_frame=3,source_patches=[0],write_version=4)],target,native);expected=pos[1]+torch.tensor([-2.,5,0]);self.assertTrue(torch.equal(state['pos'][0][1],expected));self.assertTrue(torch.equal(state['pos'][0][[0,2]],pos[[0,2]]));self.assertTrue(torch.equal(state['memory'][0],features));self.assertTrue(e['features_other_state_unchanged'])
 def test_lossless_maps(self):
  a=np.random.default_rng(0).normal(size=(384,512,3)).astype(np.float32)
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);h=save_map(p,a);self.assertTrue(np.array_equal(load_map(p,h),a))
 def test_map_must_be_historical(self):
  x=self.result(5,True);x.map_max_frame=5
  with self.assertRaises(AssertionError):x.validate(30)
if __name__=='__main__':unittest.main()
