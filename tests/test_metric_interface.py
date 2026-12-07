import unittest
import torch
from point3r_sfm.runtime import bootstrap
bootstrap()
from dust3r.point3r import Point3R
from eval.mv_recon.criterion import get_pred_pts3d
class MetricInterfaceTests(unittest.TestCase):
 def test_global_map_not_transformed_again(self):
  x=torch.arange(18).reshape(1,2,3,3).float();pose=torch.eye(4)[None];pose[0,0,3]=100
  y=get_pred_pts3d({'camera_pose':pose},{'pts3d_in_other_view':x},use_pose=True)
  self.assertTrue(torch.equal(x,y))
if __name__=='__main__':unittest.main()
