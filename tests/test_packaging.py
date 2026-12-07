import ast,json,tempfile,unittest
from pathlib import Path
from point3r_sfm.runtime import ROOT, load_config
class PackagingTests(unittest.TestCase):
 def test_no_historical_absolute_paths_in_runtime(self):
  for p in (ROOT/'src').rglob('*.py'):self.assertNotIn('/Data/',p.read_text(),str(p))
 def test_frozen_config(self):
  for name in ['nrgbd_300','nrgbd_400','nrgbd_500','7scenes_300']:
   cfg=json.loads((ROOT/'configs'/f'sgm3r_{name}.json').read_text())
   self.assertEqual(cfg['schedule'],'map8_query4')
   self.assertEqual(cfg['query_reference_limit'],8)
   self.assertIs(cfg['audit_B'],False)
   self.assertEqual(cfg['memory_correction'],'damped100')
   self.assertIs(cfg['depth_landmark_fallback'],False)
   self.assertEqual(cfg['max_frames'],int(name.rsplit('_',1)[-1]))
   if cfg['dataset']=='nrgbd':
    self.assertEqual(cfg['pnp_max_error'],6.0)
 def test_new_config_defaults_to_incremental_and_historical_ar_uses_b(self):
  with tempfile.TemporaryDirectory() as temp:
   path=Path(temp)/'config.json'
   for config, expected in [({},'damped100'),({'method':'AR'},'current'),({'memory_correction':'current'},'current')]:
    path.write_text(json.dumps(config))
    self.assertEqual(load_config(path)['memory_correction'],expected)
 def test_source_parses(self):
  for p in (ROOT/'src').rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
if __name__=='__main__':unittest.main()
