import unittest,tempfile,sqlite3,json,shutil,subprocess,sys,os
from pathlib import Path
from point3r_sfm.runtime import ROOT
class PrefixTests(unittest.TestCase):
 def test_prefix_database_has_no_future_endpoint(self):
  try:import pycolmap
  except ImportError:self.skipTest('install pinned pycolmap for worker integration test')
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);(p/'images').mkdir();(p/'prefixes').mkdir();template=ROOT/'src/point3r_sfm/sfm/templates'
   for n in ['common.py','prepare_prefix.py']:shutil.copy2(template/n,p/n)
   (p/'sequence.json').write_text(json.dumps(dict(frames=24,camera_params=[1.,1.,1.,1.])));(p/'protocol.json').write_text(json.dumps(dict(configuration={})))
   schema={'cameras':'CREATE TABLE cameras(camera_id INTEGER PRIMARY KEY,model INTEGER)', 'images':'CREATE TABLE images(image_id INTEGER PRIMARY KEY,name TEXT,camera_id INTEGER)','pose_priors':'CREATE TABLE pose_priors(image_id INTEGER PRIMARY KEY)', 'keypoints':'CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY,data BLOB)','descriptors':'CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY,data BLOB)','matches':'CREATE TABLE matches(pair_id INTEGER PRIMARY KEY,data BLOB)','two_view_geometries':'CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY,data BLOB)'}
   c=sqlite3.connect(p/'database.db')
   for s in schema.values():c.execute(s)
   c.execute('insert into cameras values(1,0)')
   for iid,f in [(10,0),(5,8),(2,16)]:
    name=f'frame-{f:06d}.color.png';(p/'images'/name).write_bytes(b'fixture');c.execute('insert into images values(?,?,1)',(iid,name))
    for tab in ['keypoints','descriptors']:c.execute(f'insert into {tab} values(?,?)',(iid,b'x'))
   for a,b in [(5,10),(2,5),(2,10)]:
    pair=a*2147483647+b
    for tab in ['matches','two_view_geometries']:c.execute(f'insert into {tab} values(?,?)',(pair,b'x'))
   c.commit();c.close();(p/'database_provenance.json').write_text(json.dumps(dict(schema=schema)))
   r=subprocess.run([sys.executable,str(p/'prepare_prefix.py'),'8'],cwd=p,capture_output=True,text=True);self.assertEqual(r.returncode,0,r.stderr)
   c=sqlite3.connect(p/'prefixes/000008/database.db');self.assertEqual({x[0] for x in c.execute('select image_id from images')},{5,10})
   for tab in ['matches','two_view_geometries']:self.assertEqual([x[0] for x in c.execute(f'select pair_id from {tab}')],[5*2147483647+10])

   c.close();shutil.rmtree(p/'prefixes/000008');(p/'prefix_preparation_8.json').unlink()
   from point3r_sfm.sfm.resident import ResidentWorker
   worker=ResidentWorker(p)
   try:
    for limit in [0,8,16]:
     worker.request('prepare',limit,'COLD',p/'resident.log')
     snapshot=p/'prefixes'/f'{limit:06d}'
     resident=sqlite3.connect(snapshot/'database.db')
     actual={tab:resident.execute('SELECT * FROM '+tab+' ORDER BY 1').fetchall() for tab in schema}
     resident.close();shutil.rmtree(snapshot)
     answer=subprocess.run([sys.executable,str(p/'prepare_prefix.py'),str(limit)],cwd=p,capture_output=True,text=True)
     self.assertEqual(answer.returncode,0,answer.stderr)
     reference=sqlite3.connect(snapshot/'database.db')
     expected={tab:reference.execute('SELECT * FROM '+tab+' ORDER BY 1').fetchall() for tab in schema}
     reference.close();self.assertEqual(actual,expected)
   finally:worker.close()
   self.assertEqual(worker.p.returncode,0)

if __name__=='__main__':unittest.main()
