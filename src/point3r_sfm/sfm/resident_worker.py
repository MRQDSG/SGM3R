"""Persistent interpreter; incremental_mapping still restores the accepted model."""
import sys,os,json,sqlite3,runpy,time,traceback,shutil,itertools
from pathlib import Path
ROOT=Path(sys.argv[1]).resolve();os.chdir(ROOT);sys.path.insert(0,str(ROOT))
# Import expensive libraries once. No future reconstruction or DatabaseCache is created.
import pycolmap,numpy
source=sqlite3.connect('file:'+str(ROOT/'database.db')+'?mode=ro',uri=True)
active=sqlite3.connect(ROOT/'historical_active.db');schema=json.loads((ROOT/'database_provenance.json').read_text())['schema']
for table in ['cameras','images','pose_priors','keypoints','descriptors','matches','two_view_geometries']:active.execute(schema[table])
active.commit();admitted=set();cameras=set();last=-1

def prepare(limit):
 global last
 assert limit>last
 images=[row for row in source.execute('SELECT * FROM images ORDER BY image_id') if int(row[1][6:12])<=limit];allids={row[0] for row in images};new=allids-admitted
 def insert(table,rows):
  if rows:active.executemany('INSERT INTO '+table+' VALUES ('+','.join('?' for _ in rows[0])+')',rows)
 cams={row[2] for row in images}-cameras;insert('cameras',[row for row in source.execute('SELECT * FROM cameras') if row[0] in cams]);insert('images',[row for row in images if row[0] in new])
 for table in ['keypoints','descriptors']:
  insert(table,[row for row in source.execute('SELECT * FROM '+table+' ORDER BY image_id') if row[0] in new])
 for table in ['matches','two_view_geometries']:
  rows=[]
  for row in source.execute('SELECT * FROM '+table+' ORDER BY pair_id'):
   a,b=divmod(row[0],2147483647)
   if a in allids and b in allids and (a in new or b in new):rows.append(row)
  insert(table,rows)
 active.commit();admitted.update(new);cameras.update(cams);last=limit
 # Mapping sees this physical historical snapshot, never the full source cache.
 p=ROOT/'prefixes'/f'{limit:06d}';p.mkdir();(p/'images').mkdir()
 for row in images:(p/'images'/row[1]).symlink_to(ROOT/'images'/row[1])
 db=sqlite3.connect(p/'database.db');active.backup(db);db.close()
 for (name,) in active.execute('SELECT name FROM images'):assert int(name[6:12])<=limit
 assert active.execute('SELECT COUNT(*) FROM pose_priors').fetchone()[0]==0
 (p/'causal_incremental.json').write_text(json.dumps(dict(limit=limit,stable_image_ids=sorted(allids),new_ids=sorted(new),no_future_endpoints=True,append_only=True,immutable_mapping_snapshot=True)))

print(json.dumps(dict(ready=True)),flush=True)
for line in sys.stdin:
 cmd=json.loads(line)
 if cmd['op']=='close':break
 savedout=os.dup(1);savederr=os.dup(2);ok=True;error=None;started=time.perf_counter()
 try:
  with open(cmd['log'],'a') as log:
   os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
   if cmd['op']=='prepare':prepare(cmd['frame'])
   elif cmd['op']=='map':
    sys.argv=[str(ROOT/'worker.py'),'shared',str(cmd['frame']),cmd['source'],'NONE'];runpy.run_path(str(ROOT/'worker.py'),run_name='__main__')
   else:raise ValueError(cmd)
 except BaseException:error=traceback.format_exc();ok=False
 finally:
  sys.stdout.flush();sys.stderr.flush();os.dup2(savedout,1);os.dup2(savederr,2);os.close(savedout);os.close(savederr)
 print(json.dumps(dict(ok=ok,error=error,seconds=time.perf_counter()-started)),flush=True)
 if not ok:break
active.close();source.close()
