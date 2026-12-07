from common import *
import sqlite3,itertools,gzip,pycolmap as c
start=time.perf_counter();cpu=time.process_time();limit=int(sys.argv[1]);root=R/'prefixes'/f'{limit:06d}';root.mkdir(exist_ok=False);cfg=read('protocol.json')['configuration'];source=sqlite3.connect('file:'+str(S/'database.db')+'?mode=ro',uri=True)
t0=time.perf_counter();c0=time.process_time();images=[row for row in source.execute('SELECT * FROM images ORDER BY image_id') if int(row[1][6:12])<=limit];ids={row[0] for row in images};framebyid={row[0]:int(row[1][6:12]) for row in images};assert ids and max(framebyid.values())<=limit
(root/'images').mkdir()
for row in images:(root/'images'/row[1]).symlink_to(S/'images'/row[1])
con=sqlite3.connect(root/'database.db');schema=read('database_provenance.json')['schema']
for table in ['cameras','images','pose_priors','keypoints','descriptors','matches','two_view_geometries']:con.execute(schema[table])
record_manifest=[];tablecounts={}
def rowhash(row):
 h=hashlib.sha256()
 for v in row:
  b=v if isinstance(v,bytes) else repr(v).encode();h.update(str(len(b)).encode()+b':'+b)
 return h.hexdigest()
def insert(table,rr):
 if rr:con.executemany('INSERT INTO '+table+' VALUES ('+','.join('?' for _ in rr[0])+')',rr)
 tablecounts[table]=len(rr)
 for row in rr:record_manifest.append(dict(table=table,record_id=int(row[0]),source_row_sha256=rowhash(row)))
cameraids={row[2] for row in images};insert('cameras',[row for row in source.execute('SELECT * FROM cameras') if row[0] in cameraids]);insert('images',images)
for table in ['keypoints','descriptors']:
 rr=source.execute('SELECT * FROM '+table+' WHERE image_id IN ('+','.join('?' for _ in ids)+') ORDER BY image_id',tuple(sorted(ids))).fetchall();insert(table,rr)
pairids=sorted(min(a,b)*2147483647+max(a,b) for a,b in itertools.combinations(ids,2))
for table in ['matches','two_view_geometries']:
 rr=[]
 for k in range(0,len(pairids),500):rr+=source.execute('SELECT * FROM '+table+' WHERE pair_id IN ('+','.join('?' for _ in pairids[k:k+500])+')',pairids[k:k+500]).fetchall()
 for row in rr:
  a,b=divmod(row[0],2147483647);assert a in ids and b in ids and framebyid[a]<=limit and framebyid[b]<=limit
 insert(table,sorted(rr))
assert con.execute('SELECT COUNT(*) FROM pose_priors').fetchone()[0]==0;con.commit();con.close();source.close()
with gzip.open(root/'input_records.json.gz','xt') as h:json.dump(dict(latest_allowed_frame=limit,images=[dict(image_id=r[0],frame=framebyid[r[0]],name=r[1],source=str(S/'database.db')) for r in images],table_counts=tablecounts,records=record_manifest,no_pose_priors=True,no_full_model_state=True,physical_image_directory_only_prefix=True,restore_source=None),h,indent=2)
copyres=res(t0,c0,feature_extractions=0,new_matching=0,records_copied=tablecounts)
save('prefix_preparation_'+str(limit)+'.json',copyres)
print('PREFIX_DB_READY',limit,flush=True)
