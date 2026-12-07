"""Branch-independent map maintenance and read-only single-frame PnP.

Only independent pairwise cache rows are reused; every mapping database is
physically filtered to arrived keyframes. Queries never modify reconstruction.
"""
import ast,json,sqlite3,subprocess,time,sys,hashlib
from pathlib import Path
import numpy as np
from .b_holdout import HeldOutMatches, align_map_points, reserve_matches
from .scheduler import QueryResult

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()

def dump(p,x):
    def conv(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,Path):return str(v)
        raise TypeError(type(v))
    p.write_text(json.dumps(x,indent=2,default=conv,allow_nan=False))


def place_map_pose(pose, origin, anchor, baseline, scale):
    placed = np.eye(4)
    placed[:3, :3] = anchor[:3, :3] @ origin[:3, :3].T @ pose[:3, :3]
    placed[:3, 3] = (anchor[:3, 3] + scale * anchor[:3, :3] @ origin[:3, :3].T
                     @ (pose[:3, 3] - origin[:3, 3]) / baseline)
    return placed


class SharedSfM:
    def __init__(self,root,config):
        import pycolmap as c
        self.c=c;self.root=Path(root);self.cfg=config;self.N=config['frames'];self.CAM=config['camera_params'];self.M=config['M'];self.version=0;self.max_frame=-1;self.rec=None;self.source=None;self.ref=None;self.ready_at=None;self.init_seconds=0.;self.map_seconds=0.;self.feature_seconds=0.;self.records=[];self.native={};self.localz={};self.query_cache={};self.keyframe_features={}
        self.db=sqlite3.connect('file:'+str(self.root/'database.db')+'?mode=ro',uri=True,check_same_thread=False)
        self.dbimages={int(n[6:12]):(int(i),n) for i,n in self.db.execute('SELECT image_id,name FROM images')}
        # Extract only the existing admission function, without importing experiment globals.
        tree=ast.parse((self.root/'assess_source.py').read_text());ns=dict(R=self.root/'shared',np=np,json=json,re=__import__('re'),c=c,CAM=self.CAM)
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='assess'],type_ignores=[]),'assess_source.py','exec'),ns);self.assess=ns['assess']
        from .sfm.resident import ResidentWorker
        from .sfm.query_sift import QuerySiftWorker
        self.worker=ResidentWorker(self.root)
        self.query_sift_worker = QuerySiftWorker()
        self.local_extension = None
        self.depth_landmarks = None
        if config.get('depth_landmark_fallback', False):
            from .sfm.depth_landmarks import DepthLandmarks
            self.depth_landmarks = DepthLandmarks()
        if config.get('local_extension', False):
            from .sfm.local_extension import LocalMapExtension

            self.local_extension = LocalMapExtension(self.root, config['keyframe_interval'])

    def __enter__(self):return self

    def __exit__(self,*exc):
        try:
            self.query_sift_worker.close()
        finally:
            try:self.worker.close()
            finally:self.db.close()

    def features(self,f):
        if f in self.keyframe_features:return self.keyframe_features[f]
        iid,_=self.dbimages[f];rr,cc,b=self.db.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?',(iid,)).fetchone();xy=np.frombuffer(b,np.float32).reshape(rr,cc)[:,:2].copy();rr,cc,b=self.db.execute('SELECT rows,cols,data FROM descriptors WHERE image_id=?',(iid,)).fetchone();de=np.frombuffer(b,np.uint8).reshape(rr,cc).astype(np.float32)/512.;self.keyframe_features[f]=(xy,de);return xy,de

    def record_depth_landmarks(self, frame, pointmap, confidence):
        self.depth_landmarks.record(frame, self.features(frame)[0], pointmap, confidence)

    def update(self,f,native,local):
        """Called after frame f native outputs; snapshot first usable at f+1."""
        if f%self.cfg['keyframe_interval']:return
        started=time.perf_counter()
        if self.ref is None:
            assert native is not None and local is not None
            self.native[f]=native.copy();xy,_=self.features(f);ij=np.floor(xy).astype(int);self.localz[f]=local[ij[:,1],ij[:,0],2].copy()
        else:
            assert native is None and local is None, 'frozen map updates must not consume corrected branch predictions'
        log=self.root/'map_logs'/f'{f:06d}.log';log.parent.mkdir(exist_ok=True)
        with log.open('w') as out:
            self.worker.request('prepare',f,'COLD',log)
            self.worker.request('map',f,str(self.source) if self.source else 'COLD',log)
        poses,admission=self.assess(f,log);root=self.root/'shared/prefixes'/f'{f:06d}'
        assert all(t<=f for t in poses)
        accepted=admission['initialization_admission_pass']
        if self.ref is not None:accepted=accepted and self.ref['a'] in poses and self.ref['b'] in poses
        reason=None;extension_record=None;source=root/'model'
        if accepted:
            rec=self.c.Reconstruction(str(source))
            for im in rec.images.values():assert int(im.name[6:12])<=f
            for p in rec.points3D.values():
                for e in p.track.elements:assert int(rec.images[e.image_id].name[6:12])<=f
            if self.ref is None:
                try:self._freeze_scale(rec,poses,f)
                except ValueError as e:reason=str(e)
        if self.local_extension is not None and self.ref is not None and self.rec is not None:
            previous_ids = set(self.rec.reg_image_ids())
            candidate = rec if accepted else self.rec
            grew = bool(set(candidate.reg_image_ids()) - previous_ids)
            extension, extension_record = self.local_extension.maybe_extend(self.c,f,candidate,self.ref,grew)
            if extension is not None:
                rec, source = extension
                poses = {int(rec.images[i].name[6:12]): rec.images[i].cam_from_world.inverse().matrix()
                         for i in rec.reg_image_ids()}
                accepted = True
        if accepted:
            self.rec=rec;self.source=source;self.version+=1;self.max_frame=f
            dump(root/'map_manifest.json',dict(version=self.version,max_frame=f,registered_frames=sorted(poses),all_tracks_historical=True,hashes={p.name:sha(p) for p in self.source.glob('*.bin')}))
            if self.ref is not None and self.ready_at is None:self.ready_at=f
        elapsed=time.perf_counter()-started;self.map_seconds+=elapsed
        if self.ready_at is None or self.ready_at==f:self.init_seconds+=elapsed
        row=dict(frame=f,map_version=self.version,map_max_frame=self.max_frame,accepted=accepted,scale_frozen=self.ref is not None,ready_at=self.ready_at,scale_failure=reason,seconds=elapsed,admission=admission,map_source=str(self.source) if self.source else None)
        if extension_record is not None:
            row['local_extension'] = extension_record
        self.records.append(row);dump(self.root/'map_history.json',self.records)
        with (self.root/'map_history.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')

    def _freeze_scale(self,rec,poses,f):
        from .depth_rule import estimate_depth_scale
        a=min(poses);b=min((k for k in poses if k!=a),key=lambda k:(-np.linalg.norm(poses[k][:3,3]-poses[a][:3,3]),k));Ta=poses[a];d=float(np.linalg.norm(poses[b][:3,3]-Ta[:3,3]));assert d>0
        X=np.array([Ta[:3,:3].T@(poses[k][:3,3]-Ta[:3,3])/d for k in sorted(poses)]);V=np.array([self.native[a][:3,:3].T@(self.native[k][:3,3]-self.native[a][:3,3]) for k in sorted(poses)]);beta_center=float(np.sum(X*V)/np.sum(X*X))
        if not np.isfinite(beta_center) or beta_center<=0:raise ValueError('existing positive center-scale admission failed')
        observations=[]
        for pid,p in rec.points3D.items():
            for e in p.track.elements:
                im=rec.images[e.image_id];k=int(im.name[6:12]);w=im.cam_from_world.matrix();ki=int(e.point2D_idx);xy,_=self.features(k);assert np.array_equal(xy[ki].astype(float),im.points2D[ki].xy)
                observations.append(dict(point3D_id=int(pid),z_local=float(self.localz[k][ki]),z_SfM_norm=float((w[:,:3]@p.xyz+w[:,3])[2]/d),frame=k))
        beta=estimate_depth_scale(observations);self.ref=dict(a=a,b=b,beta_depth=beta,beta_center=beta_center,U_reference_c2w=self.native[a].copy(),frozen_at=f,observations=len(observations))
        dump(self.root/'depth_scale.json',self.ref);dump(self.root/'initialization_depth_observations.json',observations)

    def _registered_poses(self):
        return {int(self.rec.images[i].name[6:12]): self.rec.images[i].cam_from_world.inverse().matrix()
                for i in self.rec.reg_image_ids()}

    def _placement_reference(self, poses):
        origin = poses[self.ref['a']]
        baseline = float(np.linalg.norm(poses[self.ref['b']][:3, 3] - origin[:3, 3]))
        return origin, np.asarray(self.ref['U_reference_c2w']), baseline, self.ref['beta_depth']

    def anchor_poses(self):
        """Cameras in the same frozen reference gauge as the PnP output."""
        poses = self._registered_poses()
        origin, anchor, baseline, scale = self._placement_reference(poses)
        if not np.isfinite(baseline) or baseline <= np.finfo(float).eps:
            return {}
        return {frame: place_map_pose(pose, origin, anchor, baseline, scale)
                for frame, pose in poses.items()}

    def _query_features(self, t, gray):
        if t in self.dbimages:
            return self.features(t)
        if self.cfg.get('schedule') not in ('map4_query4', 'map8_query4'):
            return self._query_features_in_process(t, gray)
        import cv2
        from contextlib import closing
        from tempfile import TemporaryDirectory

        cache = self.root / 'query_features' / f'{t:06d}'
        cache.mkdir(parents=True, exist_ok=True)
        params = ','.join(map(str, self.CAM))
        worker = Path(__file__).parent / 'sfm' / 'query_sift.py'
        for attempt in range(4):
            with TemporaryDirectory(prefix='sgm3r-sift-') as temporary:
                directory = Path(temporary)
                if not cv2.imwrite(str(directory / 'frame.png'), gray):
                    raise OSError(f'failed to write query image for frame {t}')
                resident = attempt == 0
                log_path = (cache.parent / 'resident_sift.log' if resident
                            else cache / f'extract_{attempt - 1}.log')
                with log_path.open('a' if resident else 'w') as log:
                    try:
                        if resident:
                            self.query_sift_worker.extract(directory, params, log)
                        else:
                            subprocess.run([sys.executable, '-B', str(worker), str(directory), params],
                                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=30)
                    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                        if not resident and (attempt == 3 or not isinstance(error, subprocess.TimeoutExpired)):
                            raise
                        print(f'frame {t}: {error}', file=log, flush=True)
                        continue
                with closing(sqlite3.connect(directory / 'query.db')) as con:
                    rows, cols, data = con.execute('SELECT rows,cols,data FROM keypoints').fetchone()
                    xy = np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2].copy()
                    rows, cols, data = con.execute('SELECT rows,cols,data FROM descriptors').fetchone()
                    descriptors = np.frombuffer(data, np.uint8).reshape(rows, cols).astype(np.float32) / 512.
                return xy, descriptors

    def _query_features_in_process(self,t,gray):
        if t in self.dbimages:return self.features(t)
        # Same CPU SIFT options and descriptor quantization as existing database.
        cache=self.root/'query_features'/f'{t:06d}';cache.mkdir(parents=True,exist_ok=True)
        import cv2
        image=cache/'frame.png';cv2.imwrite(str(image),gray)
        c=self.c;ex=c.SiftExtractionOptions();ex.num_threads=8;reader=c.ImageReaderOptions();reader.camera_model='PINHOLE';reader.camera_params=','.join(map(str,self.CAM))
        c.extract_features(str(cache/'query.db'),str(cache),image_list=['frame.png'],camera_mode=c.CameraMode.SINGLE,camera_model='PINHOLE',reader_options=reader,sift_options=ex,device=c.Device.cpu)
        con=sqlite3.connect(cache/'query.db');rr,cc,b=con.execute('SELECT rows,cols,data FROM keypoints').fetchone();xy=np.frombuffer(b,np.float32).reshape(rr,cc)[:,:2].copy();rr,cc,b=con.execute('SELECT rows,cols,data FROM descriptors').fetchone();de=np.frombuffer(b,np.uint8).reshape(rr,cc).astype(np.float32)/512.;con.close();return xy,de

    def query(self,t,gray,*,b_holdout='off'):
        assert self.rec is not None and self.ref is not None and self.max_frame<t
        key=(self.version,t) if b_holdout=='off' else (self.version,t,b_holdout)
        if key in self.query_cache:
            import copy
            q=copy.deepcopy(self.query_cache[key]);q.seconds=self.query_cache[key].seconds;return q,True
        import cv2
        started=time.perf_counter();snapshot={p.name:sha(p) for p in self.source.glob('*.bin')};xy,des=self._query_features(t,gray);votes={};matcher=cv2.BFMatcher(cv2.NORM_L2)
        def collect(image_ids):
            for iid in image_ids:
                im=self.rec.images[iid];k=int(im.name[6:12]);assert k<=self.max_frame<t;_,kd=self.features(k)
                if len(kd)<2 or len(des)<2:continue
                matches=matcher.knnMatch(des,kd,k=2);reverse=matcher.match(kd,des);back={m.queryIdx:m.trainIdx for m in reverse}
                for pair in matches:
                    if len(pair)!=2:continue
                    m,n=pair
                    if m.distance>=.8*n.distance or m.distance>.7 or back.get(m.trainIdx)!=m.queryIdx:continue
                    p=im.points2D[m.trainIdx]
                    if not p.has_point3D():continue
                    pid=int(p.point3D_id);key0=(int(m.queryIdx),pid);v=votes.setdefault(key0,[0,float(m.distance)]);v[0]+=1;v[1]=min(v[1],float(m.distance))
        pnp_calls = 0
        native_pairs = []
        def solve():
            nonlocal pnp_calls
            usedxy=set();usedpid=set();corr=[]
            for (qi,pid),v in sorted(votes.items(),key=lambda item:(-item[1][0],item[1][1],item[0])):
                if qi in usedxy or pid in usedpid:continue
                usedxy.add(qi);usedpid.add(pid);corr.append((qi,pid))
            native_pairs[:] = corr
            q=QueryResult(t,self.version,self.max_frame,False,reason='insufficient_2D_3D_correspondences',num_correspondences=len(corr))
            if b_holdout!='off':
                q.holdout_reason = 'insufficient_correspondences'
            if len(corr)>=self.M:
                c=self.c;opts=c.AbsolutePoseEstimationOptions();opts.estimate_focal_length=False;opts.ransac.max_error=self.cfg['pnp_max_error'];opts.ransac.min_inlier_ratio=self.cfg['pnp_min_inlier_ratio'];refine=c.AbsolutePoseRefinementOptions();refine.refine_focal_length=False;refine.refine_extra_params=False;c.set_random_seed(0)
                uv=np.array([xy[i] for i,p in corr],float);xyz=np.array([self.rec.points3D[p].xyz for i,p in corr],float)
                held_uv = held_xyz = None
                if b_holdout!='off':
                    split_start = time.perf_counter()
                    held, q.holdout_reason = reserve_matches(uv, gray.shape, self.M)
                    if held is not None:
                        fit = np.ones(len(uv), dtype=bool)
                        fit[held] = False
                        held_uv, held_xyz = uv[held], xyz[held]
                        uv, xyz = uv[fit], xyz[fit]
                        q.num_held_out = len(held)
                    q.split_seconds = time.perf_counter() - split_start
                cam=c.Camera(model='PINHOLE',width=512,height=384,params=self.CAM)
                pnp_calls += 1
                answer=c.estimate_and_refine_absolute_pose(uv,xyz,cam,opts,refine)
                q.reason='pnp_failed'
                if answer is not None:
                    mask=np.asarray(answer['inlier_mask'],bool);q.num_inliers=int(mask.sum());w=answer['cam_from_world'].matrix();T=np.eye(4);T[:3,:3]=w[:,:3].T;T[:3,3]=-T[:3,:3]@w[:,3]
                    valid=np.isfinite(T).all() and np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6) and q.num_inliers>=self.M and q.num_inliers/len(uv)>=self.cfg['pnp_min_inlier_ratio']
                    if valid:
                        Ta,anchor,d,scale=self._placement_reference(self._registered_poses());P=place_map_pose(T,Ta,anchor,d,scale)
                        pix=uv[mask];h,wid=gray.shape;inside=np.isfinite(pix).all(1)&(pix[:,0]>=0)&(pix[:,0]<wid)&(pix[:,1]>=0)&(pix[:,1]<h)
                        if inside.all():q.success=True;q.T_P_depth=P;q.inlier_pixels=pix;q.reason='accepted'
                        if q.success and self.cfg.get('memory_correction') == 'native_scale':
                            q.sparse_depth = (xyz[mask] @ w[2, :3] + w[2, 3]) * (scale / d)
                        if q.success and b_holdout=='selective' and held_uv is not None:
                            align_start = time.perf_counter()
                            X = align_map_points(held_xyz, Ta, anchor, scale/d)
                            q.held_out = HeldOutMatches(held_uv, X, gray.shape)
                            q.align_seconds = time.perf_counter() - align_start
                    if not q.success:q.reason='pnp_acceptance_failed'
            return q

        image_ids = sorted(self.rec.reg_image_ids())
        limit = self.cfg.get('query_reference_limit')
        if limit is not None:
            image_ids.sort(key=lambda i: int(self.rec.images[i].name[6:12]), reverse=True)
        initial = image_ids[:limit]
        collect(initial)
        q = solve()
        q.reference_images = len(initial)
        if not q.success and len(initial) < len(image_ids):
            # Experimental queries can expand the reference set before spending
            # their only PnP call. The original retry remains in mode off.
            if b_holdout=='off' or pnp_calls==0:
                collect(image_ids[len(initial):])
                q = solve()
                q.reference_images = len(image_ids)
                q.reference_fallback = True
            else:
                q.reference_retry_skipped = True
        if not q.success and b_holdout == 'off' and getattr(self, 'depth_landmarks', None) is not None:
            q = self.depth_landmarks.recover(self, q, xy, des, gray.shape, native_pairs)
        q.pnp_calls = pnp_calls
        q.seconds=time.perf_counter()-started;q.validate(self.M);assert snapshot=={p.name:sha(p) for p in self.source.glob('*.bin')},'query mutated map'
        self.query_cache[key]=q
        record = dict(frame=t,map_version=q.map_version,map_max_frame=q.map_max_frame,success=q.success,T_P_depth=q.T_P_depth,inlier_pixels=q.inlier_pixels,reason=q.reason,num_inliers=q.num_inliers,num_correspondences=q.num_correspondences,seconds=q.seconds,map_hashes=snapshot,query_did_not_mutate_map=True,reference_images=q.reference_images,reference_fallback=q.reference_fallback)
        if b_holdout!='off':
            record['holdout'] = q.holdout_metadata()
        dump(self.root/'query_features'/f'result_v{self.version}_{t:06d}.json',record)
        if self.local_extension is not None:
            self.local_extension.observe_query(q.success)
        return q,False
