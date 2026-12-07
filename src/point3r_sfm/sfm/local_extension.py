"""Bounded, causal local SfM registration with a fixed older map."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
import time

import numpy as np

from ..service import dump


_PAIR_BASE = 2147483647
_TABLES = ('cameras', 'images', 'pose_priors', 'keypoints', 'descriptors',
           'matches', 'two_view_geometries')


def _frame(image):
    return int(image.name[6:12])


def _local_database(source, destination, frame, old_ids):
    with closing(sqlite3.connect(f'file:{source}?mode=ro&immutable=1', uri=True)) as src:
        frames = {i: int(name[6:12]) for i, name in src.execute('SELECT image_id,name FROM images')}
        assert max(frames.values()) <= frame
        old_ids = set(old_ids)
        latest = max(frames[i] for i in old_ids)
        overlap = sorted(old_ids, key=frames.get)[-5:]
        recent = sorted((i for i, f in frames.items() if f > latest), key=frames.get)[-5:]
        if len(recent) < 2:
            return {}, {}
        selected = {i: frames[i] for i in overlap + recent}
        pairs = {}
        with closing(sqlite3.connect(destination)) as dst, dst:
            for name in _TABLES:
                schema = src.execute('SELECT sql FROM sqlite_master WHERE name=?', (name,)).fetchone()[0]
                dst.execute(schema)
                for row in src.execute(f'SELECT * FROM {name}'):
                    if name in ('images', 'keypoints', 'descriptors') and row[0] not in selected:
                        continue
                    if name in ('matches', 'two_view_geometries'):
                        a, b = divmod(row[0], _PAIR_BASE)
                        if a not in selected or b not in selected:
                            continue
                        if name == 'two_view_geometries' and row[1]:
                            pairs[a, b] = np.frombuffer(row[3], np.uint32).reshape(row[1], row[2])
                    dst.execute('INSERT INTO '+name+' VALUES ('+','.join('?' for _ in row)+')', row)
            assert dst.execute('SELECT COUNT(*) FROM pose_priors').fetchone()[0] == 0
    return selected, pairs


def _observations(rec):
    return {(e.image_id, e.point2D_idx): pid
            for pid, point in rec.points3D.items() for e in point.track.elements}


def _track_links(local, old, pairs, old_ids, new_ids):
    links = Counter((pid, old[k]) for k, pid in local.items() if k in old)
    for (a, b), matches in pairs.items():
        if b in old_ids and a in new_ids:
            a, b, matches = b, a, matches[:, ::-1]
        if a not in old_ids or b not in new_ids:
            continue
        for ia, ib in matches:
            ka, kb = (a, int(ia)), (b, int(ib))
            if ka in old and kb in local:
                links[local[kb], old[ka]] += 1
    return links


def _correspondences(local, old, pairs):
    loc, glob = _observations(local), _observations(old)
    old_ids = set(old.reg_image_ids())
    shared = _track_links(loc, glob, pairs, old_ids, set(local.reg_image_ids())-old_ids)
    output = []
    used_local = set()
    used_old = set()
    for (l, g), _ in sorted(shared.items(), key=lambda item: (-item[1], item[0])):
        if l not in used_local and g not in used_old:
            output.append((l, g))
            used_local.add(l)
            used_old.add(g)
    return sorted(output, key=lambda pair: (pair[1], pair[0]))


def _reprojection_error(model, image_id, index, xyz):
    im = model.images[image_id]
    pose = im.cam_from_world.matrix()
    x = pose[:, :3] @ xyz + pose[:, 3]
    if x[2] <= 0:
        return np.inf
    fx, fy, cx, cy = model.cameras[im.camera_id].params
    uv = x[:2] / x[2] * [fx, fy] + [cx, cy]
    return float(np.linalg.norm(uv - im.points2D[index].xy))


def _triangulate(rec, elements):
    rows = []
    for image_id, index in elements:
        im = rec.images[image_id]
        fx, fy, cx, cy = rec.cameras[im.camera_id].params
        u, v = im.points2D[index].xy
        p = im.cam_from_world.matrix()
        rows.extend([(u-cx)/fx*p[2]-p[0], (v-cy)/fy*p[2]-p[1]])
    if len(rows) < 4:
        return None
    _, _, v = np.linalg.svd(rows, full_matrices=False)
    if abs(v[-1, 3]) < 1e-12:
        return None
    xyz = v[-1, :3] / v[-1, 3]
    if not np.isfinite(xyz).all() or not all(_reprojection_error(rec,i,k,xyz)<=4 for i,k in elements):
        return None
    return xyz


def _anchor(c, local, old, pairs, baseline):
    matched = _correspondences(local, old, pairs)
    held = np.arange(len(matched)) % 5 == 0
    row = dict(fit_tracks=int((~held).sum()), holdout_tracks=int(held.sum()))
    if held.sum() < 6 or (~held).sum() < 15:
        return dict(row, reason='insufficient_ties'), None
    initial = np.asarray([local.points3D[l].xyz for l, _ in matched])
    reference = np.asarray([old.points3D[g].xyz for _, g in matched])
    max_error = .03 * baseline
    ransac = c.RANSACOptions()
    ransac.max_error = max_error
    ransac.min_inlier_ratio = .70
    c.set_random_seed(0)
    rough = c.estimate_sim3d_robust(initial[~held],reference[~held],ransac)
    if rough is None or not (.05 <= rough['tgt_from_src'].scale <= 20):
        return dict(row,reason='initialization_failed'),None
    local.transform(rough['tgt_from_src'])
    fixed = set(local.reg_image_ids()) & set(old.reg_image_ids())
    if len(fixed) < 2:
        return dict(row,reason='insufficient_fixed_cameras'),None
    cfg = c.BundleAdjustmentConfig()
    for i in local.reg_image_ids():
        cfg.add_image(i)
        if i in fixed:
            local.images[i].cam_from_world = old.images[i].cam_from_world
            cfg.set_constant_cam_pose(i)
    for i in local.cameras:
        cfg.set_constant_cam_intrinsics(i)

    withheld = []
    training = []
    for is_held,(lid,_),xyz in zip(held,matched,reference):
        point = local.points3D[lid]
        if is_held:
            elements = [(e.image_id,e.point2D_idx) for e in point.track.elements]
            withheld.append((xyz,elements,point.color.copy()))
            local.delete_point3D(lid)
        else:
            training.append((lid,xyz))
            if np.linalg.norm(point.xyz-xyz) <= max_error:
                point.xyz = xyz
                cfg.add_constant_point(lid)

    row.update(fixed_cameras=len(fixed),fixed_training_points=cfg.num_constant_points())
    opts = c.BundleAdjustmentOptions()
    opts.refine_focal_length = False
    opts.refine_principal_point = False
    opts.refine_extra_params = False
    opts.loss_function_type = c.LossFunctionType.CAUCHY
    opts.loss_function_scale = 4.
    opts.solver_options.num_threads = 8
    opts.print_summary = False
    solution = c.create_default_bundle_adjuster(opts,cfg,local).solve()
    if not solution.IsSolutionUsable():
        return dict(row,reason='bundle_adjustment_failed'),None

    fit = [np.linalg.norm(local.points3D[lid].xyz-xyz) <= max_error for lid,xyz in training]
    independent = []
    new_reprojection = []
    restored = []
    for xyz,elements,color in withheld:
        point = _triangulate(local,elements)
        independent.append(point is not None and np.linalg.norm(xyz-point) <= max_error)
        new_errors = [_reprojection_error(local,i,k,xyz) for i,k in elements if i not in fixed]
        if new_errors:
            new_reprojection.append(np.median(new_errors) <= 4)
        if point is not None:
            restored.append((point,elements,color))
    row.update(fit_inlier_ratio=float(np.mean(fit)),holdout_inlier_ratio=float(np.mean(independent)),
               holdout_retriangulated=len(restored),heldout_tracks_visible_in_new_images=len(new_reprojection),
               holdout_new_reprojection_ratio=float(np.mean(new_reprojection)) if new_reprojection else None)
    if len(new_reprojection) < 6 or min(row['fit_inlier_ratio'],row['holdout_inlier_ratio'],row['holdout_new_reprojection_ratio']) < .70:
        return dict(row,reason='independent_alignment_checks_failed'),None
    for point,elements,color in restored:
        local.add_point3D(point,c.Track([c.TrackElement(i,k) for i,k in elements]),color)
    local.check()
    return dict(row,reason='accepted'),local


def _extend(c, old, local, pairs):
    out = c.Reconstruction(old)
    original = set(old.reg_image_ids())
    new = set(local.reg_image_ids()) - original
    local_obs, old_obs = _observations(local), _observations(old)
    ties = {}
    for lid,gid in _track_links(local_obs,old_obs,pairs,original,new):
        ties.setdefault(lid,set()).add(gid)

    for iid in sorted(new):
        im = local.images[iid]
        keypoints = np.asarray([p.xy for p in im.points2D])
        out.add_image(c.Image(name=im.name,keypoints=keypoints,cam_from_world=im.cam_from_world,
                              camera_id=im.camera_id,id=iid))
        if not out.is_image_registered(iid):
            out.register_image(iid)

    attached = 0
    novel = 0
    seen = {}
    parallax_bound = np.cos(np.deg2rad(1.5))
    for lid,point in local.points3D.items():
        elems = [e for e in point.track.elements if e.image_id in new]
        linked = ties.get(lid,set())
        if len(linked) > 1:
            continue
        if linked:
            gid = next(iter(linked))
            p = out.points3D[gid]
            if gid not in seen:
                seen[gid] = {e.image_id for e in p.track.elements}
            for e in elems:
                if e.image_id not in seen[gid] and _reprojection_error(out,e.image_id,e.point2D_idx,p.xyz) <= 4:
                    out.add_observation(gid,e)
                    seen[gid].add(e.image_id)
                    attached += 1
        else:
            valid = [e for e in elems if _reprojection_error(out,e.image_id,e.point2D_idx,point.xyz) <= 4]
            if len(valid) < 2:
                continue
            rays = point.xyz-np.asarray([out.images[e.image_id].projection_center() for e in valid])
            lengths = np.linalg.norm(rays,axis=1)
            if np.any(lengths<=0):
                continue
            rays = rays / lengths[:,None]
            if (rays@rays.T).min() <= parallax_bound:
                out.add_point3D(point.xyz,c.Track(valid),point.color)
                novel += 1
    out.check()
    old_obs_after = _observations(out)
    assert all(old_obs_after[k]==pid for k,pid in old_obs.items())
    assert all(np.array_equal(out.point3D(pid).xyz,p.xyz) for pid,p in old.points3D.items())
    assert all(np.array_equal(out.images[i].cam_from_world.matrix(),old.images[i].cam_from_world.matrix())
               for i in original)
    return out,dict(new_frames=sorted(_frame(out.images[i]) for i in new),
                    added_observations_on_old_points=attached,new_points_2views=novel)


class LocalMapExtension:
    """Try a small local map only during concurrent registration and query stalls."""

    def __init__(self, root, interval):
        self.root = Path(root)
        self.interval = interval
        self.stalled_updates = 0
        self.query_failures = 0
        self.last_attempt = None

    def observe_query(self, success):
        self.query_failures = 0 if success else self.query_failures + 1

    def maybe_extend(self, c, frame, old, ref, grew):
        self.stalled_updates = 0 if grew else self.stalled_updates + 1
        if self.stalled_updates < 2 or self.query_failures < 2:
            return None,None
        if self.last_attempt is not None and frame-self.last_attempt < 2*self.interval:
            return None,None
        self.last_attempt = frame
        started = time.perf_counter()
        folder = self.root/'local_extension'/f'{frame:06d}'
        folder.mkdir(parents=True)
        try:
            result, row = self._build(c, frame, old, ref, folder)
        except RuntimeError as error:
            result, row = None, dict(reason='solver_error', error=str(error))
        source = None
        if result is not None:
            source = folder/'model'
            source.mkdir()
            result.write(str(source))
        row.update(frame=frame, seconds=time.perf_counter()-started, accepted=result is not None,
                   stalled_updates=self.stalled_updates, query_failures=self.query_failures)
        dump(folder/'extension.json',row)
        if result is None:
            return None,row
        self.stalled_updates = 0
        return (result,source),row

    def _build(self, c, frame, old, ref, folder):
        prefix = self.root/'prefixes'/f'{frame:06d}'
        old_ids = set(old.reg_image_ids())
        frames,pairs = _local_database(prefix/'database.db',folder/'local.db',frame,old_ids)
        diagnostics = []
        if not frames:
            return None,dict(candidates=diagnostics,reason='insufficient_recent_images')
        newest_old = max(_frame(old.images[i]) for i in old_ids)
        cross = [p for p,arr in pairs.items() if frames[p[0]]<=newest_old<frames[p[1]] and len(arr)>=60]
        recent = [p for p,arr in pairs.items() if newest_old<frames[p[0]]
                  and frames[p[1]]-frames[p[0]]==self.interval and len(arr)>=60]
        seeds = [(tag,max(group,key=lambda p:(len(pairs[p]),-p[0],-p[1])))
                 for tag,group in [('cross_boundary',cross),('recent_pair',recent)] if group]
        seeds.append(('automatic',None))
        poses = {_frame(old.images[i]):old.images[i].projection_center() for i in old_ids}
        baseline = float(np.linalg.norm(poses[ref['a']]-poses[ref['b']]))
        best = None
        for order,(tag,seed) in enumerate(seeds):
            path = folder/tag
            path.mkdir()
            opts = c.IncrementalPipelineOptions()
            opts.multiple_models = False
            opts.num_threads = 8
            opts.mapper.num_threads = 8
            opts.ba_refine_focal_length = False
            opts.ba_refine_principal_point = False
            opts.ba_refine_extra_params = False
            opts.mapper.abs_pose_refine_focal_length = False
            opts.mapper.abs_pose_refine_extra_params = False
            opts.mapper.init_min_num_inliers = 60
            if seed is not None:
                opts.init_image_id1,opts.init_image_id2 = seed
            c.set_random_seed(0)
            models = c.incremental_mapping(str(folder/'local.db'),str(prefix/'images'),str(path),options=opts)
            diag = dict(candidate=tag,seed=[frames[i] for i in seed] if seed else None)
            diagnostics.append(diag)
            if len(models)!=1:
                diag['reason']='local_reconstruction_unavailable'
                continue
            local = next(iter(models.values()))
            new = set(local.reg_image_ids())-old_ids
            tracks = sum(sum(e.image_id in new for e in p.track.elements)>=2 for p in local.points3D.values())
            diag.update(new_cameras=len(new),two_new_view_tracks=tracks)
            if len(new)<2 or not tracks:
                diag['reason']='insufficient_new_local_geometry'
                continue
            checks,anchored = _anchor(c,local,old,pairs,baseline)
            diag.update(checks)
            if anchored is not None:
                rank = (len(new),tracks,-order)
                if best is None or rank>best[0]:
                    best = (rank,tag,anchored)
        if best is None:
            return None,dict(candidates=diagnostics,reason='no_validated_candidate')
        result,stats = _extend(c,old,best[2],pairs)
        assert all(_frame(im)<=frame for im in result.images.values())
        if not stats['new_points_2views']:
            return None,dict(candidates=diagnostics,chosen=best[1],reason='no_verified_new_points',**stats)
        return result,dict(candidates=diagnostics,chosen=best[1],reason='accepted',**stats)
