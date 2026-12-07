"""Causal, read-only landmark assistance for a failed sparse query."""

import numpy as np

from ..scheduler import QueryResult


class DepthLandmarks:
    def __init__(self):
        self.observations = {}

    def record(self, frame, pixels, pointmap, confidence):
        finite = np.isfinite(confidence) & np.isfinite(pointmap).all(axis=-1) & (pointmap[..., 2] > 0)
        high = np.zeros_like(finite)
        if finite.any():
            high = confidence >= np.median(confidence[finite])
        indices = np.floor(pixels).astype(int)
        inside = ((indices >= 0) & (indices < np.array(finite.shape[::-1]))).all(axis=1)
        local = np.full((len(pixels), 3), np.nan)
        usable = np.zeros(len(pixels), dtype=bool)
        x, y = indices[inside].T
        local[inside] = pointmap[y, x]
        usable[inside] = (finite & high)[y, x]
        self.observations[frame] = local, usable

    def recover(self, service, query, pixels, descriptors, shape, native_pairs):
        import cv2
        from ..service import place_map_pose

        used_queries = {i for i, _ in native_pairs}
        proposals = []
        origin, anchor, baseline, fixed_scale = service._placement_reference(service._registered_poses())
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for iid in sorted(service.rec.reg_image_ids()):
            image = service.rec.images[iid]
            frame = int(image.name[6:12])
            if frame >= query.frame or frame not in self.observations:
                continue
            local, usable = self.observations[frame]
            _, reference = service.features(frame)
            if len(reference) < 2 or len(descriptors) < 2:
                continue
            w = image.cam_from_world.matrix()
            observations = []
            for j, point in enumerate(image.points2D):
                if point.has_point3D() and np.isfinite(local[j, 2]) and local[j, 2] > 0:
                    xyz = service.rec.points3D[point.point3D_id].xyz
                    depth = float(w[2, :3] @ xyz + w[2, 3])
                    if depth > 0 and np.isfinite(depth):
                        observations.append(depth / local[j, 2])
            scale = np.median(observations) if len(observations) >= service.M else baseline / fixed_scale
            reverse = {m.queryIdx:m.trainIdx for m in matcher.match(reference, descriptors)}
            for pair in matcher.knnMatch(descriptors, reference, k=2):
                if len(pair) != 2:
                    continue
                match, next_match = pair
                i, j = match.queryIdx, match.trainIdx
                if (i in used_queries or not usable[j] or image.points2D[j].has_point3D()
                    or match.distance >= .8 * next_match.distance or match.distance > .7
                    or reverse.get(j) != i):
                    continue
                world = (local[j] * scale - w[:, 3]) @ w[:, :3]
                proposals.append((match.distance, i, frame, j, world))

        auxiliary = []
        for _, i, _, _, world in sorted(proposals, key=lambda row: row[:4]):
            if i not in used_queries:
                auxiliary.append((i, world))
                used_queries.add(i)
        if not auxiliary:
            return query
        correspondences = [(i, service.rec.points3D[pid].xyz) for i,pid in native_pairs] + auxiliary
        if len(correspondences) < service.M:
            return query

        c = service.c
        uv = np.asarray([pixels[i] for i,_ in correspondences], dtype=float)
        xyz = np.asarray([x for _,x in correspondences], dtype=float)
        opts = c.AbsolutePoseEstimationOptions()
        opts.estimate_focal_length = False
        opts.ransac.max_error = service.cfg['pnp_max_error']
        opts.ransac.min_inlier_ratio = service.cfg['pnp_min_inlier_ratio']
        refine = c.AbsolutePoseRefinementOptions()
        refine.refine_focal_length = False
        refine.refine_extra_params = False
        cam = c.Camera(model='PINHOLE', width=shape[1], height=shape[0], params=service.CAM)
        c.set_random_seed(0)
        answer = c.estimate_and_refine_absolute_pose(uv, xyz, cam, opts, refine)
        if answer is None:
            return query
        mask = np.asarray(answer['inlier_mask'], dtype=bool)
        count = int(mask.sum())
        if count < service.M or count / len(uv) < service.cfg['pnp_min_inlier_ratio']:
            return query
        w = answer['cam_from_world'].matrix()
        pose = np.eye(4)
        pose[:3, :3] = w[:, :3].T
        pose[:3, 3] = -pose[:3, :3] @ w[:, 3]
        return QueryResult(query.frame, query.map_version, query.map_max_frame, True,
                           T_P_depth=place_map_pose(pose, origin, anchor, baseline, fixed_scale),
                           inlier_pixels=uv[mask], reason='depth_lift_accepted',
                           num_correspondences=len(uv), num_inliers=count,
                           reference_images=query.reference_images,
                           reference_fallback=query.reference_fallback)
