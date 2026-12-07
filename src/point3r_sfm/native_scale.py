"""Place sparse cameras in memory units and export geometry in the fixed gauge."""

import numpy as np

from .b_holdout import pixel_indices


class NativeScale:
    def __init__(self):
        self.log_ratio = None

    @property
    def ratio(self):
        return 1.0 if self.log_ratio is None else float(np.exp(self.log_ratio))

    def observe(self, local_points, pixels, sparse_depth):
        inside, raster = pixel_indices(pixels, local_points.shape[:2])
        # Count a raster pixel once even if several SIFT orientations matched.
        _, unique = np.unique(raster, axis=0, return_index=True)
        x, y = raster[unique].T
        native = local_points[y, x, 2]
        sparse = sparse_depth[inside][unique]
        valid = np.isfinite(native) & np.isfinite(sparse) & (native > 0) & (sparse > 0)
        if np.count_nonzero(valid) < 30:
            return
        estimate = float(np.median(np.log(native[valid].astype(float)) - np.log(sparse[valid])))
        self.log_ratio = estimate if self.log_ratio is None else 0.85 * self.log_ratio + 0.15 * estimate

    def memory_pose(self, pose, origin):
        placed = pose.copy()
        placed[:3, 3] = origin + self.ratio * (pose[:3, 3] - origin)
        return placed

    def output_points(self, points, origin):
        return (origin + (points - origin) / self.ratio).astype(np.float32)
