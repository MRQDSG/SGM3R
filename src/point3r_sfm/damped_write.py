"""Interpolate a camera pose in SE(3) for memory writeback."""

import numpy as np
from scipy.spatial.transform import Rotation


def median_positive_depth(depth):
    valid = depth[np.isfinite(depth) & (depth > 0)]
    return float(np.median(valid)) if valid.size else None


class ContinuousTranslation:
    def __init__(self, metric, tau, *, welsch=False):
        if metric not in ('r_abs', 'r_inc') or not np.isfinite(tau) or tau <= 0:
            raise ValueError('continuous damping requires r_abs or r_inc and a positive finite threshold')
        self.metric = metric
        self.tau = tau
        self.welsch = welsch
        self.previous_offset = None

    def observe(self, native, pnp, local_depth):
        offset = pnp[:3, 3] - native[:3, 3]
        difference = offset
        if self.metric == 'r_inc':
            difference = None if self.previous_offset is None else offset - self.previous_offset
        self.previous_offset = offset
        depth = median_positive_depth(local_depth)
        if difference is None or depth is None:
            return None, .25
        residual = float(np.linalg.norm(difference) / depth)
        if self.welsch:
            return residual, .25 + .75 * np.exp(-.5 * (residual / self.tau)**2)
        return residual, .25 + .75 * (residual / np.hypot(residual, self.tau))**2


def _left_jacobian(vector):
    x, y, z = vector
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = np.linalg.norm(vector)
    if angle < 1e-5:
        return np.eye(3) + skew / 2 + (skew @ skew) / 6
    return (np.eye(3) + (1 - np.cos(angle)) / angle**2 * skew
            + (angle - np.sin(angle)) / angle**3 * (skew @ skew))


def damped_pose(native, pnp, rotation_weight, translation_weight):
    delta = np.linalg.solve(native, pnp)
    vector = Rotation.from_matrix(delta[:3, :3]).as_rotvec()
    partial = vector * rotation_weight
    step = np.eye(4)
    step[:3, :3] = Rotation.from_rotvec(partial).as_matrix()
    if rotation_weight == translation_weight:
        velocity = np.linalg.solve(_left_jacobian(vector), delta[:3, 3])
        step[:3, 3] = _left_jacobian(partial) @ (velocity * translation_weight)
    else:
        # Interpolate camera centers separately so zero translation weight
        # keeps the native center even under a full rotation correction.
        step[:3, 3] = translation_weight * delta[:3, 3]
    return native @ step
