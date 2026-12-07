"""Measure native point maps in a common alignment set by frame zero."""

import numpy as np


def _correspondences(prediction, view, crop):
    height, width = prediction.shape[:2]
    if 0 < crop <= min(height, width):
        y, x = height // 2 - crop // 2, width // 2 - crop // 2
        region = np.s_[y:y + crop, x:x + crop]
    else:
        region = np.s_[:, :]
    pred = prediction[region]
    gt = view['pts3d'][region]
    valid = view['valid_mask'][region] & np.isfinite(pred).all(axis=-1) & np.isfinite(gt).all(axis=-1)
    return pred[valid].astype(np.float64), gt[valid].astype(np.float64)


def _fit_similarity(pred, gt):
    if len(pred) < 3:
        return None
    pred_center = pred.mean(axis=0)
    gt_center = gt.mean(axis=0)
    x, y = pred - pred_center, gt - gt_center
    left, singular, right = np.linalg.svd(x.T @ y)
    if singular[1] <= singular[0] * 1e-12:
        return None
    signs = np.ones(3)
    signs[-1] = np.linalg.det(left @ right)
    linear = (singular @ signs / np.square(x).sum()) * ((left * signs) @ right)
    return linear, gt_center - pred_center @ linear


def native_frame_diagnostics(views, maps, query_events, crop):
    first_pred, first_gt = _correspondences(maps[0], views[0], crop)
    alignment = _fit_similarity(first_pred, first_gt)
    if alignment is None:
        return dict(status='degenerate_frame_zero_alignment', fit_points=len(first_pred), frames=[])

    linear, translation = alignment
    queries = {event['frame']: event['success'] for event in query_events}
    last_success = None
    rows = []
    for frame, (view, points) in enumerate(zip(views, maps)):
        if queries.get(frame):
            last_success = frame
            continue
        pred, gt = _correspondences(points, view, crop)
        distances = np.linalg.norm(pred @ linear + translation - gt, axis=-1)
        rows.append(dict(frame=frame, points=len(distances), query_attempted=frame in queries,
                         frames_since_success=frame - last_success if last_success is not None else None,
                         mean_mm=float(distances.mean() * 1000) if len(distances) else None))
    return dict(status='ok', fit_frame=0, fit_points=len(first_pred),
                linear=linear, translation=translation, frames=rows)
