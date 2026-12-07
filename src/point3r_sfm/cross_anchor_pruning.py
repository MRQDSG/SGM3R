"""Remove stale pointers that collide with relocated cross-anchor pointers."""

import numpy as np
import torch
from scipy.spatial import cKDTree


def prune_relocated(state, anchored, tracker, relocated, radius):
    positions = state['pos'][0]
    count = len(positions)
    moved = torch.nonzero(relocated, as_tuple=True)[0].cpu().numpy()
    if radius <= 0 or not np.isfinite(radius) or not len(moved):
        return dict(removed=0, candidates=count, relocated=len(moved))

    points = positions.cpu().numpy().astype(np.float64)
    owners = anchored.owners.cpu().numpy()
    frames = np.array([row['source_frame'] for row in tracker.meta])
    finite = np.isfinite(points).all(axis=1)
    valid = np.flatnonzero(finite)
    moved = moved[finite[moved]]
    # Keep newer relocated anchors first. A removed pointer cannot remove others.
    moved = moved[np.argsort(-owners[moved], kind='stable')]
    tree = cKDTree(points[valid])
    keep = np.ones(count, dtype=bool)
    for winner, neighbors in zip(moved, tree.query_ball_point(points[moved], radius), strict=True):
        if not keep[winner]:
            continue
        other = valid[neighbors]
        stale = (owners[other] < owners[winner]) & (frames[other] < frames[winner])
        other = other[stale]
        inside = np.linalg.norm(points[other] - points[winner], axis=1) < radius
        keep[other[inside]] = False

    removed = count - int(keep.sum())
    if removed:
        indices = torch.from_numpy(np.flatnonzero(keep)).to(positions.device)
        for field in ('pos', 'memory', 'init'):
            state[field][0] = state[field][0].index_select(0, indices)
        anchored.local = anchored.local.index_select(0, indices)
        anchored.owners = anchored.owners.index_select(0, indices)
        tracker.compact(keep)
    return dict(removed=removed, candidates=count, relocated=len(moved))
