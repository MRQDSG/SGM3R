"""Independent sparse evidence for the frame-level B writeback."""
from dataclasses import dataclass

import numpy as np


MODES = ('off', 'reserve', 'selective')
PATCH_SIZE = 16  # Point3R _forward_addmemory_merge uses a 16x16 row-major grid.
MIN_POINTS = 6
MAX_POINTS = 12
MIN_CELLS = 4
GRID = np.array([4, 3])
MIN_SPAN = 0.25


def pixel_indices(uv, shape):
    """COLMAP coordinates use pixel centers at half integers in the cropped RGB."""
    size = np.asarray(shape[::-1])
    inside = (np.isfinite(uv).all(axis=1) & (uv >= 0).all(axis=1)
              & (uv < size).all(axis=1))
    return inside, np.floor(uv[inside]).astype(np.intp)


def patch_ids(pixels, shape):
    width = shape[1] // PATCH_SIZE
    x, y = (pixels // PATCH_SIZE).T
    return y * width + x


def cell_ids(uv, shape):
    cells = (uv * GRID / np.asarray(shape[::-1])).astype(np.intp)
    return cells[:, 1] * GRID[0] + cells[:, 0]


def coverage(uv, shape):
    cells = len(np.unique(cell_ids(uv, shape))) if len(uv) else 0
    span = np.ptp(uv, axis=0) / np.asarray(shape[::-1]) if len(uv) else np.zeros(2)
    return cells, span


def reserve_matches(uv, shape, min_fit):
    """Return row indices before RANSAC. Input rows are in existing match rank order."""
    limit = min(MAX_POINTS, len(uv) // 8, len(uv) - min_fit)
    if limit < MIN_POINTS:
        return None, 'insufficient_correspondences'

    inside, pixels = pixel_indices(uv, shape)
    rows = np.flatnonzero(inside)
    # SIFT can assign several orientations to one pixel. Only reserve pixels
    # with a single correspondence so the fit cannot reuse the same measurement.
    raster = pixels[:, 1] * shape[1] + pixels[:, 0]
    _, inverse, counts = np.unique(raster, return_inverse=True, return_counts=True)
    unique = counts[inverse] == 1
    rows, pixels = rows[unique], pixels[unique]
    # Keep the highest-ranked match per patch, then take one per image cell before
    # taking a second from any cell. Resolve partial rounds by original match rank.
    _, first = np.unique(patch_ids(pixels, shape), return_index=True)
    rows = rows[np.sort(first)]
    cells = cell_ids(uv[rows], shape)
    by_cell = np.argsort(cells, kind='stable')
    _, starts, counts = np.unique(cells[by_cell], return_index=True, return_counts=True)
    rounds = np.empty(len(rows), dtype=np.intp)
    rounds[by_cell] = np.arange(len(rows)) - np.repeat(starts, counts)
    held = rows[np.argsort(rounds, kind='stable')[:limit]]
    count, span = coverage(uv[held], shape)
    if len(held) < MIN_POINTS or count < MIN_CELLS or (span < MIN_SPAN).any():
        return None, 'insufficient_spatial_coverage'
    return held, 'reserved'


def align_map_points(xyz, map_anchor, native_anchor, scale):
    """Apply the same map-to-native similarity underlying P_depth."""
    rotation = native_anchor[:3, :3] @ map_anchor[:3, :3].T
    return ((xyz - map_anchor[:3, 3]) @ rotation.T) * scale + native_anchor[:3, 3]


@dataclass(frozen=True)
class HeldOutMatches:
    pixels: np.ndarray
    world_points: np.ndarray
    image_shape: tuple[int, int]


def assess_writeback(evidence, native, written_patch_count, delta):
    """Score native global pixels using B's exact rigid transform, in one batch."""
    shape = native.shape[:2]
    if shape != evidence.image_shape or any(n % PATCH_SIZE for n in shape):
        return dict(reason='incompatible_pixel_grid', accepted=False)
    inside, pixels = pixel_indices(evidence.pixels, shape)
    written = patch_ids(pixels, shape) < written_patch_count
    x, y = pixels[written].T
    g = native[y, x].astype(np.float64)
    X = evidence.world_points[inside][written]
    valid = np.isfinite(g).all(axis=1) & np.isfinite(X).all(axis=1)
    uv = evidence.pixels[inside][written][valid]
    cells, span = coverage(uv, shape)
    result = dict(valid_matches=len(uv), coverage_cells=cells, coverage_span=span.tolist(),
                  median_gain=None)
    if len(uv) < MIN_POINTS:
        return dict(result, reason='insufficient_valid_written_matches', accepted=False)
    if cells < MIN_CELLS or (span < MIN_SPAN).any():
        return dict(result, reason='insufficient_written_coverage', accepted=False)

    g, X = g[valid], X[valid]
    before = np.linalg.norm(g - X, axis=1)
    after = np.linalg.norm(g @ delta[:3, :3].T + delta[:3, 3] - X, axis=1)
    gain = float(np.median(before - after))
    if not np.isfinite(gain):
        return dict(result, reason='nonfinite_gain', accepted=False)
    return dict(result, median_gain=gain, accepted=gain > 0,
                reason='positive_gain' if gain > 0 else 'nonpositive_gain')
