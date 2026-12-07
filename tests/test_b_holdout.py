import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pycolmap
import torch

from point3r_sfm.b_holdout import (
    HeldOutMatches, align_map_points, assess_writeback, patch_ids, pixel_indices,
    reserve_matches,
)
from point3r_sfm.pointer import WriteTracker, correct_written_positions, writeback_delta
from point3r_sfm.service import SharedSfM


SHAPE = (384, 512)


class HoldoutGeometryTests(unittest.TestCase):
    def test_split_is_deterministic_balanced_and_leaves_fit_support(self):
        x, y = np.meshgrid(np.arange(24.5, 512, 40), np.arange(24.5, 384, 40))
        uv = np.column_stack((x.ravel(), y.ravel()))
        held, reason = reserve_matches(uv, SHAPE, 30)
        self.assertEqual(reason, 'reserved')
        np.testing.assert_array_equal(held, reserve_matches(uv, SHAPE, 30)[0])
        self.assertEqual(len(held), 12)
        self.assertEqual(len(np.unique(patch_ids(np.floor(uv[held]).astype(int), SHAPE))), 12)
        self.assertGreaterEqual(len(uv) - len(held), 30)
        self.assertEqual(reserve_matches(uv[:30], SHAPE, 30), (None, 'insufficient_correspondences'))
        self.assertEqual(reserve_matches(uv % 12, SHAPE, 30), (None, 'insufficient_spatial_coverage'))
        duplicate = np.vstack([uv[held] + 0.1, uv])
        new_held, _ = reserve_matches(duplicate, SHAPE, 30)
        self.assertFalse(set(held + 12).intersection(new_held))
        self.assertTrue((new_held >= 12).all())

    def test_crop_pixels_and_actual_native_patch_groups(self):
        uv = np.array([[0.5, 0.5], [15.99, 16.0], [16.0, 15.99],
                       [511.999, 383.999], [512., 383.], [-0.01, 0.], [np.nan, 0.]])
        inside, pixels = pixel_indices(uv, SHAPE)
        np.testing.assert_array_equal(inside, [True, True, True, True, False, False, False])
        np.testing.assert_array_equal(patch_ids(pixels, SHAPE), [0, 32, 1, 767])
        tracker = WriteTracker()
        tracker.begin(0)
        tracker.finish(dict(pos=[torch.zeros(768, 3)]))
        tracker.begin(1)
        add = torch.arange(768) == 767
        tracker.observe(0, None, torch.zeros(768, dtype=torch.int64), add)
        writes = tracker.finish(dict(pos=[torch.zeros(769, 3)]))
        self.assertEqual(tracker.written_patch_count, 768)
        self.assertEqual(writes[-1]['source_patches'], [767])
        self.assertEqual(writes[0]['source_patches'], list(range(767)))

    def test_map_similarity_and_exact_B_delta_on_native_global(self):
        # Nonidentity anchors and scale catch both transform direction and scale errors.
        R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        map_anchor, native_anchor = np.eye(4), np.eye(4)
        map_anchor[:3, :3], map_anchor[:3, 3] = R, [5., 8., 3.]
        native_anchor[:3, 3] = [2., -3., 4.]
        anchor_points = np.column_stack((np.arange(6.), np.arange(6.) + 1, np.ones(6)))
        xyz = anchor_points @ R.T + map_anchor[:3, 3]
        X = align_map_points(xyz, map_anchor, native_anchor, 2.)
        np.testing.assert_array_equal(X, 2 * anchor_points + native_anchor[:3, 3])

        uv = np.array([[20.5, 30.5], [180.5, 30.5], [470.5, 30.5],
                       [20.5, 340.5], [180.5, 340.5], [470.5, 340.5]])
        T_native, T_pnp = np.eye(4), np.eye(4)
        T_native[:3, 3], T_pnp[:3, 3] = [5., 4., 3.], [7., 3., 3.]
        T_pnp[:3, :3] = R
        delta = writeback_delta(T_pnp, T_native)
        x, y = np.floor(uv).astype(int).T
        native = np.zeros((*SHAPE, 3), dtype=np.float32)
        native[y, x] = (X - delta[:3, 3]) @ delta[:3, :3]
        evidence = HeldOutMatches(uv, X, SHAPE)
        gate = assess_writeback(evidence, native, 768, delta)
        self.assertTrue(gate['accepted'])
        self.assertGreater(gate['median_gain'], 0)
        self.assertFalse(assess_writeback(evidence, native, 300, delta)['accepted'])
        native[y, x] = X
        self.assertEqual(assess_writeback(evidence, native, 768, delta)['reason'], 'nonpositive_gain')
        native[y[0], x[0]] = np.nan
        self.assertEqual(assess_writeback(evidence, native, 768, delta)['reason'],
                         'insufficient_valid_written_matches')

        state = dict(pos=[torch.tensor([[0., 1., 2.], [3., 4., 5.]])])
        writes = [dict(pointer_id=1)]
        expected = torch.as_tensor(np.array([3., 4., 5.]) @ delta[:3, :3].T + delta[:3, 3]).float()
        correct_written_positions(state, writes, T_pnp, T_native, delta=delta)
        torch.testing.assert_close(state['pos'][0], torch.stack((torch.tensor([0., 1., 2.]), expected)))


class QueryBudgetTests(unittest.TestCase):
    def service(self, directory, recent_count, count):
        sfm = SharedSfM.__new__(SharedSfM)
        sfm.local_extension = None
        sfm.root = sfm.source = Path(directory)
        (sfm.root / 'query_features').mkdir()
        sfm.c, sfm.version, sfm.max_frame, sfm.M = pycolmap, 2, 16, 30
        sfm.CAM = [443., 443., 256., 192.]
        sfm.cfg = dict(query_reference_limit=1, pnp_max_error=12., pnp_min_inlier_ratio=.25)
        sfm.query_cache = {}
        x, y = np.meshgrid(np.arange(24.5, 512, 48), np.arange(24.5, 384, 56))
        uv = np.column_stack((x.ravel(), y.ravel()))[:count]
        des = np.eye(count, dtype=np.float32)
        sfm._query_features = lambda t, gray: (uv, des)
        sfm.features = lambda frame: (uv, des[:recent_count] if frame == 16 else des)
        points = [SimpleNamespace(has_point3D=lambda: True, point3D_id=i) for i in range(count)]
        sfm.rec = SimpleNamespace(
            reg_image_ids=lambda: [1, 2],
            images={i: SimpleNamespace(name=f'frame-{f:06d}.color.png', points2D=points)
                    for i, f in [(1, 8), (2, 16)]},
            points3D={i: SimpleNamespace(xyz=np.array([i, i * i, 1.])) for i in range(count)})
        sfm.ref = {}
        return sfm, uv

    def test_one_solve_after_split_failure_and_baseline_retry(self):
        for mode, expected_calls in [('off', 2), ('reserve', 1), ('selective', 1)]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                sfm, uv = self.service(directory, recent_count=54, count=65)
                with patch.object(pycolmap, 'estimate_and_refine_absolute_pose', return_value=None) as solve:
                    q, _ = sfm.query(17, np.zeros(SHAPE, np.uint8), b_holdout=mode)
                self.assertFalse(q.success)
                self.assertEqual(solve.call_count, expected_calls)
                first_fit = solve.call_args_list[0].args[0]
                self.assertEqual(len(first_fit), 54 - q.num_held_out)
                self.assertEqual(q.reference_retry_skipped, mode != 'off')
                if mode != 'off':
                    self.assertGreater(q.num_held_out, 0)
                else:
                    np.testing.assert_array_equal(first_fit, uv[:54])

    def test_reference_expansion_precedes_the_only_full_solve_with_few_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            sfm, uv = self.service(directory, recent_count=24, count=35)
            for i, image in sfm.rec.images.items():
                c2w = np.eye(4)[:3]
                c2w[0, 3] = i
                image.cam_from_world = SimpleNamespace(
                    inverse=lambda c2w=c2w: SimpleNamespace(matrix=lambda: c2w))
            sfm.ref = dict(a=8, b=16, beta_depth=1., U_reference_c2w=np.eye(4))
            answer = dict(cam_from_world=SimpleNamespace(matrix=lambda: np.eye(4)[:3]),
                          inlier_mask=np.ones(len(uv), dtype=bool))
            with patch.object(pycolmap, 'estimate_and_refine_absolute_pose', return_value=answer) as solve:
                q, _ = sfm.query(17, np.zeros(SHAPE, np.uint8), b_holdout='selective')
            self.assertEqual(solve.call_count, 1)
            np.testing.assert_array_equal(solve.call_args.args[0], uv)
            self.assertTrue(q.success)
            np.testing.assert_array_equal(q.inlier_pixels, uv)
            self.assertTrue(q.reference_fallback)
            self.assertEqual(q.holdout_reason, 'insufficient_correspondences')
            self.assertIsNone(q.held_out)
