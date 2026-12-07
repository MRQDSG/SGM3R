import unittest

import numpy as np
import torch

from point3r_sfm.anchored_memory import AnchoredMemory
from point3r_sfm.native_diagnostics import native_frame_diagnostics
from point3r_sfm.native_scale import NativeScale
from point3r_sfm.damped_write import ContinuousTranslation, damped_pose
from point3r_sfm.cross_anchor_pruning import prune_relocated
from point3r_sfm.pointer import WriteTracker


def camera(x=0, y=0, quarter_turn=False):
    pose = np.eye(4)
    pose[:2, 3] = [x, y]
    if quarter_turn:
        pose[:2, :2] = [[0, -1], [1, 0]]
    return pose


def writes(*ids):
    return [{'pointer_id': i} for i in ids]


class AnchoredMemoryTests(unittest.TestCase):
    def test_pruning_protects_same_anchor_and_compacts_aligned_state(self):
        memory = AnchoredMemory(8, incremental=True)
        state = dict(pos=[torch.tensor([[0., 0., 0.], [.1, 0., 0.], [.2, 0., 0.], [3., 0., 0.]])],
                     memory=[torch.arange(4)[:, None]], init=[torch.arange(4)[:, None] + 10],
                     imgpos=[torch.zeros(2, 3)])
        memory.owners = torch.tensor([0, 1, 1, 0])
        memory.local = state['pos'][0].clone()
        tracker = WriteTracker([dict(pointer_id=i, source_frame=t) for i,t in enumerate((0,8,9,0))])
        stats = prune_relocated(state, memory, tracker, torch.tensor([False, False, True, False]), .5)
        self.assertEqual(stats['removed'], 1)
        self.assertEqual(memory.owners.tolist(), [1, 1, 0])
        self.assertEqual(state['memory'][0][:,0].tolist(), [1, 2, 3])
        self.assertEqual(state['init'][0][:,0].tolist(), [11, 12, 13])
        self.assertEqual([r['pointer_id'] for r in tracker.meta], [0, 1, 2])
        self.assertEqual([r['source_frame'] for r in tracker.meta], [8, 9, 0])
        self.assertTrue(torch.equal(memory.local, state['pos'][0]))
        self.assertEqual(state['imgpos'][0].shape, (2, 3))

    def test_disabled_relocation_tracking_is_bitwise_identical(self):
        results = []
        for tracking in (False, True):
            memory = AnchoredMemory(8, incremental=True)
            state = dict(pos=[torch.tensor([[1., 2., 3.]])], imgpos=[torch.tensor([[1., 2., 3.]])])
            memory.record_write(state, 0, camera(), writes(0), localized=False)
            memory.reproject(state, {0: camera(x=5)})
            marker = torch.zeros(1, dtype=torch.bool) if tracking else None
            memory.reproject(state, {0: camera(x=6, quarter_turn=True)}, relocated=marker)
            results.append((state['pos'][0], state['imgpos'][0]))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(*results)))

    def test_incremental_anchor_preserves_write_frame_on_first_registration(self):
        memory = AnchoredMemory(8, incremental=True)
        state = dict(pos=[torch.tensor([[5., 0., 0.]])], imgpos=[torch.tensor([[5., 0., 0.]])])
        memory.record_write(state, 0, camera(), writes(0), localized=False)
        self.assertEqual(memory.reproject(state, {0: camera(x=10)})['pointer_count'], 0)
        memory.reproject(state, {0: camera(x=12)})
        torch.testing.assert_close(state['pos'][0], torch.tensor([[7., 0., 0.]]))

    def test_repeated_revisions_rematerialize_positions_and_query_coordinates(self):
        memory = AnchoredMemory(keyframe_interval=2)
        frame_zero = torch.tensor([[[1., 1., 1.], [2., 1., 1.]]])
        state = dict(pos=frame_zero.clone(), imgpos=frame_zero.clone(), memory=torch.rand(2, 7))
        memory.record_write(state, 0, camera(), writes(0, 1), localized=False)

        image = torch.tensor([[12., 1., 1.], [14., 1., 1.]])
        state['pos'] = [torch.tensor([[1., 1., 1.], [2., 1., 1.], [12., 1., 1.]])]
        state['imgpos'] = [image]
        features = state['memory'].clone()
        memory.record_write(state, 2, camera(x=10), writes(2), localized=False)

        revised = {0: camera(x=1, quarter_turn=True), 2: camera(x=20, y=3)}
        event = memory.reproject(state, revised)
        self.assertEqual(event, dict(changed_anchors=[0, 2], pointer_count=3, image_reprojected=True))
        torch.testing.assert_close(state['pos'][0], torch.tensor([[0., 1., 1.], [0., 2., 1.], [22., 4., 1.]]))
        torch.testing.assert_close(state['imgpos'][0], torch.tensor([[22., 4., 1.], [24., 4., 1.]]))
        torch.testing.assert_close(state['memory'], features)

        noop = memory.reproject(state, revised)
        self.assertEqual(noop['pointer_count'], 0)
        memory.reproject(state, {0: camera(), 2: camera(x=10)})
        torch.testing.assert_close(state['pos'][0][:2], frame_zero[0], rtol=0, atol=0)
        torch.testing.assert_close(state['pos'][0][2], torch.tensor([12., 1., 1.]), rtol=0, atol=0)

    def test_localized_overwrite_belongs_to_a_published_anchor(self):
        memory = AnchoredMemory(keyframe_interval=2)
        state = dict(pos=[torch.zeros(2, 3)], imgpos=[torch.zeros(1, 3)])
        memory.record_write(state, 0, camera(), writes(0, 1), localized=False)
        memory.reproject(state, {0: camera(x=1)})

        state['pos'][0][0, 0] = 60.
        state['imgpos'][0][0, 0] = 62.
        memory.record_write(state, 2, camera(x=5), writes(0), localized=True)
        memory.reproject(state, {0: camera(x=3), 2: camera(x=100)})
        torch.testing.assert_close(state['pos'][0][:, 0], torch.tensor([62., 3.]))
        torch.testing.assert_close(state['imgpos'][0][:, 0], torch.tensor([64.]))

        state['pos'][0][0, 0] = 107.
        memory.record_write(state, 3, camera(x=6), writes(0), localized=False)
        memory.reproject(state, {0: camera(x=10), 2: camera(x=98)})
        torch.testing.assert_close(state['pos'][0][:, 0], torch.tensor([105., 10.]))


class NativeScaleTests(unittest.TestCase):
    def test_scale_maps_camera_centers_and_exports_points_in_fixed_gauge(self):
        scale = NativeScale()
        points = np.zeros((6, 6, 3))
        points[..., 2] = 2.3
        pixels = np.array([(x + .5, y + .5) for y in range(6) for x in range(6)])
        scale.observe(points, pixels, np.full(len(pixels), 2.))
        self.assertAlmostEqual(scale.ratio, 1.15)
        origin = np.array([1., 0., 0.])
        pose = camera(x=3, quarter_turn=True)
        memory_pose = scale.memory_pose(pose, origin)
        np.testing.assert_array_equal(memory_pose[:3, :3], pose[:3, :3])
        np.testing.assert_allclose(scale.output_points(memory_pose[:3, 3], origin), pose[:3, 3])

    def test_damped_pose_endpoints_and_rotation_only_preserve_center(self):
        native = camera(x=4)
        target = camera(x=10, y=3, quarter_turn=True)
        np.testing.assert_allclose(damped_pose(native, target, 0., 0.), native, atol=1e-12)
        np.testing.assert_allclose(damped_pose(native, target, 1., 1.), target, atol=1e-12)
        rotated = damped_pose(native, target, 1., 0.)
        np.testing.assert_allclose(rotated[:3, 3], native[:3, 3], atol=1e-12)
        np.testing.assert_allclose(rotated[:3, :3], target[:3, :3], atol=1e-12)

    def test_continuous_increment_uses_successive_offsets_and_positive_depth(self):
        for units in (1., 10.):
            rule = ContinuousTranslation('r_inc', .25)
            depth = units * np.array([4., 4., 0., np.nan])
            self.assertEqual(rule.observe(camera(), camera(x=units), depth), (None, .25))
            residual, weight = rule.observe(camera(x=units), camera(x=3*units), depth)
            self.assertAlmostEqual(residual, .25)
            self.assertAlmostEqual(weight, .625)

    def test_continuous_absolute_handles_zero_and_missing_depth(self):
        rule = ContinuousTranslation('r_abs', .25)
        self.assertEqual(rule.observe(camera(), camera(), np.array([2.])), (0., .25))
        self.assertEqual(rule.observe(camera(), camera(x=3), np.array([0.])), (None, .25))

    def test_welsch_translation_falls_with_unitless_increment(self):
        rule = ContinuousTranslation('r_inc', .25, welsch=True)
        depth = np.array([4.])
        self.assertEqual(rule.observe(camera(), camera(), depth), (None, .25))
        self.assertEqual(rule.observe(camera(x=1), camera(x=1), depth), (0., 1.))
        residual, weight = rule.observe(camera(x=2), camera(x=3), depth)
        self.assertEqual(residual, .25)
        self.assertAlmostEqual(weight, .25 + .75 * np.exp(-.5))
        _, stronger_damping = rule.observe(camera(x=3), camera(x=8), depth)
        self.assertLess(stronger_damping, weight)


class NativeDiagnosticsTests(unittest.TestCase):
    def test_single_fixed_alignment_excludes_pnp_placed_outputs(self):
        first = np.array([[[0., 0., 0.], [1., 2., 0.]], [[1., 0., 2.], [-1., 2., 1.]]])
        transform = 2 * camera(quarter_turn=True)[:3, :3].T
        target = first @ transform + [1., 2., 3.]
        view = dict(pts3d=target, valid_mask=np.ones((2, 2), dtype=bool))
        queries = [dict(frame=1, success=True), dict(frame=3, success=False)]
        maps = [first, first + 100., first + [1., 0., 0.], first]
        result = native_frame_diagnostics([view] * len(maps), maps, queries, crop=2)
        rows = result['frames']
        self.assertEqual([r['frame'] for r in rows], [0, 2, 3])
        self.assertEqual([r['frames_since_success'] for r in rows], [None, 1, 2])
        self.assertAlmostEqual(rows[2]['mean_mm'], 0.)
        self.assertAlmostEqual(rows[1]['mean_mm'], 2000.)
        self.assertTrue(rows[2]['query_attempted'])


if __name__ == '__main__':
    unittest.main()
