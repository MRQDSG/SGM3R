from types import SimpleNamespace
import unittest

import numpy as np
import torch

from point3r_sfm.anchored_memory import AnchoredMemory
from point3r_sfm.writeback_arming import WritebackArming


def query(inliers, success=True):
    return SimpleNamespace(success=success, num_inliers=inliers)


class WritebackArmingTests(unittest.TestCase):
    def test_disarmed_blocks_weak_success_and_failure(self):
        gate = WritebackArming(100, "current")
        for frame, result in enumerate((None, query(99), query(150, success=False), query(30))):
            self.assertFalse(gate.observe(frame, result))
            self.assertFalse(gate.armed)
            self.assertIsNone(gate.activation_frame)

    def test_activation_seeds_current_snapshot_without_moving_old_state(self):
        gate = WritebackArming(100, "damped100")
        memory = AnchoredMemory(8, incremental=True)
        state = {"pos": [torch.ones(1, 3)], "imgpos": [torch.ones(1, 3)]}
        native = np.eye(4)
        memory.record_write(state, 0, native, [{"pointer_id": 0}], localized=False)
        self.assertEqual(memory.registered, set())
        baseline = native.copy()
        baseline[0, 3] = 12
        self.assertTrue(gate.observe(17, query(100)))
        memory.seed_sparse_reference({0: baseline})
        self.assertTrue(torch.equal(state["pos"][0], torch.ones(1, 3)))
        self.assertTrue(torch.equal(state["imgpos"][0], torch.ones(1, 3)))
        self.assertEqual(memory.reproject(state, {0: baseline})["pointer_count"], 0)
        revision = baseline.copy()
        revision[0, 3] += 2
        self.assertEqual(memory.reproject(state, {0: revision})["pointer_count"], 1)
        self.assertTrue(torch.equal(state["pos"][0], torch.tensor([[3., 1., 1.]])))

    def test_latched_gate_allows_later_low_inlier_success(self):
        gate = WritebackArming(100, "damped100")
        self.assertTrue(gate.observe(81, query(100)))
        for frame, result in ((85, query(0, False)), (89, query(30)), (93, query(99))):
            self.assertFalse(gate.observe(frame, result))
            self.assertTrue(gate.armed)
            self.assertEqual(gate.activation_frame, 81)

    def test_disabled_gate_is_always_armed(self):
        for mode in ("current", "damped100", "output_only"):
            gate = WritebackArming(0, mode)
            self.assertTrue(gate.armed)
            self.assertFalse(gate.observe(1, query(100)))
            self.assertIsNone(gate.activation_frame)
