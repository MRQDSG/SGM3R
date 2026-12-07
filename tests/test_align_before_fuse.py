import unittest
from types import SimpleNamespace

import torch

from point3r_sfm.runtime import bootstrap

bootstrap()
from dust3r.point3r import Point3R


class AlignBeforeFuseTests(unittest.TestCase):
    def merge(self, **extra):
        operator = Point3R._forward_addmemory_merge
        model = SimpleNamespace(
            memory_attn_head=lambda x: torch.zeros((1, 1, 768)),
            enc_pts_value=lambda points, shape: torch.zeros((1, 1, 768)),
            decoder_embed_memory=lambda x: x,
        )
        points = torch.zeros((1, 16, 16, 3))
        points[..., 0] = 10.
        token = torch.zeros((1, 1, 768))
        bank = torch.zeros((2, 768))
        addresses = torch.tensor([[0., 0., 0.], [-20., 0., 0.]])
        return operator(model, 1, points, [bank], [bank.clone()], [addresses],
                        token, token, None, **extra)

    def test_unlocalized_query_uses_bitwise_native_fusion(self):
        native = self.merge()
        skipped = self.merge(transform_candidates=None)
        for a, b in zip(native, skipped):
            torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)

    def test_localized_candidate_is_fused_at_corrected_address(self):
        native = self.merge()
        corrected = self.merge(transform_candidates=lambda img: img - torch.tensor([10., 0., 0.]))
        self.assertEqual(len(native[1][0]), 3)
        self.assertEqual(len(corrected[1][0]), 2)
        torch.testing.assert_close(corrected[1][0][0], torch.zeros(3), atol=0, rtol=0)
        torch.testing.assert_close(corrected[3][0], native[3][0], atol=0, rtol=0)
