import unittest

import numpy as np

from point3r_sfm.sfm.depth_landmarks import DepthLandmarks


class DepthLandmarkTests(unittest.TestCase):
    def test_record_filters_confidence_depth_and_image_bounds(self):
        layer = DepthLandmarks()
        points = np.array([[[0., 0., 1.], [1., 0., 2.], [2., 0., -1.]]])
        confidence = np.array([[1., 3., 10.]])
        pixels = np.array([[.5, .5], [1.5, .5], [2.5, .5], [3.5, .5]])
        layer.record(8, pixels, points, confidence)
        stored, usable = layer.observations[8]
        np.testing.assert_array_equal(usable, [False, True, False, False])
        np.testing.assert_array_equal(stored[1], [1., 0., 2.])
        self.assertTrue(np.isnan(stored[3]).all())
