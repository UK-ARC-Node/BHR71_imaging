"""Noise-weighted mosaic combination on toy arrays."""
import unittest

import numpy as np

from aca_line_imaging.linear_mosaic import combine


class CombineTest(unittest.TestCase):
    def setUp(self):
        self.shape = (4, 3, 2)      # x, y, channel
        self.pb_a = np.full(self.shape[:2], 0.8)
        self.pb_b = np.full(self.shape[:2], 0.5)
        self.pb_b[0, :] = 0.1       # below the cut-off: field B does not contribute here

    def test_single_field_is_primary_beam_corrected(self):
        cube = np.full(self.shape, 0.8)
        mosaic, noise, weight, nfields = combine([cube], [self.pb_a], [0.1], 0.2)
        np.testing.assert_allclose(mosaic, 1.0)
        np.testing.assert_allclose(noise, 0.1 / 0.8)
        np.testing.assert_allclose(weight, 0.8 ** 2 / 0.1 ** 2)
        self.assertTrue((nfields == 1).all())

    def test_weights_are_pb_squared_over_sigma_squared(self):
        cube_a = np.full(self.shape, 0.8 * 2.0)     # true sky 2.0 Jy/beam, flat-noise
        cube_b = np.full(self.shape, 0.5 * 4.0)     # true sky 4.0 Jy/beam
        mosaic, noise, weight, nfields = combine([cube_a, cube_b], [self.pb_a, self.pb_b], [0.1, 0.2], 0.2)
        w_a, w_b = 0.8 ** 2 / 0.1 ** 2, 0.5 ** 2 / 0.2 ** 2
        expected = (w_a * 2.0 + w_b * 4.0) / (w_a + w_b)
        np.testing.assert_allclose(mosaic[1:], expected)
        np.testing.assert_allclose(mosaic[0], 2.0)                  # field B excluded by the cut-off
        np.testing.assert_allclose(noise[1:], 1 / np.sqrt(w_a + w_b))
        self.assertEqual(nfields[0, 0], 1)
        self.assertEqual(nfields[1, 0], 2)

    def test_blank_pixel_in_one_channel_gets_zero_weight_in_that_channel(self):
        cube_a = np.full(self.shape, 0.8 * 2.0)
        cube_b = np.full(self.shape, 0.5 * 4.0)
        cube_b[2, 1, 0] = np.nan
        mosaic, _, _, _ = combine([cube_a, cube_b], [self.pb_a, self.pb_b], [0.1, 0.1], 0.2)
        self.assertAlmostEqual(mosaic[2, 1, 0], 2.0)        # only field A in this channel
        self.assertGreater(mosaic[2, 1, 1], 2.0)            # both fields in the other channel

    def test_uncovered_pixels_are_nan(self):
        pb = np.zeros(self.shape[:2])
        mosaic, noise, weight, nfields = combine([np.ones(self.shape)], [pb], [0.1], 0.2)
        self.assertTrue(np.isnan(mosaic).all())
        self.assertTrue(np.isnan(noise).all())
        self.assertTrue((weight == 0).all())
        self.assertTrue((nfields == 0).all())


if __name__ == '__main__':
    unittest.main()
