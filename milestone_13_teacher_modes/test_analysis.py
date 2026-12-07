"""Synthetic tests for first entry and time/distance semantics; no ETO solves."""
from runtime import HERE
import unittest
import numpy as np
from common import first_entry, mode_from_times, resample, trajectory_distance, density, design


class AnalysisTests(unittest.TestCase):
    def test_disk_crossing_between_outside_samples(self):
        self.assertAlmostEqual(first_entry(np.array([0., 2.]), np.array([[0., 0.], [2., 0.]]),
                                          np.array([1., 0.]), .2), .8)
        self.assertIsNone(first_entry(np.array([0., 2.]), np.array([[0., 1.], [2., 1.]]),
                                     np.array([1., 0.]), .2))
        self.assertEqual(first_entry(np.array([0., 1.]), np.zeros((2, 2)), np.zeros(2), .2), 0.)

    def test_entry_order_and_missing_peaks(self):
        for times, expected in (([1, 2], '1→2'), ([2, 1], '2→1'), ([1, None], '只到 1'),
                                ([None, 1], '只到 2'), ([None, None], '都没到'),
                                ([1], '到达'), ([None], '未到达')):
            self.assertEqual(mode_from_times(times), expected)

    def test_m6_node_times_and_terminal_hold(self):
        xy = np.array([[0., 0.], [1., 0.]])
        np.testing.assert_array_equal(resample(xy, 2, np.array([0., .5, 1., 1.5, 2.])),
                                      [[0, 0], [.5, 0], [1, 0], [1, 0], [1, 0]])
        self.assertAlmostEqual(trajectory_distance(xy, 2, xy, 9), 0, places=14)
        self.assertAlmostEqual(trajectory_distance(xy, 2, xy+[0, 3], 9), 3, places=14)

    def test_density_agrees_with_m6_single_peak(self):
        from milestone_4.scene_manifest import gaussian_density
        from common import grid, SIGMA, BACKGROUND
        for scene in design()[:10]:
            expected = gaussian_density(grid(), np.ones(1600, dtype=bool), scene['centers'][0], SIGMA, BACKGROUND)
            np.testing.assert_array_equal(density(scene), expected)


if __name__ == '__main__':
    unittest.main()
