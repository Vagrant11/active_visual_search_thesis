"""Non-solver checks of data semantics and failure retention."""
from runtime import HERE
import unittest
from unittest.mock import patch
import tempfile

import numpy as np
from common import (splits, prior, guess, new_row, write_json, NODES)
from milestone_3.experiment import make_priors
from milestone_5_init_sensitivity.common import make_guess
from summarize import aggregate


class DatasetTests(unittest.TestCase):
    def test_no_obstacles_and_oracle_normalization(self):
        env, points, free, center, phi = prior(0)
        self.assertEqual(env.collision_disks.shape, (0, 3))
        self.assertTrue(free.all())
        self.assertEqual(phi.shape, (1600,))
        self.assertAlmostEqual(phi.sum(), 1)
        self.assertTrue((phi > 0).all())
        np.testing.assert_array_equal(center, np.random.default_rng(0).uniform(.15, .85, 2))
        from milestone_4.scene_manifest import gaussian_density, SIGMA, BACKGROUND
        old_points, old = make_priors(env)
        np.testing.assert_array_equal(points, old_points)
        np.testing.assert_array_equal(gaussian_density(points, free, [.75, .70], SIGMA, BACKGROUND), old['oracle'])

    def test_split_is_by_phi_and_fixed(self):
        values = splits()
        self.assertEqual({s: int(np.sum(values == s)) for s in set(values)}, {'train':160, 'val':20, 'test':20})
        for seed in range(200):
            self.assertEqual(len({new_row(seed, i)['split'] for i in range(3)}), 1)

    def test_exact_m5_guesses(self):
        for seed in (0, 4, 199):
            for init_id, expected in enumerate((None, 2*seed, 2*seed+1)):
                actual_seed, w, xy, group = guess(seed, init_id)
                old_w, old_xy, old_group = make_guess(NODES, expected)
                self.assertEqual(actual_seed, expected)
                self.assertEqual(group, old_group)
                np.testing.assert_array_equal(w, old_w)
                np.testing.assert_array_equal(xy, old_xy)

    def test_failure_retained_in_aggregate(self):
        with tempfile.TemporaryDirectory(dir=str(HERE)) as temp:
            from pathlib import Path
            for i in range(3):
                directory = Path(temp) / str(i)
                directory.mkdir()
                row = new_row(0, i)
                write_json(directory / 'row.json', row)
                arrays = {k: np.zeros(shape) for k, shape in dict(phi_grid=(40,40), phi_k=(64,), center=(2,),
                    initial_positions=(50,2), initial_waypoints=(4,2), positions=(50,2), velocities=(50,2),
                    controls=(50,2), node_times=(50,), first_seen_grid=(40,40), grid_points=(1600,2),
                    free_mask=(1600,), basis_k=(64,2), basis_hk=(64,)).items()}
                arrays['positions'][:] = np.nan
                np.savez_compressed(directory / 'arrays.npz', **arrays)
            with patch('summarize.run_directory', lambda seed, i: Path(temp) / str(i)):
                rows, arrays = aggregate([0])
            self.assertEqual(len(rows), 3)
            self.assertFalse(arrays['valid'].any())
            self.assertTrue(np.isnan(arrays['tf']).all())
            self.assertTrue(np.isnan(arrays['positions']).all())
            self.assertEqual(arrays['phi_grid'].shape, (3,40,40))


if __name__ == '__main__':
    unittest.main()
