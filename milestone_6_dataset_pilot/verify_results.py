"""Read-only checks of exported data, split membership, metrics and source integrity."""
from runtime import HERE
import argparse
import csv
import json

import numpy as np
from common import inventory, splits, guess, prior, input_path, run_directory
from milestone_4.analyze_pilot import weighted_detection_stats


def verify(phase):
    output = HERE / phase
    count = 5 if phase == 'smoke' else 200
    rows = list(csv.DictReader((output / 'index.csv').open()))
    assert len(rows) == count * 3
    with np.load(output / 'dataset.npz', allow_pickle=False) as d:
        for key in d.files:
            assert not d[key].dtype.hasobject, key
        assert d['phi_grid'].shape == (count*3, 40, 40)
        assert d['phi_k'].shape == (count*3, 64)
        assert d['positions'].shape == d['velocities'].shape == d['controls'].shape == (count*3,50,2)
        assert set(d['phi_seed']) == set(range(count))
        assert len(set(d['run_id'])) == count * 3
        for i, row in enumerate(rows):
            seed, init_id = int(row['phi_seed']), int(row['init_id'])
            assert row['run_id'] == d['run_id'][i]
            assert int(row['npz_row']) == i == d['npz_row'][i]
            assert seed == d['phi_seed'][i] and init_id == d['init_id'][i]
            assert row['split'] == splits()[seed] == d['split'][i]
            assert row['valid'] == str(bool(d['valid'][i]))
            assert row['solver_success'] == str(bool(d['solver_success'][i]))
            assert int(row['attempt_count']) == d['attempt_count'][i] == 1
            assert len(np.flatnonzero(d['phi_seed'] == seed)) == 3
            assert set(d['init_id'][d['phi_seed'] == seed]) == {0,1,2}
            env, points, free, center, phi = prior(seed)
            np.testing.assert_array_equal(d['phi_grid'][i].ravel(), phi)
            np.testing.assert_array_equal(d['center'][i], center)
            np.testing.assert_array_equal(d['initial_positions'][i], guess(seed, init_id)[2])
            with np.load(input_path(seed), allow_pickle=False) as inp:
                np.testing.assert_array_equal(d['phi_k'][i], inp['phi_k'])
            if d['valid'][i]:
                assert d['solver_success'][i] and d['has_trajectory'][i]
                for key in ('positions','velocities','controls'):
                    assert np.isfinite(d[key][i]).all()
                assert d['tf'][i] >= .1
                np.testing.assert_allclose(d['node_times'][i], np.arange(50)*d['tf'][i]/50, rtol=0, atol=0)
                assert d['ergodicity'][i] <= d['gamma'][i] + 1e-6
            if d['detection_evaluated'][i]:
                assert d['valid'][i]
                first = d['first_seen_grid'][i].ravel()
                assert not np.isnan(first).any()
                assert ((first[np.isfinite(first)] >= 0) & (first[np.isfinite(first)] <= d['tf'][i])).all()
                stats = weighted_detection_stats(first, phi)
                assert stats['detection_probability'] == d['detection_probability_tf'][i]
                assert stats['weighted_mean_t_find'] == d['weighted_mean_t_find_tf'][i]
            else:
                assert np.isnan(d['detection_probability_tf'][i])
            for key in ('tf', 'ergodicity', 'detection_probability_tf', 'weighted_mean_t_find_tf', 'attempt_wall_seconds'):
                if row[key] == '':
                    assert np.isnan(d[key][i])
                else:
                    assert float(row[key]) == d[key][i]
            with np.load(run_directory(seed,init_id)/'arrays.npz', allow_pickle=False) as raw:
                if 'initial_state' in raw:
                    if d['valid'][i]:
                        np.testing.assert_allclose(np.r_[d['positions'][i,0],d['velocities'][i,0]],raw['initial_state'],atol=1e-5)
                        np.testing.assert_allclose(np.r_[d['positions'][i,-1],d['velocities'][i,-1]],raw['terminal_state'],atol=1e-5)
        print(f"Verified {len(rows)} records, {np.sum(d['valid'])} valid; shapes, row alignment, splits, guesses, tf metrics.")
    before = json.loads((HERE / 'protected_before.json').read_text())
    assert inventory() == before, 'Protected files changed'
    print(f'Protected files unchanged: {len(before)} files in four trees.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['smoke','full'], default='smoke')
    verify(parser.parse_args().phase)
