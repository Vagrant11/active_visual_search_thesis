"""Audit frozen inputs, each recorded solve and the planner's mirror metric."""
from runtime import HERE
import argparse
import csv
from itertools import combinations
import numpy as np
from common import (N, K, SIGMA, GAMMA, TF_INIT, RADII, SYMMETRY_ATOL, SYMMETRY_RTOL,
                    design, initial_guesses, grid, density, attempt_dir, read_json,
                    write_json, classify, inventory)


def verify(scenes, smoke=False):
    from milestone_3 import planner
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    errors = []
    valid_counts = {}
    mirror_errors = []
    rows = []
    cp, curves = initial_guesses()
    assert cp.shape == (8, 4, 2) and curves.shape == (8, 50, 2)
    assert np.all((cp >= 0) & (cp <= 1))
    assert np.all(cp[:4, 1:3, 1] > cp[:4, 1:3, 0])
    assert np.all(cp[4:, 1:3, 1] < cp[4:, 1:3, 0])
    assert np.all(curves[:, 0] == [.1, .1]) and np.all(curves[:, -1] == [.9, .9])
    with np.load(HERE / 'inputs' / 'initial_guesses.npz', allow_pickle=False) as initial:
        np.testing.assert_array_equal(initial['initial_positions'], curves)
        np.testing.assert_array_equal(initial['control_points'], cp)
        assert not initial['initial_velocities'].any() and not initial['initial_controls'].any()
        assert float(initial['initial_tf']) == TF_INIT
    for scene in scenes:
        phi_id = scene['phi_id']
        valid_counts[phi_id] = 0
        try:
            centers = np.array(scene['centers'])
            assert np.all((centers >= .2) & (centers <= .8))
            if scene['group'] != 'A':
                assert np.linalg.norm(centers[0]-centers[1]) >= 4*SIGMA
            with np.load(HERE / 'inputs' / f'{phi_id}.npz', allow_pickle=False) as frozen:
                phi = frozen['phi_grid'].ravel()
                phik = frozen['phi_k']
                np.testing.assert_array_equal(phi, density(scene))
                np.testing.assert_array_equal(frozen['grid_points'], grid())
                np.testing.assert_array_equal(phik, planner.get_phik((planner.jnp.array(phi), planner.jnp.array(grid())), basis))
                assert abs(phi.sum()-1) < 1e-14 and np.all(phi > 0)
                if scene['group'] == 'B':
                    np.testing.assert_array_equal(centers[0], centers[1, ::-1])
                    np.testing.assert_allclose(phi.reshape(40, 40), phi.reshape(40, 40).T, atol=1e-16, rtol=1e-14)
            for i in range(K):
                directory = attempt_dir(phi_id, i)
                row = read_json(directory / 'row.json')
                rows.append(row)
                assert (row['phi_id'], row['group'], row['init_id']) == (phi_id, scene['group'], i)
                assert row['attempt_count'] == 1
                assert (directory / 'started.json').exists()
                if row['status'] in ('valid', 'invalid'):
                    with np.load(directory / 'trajectory.npz', allow_pickle=False) as data:
                        np.testing.assert_array_equal(data['initial_positions'], curves[i])
                        np.testing.assert_array_equal(data['injected_states'][:, :2], curves[i])
                        assert not data['injected_states'][:, 2:].any() and not data['injected_controls'].any()
                        assert float(data['initial_tf']) == TF_INIT
                if smoke:
                    assert row['status'] in ('valid', 'invalid'), f"Smoke infrastructure error: {row['status']}"
                if not row['success']:
                    assert row['failure_reason']
                    continue
                valid_counts[phi_id] += 1
                assert row['solver_success'] and row['feasible']
                with np.load(directory / 'trajectory.npz', allow_pickle=False) as data:
                    states, controls, tf = data['states'], data['controls'], float(data['tf'])
                    np.testing.assert_array_equal(data['initial_positions'], curves[i])
                    np.testing.assert_array_equal(data['injected_states'][:, :2], curves[i])
                    assert not data['injected_states'][:, 2:].any() and not data['injected_controls'].any()
                    assert float(data['initial_tf']) == 10
                    assert states.shape == (N, 4) and controls.shape == (N, 2)
                    assert np.isfinite(states).all() and np.isfinite(controls).all() and tf >= .1
                    np.testing.assert_allclose(states[0], [.1, .1, 0, 0], atol=1e-5, rtol=0)
                    np.testing.assert_allclose(states[-1], [.9, .9, 0, 0], atol=1e-5, rtol=0)
                    derivative = np.column_stack((states[:-1, 2:], controls[:-1]))
                    assert np.max(np.abs(states[1:]-states[:-1]-tf/N*derivative)) <= 1e-5
                    assert np.max(np.abs(controls)) <= 1+1e-6
                    assert np.max(np.sum(states[:, 2:]**2, axis=1)) <= 1+1e-6
                    assert np.min(states[:, :2]) >= -1e-6 and np.max(states[:, :2]) <= 1+1e-6
                    np.testing.assert_array_equal(data['node_times'], np.arange(N)*tf/N)
                    E = float(metric(planner.get_ck(planner.jnp.array(states[:, :2]), basis, tf, tf/N), planner.jnp.array(phik)))
                    assert abs(E-row['E']) < 1e-12 and E <= GAMMA+1e-6
                    assert abs(row['phi_norm2_Lambda']-float(np.sum(np.asarray(metric.lamk)*phik**2))) < 1e-12
                    classifications = classify(states[:, :2], tf, centers)
                    for multiplier in RADII:
                        values = classifications[f'{multiplier:g}']
                        for name in ('mode', 'tau_1', 'tau_2'):
                            recorded = row[f'{name}_r{multiplier:g}']
                            actual = values[name]
                            if isinstance(actual, float):
                                assert abs(actual-recorded) < 1e-10
                            else:
                                assert actual == recorded
                            if multiplier == 1:
                                assert row[name] == recorded
                    if scene['group'] == 'B':
                        reflected_E = float(metric(planner.get_ck(planner.jnp.array(states[:, [1, 0]]), basis, tf, tf/N), planner.jnp.array(phik)))
                        delta = abs(E-reflected_E)
                        mirror_errors.append(delta)
                        assert np.isclose(E, reflected_E, atol=SYMMETRY_ATOL, rtol=SYMMETRY_RTOL)
                        assert row['mirror_E_pass'] and abs(row['mirror_E']-reflected_E) < 1e-12
        except Exception as exc:
            import traceback
            errors.append(dict(phi_id=phi_id, error=repr(exc), traceback=traceback.format_exc()))
    if smoke:
        for phi_id, count in valid_counts.items():
            if count == 0:
                errors.append(dict(phi_id=phi_id, error='Smoke requires at least one valid solution per phi'))
    before = read_json(HERE / 'protected_before.json')
    after = inventory()
    changed = [k for k in sorted(set(before)|set(after)) if before.get(k) != after.get(k)]
    if changed:
        errors.append(dict(error='Protected files changed', paths=changed))
    expected = len(scenes)*K
    if len(rows) != expected:
        errors.append(dict(error='Incorrect attempt count', expected=expected, actual=len(rows)))
    return dict(passed=not errors, smoke=smoke, expected_attempts=expected, recorded_attempts=len(rows),
                valid_attempts=sum(valid_counts.values()), valid_per_phi=valid_counts,
                mirror_checks=len(mirror_errors), max_mirror_E_error=max(mirror_errors, default=None),
                symmetry_atol=SYMMETRY_ATOL, symmetry_rtol=SYMMETRY_RTOL,
                protected_unchanged=not changed, errors=errors)


def verify_exports(scenes, output):
    """Check CSV row retention, raw-result agreement and independent aggregations."""
    from collections import Counter
    from common import trajectory_distance
    def table(name):
        with (output / name).open(newline='') as stream:
            return list(csv.DictReader(stream))
    raw = [read_json(attempt_dir(s['phi_id'], i) / 'row.json') for s in scenes for i in range(K)]
    exported = table('runs.csv')
    assert len(exported) == len(raw) == len(scenes)*K
    keyed = {(r['phi_id'], int(r['init_id'])): r for r in exported}
    assert len(keyed) == len(raw)
    for row in raw:
        out = keyed[(row['phi_id'], row['init_id'])]
        for key, value in row.items():
            if value is None:
                assert out[key] == ''
            elif isinstance(value, (bool, str)):
                assert out[key] == str(value)
            else:
                assert float(out[key]) == float(value)
    per_phi = table('per_phi.csv')
    by_radius = table('per_phi_by_radius.csv')
    modes = table('per_mode.csv')
    pairs = table('trajectory_pairs.csv')
    assert len(per_phi) == len(scenes) and len(by_radius) == len(scenes)*3
    for scene in scenes:
        phi_id = scene['phi_id']
        valid = [r for r in raw if r['phi_id'] == phi_id and r['success']]
        for multiplier in RADII:
            sub = [r for r in by_radius if r['phi_id'] == phi_id and float(r['radius_multiplier']) == multiplier]
            assert len(sub) == 1
            counts = Counter(r[f'mode_r{multiplier:g}'] for r in valid)
            assert int(sub[0]['valid_count']) == len(valid) and int(sub[0]['mode_count']) == len(counts)
            mode_rows = [r for r in modes if r['phi_id'] == phi_id and float(r['radius_multiplier']) == multiplier]
            assert sum(int(r['count']) for r in mode_rows) == len(valid)
            for out in mode_rows:
                members = [r for r in valid if r[f'mode_r{multiplier:g}'] == out['mode']]
                assert int(out['count']) == len(members)
                for name, source in (('mean_tf', 'tf'), ('mean_E', 'E')):
                    if members:
                        assert abs(float(out[name])-sum(r[source] for r in members)/len(members)) < 1e-12
                    else:
                        assert out[name] == ''
            pair_rows = [r for r in pairs if r['phi_id'] == phi_id and float(r['radius_multiplier']) == multiplier]
            expected = set(combinations(sorted(r['init_id'] for r in valid), 2))
            assert {(int(r['init_a']), int(r['init_b'])) for r in pair_rows} == expected
            assert len(pair_rows) == len(expected)
            for out in pair_rows:
                a, b = (next(r for r in valid if r['init_id'] == int(out[k])) for k in ('init_a', 'init_b'))
                assert out['same_mode'] == str(a[f'mode_r{multiplier:g}'] == b[f'mode_r{multiplier:g}'])
            for same, field, number in ((True, 'same_mode_mean_L2', 'same_mode_pairs'),
                                         (False, 'different_mode_mean_L2', 'different_mode_pairs')):
                values = [float(r['trajectory_L2']) for r in pair_rows if r['same_mode'] == str(same)]
                assert int(sub[0][number]) == len(values)
                if values:
                    assert abs(float(sub[0][field])-sum(values)/len(values)) < 1e-12
                else:
                    assert sub[0][field] == ''
        # Recompute each distance from saved trajectories once (all radii share it).
        for pair in (r for r in pairs if r['phi_id'] == phi_id and float(r['radius_multiplier']) == 1):
            a, b = (next(r for r in valid if r['init_id'] == int(pair[k])) for k in ('init_a', 'init_b'))
            with np.load(attempt_dir(phi_id, a['init_id']) / 'trajectory.npz', allow_pickle=False) as da, \
                    np.load(attempt_dir(phi_id, b['init_id']) / 'trajectory.npz', allow_pickle=False) as db:
                distance = trajectory_distance(da['states'][:, :2], a['tf'], db['states'][:, :2], b['tf'])
            assert abs(distance-float(pair['trajectory_L2'])) < 1e-12
    return dict(passed=True, runs=len(exported), per_phi=len(per_phi), per_phi_by_radius=len(by_radius),
                per_mode=len(modes), trajectory_pairs=len(pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    scenes = [s for s in design() if not args.smoke or s['phi_id'] in ('A_00', 'B_00')]
    result = verify(scenes, args.smoke)
    output = HERE / 'smoke' if args.smoke else HERE
    if (output / 'runs.csv').exists():
        try:
            result['exports'] = verify_exports(scenes, output)
        except Exception:
            import traceback
            result['passed'] = False
            result['errors'].append(dict(error='Export audit failed', traceback=traceback.format_exc()))
    write_json((HERE / 'smoke' if args.smoke else HERE) / 'verification.json', result)
    print(result)
    raise SystemExit(0 if result['passed'] else 1)
