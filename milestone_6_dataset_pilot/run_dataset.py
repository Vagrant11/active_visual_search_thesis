"""Serial, durable one-shot attempts. Smoke is the default and runs only seeds 0..4."""
from runtime import HERE, ROOT
import argparse
from dataclasses import replace
import importlib.metadata
import inspect
import json
import subprocess
import sys
from time import perf_counter, time
import traceback
from unittest.mock import patch

import numpy as np
from common import (GAMMA, NODES, TOTAL_PHI, configuration, inventory, write_json,
                    prepare_inputs, run_directory, new_row, empty_arrays, guess, prior,
                    replace_positions, geometry_audit, bounds_from_grid)
from milestone_4.analyze_pilot import first_seen_grid, weighted_detection_stats


def worker(seed, init_id):
    directory = run_directory(seed, init_id)
    assert (directory / 'started.json').exists() and not (directory / 'row.json').exists()
    row = new_row(seed, init_id)
    arrays = empty_arrays(seed, init_id)
    started = perf_counter()
    stage = 'setup'
    try:
        environment, points, free, _, phi = prior(seed)
        xy = arrays['initial_positions']
        row.update({'initial_' + k: v for k, v in geometry_audit(xy, environment, bounds_from_grid(points)).items()})
        from milestone_3 import planner
        original_builder = planner.reference.build_erg_time_opt_solver
        original_phik = planner.get_phik
        injections, coefficients = [], []

        def builder(initial, args, *positional, **keywords):
            old = {k: np.asarray(v).copy() for k, v in initial.items()}
            if init_id == 0:
                assert np.array_equal(old['x'][:, :2], xy), 'Original initial positions differ'
            # Identical injection point and helper to M5/run_experiment.py:115-132.
            replace_positions(initial, xy, planner.jnp.array)
            assert np.array_equal(old['x'][:, 2:], np.asarray(initial['x'])[:, 2:])
            assert np.array_equal(old['u'], np.asarray(initial['u']))
            assert np.array_equal(old['tf'], np.asarray(initial['tf']))
            arrays.update(initial_velocities=np.asarray(initial['x'])[:, 2:].copy(),
                          initial_controls=np.asarray(initial['u']).copy(), initial_tf=np.asarray(initial['tf']).copy(),
                          initial_state=np.asarray(args['x0']).copy(), terminal_state=np.asarray(args['xf']).copy())
            injections.append(True)
            return original_builder(initial, args, *positional, **keywords)

        def capture_phik(vals, basis):
            result = original_phik(vals, basis)
            assert np.array_equal(np.asarray(result), arrays['phi_k']), 'Planner Fourier input changed'
            coefficients.append(True)
            return result

        row['planner_maxiter'] = inspect.signature(planner.plan).parameters['maxiter'].default
        stage = 'planner'
        call_started = perf_counter()
        try:
            with patch.object(planner.reference, 'build_erg_time_opt_solver', builder), patch.object(planner, 'get_phik', capture_phik):
                policy = planner.plan(points, phi, GAMMA, environment, nodes=NODES)
        finally:
            row['planner_call_seconds'] = perf_counter() - call_started
        assert len(injections) == len(coefficients) == 1
        diagnostics = policy['diagnostics']
        write_json(directory / 'diagnostics.json', diagnostics)
        row.update({k: diagnostics[k] for k in ('solver_success', 'valid', 'ergodicity', 'iterations',
                   'solver_message', 'optimization_seconds', 'planning_seconds_including_compile',
                   'feasible', 'max_equality_residual', 'max_inequality_violation')})
        row.update(tf=policy['tf'], has_trajectory=True, status='valid' if diagnostics['valid'] else 'invalid')
        arrays.update(positions=policy['states'][:, :2], velocities=policy['states'][:, 2:],
                      controls=policy['controls'], node_times=np.arange(NODES) * policy['tf'] / NODES)
        stage = 'evaluation'
        if row['valid']:
            first = first_seen_grid(policy, replace(environment, budget=policy['tf']), points, free)
            stats = weighted_detection_stats(first, phi)
            arrays['first_seen_grid'] = first.reshape(arrays['phi_grid'].shape)
            row.update(detection_evaluated=True, detection_probability_tf=stats['detection_probability'],
                       weighted_mean_t_find_tf=stats['weighted_mean_t_find'])
    except Exception:
        row.update(status=stage + '_exception', error=traceback.format_exc())
        (directory / 'exception.txt').write_text(row['error'])
    finally:
        row['worker_seconds'] = perf_counter() - started
        np.savez_compressed(directory / 'arrays.npz', **arrays)
        write_json(directory / 'row.json', row)
    return row


def run(phase):
    started = perf_counter()
    protected = inventory()
    before_path = HERE / 'protected_before.json'
    if before_path.exists():
        assert json.loads(before_path.read_text()) == protected, 'Protected files changed since dataset began; stop'
    else:
        write_json(before_path, protected)
    config = configuration()
    config_path = HERE / 'config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, 'Frozen configuration differs'
    else:
        write_json(config_path, config)
    seeds = list(range(5 if phase == 'smoke' else TOTAL_PHI))
    output = HERE / phase
    output.mkdir(exist_ok=True)
    write_json(output / 'runtime.json', dict(python=sys.version, executable=sys.executable,
               versions={p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'jax', 'jaxlib', 'matplotlib')},
               phase=phase, phi_seeds=seeds, parallel=False))
    new_attempts = 0
    try:
        prepare_inputs(seeds)
        for seed in seeds:
            for init_id in range(3):
                directory = run_directory(seed, init_id)
                if directory.exists():
                    if not (directory / 'row.json').exists():
                        # Interrupted attempts are failed observations, never rerun.
                        row = new_row(seed, init_id)
                        row.update(status='interrupted', error='Existing attempt has no completion record; not retried.')
                        if not (directory / 'arrays.npz').exists():
                            np.savez_compressed(directory / 'arrays.npz', **empty_arrays(seed, init_id))
                        write_json(directory / 'row.json', row)
                    print(f'REUSE phi={seed} init={init_id}; no retry', flush=True)
                    continue
                directory.mkdir(parents=True, exist_ok=False)
                write_json(directory / 'started.json', dict(phi_seed=seed, init_id=init_id, attempt_count=1, unix_time=time()))
                attempt_started = perf_counter()
                with (directory / 'worker.log').open('w') as log:
                    process = subprocess.run([sys.executable, '-B', str(HERE / 'run_dataset.py'),
                                              '--worker', str(seed), str(init_id)],
                                             cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
                if not (directory / 'row.json').exists():
                    row = new_row(seed, init_id)
                    row.update(status='process_failed', error=f'Worker exited {process.returncode}; see worker.log')
                    if not (directory / 'arrays.npz').exists():
                        np.savez_compressed(directory / 'arrays.npz', **empty_arrays(seed, init_id))
                else:
                    row = json.loads((directory / 'row.json').read_text())
                row.update(attempt_wall_seconds=perf_counter() - attempt_started, process_returncode=process.returncode)
                write_json(directory / 'row.json', row)
                new_attempts += 1
                print(f"phi={seed:03d} init={init_id} status={row['status']} tf={row['tf']} "
                      f"Pdet={row['detection_probability_tf']} wall={row['attempt_wall_seconds']:.1f}s", flush=True)
        from summarize import summarize
        summarize(seeds, output)
    finally:
        after = inventory()
        changes = [k for k in sorted(set(protected) | set(after)) if protected.get(k) != after.get(k)]
        write_json(output / 'integrity.json', dict(unchanged=not changes, file_count=len(protected), changed_paths=changes))
        write_json(output / 'execution.json', dict(phase=phase, new_attempts=new_attempts,
                   wall_seconds=perf_counter() - started, protected_unchanged=not changes))
        assert not changes, f'Protected files changed: {changes}'
    print(f'FINISHED {phase}: {new_attempts} new attempts; protected files unchanged', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--confirm-full-200', action='store_true', help='Use only after user approves smoke results')
    parser.add_argument('--worker', nargs=2, type=int, metavar=('PHI_SEED', 'INIT_ID'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        seed, init_id = args.worker
        assert 0 <= seed < TOTAL_PHI and 0 <= init_id < 3
        worker(seed, init_id)
    else:
        if args.phase == 'full' and not args.confirm_full_200:
            parser.error('Full 200-phi generation requires confirmation after the smoke test')
        run(args.phase)
