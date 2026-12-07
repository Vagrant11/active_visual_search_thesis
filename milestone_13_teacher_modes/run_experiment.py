"""One fresh process per ETO solve; durable attempts are never retried."""
from runtime import HERE, ROOT
import argparse
import importlib.metadata
import inspect
import subprocess
import sys
from time import perf_counter, time
import traceback
from unittest.mock import patch
import numpy as np
from common import (N, K, GAMMA, TF_INIT, SYMMETRY_ATOL, SYMMETRY_RTOL,
                    prepare, design, initial_guesses, attempt_dir, empty_row,
                    write_json, read_json, inventory, classify)


def worker(phi_id, init_id):
    scene = next(s for s in design() if s['phi_id'] == phi_id)
    directory = attempt_dir(phi_id, init_id)
    assert (directory / 'started.json').exists() and not (directory / 'row.json').exists()
    row = empty_row(scene, init_id)
    started = perf_counter()
    arrays = {}
    stage = 'setup'
    try:
        from milestone_3 import planner
        from milestone_3.experiment import Environment
        with np.load(HERE / 'inputs' / f'{phi_id}.npz', allow_pickle=False) as frozen:
            phi, points, phik = frozen['phi_grid'].ravel(), frozen['grid_points'], frozen['phi_k']
        cp, curves = initial_guesses()
        xy = curves[init_id]
        arrays.update(initial_positions=xy, control_points=cp[init_id],
                      initial_velocities=np.zeros_like(xy), initial_controls=np.zeros_like(xy),
                      initial_tf=np.array(TF_INIT))
        basis = planner.BasisFunc([8, 8])
        metric = planner.ErgodicMetric(basis)
        row['phi_norm2_Lambda'] = float(np.sum(np.asarray(metric.lamk)*phik**2))
        original_builder = planner.reference.build_erg_time_opt_solver
        original_phik = planner.get_phik
        captures = []

        def builder(initial, args, *positional, **keywords):
            assert np.all(np.asarray(initial['x'])[:, 2:] == 0)
            assert np.all(np.asarray(initial['u']) == 0)
            assert float(initial['tf']) == TF_INIT
            assert int(args['N']) == N and float(args['erg_ub']) == GAMMA
            np.testing.assert_array_equal(args['x0'], [.1, .1, 0, 0])
            np.testing.assert_array_equal(args['xf'], [.9, .9, 0, 0])
            states = np.asarray(initial['x']).copy()
            states[:, :2] = xy
            initial['x'] = planner.jnp.array(states)
            arrays['injected_states'] = np.asarray(initial['x']).copy()
            arrays['injected_controls'] = np.asarray(initial['u']).copy()
            captures.append('initial')
            return original_builder(initial, args, *positional, **keywords)

        def capture_phik(vals, used_basis):
            result = original_phik(vals, used_basis)
            np.testing.assert_array_equal(np.asarray(result), phik)
            captures.append('phik')
            return result

        assert inspect.signature(planner.plan).parameters['maxiter'].default == 600
        stage = 'planner'
        call_started = perf_counter()
        try:
            with patch.object(planner.reference, 'build_erg_time_opt_solver', builder), \
                    patch.object(planner, 'get_phik', capture_phik):
                policy = planner.plan(points, phi, GAMMA, Environment(obstacles=()), nodes=N)
        finally:
            row['solve_seconds'] = perf_counter() - call_started
        assert captures == ['initial', 'phik']
        diagnostics = policy['diagnostics']
        write_json(directory / 'diagnostics.json', diagnostics)
        row.update(success=diagnostics['valid'], solver_success=diagnostics['solver_success'],
                   feasible=diagnostics['feasible'], solver_message=diagnostics['solver_message'],
                   iterations=diagnostics['iterations'], tf=policy['tf'], E=diagnostics['ergodicity'],
                   optimization_seconds=diagnostics['optimization_seconds'],
                   status='valid' if diagnostics['valid'] else 'invalid',
                   max_equality_residual=diagnostics['max_equality_residual'],
                   max_inequality_violation=diagnostics['max_inequality_violation'])
        arrays.update(states=policy['states'], controls=policy['controls'],
                      node_times=np.arange(N)*policy['tf']/N, tf=np.array(policy['tf']))
        if not row['success']:
            reasons = []
            if not diagnostics['solver_success']:
                reasons.append(diagnostics['solver_message'])
            if not diagnostics['finite']:
                reasons.append('nonfinite result')
            if not diagnostics['feasible']:
                reasons.append(f"infeasible: eq={row['max_equality_residual']:.6g}, ineq={row['max_inequality_violation']:.6g}, tf={row['tf']:.6g}")
            row['failure_reason'] = '; '.join(reasons)
        else:
            stage = 'analysis'
            modes = classify(policy['states'][:, :2], policy['tf'], scene['centers'])
            for multiplier, values in modes.items():
                for name, value in values.items():
                    row[f'{name}_r{multiplier}'] = value
            row.update(modes['1'])
            if scene['group'] == 'B':
                mirrored = planner.jnp.array(policy['states'][:, [1, 0]])
                mirrored_E = float(metric(planner.get_ck(mirrored, basis, policy['tf'], policy['tf']/N),
                                          planner.jnp.array(phik)))
                row.update(mirror_E=mirrored_E, mirror_E_abs_error=abs(mirrored_E-row['E']),
                           mirror_E_pass=bool(np.isclose(mirrored_E, row['E'], atol=SYMMETRY_ATOL,
                                                        rtol=SYMMETRY_RTOL)))
    except Exception:
        error = traceback.format_exc()
        row.update(status=f'{stage}_exception', success=False, failure_reason=error)
        (directory / 'exception.txt').write_text(error)
    finally:
        row['worker_seconds'] = perf_counter()-started
        np.savez_compressed(directory / 'trajectory.npz', **arrays)
        write_json(directory / 'row.json', row)


def run_one(scene, init_id):
    directory = attempt_dir(scene['phi_id'], init_id)
    if directory.exists():
        if not (directory / 'row.json').exists():
            row = empty_row(scene, init_id)
            row.update(status='interrupted', failure_reason='Attempt directory already exists without completion; not retried.')
            write_json(directory / 'row.json', row)
        return read_json(directory / 'row.json')
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'started.json', dict(phi_id=scene['phi_id'], init_id=init_id,
                                               attempt_count=1, unix_time=time()))
    started = perf_counter()
    with (directory / 'worker.log').open('w') as log:
        result = subprocess.run([sys.executable, '-B', str(HERE / 'run_experiment.py'),
                                 '--worker', scene['phi_id'], str(init_id)], cwd=str(ROOT),
                                stdout=log, stderr=subprocess.STDOUT)
    if (directory / 'row.json').exists():
        row = read_json(directory / 'row.json')
    else:
        row = empty_row(scene, init_id)
        row.update(status='process_failed', failure_reason=f'Worker exited {result.returncode}; see worker.log')
    row.update(attempt_wall_seconds=perf_counter()-started, process_returncode=result.returncode)
    write_json(directory / 'row.json', row)
    return row


def run(phase):
    started = perf_counter()
    protected = inventory()
    inventory_path = HERE / 'protected_before.json'
    if inventory_path.exists():
        assert read_json(inventory_path) == protected, 'Protected files changed; stop'
    else:
        write_json(inventory_path, protected)
    try:
        scenes = prepare()
        write_json(HERE / 'runtime.json', dict(python=sys.version, executable=sys.executable,
                   versions={p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'jax', 'jaxlib', 'matplotlib')}))
        from verify import verify
        from summarize import summarize
        smoke = [s for s in scenes if s['phi_id'] in ('A_00', 'B_00')]
        for count, scene in enumerate(smoke):
            for i in range(K):
                row = run_one(scene, i)
                print(f"SMOKE {scene['phi_id']} init={i} {row['status']} tf={row['tf']} E={row['E']}", flush=True)
        verification = verify(smoke, smoke=True)
        summarize(smoke, HERE / 'smoke')
        write_json(HERE / 'smoke' / 'verification.json', verification)
        assert verification['passed'], 'Smoke failed; do not run full experiment'
        print('SMOKE PASSED', flush=True)
        if phase == 'smoke':
            return
        for count, scene in enumerate(scenes):
            for i in range(K):
                row = run_one(scene, i)
                done = count*K+i+1
                write_json(HERE / 'progress.json', dict(completed=done, total=len(scenes)*K,
                           last_phi=scene['phi_id'], last_init=i, last_status=row['status'],
                           elapsed_seconds=perf_counter()-started))
                print(f"FULL {done:03d}/320 {scene['phi_id']} init={i} {row['status']} "
                      f"tf={row['tf']} E={row['E']} mode={row['mode']}", flush=True)
        verification = verify(scenes)
        summarize(scenes, HERE)
        write_json(HERE / 'verification.json', verification)
        assert verification['passed'], 'Final verification failed; inspect verification.json'
        write_json(HERE / 'COMPLETE.json', dict(attempts=320, verification_passed=True,
                                               elapsed_seconds=perf_counter()-started))
        print('COMPLETE: 320 attempts; final verification passed', flush=True)
    finally:
        after = inventory()
        changed = [k for k in sorted(set(protected)|set(after)) if protected.get(k) != after.get(k)]
        write_json(HERE / 'integrity.json', dict(unchanged=not changed, protected_files=len(protected), changed_paths=changed))
        assert not changed, f'Protected sources changed: {changed}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('smoke', 'full'), default='full')
    parser.add_argument('--worker', nargs=2, metavar=('PHI_ID', 'INIT_ID'))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker[0], int(args.worker[1]))
    else:
        run(args.phase)
