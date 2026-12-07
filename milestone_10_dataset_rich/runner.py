"""串行单次求解、逐次持久化、自动冒烟阈值和断点恢复。"""
from runtime import HERE, ROOT
import argparse
from dataclasses import replace
import fcntl
import importlib.metadata
import inspect
import json
import os
import signal
import subprocess
import sys
from time import perf_counter, time
import traceback
from unittest.mock import patch
import numpy as np
from common import (M6, TOTAL_PHI, N_INITIALIZATIONS, SMOKE_PHI, SMOKE_THRESHOLD, GAMMA, NODES,
    reuse, new_row, empty_arrays, guess, prior, replace_positions, geometry_audit, bounds_from_grid,
    run_directory, prepare_inputs, write_json, configuration, inventory, route_side, atomic_npz)
from milestone_4.analyze_pilot import first_seen_grid, weighted_detection_stats

_worker = reuse(M6/'run_dataset.py', 'worker', globals())


def worker(seed, init_id):
    # 同 M8：原 M6 worker 原样执行 planner.plan、M5位置注入、诊断和检测。
    row = _worker(seed, init_id)
    directory = run_directory(seed, init_id)
    if row['has_trajectory']:
        with np.load(directory/'arrays.npz', allow_pickle=False) as a:
            row['final_route_side'] = route_side(a['positions'], prior(seed)[0])['side']
    write_json(directory/'row.json', row)
    return row


def recover_failure(seed, init_id, status, message):
    directory = run_directory(seed, init_id)
    row = new_row(seed, init_id)
    row.update(status=status, error=message)
    path = directory/'arrays.npz'
    valid_archive = False
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as a:
                for key in a.files: a[key]
                valid_archive = True
                row['has_trajectory'] = bool(np.isfinite(a['positions']).all())
                if row['has_trajectory']:
                    row['final_route_side'] = route_side(a['positions'], prior(seed)[0])['side']
        except Exception:
            path.replace(directory/'arrays.interrupted.npz')
    if not valid_archive: atomic_npz(path, empty_arrays(seed, init_id))
    write_json(directory/'row.json', row)
    return row


def completed_rows():
    return [json.loads(p.read_text()) for p in sorted((HERE/'attempts').glob('phi_*/init_*/row.json'))]


def progress(phase, active=None):
    rows = completed_rows()
    counts = {}
    for r in rows: counts[r['phi_seed']] = counts.get(r['phi_seed'], 0)+1
    result = dict(phase=phase, completed=len(rows), total=TOTAL_PHI*N_INITIALIZATIONS,
        valid=sum(r['valid'] for r in rows), failed=sum(not r['valid'] for r in rows),
        completed_phi=sum(n == N_INITIALIZATIONS for n in counts.values()), total_phi=TOTAL_PHI,
        active=active, updated_unix=time(), runner_pid=os.getpid())
    write_json(HERE/'full/progress.json', result)
    return result


def attempt(seed, init_id, phase):
    directory = run_directory(seed, init_id)
    if (directory/'row.json').exists(): return json.loads((directory/'row.json').read_text())
    if directory.exists():
        row = recover_failure(seed, init_id, 'interrupted', 'Existing attempt has no completion marker; counted failed, never retried.')
    else:
        directory.mkdir(parents=True)
        write_json(directory/'started.json', dict(phi_seed=seed, init_id=init_id, attempt_count=1, unix_time=time()))
        begin = perf_counter()
        progress(phase, dict(phi_seed=seed, init_id=init_id))
        with (directory/'worker.log').open('w') as log:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(HERE/'runner.py'), '--worker', str(seed), str(init_id)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            # worker共享占用锁；即使父runner异常退出，新runner也不能与残存求解重叠。
            write_json(directory/'process.json', dict(worker_pid=child.pid, runner_pid=os.getpid()))
            rc = child.wait()
        if (directory/'row.json').exists(): row = json.loads((directory/'row.json').read_text())
        else: row = recover_failure(seed, init_id, 'process_failed', f'Worker returncode={rc}; see worker.log; no retry.')
        row.update(attempt_wall_seconds=perf_counter()-begin, process_returncode=rc)
        write_json(directory/'row.json', row)
    p = progress(phase)
    print(f'{p["completed"]}/1800 phi={seed} init={init_id} K={row["gaussian_count"]} status={row["status"]} '
          f'valid={row["valid"]} tf={row["tf"]} failed={p["failed"]}', flush=True)
    return row


def validate_archive_rows():
    # 原worker落盘顺序 arrays -> row；恢复时不能把损坏数组当作完成的数据。
    for row in completed_rows():
        path = run_directory(row['phi_seed'], row['init_id'])/'arrays.npz'
        with np.load(path, allow_pickle=False) as a:
            assert a['positions'].shape == (NODES, 2)
            assert int(a['gaussian_count']) == row['gaussian_count']


def run():
    (HERE/'full').mkdir(exist_ok=True)
    lock = (HERE/'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # 防止旧runner死亡后留下的worker继续运行而产生并行/覆盖。
    busy = (HERE/'worker.lock').open('a')
    fcntl.flock(busy, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(busy, fcntl.LOCK_UN)
    if (HERE/'full/COMPLETE.json').exists():
        print('Already complete; no work repeated.', flush=True)
        return
    process = dict(runner_pid=os.getpid(), process_group=os.getpgrp(), session_id=os.getsid(0), started_unix=time())
    write_json(HERE/'full/process.json', process)
    print('RUNNER '+json.dumps(process), flush=True)
    protected = inventory()
    path = HERE/'protected_before.json'
    if path.exists():
        # 用户之后可以独立开展其他实验；本次运行仍核查旧文件，但不允许本程序写旧目录。
        previous = json.loads(path.read_text())
        changes = [k for k in set(previous)|set(protected) if previous.get(k) != protected.get(k)]
        if changes:
            write_json(HERE/'full/external_changes_since_first_launch.json', dict(paths=sorted(changes)))
            print(f'NOTICE {len(changes)} old paths changed outside M10 since first launch; record current baseline.', flush=True)
    else: write_json(path, protected)
    config = configuration()
    frozen = HERE/'config.json'
    if frozen.exists(): assert json.loads(frozen.read_text()) == json.loads(json.dumps(config, default=lambda a:a.tolist())), 'Frozen configuration/source changed'
    else: write_json(frozen, config)
    write_json(HERE/'full/runtime.json', dict(python=sys.version, executable=sys.executable, parallel=False,
        versions={p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'jax', 'jaxlib', 'matplotlib')}))
    begin = perf_counter()
    try:
        progress('smoke')
        prepare_inputs(list(range(SMOKE_PHI)))
        for seed in range(SMOKE_PHI):
            for init_id in range(N_INITIALIZATIONS): attempt(seed, init_id, 'smoke')
        rows = [r for r in completed_rows() if r['phi_seed'] < SMOKE_PHI]
        assert len(rows) == SMOKE_PHI*N_INITIALIZATIONS
        valid = sum(r['valid'] for r in rows)
        rate = valid/len(rows)
        passed = rate >= SMOKE_THRESHOLD
        gate = dict(attempts=len(rows), valid=valid, valid_rate=rate, threshold=SMOKE_THRESHOLD,
            passed=passed, decision='continue_full' if passed else 'stop_low_valid_rate',
            reason=f'Smoke valid={valid}/{len(rows)} ({rate:.1%}); required >=80% (12/15). No retries.', evaluated_unix=time())
        gate_path = HERE/'smoke/gate.json'
        gate_path.parent.mkdir(exist_ok=True)
        if gate_path.exists():
            old = json.loads(gate_path.read_text())
            assert (old['valid'],old['attempts'],old['passed']) == (valid,len(rows),passed)
        else: write_json(gate_path, gate)
        print('SMOKE_GATE '+gate['reason']+' '+gate['decision'], flush=True)
        from summarize import summarize
        if not (HERE/'smoke/COMPLETE.json').exists():
            summarize(list(range(SMOKE_PHI)), HERE/'smoke')
            write_json(HERE/'smoke/COMPLETE.json', dict(attempts=len(rows),valid=valid,gate_passed=passed))
        if not passed:
            write_json(HERE/'full/STOPPED.json', gate)
            progress('stopped_low_smoke_valid_rate')
            return
        progress('full')
        prepare_inputs(list(range(SMOKE_PHI, TOTAL_PHI)))
        for seed in range(SMOKE_PHI, TOTAL_PHI):
            for init_id in range(N_INITIALIZATIONS): attempt(seed, init_id, 'full')
        validate_archive_rows()
        summarize(list(range(TOTAL_PHI)), HERE/'full')
        p = progress('complete')
        assert p['completed'] == TOTAL_PHI*N_INITIALIZATIONS
        write_json(HERE/'full/COMPLETE.json', dict(**p, wall_seconds_this_session=perf_counter()-begin))
    except BaseException:
        error = traceback.format_exc()
        print(error, flush=True)
        write_json(HERE/'full/last_runner_exception.json', dict(error=error, unix_time=time()))
        raise
    finally:
        after = inventory()
        changed = sorted(k for k in set(protected)|set(after) if protected.get(k) != after.get(k))
        write_json(HERE/'full/integrity.json', dict(unchanged=not changed, changed_paths=changed,
            protected_file_count=len(protected), note='stat comparison; concurrent external work may also change files'))
        print(f'SESSION_END seconds={perf_counter()-begin:.2f}; protected changes={len(changed)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', nargs=2, type=int)
    args = parser.parse_args()
    if args.worker is not None:
        seed, init_id = args.worker
        assert 0 <= seed < TOTAL_PHI and 0 <= init_id < N_INITIALIZATIONS
        lock = (HERE/'worker.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker(seed, init_id)
    else: run()
