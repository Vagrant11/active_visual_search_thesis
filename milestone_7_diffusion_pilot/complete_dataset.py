"""只重定向 M6 的输出路径；原 worker、planner、初猜及评测函数全部复用。"""
import os
import sys
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
from time import perf_counter, time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / 'milestone_6_dataset_pilot'
FULL = OLD / 'full'
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.path.insert(0, str(OLD))
import runtime
runtime.HERE = FULL
os.environ['MPLCONFIGDIR'] = str(FULL / '.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(FULL / '.cache')
import common
import run_dataset as original
import numpy as np


def protected_inventory():
    paths = []
    for name in ('milestone_3', 'milestone_4', 'milestone_5_init_sensitivity', 'external', 'milestone_6_dataset_pilot'):
        paths.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and FULL not in p.parents)
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main():
    started = perf_counter()
    FULL.mkdir(exist_ok=True)
    baseline = protected_inventory()
    audit = FULL / 'protected_before.json'
    if audit.exists():
        assert json.loads(audit.read_text()) == baseline
    else:
        common.write_json(audit, baseline)
    common.write_json(FULL / 'config.json', common.configuration())
    # 已有 15 次结果只复制，不再求解，也不改原文件。
    for seed in range(5):
        for init_id in range(3):
            target = common.run_directory(seed, init_id)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(OLD/'attempts'/f'phi_{seed:03d}'/f'init_{init_id}', target)
    common.prepare_inputs(range(200))
    completed = 15
    new_attempts = 0
    for seed in range(5, 200):
        for init_id in range(3):
            directory = common.run_directory(seed, init_id)
            if directory.exists():
                if not (directory/'row.json').exists():
                    row = common.new_row(seed, init_id)
                    row.update(status='interrupted', error='Earlier attempt interrupted; no retry.')
                    if not (directory/'arrays.npz').exists():
                        np.savez_compressed(directory/'arrays.npz', **common.empty_arrays(seed, init_id))
                    common.write_json(directory/'row.json', row)
                completed += 1
                continue
            directory.mkdir(parents=True, exist_ok=False)
            common.write_json(directory/'started.json', dict(phi_seed=seed, init_id=init_id, attempt_count=1, unix_time=time()))
            t = perf_counter()
            with (directory/'worker.log').open('w') as log:
                result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker', str(seed), str(init_id)],
                                        cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
            if (directory/'row.json').exists():
                row = json.loads((directory/'row.json').read_text())
            else:
                row = common.new_row(seed, init_id)
                row.update(status='process_failed', error=f'Exit code {result.returncode}; no retry.')
                if not (directory/'arrays.npz').exists():
                    np.savez_compressed(directory/'arrays.npz', **common.empty_arrays(seed, init_id))
            row.update(attempt_wall_seconds=perf_counter()-t, process_returncode=result.returncode)
            common.write_json(directory/'row.json', row)
            completed += 1
            new_attempts += 1
            common.write_json(FULL/'progress.json', dict(completed=completed, total=600, phi_seed=seed,
                                                       init_id=init_id, elapsed_seconds=perf_counter()-started))
            print(f"{completed}/600 phi={seed} init={init_id} status={row['status']} seconds={row['attempt_wall_seconds']:.1f}", flush=True)
    import summarize
    summarize.summarize(list(range(200)), FULL)
    after = protected_inventory()
    changed = [p for p in set(baseline)|set(after) if baseline.get(p) != after.get(p)]
    common.write_json(FULL/'integrity.json', dict(unchanged=not changed, file_count=len(baseline), changed_paths=changed))
    assert not changed, changed
    common.write_json(FULL/'execution.json', dict(new_attempts=new_attempts, reused_smoke_attempts=15,
                                                 wall_seconds=perf_counter()-started, protected_unchanged=True))
    common.write_json(FULL/'COMPLETE.json', dict(phi_count=200, rows=600, completed=True))
    print('FULL DATASET COMPLETE; all protected files unchanged.', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        original.worker(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
