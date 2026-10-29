"""第 3 步：双峰 φ 的 ETO 老师数据生成（已写好，尚未运行；正式运行需 --confirm）。

φ：两个等权高斯（各 0.5），σ=0.13，背景 0.03，40×40 单元中心网格；中心在 [0.2,0.8]² 均匀抽样，
峰距 ≥ 0.52（=4σ，拒绝抽样）。一般 φ 数量 --n-phi（默认 300）按 80/10/10 划分 train/val/test；
另有 20 个对称 φ（中心 (a,b) 与 (b,a)，峰 1 在 y=x 上方），10 个 val、10 个 test，只用于诊断。
峰编号：一般 φ 按抽样顺序（同 M13 C 组），对称 φ 左上为峰 1（同 M13 B 组）。
第 i 个一般 φ 只取决于种子和 i，与 --n-phi 无关。

ETO 与 M6 相同：直接调用未修改的 milestone_3.planner.plan，N=50、tf_init=10、γ=0.05、
u 逐分量 ≤1、‖v‖≤1、速度/控制初值全零、SLSQP maxiter=600（ftol 1e-9）。只替换初始位置。
初猜：M13 的 8 条共享 cubic Bezier 中的 {0,1,4,5}（0,1 在对角线左上，4,5 在右下），所有 φ 共用；
按 M13 种子重算，并与 M13 冻结的 inputs/initial_guesses.npz 逐元素比对（--phase check）。

每次求解是独立的新进程，只调用一次 planner，不重试，不设超时；中断的尝试记为失败。
XLA/BLAS 单线程，结果只取决于 (φ, init_id)，与 --workers 无关；汇总按固定顺序。
保留每个 φ 的全部尝试（含无效），有效解记录 init_id、r=σ 模态与首次进入时刻。

  --phase check    不求解：检查设计约束、对称性、划分，以及与 M13 冻结初猜一致
  --phase run      冻结输入 → 并行求解全部尝试 → 汇总（需 --confirm）
  --phase collect  只从已完成尝试重建 dataset.npz / per_phi.csv / summary.json
"""
from runtime import HERE, ROOT
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter, time
import traceback
from unittest.mock import patch
import numpy as np
from common import ERG, N, GAMMA, write_json, read_json, write_csv, load_npz, sha256, inventory
import m13_functions as m13

OUT = HERE / 'bimodal'
M13_GUESSES = ROOT / 'milestone_13_teacher_modes/inputs/initial_guesses.npz'
SEEDS = dict(general=2026102941, symmetric=2026102942, split=2026102943)
CENTER_RANGE = (0.2, 0.8)
MIN_DISTANCE = 4 * m13.SIGMA
WEIGHTS = [0.5, 0.5]
N_SYMMETRIC = 20
INIT_IDS = (0, 1, 4, 5)
TF_INIT = 10.0
MAXITER = 600
SPLIT_FRACTIONS = (0.8, 0.1)


def design(n_phi):
    scenes = []
    rng = np.random.default_rng(SEEDS['general'])
    for i in range(n_phi):
        draws = 0
        while True:
            draws += 1
            centers = rng.uniform(*CENTER_RANGE, (2, 2))
            if np.linalg.norm(centers[0] - centers[1]) >= MIN_DISTANCE:
                break
        scenes.append(dict(phi_id=f'G_{i:03d}', group='general', accepted_draw=draws,
                           centers=centers.tolist(), weights=WEIGHTS))
    # 一般 φ 的划分：固定种子置换，前 80% train，其后 10% val，余下 test。
    order = np.random.default_rng(SEEDS['split']).permutation(n_phi)
    n_train = int(round(SPLIT_FRACTIONS[0] * n_phi))
    n_val = int(round(SPLIT_FRACTIONS[1] * n_phi))
    for rank, i in enumerate(order):
        scenes[i]['split'] = 'train' if rank < n_train else 'val' if rank < n_train + n_val else 'test'
    rng = np.random.default_rng(SEEDS['symmetric'])
    for i in range(N_SYMMETRIC):
        draws = 0
        while True:
            draws += 1
            a, b = rng.uniform(*CENTER_RANGE, 2)
            # 峰 1 在 y=x 上方（左上），峰 2 为其关于对角线的镜像。
            centers = np.array([[min(a, b), max(a, b)], [max(a, b), min(a, b)]])
            if np.linalg.norm(centers[0] - centers[1]) >= MIN_DISTANCE:
                break
        scenes.append(dict(phi_id=f'S_{i:02d}', group='symmetric', accepted_draw=draws, centers=centers.tolist(),
                           weights=WEIGHTS, split='val' if i < N_SYMMETRIC // 2 else 'test'))
    return scenes


def bezier_guesses():
    controls, curves = m13.initial_guesses()
    return controls[list(INIT_IDS)], curves[list(INIT_IDS)]


def check_m13_guesses():
    # 只读 M13 冻结文件；全部 8 条逐元素相同，再取 {0,1,4,5}。
    controls, curves = m13.initial_guesses()
    frozen = load_npz(M13_GUESSES)
    result = dict(path=str(M13_GUESSES.relative_to(ROOT)), sha256=sha256(M13_GUESSES),
                  control_points_equal=bool(np.array_equal(frozen['control_points'], controls)),
                  initial_positions_equal=bool(np.array_equal(frozen['initial_positions'], curves)),
                  initial_velocities_zero=bool(np.all(frozen['initial_velocities'] == 0)),
                  initial_controls_zero=bool(np.all(frozen['initial_controls'] == 0)),
                  initial_tf=float(frozen['initial_tf']))
    halves = ['upper_left' if np.all(cp[1:3, 1] > cp[1:3, 0]) else 'lower_right' if np.all(cp[1:3, 1] < cp[1:3, 0]) else 'mixed'
              for cp in controls[list(INIT_IDS)]]
    result.update(selected=list(INIT_IDS), selected_interior_halves=halves)
    return result


def check(n_phi):
    scenes = design(n_phi)
    general = [s for s in scenes if s['group'] == 'general']
    symmetric = [s for s in scenes if s['group'] == 'symmetric']
    centers = np.array([s['centers'] for s in scenes])
    distances = np.linalg.norm(centers[:, 0] - centers[:, 1], axis=1)
    asymmetry = max(float(np.abs(m13.density(s).reshape(40, 40) - m13.density(s).reshape(40, 40).T).max()) for s in symmetric)
    split = {g: {k: sum(s['split'] == k for s in scenes if s['group'] == g) for k in ('train', 'val', 'test')}
             for g in ('general', 'symmetric')}
    guesses = check_m13_guesses()
    # 前缀稳定：较小 n_phi 的设计是默认设计的前缀（划分除外）。
    prefix = all(a['centers'] == b['centers'] for a, b in zip(design(10)[:10], general[:10]))
    result = dict(n_phi=n_phi, n_symmetric=len(symmetric), attempts=len(scenes) * len(INIT_IDS), split=split,
                  centers_in_range=bool(np.all((centers >= CENTER_RANGE[0]) & (centers <= CENTER_RANGE[1]))),
                  min_peak_distance=float(distances.min()), distance_threshold=MIN_DISTANCE,
                  mean_draws_general=float(np.mean([s['accepted_draw'] for s in general])),
                  symmetric_grid_max_transpose_difference=asymmetry,
                  symmetric_peak1_above_diagonal=all(s['centers'][0][1] > s['centers'][0][0] for s in symmetric),
                  general_prefix_stable=prefix, m13_guesses=guesses, solver_called=False)
    passed = (result['centers_in_range'] and result['min_peak_distance'] >= MIN_DISTANCE and asymmetry < 1e-15
              and result['symmetric_peak1_above_diagonal'] and prefix and guesses['control_points_equal']
              and guesses['initial_positions_equal'] and guesses['initial_velocities_zero'] and guesses['initial_controls_zero']
              and guesses['initial_tf'] == TF_INIT and split['symmetric']['train'] == 0)
    result['passed'] = bool(passed)
    return result


def configuration(n_phi):
    return dict(n_phi=n_phi, n_symmetric=N_SYMMETRIC, seeds=SEEDS, center_range=CENTER_RANGE, min_peak_distance=MIN_DISTANCE,
                weights=WEIGHTS, sigma=m13.SIGMA, background=m13.BACKGROUND, grid_size=m13.GRID_SIZE,
                density='normalize(sum_j 0.5*exp(-d_j^2/(2 sigma^2)) + 0.03) (M13 density, copied)',
                split=dict(general='permutation(seed split): 80/10/10', symmetric='S_00-S_09 val, S_10-S_19 test'),
                peak_numbering=dict(general='sampling order', symmetric='peak 1 above y=x'),
                planner='unchanged milestone_3.planner.plan', N=N, gamma=GAMMA, tf_init=TF_INIT, maxiter=MAXITER, ftol=1e-9,
                u_max_per_component=1, speed_max=1, start=[.1, .1, 0, 0], end=[.9, .9, 0, 0], basis=[8, 8],
                initialization=f'M13 cubic Bezier ids {list(INIT_IDS)} (seed 2026102904), shared; v/u init zero',
                modes='M13 classify (copied), r = sigma = 0.13', threads='XLA/BLAS single thread per worker',
                attempts_per_pair=1, retries=0)


def prepare(n_phi):
    # 冻结输入；已存在时逐项核对，不覆盖。
    from milestone_3 import planner
    (OUT / 'inputs').mkdir(parents=True, exist_ok=True)
    config, scenes = configuration(n_phi), design(n_phi)
    for name, value in (('config.json', config), ('manifest.json', scenes)):
        path = OUT / name
        if path.exists():
            assert read_json(path) == json.loads(json.dumps(value)), f'Frozen {name} differs'
        else:
            write_json(path, value)
    guess = check_m13_guesses()
    assert guess['control_points_equal'] and guess['initial_positions_equal'], guess
    controls, curves = bezier_guesses()
    freeze(OUT / 'inputs/initial_guesses.npz', dict(init_id=np.array(INIT_IDS), control_points=controls, initial_positions=curves,
                                                   initial_tf=np.array(TF_INIT)))
    basis = planner.BasisFunc([8, 8])
    points = m13.grid()
    for scene in scenes:
        phi = m13.density(scene)
        phik = np.asarray(planner.get_phik((planner.jnp.array(phi), planner.jnp.array(points)), basis))
        freeze(OUT / 'inputs' / f"{scene['phi_id']}.npz",
               dict(phi_grid=phi.reshape(m13.GRID_SIZE, m13.GRID_SIZE), phi_k=phik, centers=np.array(scene['centers']),
                    weights=np.array(scene['weights']), grid_points=points, basis_k=np.asarray(basis.k_list),
                    basis_hk=np.asarray(basis.hk_list)))
    return scenes


def freeze(path, arrays):
    if path.exists():
        previous = load_npz(path)
        assert set(previous) == set(arrays) and all(np.array_equal(previous[k], v) for k, v in arrays.items()), f'Frozen {path} differs'
    else:
        np.savez_compressed(path, **arrays)


def attempt_dir(phi_id, init_id):
    return OUT / 'attempts' / phi_id / f'init_{init_id}'


def empty_row(scene, init_id):
    return dict(phi_id=scene['phi_id'], group=scene['group'], split=scene['split'], init_id=init_id, status='not_run',
                success=False, solver_success=False, feasible=False, solver_message='', iterations=None, tf=None, E=None,
                mode='', tau_1=None, tau_2=None, max_equality_residual=None, max_inequality_violation=None,
                solve_seconds=None, optimization_seconds=None, worker_seconds=None, failure_reason='')


def worker(phi_id, init_id):
    scene = next(s for s in read_json(OUT / 'manifest.json') if s['phi_id'] == phi_id)
    directory = attempt_dir(phi_id, init_id)
    assert (directory / 'started.json').exists() and not (directory / 'row.json').exists()
    row = empty_row(scene, init_id)
    started = perf_counter()
    arrays = {}
    stage = 'setup'
    try:
        from milestone_3 import planner
        from milestone_3.experiment import Environment
        frozen = load_npz(OUT / 'inputs' / f'{phi_id}.npz')
        guesses = load_npz(OUT / 'inputs/initial_guesses.npz')
        xy = guesses['initial_positions'][list(guesses['init_id']).index(init_id)]
        arrays.update(initial_positions=xy)
        original_builder = planner.reference.build_erg_time_opt_solver
        original_phik = planner.get_phik
        captures = []

        def builder(initial, args, *positional, **keywords):
            # 只替换初始位置；其余初值与 M6 相同（速度/控制全零、tf=10）。
            assert np.all(np.asarray(initial['x'])[:, 2:] == 0) and np.all(np.asarray(initial['u']) == 0)
            assert float(initial['tf']) == TF_INIT and int(args['N']) == N and float(args['erg_ub']) == GAMMA
            np.testing.assert_array_equal(args['x0'], [.1, .1, 0, 0])
            np.testing.assert_array_equal(args['xf'], [.9, .9, 0, 0])
            states = np.asarray(initial['x']).copy()
            states[:, :2] = xy
            initial['x'] = planner.jnp.array(states)
            captures.append('initial')
            return original_builder(initial, args, *positional, **keywords)

        def capture_phik(vals, used_basis):
            result = original_phik(vals, used_basis)
            np.testing.assert_array_equal(np.asarray(result), frozen['phi_k'])
            captures.append('phik')
            return result

        assert inspect.signature(planner.plan).parameters['maxiter'].default == MAXITER
        stage = 'planner'
        call_started = perf_counter()
        try:
            with patch.object(planner.reference, 'build_erg_time_opt_solver', builder), \
                    patch.object(planner, 'get_phik', capture_phik):
                policy = planner.plan(frozen['grid_points'], frozen['phi_grid'].ravel(), GAMMA, Environment(obstacles=()), nodes=N)
        finally:
            row['solve_seconds'] = perf_counter() - call_started
        assert captures == ['initial', 'phik']
        diagnostics = policy['diagnostics']
        write_json(directory / 'diagnostics.json', diagnostics)
        row.update(success=diagnostics['valid'], solver_success=diagnostics['solver_success'], feasible=diagnostics['feasible'],
                   solver_message=diagnostics['solver_message'], iterations=diagnostics['iterations'], tf=policy['tf'],
                   E=diagnostics['ergodicity'], optimization_seconds=diagnostics['optimization_seconds'],
                   max_equality_residual=diagnostics['max_equality_residual'],
                   max_inequality_violation=diagnostics['max_inequality_violation'],
                   status='valid' if diagnostics['valid'] else 'invalid')
        arrays.update(states=policy['states'], controls=policy['controls'], tf=np.array(policy['tf']))
        if row['success']:
            stage = 'analysis'
            mode = m13.mode_at_sigma(policy['states'][:, :2], policy['tf'], scene['centers'])
            row.update(mode=mode['mode'], tau_1=mode['tau_1'], tau_2=mode['tau_2'])
        else:
            row['failure_reason'] = (f"solver_success={diagnostics['solver_success']} ({diagnostics['solver_message']}); "
                                     f"finite={diagnostics['finite']}; eq={row['max_equality_residual']:.6g}; "
                                     f"ineq={row['max_inequality_violation']:.6g}; tf={row['tf']:.6g}")
    except Exception:
        error = traceback.format_exc()
        row.update(status=f'{stage}_exception', success=False, failure_reason=error)
        (directory / 'exception.txt').write_text(error)
    finally:
        row['worker_seconds'] = perf_counter() - started
        np.savez_compressed(directory / 'trajectory.npz', **arrays)
        write_json(directory / 'row.json', row)


def run_one(scene, init_id):
    directory = attempt_dir(scene['phi_id'], init_id)
    if directory.exists():
        if not (directory / 'row.json').exists():
            # 已开始但未完成：记为中断失败，不重试。
            row = empty_row(scene, init_id)
            row.update(status='interrupted', failure_reason='Attempt directory exists without completion; not retried.')
            write_json(directory / 'row.json', row)
        return read_json(directory / 'row.json')
    directory.mkdir(parents=True)
    write_json(directory / 'started.json', dict(phi_id=scene['phi_id'], init_id=init_id, attempt_count=1, unix_time=time()))
    env = dict(os.environ)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    started = perf_counter()
    with (directory / 'worker.log').open('w') as log:
        result = subprocess.run([ERG, '-B', str(HERE / 'generate_bimodal.py'), '--out', str(OUT),
                                 '--worker', scene['phi_id'], str(init_id)],
                                cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env)
    if (directory / 'row.json').exists():
        row = read_json(directory / 'row.json')
    else:
        row = empty_row(scene, init_id)
        row.update(status='process_failed', failure_reason=f'Worker exited {result.returncode}; see worker.log')
    row.update(attempt_wall_seconds=perf_counter() - started, process_returncode=result.returncode)
    write_json(directory / 'row.json', row)
    return row


def run(n_phi, workers, phi_ids=None):
    # phi_ids 仅用于冒烟：输入仍按完整设计冻结，只求解指定 φ。
    started = perf_counter()
    OUT.mkdir(exist_ok=True)
    protected = inventory()
    if (OUT / 'protected_before.json').exists():
        assert read_json(OUT / 'protected_before.json') == protected, 'Protected files changed; stop'
    else:
        write_json(OUT / 'protected_before.json', protected)
    try:
        scenes = prepare(n_phi)
        tasks = [(s, i) for s in scenes if phi_ids is None or s['phi_id'] in phi_ids for i in INIT_IDS]
        lock = threading.Lock()
        done = [0]

        def task(item):
            row = run_one(*item)
            with lock:
                done[0] += 1
                write_json(OUT / 'progress.json', dict(completed=done[0], total=len(tasks), workers=workers,
                                                      elapsed_seconds=perf_counter() - started))
                print(f"{done[0]:04d}/{len(tasks)} {row['phi_id']} init={row['init_id']} {row['status']} "
                      f"tf={row['tf']} E={row['E']} mode={row['mode']}", flush=True)
            return row

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(task, tasks))
        collect(phi_ids)
        verification = verify(smoke=phi_ids is not None)
        report()
        write_json(OUT / 'COMPLETE.json', dict(attempts=len(tasks), workers=workers, elapsed_seconds=perf_counter() - started,
                                               verification_passed=verification['passed']))
    finally:
        after = inventory()
        changed = sorted(k for k in set(protected) | set(after) if protected.get(k) != after.get(k))
        write_json(OUT / 'integrity.json', dict(unchanged=not changed, changed_paths=changed, files=len(protected)))
        assert not changed, changed


def collect(phi_ids=None):
    # 固定顺序（manifest × INIT_IDS）汇总，结果与并行进程数无关；计时字段除外。
    scenes = [s for s in read_json(OUT / 'manifest.json') if phi_ids is None or s['phi_id'] in phi_ids]
    rows, arrays = [], {k: [] for k in ('positions', 'velocities', 'controls', 'initial_positions', 'phi_grid', 'phi_k', 'centers')}
    for scene in scenes:
        frozen = load_npz(OUT / 'inputs' / f"{scene['phi_id']}.npz")
        for i in INIT_IDS:
            directory = attempt_dir(scene['phi_id'], i)
            row = read_json(directory / 'row.json') if (directory / 'row.json').exists() else empty_row(scene, i)
            traj = load_npz(directory / 'trajectory.npz') if (directory / 'trajectory.npz').exists() else {}
            states = traj.get('states', np.full((N, 4), np.nan))
            arrays['positions'].append(states[:, :2])
            arrays['velocities'].append(states[:, 2:])
            arrays['controls'].append(traj.get('controls', np.full((N, 2), np.nan)))
            arrays['initial_positions'].append(traj.get('initial_positions', np.full((N, 2), np.nan)))
            arrays['phi_grid'].append(frozen['phi_grid'])
            arrays['phi_k'].append(frozen['phi_k'])
            arrays['centers'].append(frozen['centers'])
            rows.append(row)
    num = lambda k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows])
    text = lambda k: np.array([str(r.get(k, '')) for r in rows])
    frozen = load_npz(OUT / 'inputs' / f"{scenes[0]['phi_id']}.npz")
    np.savez_compressed(OUT / 'dataset.npz', **{k: np.asarray(v) for k, v in arrays.items()},
                        phi_id=text('phi_id'), group=text('group'), split=text('split'), status=text('status'), mode=text('mode'),
                        solver_message=text('solver_message'), init_id=np.array([r['init_id'] for r in rows]),
                        valid=np.array([bool(r['success']) for r in rows]), solver_success=np.array([bool(r['solver_success']) for r in rows]),
                        tf=num('tf'), E=num('E'), tau_1=num('tau_1'), tau_2=num('tau_2'), iterations=num('iterations'),
                        max_equality_residual=num('max_equality_residual'), max_inequality_violation=num('max_inequality_violation'),
                        optimization_seconds=num('optimization_seconds'), solve_seconds=num('solve_seconds'),
                        grid_points=frozen['grid_points'], basis_k=frozen['basis_k'], basis_hk=frozen['basis_hk'])
    write_csv(OUT / 'runs.csv', rows)
    per_phi = []
    for scene in scenes:
        mine = [r for r in rows if r['phi_id'] == scene['phi_id']]
        valid = [r for r in mine if r['success']]
        modes = [r['mode'] for r in valid]
        per_phi.append(dict(phi_id=scene['phi_id'], group=scene['group'], split=scene['split'], attempts=len(mine), valid=len(valid),
                            modes='|'.join(sorted(set(modes))), mode_count=len(set(modes)),
                            **{f'n_{k}': modes.count(k) for k in ('1→2', '2→1', '只到 1', '只到 2', '都没到')},
                            valid_init_ids='|'.join(str(r['init_id']) for r in valid),
                            tf_min=min((r['tf'] for r in valid), default=None), tf_max=max((r['tf'] for r in valid), default=None)))
    write_csv(OUT / 'per_phi.csv', per_phi)
    write_json(OUT / 'summary.json', dict(
        attempts=len(rows), valid=sum(r['success'] for r in rows),
        status={s: sum(r['status'] == s for r in rows) for s in sorted({r['status'] for r in rows})},
        phi_without_valid=sum(p['valid'] == 0 for p in per_phi),
        mode_distribution={k: sum(r['mode'] == k for r in rows if r['success']) for k in ('1→2', '2→1', '只到 1', '只到 2', '都没到')},
        phi_with_both_orders=sum(p['n_1→2'] > 0 and p['n_2→1'] > 0 for p in per_phi)))
    print(f"collect: {len(rows)} attempts, {sum(r['success'] for r in rows)} valid.", flush=True)


MODES = ('1→2', '2→1', '只到 1', '只到 2', '都没到')
SMOKE_IDS = ('G_000', 'S_00')


def verify(smoke=False):
    # 不求解：状态、初猜注入、E 复算、模态复算；有效解再用位置差分做约束检查（仅记录）。
    from milestone_3 import planner
    from common import constraint_metrics, reconstruct, INEQ_TOL
    data = load_npz(OUT / 'dataset.npz')
    centers = {s['phi_id']: s['centers'] for s in read_json(OUT / 'manifest.json')}
    guesses = load_npz(OUT / 'inputs/initial_guesses.npz')
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    problems, reconstruction_fail, v_error = [], 0, 0.0
    for i, phi_id in enumerate(data['phi_id']):
        status = str(data['status'][i])
        if status not in ('valid', 'invalid'):
            problems.append(f'{phi_id} init {data["init_id"][i]}: status {status}')
            continue
        guess = guesses['initial_positions'][list(guesses['init_id']).index(data['init_id'][i])]
        if not np.array_equal(data['initial_positions'][i], guess):
            problems.append(f'{phi_id} init {data["init_id"][i]}: injected positions differ')
        if not data['valid'][i]:
            continue
        xy, tf = data['positions'][i], float(data['tf'][i])
        E = float(metric(planner.get_ck(planner.jnp.array(xy), basis, tf, tf / N), planner.jnp.array(data['phi_k'][i])))
        if abs(E - data['E'][i]) > 1e-12 or E > GAMMA + INEQ_TOL:
            problems.append(f'{phi_id} init {data["init_id"][i]}: E {E} vs stored {data["E"][i]}')
        if m13.mode_at_sigma(xy, tf, centers[str(phi_id)])['mode'] != data['mode'][i] or data['mode'][i] not in MODES:
            problems.append(f'{phi_id} init {data["init_id"][i]}: mode mismatch')
        reconstruction_fail += constraint_metrics(xy, tf)['any_fail']
        v_error = max(v_error, float(np.abs(reconstruct(xy, tf)[0] - data['velocities'][i]).max()))
    if smoke:
        for phi_id in np.unique(data['phi_id']):
            if not data['valid'][data['phi_id'] == phi_id].any():
                problems.append(f'{phi_id}: no valid solution in smoke')
    result = dict(rows=len(data['phi_id']), valid=int(data['valid'].sum()), problems=problems, passed=not problems,
                  valid_failing_position_reconstruction_check=int(reconstruction_fail),
                  valid_velocity_reconstruction_max_error=v_error, smoke=smoke)
    write_json(OUT / 'verification.json', result)
    print(f"verify: passed={result['passed']} problems={len(problems)}", flush=True)
    return result


def compare_smoke():
    # 冒烟（单独目录）与全量中相同 (φ, init) 的结果逐元素比较：输入、轨迹、tf、迭代数、状态。
    smoke, full = HERE / 'bimodal_smoke', HERE / 'bimodal'
    rows = []
    for phi_id in SMOKE_IDS:
        inputs_equal = all(np.array_equal(a, b) for a, b in zip(load_npz(smoke / 'inputs' / f'{phi_id}.npz').values(),
                                                                load_npz(full / 'inputs' / f'{phi_id}.npz').values()))
        for i in INIT_IDS:
            a = load_npz(smoke / 'attempts' / phi_id / f'init_{i}' / 'trajectory.npz')
            b = load_npz(full / 'attempts' / phi_id / f'init_{i}' / 'trajectory.npz')
            ra = read_json(smoke / 'attempts' / phi_id / f'init_{i}' / 'row.json')
            rb = read_json(full / 'attempts' / phi_id / f'init_{i}' / 'row.json')
            rows.append(dict(phi_id=phi_id, init_id=i, inputs_equal=inputs_equal,
                             arrays_equal=set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a),
                             same=all(ra[k] == rb[k] for k in ('status', 'iterations', 'tf', 'E', 'mode'))))
    result = dict(rows=rows, all_identical=all(r['inputs_equal'] and r['arrays_equal'] and r['same'] for r in rows),
                  smoke_workers=read_json(smoke / 'COMPLETE.json')['workers'], full_workers=read_json(full / 'COMPLETE.json')['workers'])
    write_json(full / 'smoke_comparison.json', result)
    print(f"compare_smoke: all_identical={result['all_identical']}", flush=True)
    return result


def report():
    data = load_npz(OUT / 'dataset.npz')
    with (OUT / 'per_phi.csv').open() as handle:
        per_phi = list(csv.DictReader(handle))
    valid = data['valid']
    groups = ('general', 'symmetric')
    L = ['# 双峰 ETO 老师数据', '',
         f"尝试 {len(valid)}，有效 {int(valid.sum())}，失败 {int((~valid).sum())}。每个 φ 4 个初猜 {list(INIT_IDS)}，每次一个进程，不重试。", '']
    # 失败原因：状态 + 求解器信息 + 可行性。
    failures = {}
    for i in np.flatnonzero(~valid):
        key = (str(data['status'][i]), str(data['solver_message'][i]), bool(data['solver_success'][i]))
        failures.setdefault(key, []).append(i)
    L += ['## 失败原因', '', '|状态|求解器信息|solver_success|次数|一般/对称|最大等式残差|最大不等式违反|', '|---|---|---|---:|---:|---:|---:|']
    for (status, message, success), idx in sorted(failures.items(), key=lambda kv: -len(kv[1])):
        g = sum(data['group'][j] == 'general' for j in idx)
        eq = np.nanmax(data['max_equality_residual'][idx]) if np.isfinite(data['max_equality_residual'][idx]).any() else np.nan
        iq = np.nanmax(data['max_inequality_violation'][idx]) if np.isfinite(data['max_inequality_violation'][idx]).any() else np.nan
        L.append(f'|{status}|{message}|{success}|{len(idx)}|{g}/{len(idx) - g}|{eq:.3g}|{iq:.3g}|')
    L += ['', '## 每个 φ 的有效解数与模态数', '',
          '|组|φ 数|有效解数 0/1/2/3/4|模态数 0/1/2/3/4|同时有 1→2 与 2→1 的 φ|', '|---|---:|---|---|---:|']
    for g in groups:
        ps = [p for p in per_phi if p['group'] == g]
        vc = '/'.join(str(sum(int(p['valid']) == k for p in ps)) for k in range(5))
        mc = '/'.join(str(sum(int(p['mode_count']) == k for p in ps)) for k in range(5))
        both = sum(int(p['n_1→2']) > 0 and int(p['n_2→1']) > 0 for p in ps)
        L.append(f'|{g}|{len(ps)}|{vc}|{mc}|{both}|')
    L += ['', '## 各模态的 tf（有效解）', '', '|组|模态|解数|涉及 φ|tf 均值|std|最小|中位数|最大|', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    table = []
    for g in groups + ('all',):
        for mode in MODES:
            m = valid & (data['mode'] == mode) & ((data['group'] == g) if g != 'all' else True)
            tf = data['tf'][m]
            entry = dict(group=g, mode=mode, solutions=int(m.sum()), phi=len(np.unique(data['phi_id'][m])),
                         tf_mean=float(tf.mean()) if len(tf) else None, tf_std=float(tf.std()) if len(tf) else None,
                         tf_min=float(tf.min()) if len(tf) else None, tf_median=float(np.median(tf)) if len(tf) else None,
                         tf_max=float(tf.max()) if len(tf) else None)
            table.append(entry)
            f = lambda x: '—' if x is None else f'{x:.4f}'
            L.append(f"|{g}|{mode}|{entry['solutions']}|{entry['phi']}|{f(entry['tf_mean'])}|{f(entry['tf_std'])}|"
                     f"{f(entry['tf_min'])}|{f(entry['tf_median'])}|{f(entry['tf_max'])}|")
    write_csv(OUT / 'mode_tf.csv', table)
    L += ['', '## 初猜与模态（有效解计数）', '', '|init_id|有效/尝试|' + '|'.join(MODES) + '|', '|---:|---:|' + '---:|' * len(MODES)]
    for i in INIT_IDS:
        m = data['init_id'] == i
        L.append(f'|{i}|{int((valid & m).sum())}/{int(m.sum())}|' + '|'.join(str(int((valid & m & (data["mode"] == k)).sum())) for k in MODES) + '|')
    verification = read_json(OUT / 'verification.json') if (OUT / 'verification.json').exists() else {}
    L += ['', f"核查：passed={verification.get('passed')}，问题 {len(verification.get('problems', []))} 条；"
          f"有效解用位置差分重建后约束检查不通过 {verification.get('valid_failing_position_reconstruction_check')} 条，"
          f"速度重建最大差 {verification.get('valid_velocity_reconstruction_max_error')}。", '',
          '明细：runs.csv、per_phi.csv、mode_tf.csv、summary.json、verification.json、dataset.npz。']
    (OUT / 'REPORT.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', choices=('check', 'smoke', 'run', 'collect', 'report', 'compare'))
    parser.add_argument('--n-phi', type=int, default=300)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--confirm', action='store_true', help='required for --phase smoke/run')
    parser.add_argument('--out', type=Path, default=None, help='output directory (default bimodal/, smoke bimodal_smoke/)')
    parser.add_argument('--worker', nargs=2, metavar=('PHI_ID', 'INIT_ID'))
    args = parser.parse_args()
    OUT = args.out or (HERE / 'bimodal_smoke' if args.phase == 'smoke' else HERE / 'bimodal')
    if args.worker:
        worker(args.worker[0], int(args.worker[1]))
    elif args.phase == 'check':
        result = check(args.n_phi)
        write_json(HERE / 'bimodal_check.json', result)
        print(read_json(HERE / 'bimodal_check.json'))
        assert result['passed'], 'check failed'
    elif args.phase in ('smoke', 'run'):
        assert args.confirm, 'Data generation not confirmed; pass --confirm only after user approval.'
        run(args.n_phi, args.workers, SMOKE_IDS if args.phase == 'smoke' else None)
        if args.phase == 'run' and (HERE / 'bimodal_smoke/COMPLETE.json').exists():
            compare_smoke()
    elif args.phase == 'collect':
        collect()
    elif args.phase == 'report':
        report()
    elif args.phase == 'compare':
        compare_smoke()
    else:
        parser.print_help()
