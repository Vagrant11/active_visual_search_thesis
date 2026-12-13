"""M16：data scaling 用的新增双峰 ETO 老师数据。

φ：接着 M14 一般 φ 的中心随机流（seed 2026102941，拒绝抽样；第 i 个 φ 只取决于 seed 和 i）取第 300–539 个，
即 G_300–G_539 共 240 个，全部作为 train。M14 的 train/val/test 与对称 φ 不变；不使用 design() 对 540 个 φ 的划分。
ETO 与 M14 相同：未修改的 milestone_3.planner.plan，4 个共享 Bezier 初猜 {0,1,4,5}，每次一个新进程、只解一次、不重试。

COPIED 中的函数与 COPIED_CONSTANTS 从 milestone_14_imitation/generate_bimodal.py 逐字复制（test_m16.py 检查）。
run_one、run、prepare、compare_smoke 为改写：只改脚本路径、输出目录与 φ 列表。

  --phase check      不求解：design(300) 复现 M14 manifest；前 300 个中心前缀一致；初猜与 M14 冻结一致；
                     G_000 的 φ_k 复现；新 φ 的范围/峰距/不重复；距离预检（val φ 到 240 / 480 个 train φ 的 z 距离）
  --phase reproduce  用本脚本重解 M14 的 G_000 init 0/1，与 M14 已存解比较（输出 reproduction/）
  --phase smoke      G_300、G_301 × 4（需 --confirm，且 check、reproduce 已通过），输出 smoke/
  --phase run        全部 240 × 4（需 --confirm，且 smoke 已通过），输出 data/；结束后与 smoke 逐位比较
  --phase collect / report / compare   只从已完成尝试重建汇总
"""
from runtime import HERE, ROOT
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib.util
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

M14 = ROOT / 'milestone_14_imitation'
M14_SOURCE = M14 / 'generate_bimodal.py'
M14_DATA = M14 / 'bimodal'
M15_RESULTS = ROOT / 'milestone_15_u_diffusion/results'


def _load_m13():
    # M14 的 m13_functions.py（M13 函数的逐字副本）按路径只读导入。
    spec = importlib.util.spec_from_file_location('m14_m13_functions', M14 / 'm13_functions.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m13 = _load_m13()
OUT = HERE / 'data'
FIRST_NEW = 300
N_NEW = 240
WORKERS = 7
SMOKE_IDS = ('G_300', 'G_301')
COPIED = ('design', 'bezier_guesses', 'check_m13_guesses', 'freeze', 'attempt_dir', 'empty_row', 'worker', 'collect',
          'verify', 'report')
COPIED_CONSTANTS = ('M13_GUESSES', 'SEEDS', 'CENTER_RANGE', 'MIN_DISTANCE', 'WEIGHTS', 'N_SYMMETRIC', 'INIT_IDS', 'TF_INIT',
                    'MAXITER', 'SPLIT_FRACTIONS', 'MODES')

# ---------------------------------------------------------------- copied constants (milestone_14_imitation/generate_bimodal.py)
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
MODES = ('1→2', '2→1', '只到 1', '只到 2', '都没到')


# ---------------------------------------------------------------- copied functions (do not edit)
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


# ---------------------------------------------------------------- M16 functions
def new_scenes():
    # 前缀稳定：design(540) 的前 300 个一般 φ 就是 M14 的 G_000–G_299；取其后 240 个，全部记为 train。
    general = [s for s in design(FIRST_NEW + N_NEW) if s['group'] == 'general']
    scenes = general[FIRST_NEW:]
    for scene in scenes:
        scene['split'] = 'train'
    return scenes


def configuration():
    return dict(source='continuation of the M14 general centre stream', phi_ids=f'G_{FIRST_NEW:03d}-G_{FIRST_NEW + N_NEW - 1:03d}',
                n_new=N_NEW, split='all train (M14 train/val/test and symmetric phi unchanged)', seeds=SEEDS,
                center_range=CENTER_RANGE, min_peak_distance=MIN_DISTANCE, weights=WEIGHTS, sigma=m13.SIGMA,
                background=m13.BACKGROUND, grid_size=m13.GRID_SIZE, planner='unchanged milestone_3.planner.plan', N=N, gamma=GAMMA,
                tf_init=TF_INIT, maxiter=MAXITER, ftol=1e-9, initialization=f'M13 cubic Bezier ids {list(INIT_IDS)}, shared; v/u init zero',
                modes='M13 classify (M14 copy), r = sigma = 0.13', threads='XLA/BLAS single thread per worker',
                attempts_per_pair=1, retries=0, copied_from=dict(path=str(M14_SOURCE.relative_to(ROOT)), sha256=sha256(M14_SOURCE),
                                                                 functions=list(COPIED), constants=list(COPIED_CONSTANTS)))


def scene_inputs(scene, planner, basis, points):
    phi = m13.density(scene)
    phik = np.asarray(planner.get_phik((planner.jnp.array(phi), planner.jnp.array(points)), basis))
    return dict(phi_grid=phi.reshape(m13.GRID_SIZE, m13.GRID_SIZE), phi_k=phik, centers=np.array(scene['centers']),
                weights=np.array(scene['weights']), grid_points=points, basis_k=np.asarray(basis.k_list),
                basis_hk=np.asarray(basis.hk_list))


def prepare(scenes, config):
    # M14 prepare 的改写：φ 列表和配置由调用者给出；冻结输入，已存在时逐项核对，不覆盖。
    from milestone_3 import planner
    (OUT / 'inputs').mkdir(parents=True, exist_ok=True)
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
        freeze(OUT / 'inputs' / f"{scene['phi_id']}.npz", scene_inputs(scene, planner, basis, points))
    return scenes


def run_one(scene, init_id):
    # M14 run_one 的改写：worker 子进程改为调用本脚本（generate.py）。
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
        result = subprocess.run([ERG, '-B', str(HERE / 'generate.py'), '--out', str(OUT), '--worker', scene['phi_id'], str(init_id)],
                                cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env)
    if (directory / 'row.json').exists():
        row = read_json(directory / 'row.json')
    else:
        row = empty_row(scene, init_id)
        row.update(status='process_failed', failure_reason=f'Worker exited {result.returncode}; see worker.log')
    row.update(attempt_wall_seconds=perf_counter() - started, process_returncode=result.returncode)
    write_json(directory / 'row.json', row)
    return row


def run(workers, phi_ids=None):
    # M14 run 的改写：φ 列表为 new_scenes()；phi_ids 仅用于冒烟（输入仍按全部 240 个冻结，只求解指定 φ）。
    started = perf_counter()
    OUT.mkdir(exist_ok=True)
    protected = inventory()
    if (OUT / 'protected_before.json').exists():
        assert read_json(OUT / 'protected_before.json') == protected, 'Protected files changed; stop'
    else:
        write_json(OUT / 'protected_before.json', protected)
    try:
        scenes = prepare(new_scenes(), configuration())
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


def compare_smoke():
    # M14 compare_smoke 的改写：smoke/ 与 data/ 中相同 (φ, init) 的输入、轨迹、tf、迭代数、状态逐元素比较。
    smoke, full = HERE / 'smoke', HERE / 'data'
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


def check():
    # 不求解的前置检查 + 距离预检；写 check.json 与 distance_precheck.json。
    from milestone_3 import planner
    m14_manifest = read_json(M14_DATA / 'manifest.json')
    same_design = json.loads(json.dumps(design(FIRST_NEW))) == m14_manifest
    general = [s for s in design(FIRST_NEW + N_NEW) if s['group'] == 'general']
    key = lambda s: (s['phi_id'], s['centers'], s['accepted_draw'], s['weights'])
    prefix = [key(s) for s in general[:FIRST_NEW]] == [key(s) for s in m14_manifest if s['group'] == 'general']
    guesses = check_m13_guesses()
    controls, curves = bezier_guesses()
    m14_guesses = load_npz(M14_DATA / 'inputs/initial_guesses.npz')
    guesses_equal = (np.array_equal(m14_guesses['control_points'], controls) and np.array_equal(m14_guesses['initial_positions'], curves)
                     and np.array_equal(m14_guesses['init_id'], np.array(INIT_IDS)) and float(m14_guesses['initial_tf']) == TF_INIT)
    scenes = new_scenes()
    centers = np.array([s['centers'] for s in scenes])
    existing = np.array([s['centers'] for s in m14_manifest])
    duplicates = sum(any(np.allclose(np.sort(c, axis=0), np.sort(e, axis=0)) for e in existing) for c in centers)
    basis = planner.BasisFunc([8, 8])
    points = m13.grid()
    g000 = next(s for s in m14_manifest if s['phi_id'] == 'G_000')
    m14_inputs = load_npz(M14_DATA / 'inputs/G_000.npz')
    mine = scene_inputs(g000, planner, basis, points)
    inputs_equal = set(mine) == set(m14_inputs) and all(np.array_equal(mine[k], m14_inputs[k]) for k in mine)
    result = dict(design_300_equals_m14_manifest=same_design, general_prefix_equals_m14=prefix, m13_guesses=guesses,
                  initial_guesses_equal_m14=bool(guesses_equal), g000_inputs_equal_m14=bool(inputs_equal),
                  new_phi=len(scenes), new_ids=[scenes[0]['phi_id'], scenes[-1]['phi_id']],
                  new_centers_in_range=bool(np.all((centers >= CENTER_RANGE[0]) & (centers <= CENTER_RANGE[1]))),
                  new_min_peak_distance=float(np.linalg.norm(centers[:, 0] - centers[:, 1], axis=1).min()),
                  new_duplicates_of_existing=int(duplicates), solver_called=False)
    result['passed'] = bool(same_design and prefix and guesses['control_points_equal'] and guesses['initial_positions_equal']
                            and guesses_equal and inputs_equal and len(scenes) == N_NEW and result['new_centers_in_range']
                            and result['new_min_peak_distance'] >= MIN_DISTANCE and duplicates == 0)
    write_json(HERE / 'check.json', result)
    precheck = distance_precheck([scene_inputs(s, planner, basis, points)['phi_k'] for s in scenes])
    print(f"check: passed={result['passed']}; distance precheck written.", flush=True)
    return result, precheck


def distance_precheck(new_phi_k):
    # 不求解：val φ 到最近 train φ 的 z 距离（M15 的 train z-score），240 个 train φ vs 加上 240 个新 φ。
    data = load_npz(M15_RESULTS / 'train_val_u.npz')
    scaling = load_npz(M15_RESULTS / 'scaling.npz')
    worst = [w['phi_id'] for w in read_json(ROOT / 'milestone_15_u_diffusion/distance_analysis/results.json')['worst']]
    z = lambda k: (np.asarray(k) - scaling['c_mean']) / scaling['c_std']
    table = {}
    for split in ('train', 'val'):
        ids = sorted(set(data['phi_id'][data['split'] == split]))
        rows = [int(np.flatnonzero((data['phi_id'] == p) & (data['split'] == split))[0]) for p in ids]
        table[split] = (ids, z(data['phi_k'][rows]), [str(data['eval_group'][r]) for r in rows])
    train_ids, zt, _ = table['train']
    val_ids, zv, groups = table['val']
    zn = z(new_phi_k)
    d240 = np.array([np.linalg.norm(zt - v, axis=1).min() for v in zv])
    d480 = np.array([min(np.linalg.norm(zt - v, axis=1).min(), np.linalg.norm(zn - v, axis=1).min()) for v in zv])
    per_phi = [dict(phi_id=p, group=g, d_240=float(a), d_480=float(b), nearest_is_new=bool(b < a)) for p, g, a, b in zip(val_ids, groups, d240, d480)]
    summary = {}
    for name, members in (('all', ('general_1', 'general_2', 'symmetric')), ('general', ('general_1', 'general_2')),
                          ('symmetric', ('symmetric',)), ('worst5', None)):
        sel = [r for r in per_phi if (r['phi_id'] in worst if members is None else r['group'] in members)]
        summary[name] = dict(phi=len(sel), median_240=float(np.median([r['d_240'] for r in sel])),
                             median_480=float(np.median([r['d_480'] for r in sel])),
                             mean_reduction=float(np.mean([1 - r['d_480'] / r['d_240'] for r in sel])),
                             nearest_is_new=sum(r['nearest_is_new'] for r in sel))
    result = dict(z_score='milestone_15_u_diffusion/results/scaling.npz (M15 train-only)', per_phi=per_phi, summary=summary, worst5=worst)
    write_json(HERE / 'distance_precheck.json', result)
    return result


def reproduce():
    # 用本脚本的 worker 重解 M14 的 G_000 init 0/1，与 M14 已存解比较（输入、状态、iterations、tf、E、模态）。
    OUT.mkdir(exist_ok=False)
    scene = next(s for s in read_json(M14_DATA / 'manifest.json') if s['phi_id'] == 'G_000')
    prepare([scene], configuration())
    m14_inputs = load_npz(M14_DATA / 'inputs/G_000.npz')
    mine = load_npz(OUT / 'inputs/G_000.npz')
    inputs_equal = set(mine) == set(m14_inputs) and all(np.array_equal(mine[k], m14_inputs[k]) for k in mine)
    rows = []
    for init_id in (0, 1):
        row = run_one(scene, init_id)
        old_row = read_json(M14_DATA / 'attempts/G_000' / f'init_{init_id}' / 'row.json')
        a = load_npz(attempt_dir('G_000', init_id) / 'trajectory.npz')
        b = load_npz(M14_DATA / 'attempts/G_000' / f'init_{init_id}' / 'trajectory.npz')
        bitwise = set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
        max_diff = max(float(np.abs(a[k] - b[k]).max()) for k in ('states', 'controls', 'tf')) if set(a) == set(b) else np.inf
        same = all(row[k] == old_row[k] for k in ('status', 'iterations', 'mode'))
        rows.append(dict(init_id=init_id, status=row['status'], same_status_iterations_mode=same, bitwise_identical=bitwise,
                         max_abs_difference=max_diff, tf=row['tf'], m14_tf=old_row['tf'], E=row['E'], m14_E=old_row['E'],
                         solve_seconds=row['solve_seconds']))
    passed = inputs_equal and all(r['same_status_iterations_mode'] and r['max_abs_difference'] <= 1e-12
                                  and abs(r['E'] - r['m14_E']) <= 1e-12 for r in rows)
    write_json(HERE / 'reproduction.json', dict(inputs_equal=inputs_equal, attempts=rows, passed=bool(passed),
                                                criterion='same status, iterations and mode; max |difference| <= 1e-12 in states, controls, tf and E'))
    print(f"reproduce: passed={passed}; bitwise={[r['bitwise_identical'] for r in rows]}", flush=True)
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', choices=('check', 'reproduce', 'smoke', 'run', 'collect', 'report', 'compare'))
    parser.add_argument('--workers', type=int, default=WORKERS)
    parser.add_argument('--confirm', action='store_true', help='required for --phase smoke/run')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--worker', nargs=2, metavar=('PHI_ID', 'INIT_ID'))
    args = parser.parse_args()
    OUT = args.out or dict(smoke=HERE / 'smoke', reproduce=HERE / 'reproduction').get(args.phase, HERE / 'data')
    if args.worker:
        worker(args.worker[0], int(args.worker[1]))
    elif args.phase == 'check':
        result, _ = check()
        assert result['passed'], 'check failed'
    elif args.phase == 'reproduce':
        assert reproduce(), 'reproduction failed'
    elif args.phase in ('smoke', 'run'):
        assert args.confirm, 'Data generation not confirmed; pass --confirm only after user approval.'
        assert read_json(HERE / 'check.json')['passed'] and read_json(HERE / 'reproduction.json')['passed'], 'gates not passed'
        if args.phase == 'run':
            assert read_json(HERE / 'smoke/COMPLETE.json')['verification_passed'], 'smoke not passed'
        run(args.workers, SMOKE_IDS if args.phase == 'smoke' else None)
        if args.phase == 'run':
            compare_smoke()
    elif args.phase == 'collect':
        collect()
    elif args.phase == 'report':
        report()
    elif args.phase == 'compare':
        compare_smoke()
    else:
        parser.print_help()
