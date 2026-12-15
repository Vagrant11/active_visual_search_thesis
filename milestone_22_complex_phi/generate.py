"""M22：复杂度可调的 φ 族（峰数 K ∈ {1,2,3,4}）与 ETO 老师数据——阶段 0（零计算预检）与阶段 1（试点）。

φ 族与访问顺序分类见 family.py。新数据集自带 train/val/test；M14 的 test 不读取，本数据集的 test 留到最终方法确定后才用。
ETO 与 M14 完全相同：未修改的 milestone_3.planner.plan，N = 50、γ = 0.05、tf_init = 10、4 个共享 Bezier 初猜 {0,1,4,5}，
每次求解是一个独立进程、只解一次、不重试，失败照实保留。

worker / run_one / run / collect / verify / report 改写自 milestone_14_imitation/generate_bimodal.py（经 M16 的逐字副本）：
  求解路径（初猜注入、phi_k 核对、planner 调用、诊断）不变；分析段换成推广的访问顺序（family.visit_order，三个半径）；
  输入多存 sigmas；汇总时中心/σ/权重按 K ≤ 4 用 NaN 补齐。求解路径与 M14 一致由复现门槛保证。

  --phase precheck   阶段 0：生成 4 × 560 个 φ 的 φ_k；稀疏度（val → 最近 train 的距离）与 PCA 有效维度；不跑 ETO
  --phase reproduce  复现门槛：用本脚本的 worker 重解 M14 的 G_000 init 0/1（用 M14 冻结的输入），须逐位相同
  --phase smoke      K4_000 × 4 次（需 --confirm），输出 smoke/
  --phase pilot      阶段 1：每个 K 前 20 个 train φ × 4 = 320 次（需 --confirm），输出 data/（输入按全部 2240 个 φ 冻结）
  --phase report     从已完成的尝试重建试点汇总与正式运行耗时估计
"""
from runtime import HERE, ROOT
import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import os
from pathlib import Path
import subprocess
import threading
from time import perf_counter, time
import traceback
from unittest.mock import patch
import numpy as np
from common import ERG, N, GAMMA, write_json, read_json, write_csv, load_npz, sha256, inventory
import family as fam
from family import m13

M14_DATA = ROOT / 'milestone_14_imitation/bimodal'
M17_DATA = ROOT / 'milestone_17_data_scaling/results/data.npz'
M13_GUESSES = ROOT / 'milestone_13_teacher_modes/inputs/initial_guesses.npz'
OUT = HERE / 'data'
INIT_IDS = (0, 1, 4, 5)
TF_INIT = 10.0
MAXITER = 600
WORKERS = 7
PILOT_PER_K = 20
INPUTS = dict(m14_manifest=M14_DATA / 'manifest.json', m14_g000=M14_DATA / 'inputs/G_000.npz',
              m14_guesses=M14_DATA / 'inputs/initial_guesses.npz', m13_guesses=M13_GUESSES, m17_data=M17_DATA,
              m14_m13_functions=ROOT / 'milestone_14_imitation/m13_functions.py')


def all_scenes():
    return [s for K in fam.KS for s in fam.design(K)]


def bezier_guesses():
    controls, curves = m13.initial_guesses()
    return controls[list(INIT_IDS)], curves[list(INIT_IDS)]


def freeze(path, arrays):
    if path.exists():
        previous = load_npz(path)
        assert set(previous) == set(arrays) and all(np.array_equal(previous[k], v) for k, v in arrays.items()), f'Frozen {path} differs'
    else:
        np.savez_compressed(path, **arrays)


def attempt_dir(phi_id, init_id):
    return OUT / 'attempts' / phi_id / f'init_{init_id}'


def empty_row(scene, init_id):
    return dict(phi_id=scene['phi_id'], K=scene.get('K', len(scene['centers'])), group=scene['group'], split=scene['split'],
                init_id=init_id, status='not_run', success=False, solver_success=False, feasible=False, solver_message='',
                iterations=None, tf=None, E=None, mode='', mode_r0_5='', mode_r1='', mode_r1_5='', unvisited=None, ties=None,
                max_equality_residual=None, max_inequality_violation=None, solve_seconds=None, optimization_seconds=None,
                worker_seconds=None, failure_reason='')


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
            # M22 改写：推广的访问顺序，三个半径（主结果 r = σ_j）。
            stage = 'analysis'
            for multiplier, key in zip(fam.RADII, ('mode_r0_5', 'mode_r1', 'mode_r1_5')):
                order = fam.visit_order(policy['states'][:, :2], policy['tf'], scene['centers'], scene['sigmas'], multiplier)
                row[key] = order['label']
                if multiplier == 1.0:
                    row.update(mode=order['label'], unvisited=order['unvisited'], ties=order['ties'],
                               taus=[None if t is None else float(t) for t in order['taus']])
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


def configuration():
    return dict(family='see family.py', ks=list(fam.KS), seeds=fam.SEEDS, center_range=fam.CENTER_RANGE, sigma_range=fam.SIGMA_RANGE,
                weights='w = 0.1 + (1 - 0.1K) d, d ~ Dirichlet(1_K)', density='sum_j w_j exp(-d^2 / (2 sigma_j^2)) + 0.03, normalised (M14/M10 peak-height weights)',
                split=dict(train='index 0-479 (and >= 560 later)', val='480-519', test='520-559'), planner='unchanged milestone_3.planner.plan',
                N=N, gamma=GAMMA, tf_init=TF_INIT, maxiter=MAXITER, ftol=1e-9, basis=[8, 8], initialization=f'M13 cubic Bezier ids {list(INIT_IDS)}, shared',
                modes='generalised visit order, radius r = sigma_j (main), 0.5 and 1.5 sigma_j; ties and unvisited peaks recorded',
                threads='XLA/BLAS single thread per worker', attempts_per_pair=1, retries=0)


def prepare(scenes, config):
    from milestone_3 import planner
    (OUT / 'inputs').mkdir(parents=True, exist_ok=True)
    for name, value in (('config.json', config), ('manifest.json', scenes)):
        path = OUT / name
        if path.exists():
            assert read_json(path) == json.loads(json.dumps(value)), f'Frozen {name} differs'
        else:
            write_json(path, value)
    controls, curves = bezier_guesses()
    m14 = load_npz(INPUTS['m14_guesses'])
    assert np.array_equal(m14['initial_positions'], curves) and np.array_equal(m14['control_points'], controls)
    freeze(OUT / 'inputs/initial_guesses.npz', dict(init_id=np.array(INIT_IDS), control_points=controls, initial_positions=curves,
                                                   initial_tf=np.array(TF_INIT)))
    basis = planner.BasisFunc([8, 8])
    points = m13.grid()
    for scene in scenes:
        freeze(OUT / 'inputs' / f"{scene['phi_id']}.npz", fam.scene_inputs(scene, planner, basis, points))
    return scenes


def run(workers, phi_ids):
    started = perf_counter()
    OUT.mkdir(exist_ok=True)
    protected = inventory()
    if (OUT / 'protected_before.json').exists():
        assert read_json(OUT / 'protected_before.json') == protected, 'Protected files changed; stop'
    else:
        write_json(OUT / 'protected_before.json', protected)
    try:
        scenes = prepare(all_scenes(), configuration())
        tasks = [(s, i) for s in scenes if s['phi_id'] in phi_ids for i in INIT_IDS]
        lock = threading.Lock()
        done = [0]

        def task(item):
            row = run_one(*item)
            with lock:
                done[0] += 1
                write_json(OUT / 'progress.json', dict(completed=done[0], total=len(tasks), workers=workers, elapsed_seconds=perf_counter() - started))
                print(f"{done[0]:04d}/{len(tasks)} {row['phi_id']} init={row['init_id']} {row['status']} tf={row['tf']} E={row['E']} mode={row['mode']}", flush=True)
            return row

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(task, tasks))
        collect(phi_ids)
        verification = verify()
        write_json(OUT / f'COMPLETE_{len(tasks)}.json', dict(attempts=len(tasks), workers=workers, elapsed_seconds=perf_counter() - started,
                                                            verification_passed=verification['passed']))
    finally:
        after = inventory()
        changed = sorted(k for k in set(protected) | set(after) if protected.get(k) != after.get(k))
        write_json(OUT / 'integrity.json', dict(unchanged=not changed, changed_paths=changed, files=len(protected)))
        assert not changed, changed


def collect(phi_ids):
    # 固定顺序（manifest × INIT_IDS）汇总已求解的 φ；中心/σ/权重按 K ≤ 4 用 NaN 补齐。
    scenes = [s for s in read_json(OUT / 'manifest.json') if s['phi_id'] in phi_ids]
    rows, arrays = [], {k: [] for k in ('positions', 'velocities', 'controls', 'initial_positions', 'phi_k', 'centers', 'sigmas', 'weights')}
    pad = lambda values, shape: np.pad(np.asarray(values, dtype=float), [(0, s - n) for s, n in zip(shape, np.shape(values))], constant_values=np.nan)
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
            arrays['phi_k'].append(frozen['phi_k'])
            arrays['centers'].append(pad(frozen['centers'], (4, 2)))
            arrays['sigmas'].append(pad(frozen['sigmas'], (4,)))
            arrays['weights'].append(pad(frozen['weights'], (4,)))
            rows.append(row)
    num = lambda k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows])
    text = lambda k: np.array([str(r.get(k, '')) for r in rows])
    np.savez_compressed(OUT / 'dataset.npz', **{k: np.asarray(v) for k, v in arrays.items()},
                        phi_id=text('phi_id'), group=text('group'), split=text('split'), status=text('status'), mode=text('mode'),
                        mode_r0_5=text('mode_r0_5'), mode_r1_5=text('mode_r1_5'), solver_message=text('solver_message'),
                        K=np.array([r['K'] for r in rows]), init_id=np.array([r['init_id'] for r in rows]),
                        valid=np.array([bool(r['success']) for r in rows]), tf=num('tf'), E=num('E'), iterations=num('iterations'),
                        unvisited=num('unvisited'), ties=num('ties'), max_equality_residual=num('max_equality_residual'),
                        max_inequality_violation=num('max_inequality_violation'), solve_seconds=num('solve_seconds'),
                        attempt_wall_seconds=num('attempt_wall_seconds'))
    write_csv(OUT / 'runs.csv', rows)
    print(f"collect: {len(rows)} attempts, {sum(r['success'] for r in rows)} valid.", flush=True)


def verify():
    # 不求解：状态、初猜注入、E 复算、三个半径的访问顺序复算；有效解再用位置差分做约束检查（仅记录）。
    from milestone_3 import planner
    from common import constraint_metrics, reconstruct, INEQ_TOL
    data = load_npz(OUT / 'dataset.npz')
    scenes = {s['phi_id']: s for s in read_json(OUT / 'manifest.json')}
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
        scene = scenes[str(phi_id)]
        for multiplier, key in zip(fam.RADII, ('mode_r0_5', 'mode', 'mode_r1_5')):
            if fam.visit_order(xy, tf, scene['centers'], scene['sigmas'], multiplier)['label'] != data[key][i]:
                problems.append(f'{phi_id} init {data["init_id"][i]}: {key} mismatch')
        reconstruction_fail += constraint_metrics(xy, tf)['any_fail']
        v_error = max(v_error, float(np.abs(reconstruct(xy, tf)[0] - data['velocities'][i]).max()))
    result = dict(rows=len(data['phi_id']), valid=int(data['valid'].sum()), problems=problems, passed=not problems,
                  valid_failing_position_reconstruction_check=int(reconstruction_fail), valid_velocity_reconstruction_max_error=v_error)
    write_json(OUT / 'verification.json', result)
    print(f"verify: passed={result['passed']} problems={len(problems)}", flush=True)
    return result


# ---------------------------------------------------------------- phase 0: zero-compute precheck
def precheck():
    from milestone_3 import planner
    out = HERE / 'precheck'
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    basis = planner.BasisFunc([8, 8])
    lamk = np.asarray(planner.ErgodicMetric(basis).lamk)
    points = m13.grid()
    scenes = all_scenes()
    phik = {s['phi_id']: fam.scene_inputs(s, planner, basis, points)['phi_k'] for s in scenes}
    weights_min = min(min(s['weights']) for s in scenes)
    weights_sum = max(abs(sum(s['weights']) - 1) for s in scenes)
    by_k = {K: dict(train=np.array([phik[s['phi_id']] for s in scenes if s['K'] == K and s['split'] == 'train']),
                    val=np.array([phik[s['phi_id']] for s in scenes if s['K'] == K and s['split'] == 'val'])) for K in fam.KS}
    pooled = np.vstack([by_k[K]['train'] for K in fam.KS])
    pooled_mean, pooled_std = pooled.mean(axis=0), np.maximum(pooled.std(axis=0), 1e-3)
    m17 = load_npz(M17_DATA)
    first = lambda split: np.array([m17['phi_k'][int(np.flatnonzero((m17['phi_id'] == p) & (m17['split'] == split))[0])]
                                    for p in sorted(set(m17['phi_id'][m17['split'] == split]))])
    sets = dict(**{f'K{K}': by_k[K] for K in fam.KS}, M17_bimodal=dict(train=first('train'), val=first('val')))

    def nearest(train, val, metric):
        if metric == 'lambda':
            d = np.sqrt(np.sum(lamk * (val[:, None] - train[None])**2, axis=2))
            pair = np.sqrt(np.sum(lamk * (train[:, None] - train[None])**2, axis=2))
        else:
            if metric == 'z_pooled':
                zt, zv = (train - pooled_mean) / pooled_std, (val - pooled_mean) / pooled_std
            else:   # z_own：该集合自己的 train z-score
                mean, std = train.mean(axis=0), np.maximum(train.std(axis=0), 1e-3)
                zt, zv = (train - mean) / std, (val - mean) / std
            d = np.linalg.norm(zv[:, None] - zt[None], axis=2)
            pair = np.linalg.norm(zt[:, None] - zt[None], axis=2)
        nn = d.min(axis=1)
        median_pair = float(np.median(pair[np.triu_indices(len(train), 1)]))
        return dict(median=float(np.median(nn)), p10=float(np.percentile(nn, 10)), p90=float(np.percentile(nn, 90)),
                    max=float(nn.max()), median_over_pairwise=float(np.median(nn) / median_pair), median_pairwise=median_pair)

    distances = {name: {m: nearest(v['train'], v['val'], m) for m in ('z_pooled', 'z_own', 'lambda')} for name, v in sets.items()}
    pca = {}
    for name, v in sets.items():
        x = v['train'][:, 1:]                                # φ_k[0] 恒为常数
        out_k = {}
        for label, coords in (('sqrt_lambda', x * np.sqrt(lamk[1:])), ('z_own', (x - x.mean(0)) / np.maximum(x.std(0), 1e-3))):
            centred = coords - coords.mean(axis=0)
            s = np.linalg.svd(centred, compute_uv=False)
            explained = np.cumsum(s**2) / np.sum(s**2)
            out_k[label] = dict(components_95=int(np.searchsorted(explained, 0.95) + 1), components_99=int(np.searchsorted(explained, 0.99) + 1),
                                explained=explained[:20].tolist())
        pca[name] = out_k
    overlap = {}
    for K in fam.KS[1:]:
        sel = [s for s in scenes if s['K'] == K]
        count = 0
        for s in sel:
            c, sg = np.array(s['centers']), np.array(s['sigmas'])
            count += any(np.linalg.norm(c[a] - c[b]) < sg[a] + sg[b] for a in range(K) for b in range(a + 1, K))
        overlap[f'K{K}'] = dict(phi=len(sel), with_overlapping_pair=count)
    result = dict(scenes=len(scenes), weights_min=weights_min, weights_sum_max_error=weights_sum, distances=distances, pca=pca, overlap=overlap,
                  note='val -> nearest train within each K; z_pooled uses one z-score fitted on the pooled train of all K (comparable across K); '
                       'z_own is each set\'s own train z-score; lambda is the Lambda-weighted phi_k distance. M17_bimodal is the 480-prior M14+M16 set (read-only).')
    write_json(out / 'precheck.json', result)
    after = inventory()
    before = read_json(out / 'protected_before.json')
    write_json(out / 'integrity.json', dict(unchanged=before == after, files=len(before)))
    lines = ['# M22 阶段 0：零计算预检（自动生成）', '', f"φ 共 {len(scenes)} 个；最小权重 {weights_min:.4f}；权重和的最大误差 {weights_sum:.1e}。", '',
             '## val φ 到最近 train φ 的距离（中位数 [p10, p90]；最后一列为 中位数 ÷ train 两两距离中位数）', '',
             '|集合|z（合并 z-score）|z（各自 z-score）|Λ 加权|z 合并 比值|Λ 比值|', '|---|---|---|---|---:|---:|']
    for name, d in distances.items():
        cell = lambda m: f"{d[m]['median']:.3f} [{d[m]['p10']:.3f}, {d[m]['p90']:.3f}]"
        lines.append(f"|{name}|{cell('z_pooled')}|{cell('z_own')}|{cell('lambda')}|{d['z_pooled']['median_over_pairwise']:.3f}|{d['lambda']['median_over_pairwise']:.3f}|")
    lines += ['', '## PCA 有效维度（train φ_k，去掉常数项）', '', '|集合|95%（√Λ 加权）|99%（√Λ 加权）|95%（z-score）|99%（z-score）|', '|---|---:|---:|---:|---:|']
    for name, p in pca.items():
        lines.append(f"|{name}|{p['sqrt_lambda']['components_95']}|{p['sqrt_lambda']['components_99']}|{p['z_own']['components_95']}|{p['z_own']['components_99']}|")
    lines += ['', '有重叠峰对（中心距 < σ_a + σ_b）的 φ：' + '，'.join(f"{k} {v['with_overlapping_pair']}/{v['phi']}" for k, v in overlap.items()) + '。', '']
    (out / 'tables.md').write_text('\n'.join(lines))
    print(f'precheck: {len(scenes)} phi; integrity unchanged={before == after}', flush=True)


# ---------------------------------------------------------------- gate
def reproduce():
    OUT.mkdir(exist_ok=False)
    scene = dict(next(s for s in read_json(INPUTS['m14_manifest']) if s['phi_id'] == 'G_000'), sigmas=[m13.SIGMA, m13.SIGMA], K=2)
    write_json(OUT / 'manifest.json', [scene])
    (OUT / 'inputs').mkdir()
    np.savez_compressed(OUT / 'inputs/G_000.npz', **load_npz(INPUTS['m14_g000']))
    controls, curves = bezier_guesses()
    np.savez_compressed(OUT / 'inputs/initial_guesses.npz', init_id=np.array(INIT_IDS), control_points=controls, initial_positions=curves,
                        initial_tf=np.array(TF_INIT))
    density_equal = bool(np.array_equal(fam.density(scene), m13.density(scene)))
    rows = []
    for init_id in (0, 1):
        row = run_one(scene, init_id)
        old = read_json(M14_DATA / 'attempts/G_000' / f'init_{init_id}' / 'row.json')
        a = load_npz(attempt_dir('G_000', init_id) / 'trajectory.npz')
        b = load_npz(M14_DATA / 'attempts/G_000' / f'init_{init_id}' / 'trajectory.npz')
        bitwise = set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
        rows.append(dict(init_id=init_id, bitwise_identical=bitwise, same=all(row[k] == old[k] for k in ('status', 'iterations', 'tf', 'E')),
                         mode=row['mode'], m14_mode=old['mode'], solve_seconds=row['solve_seconds']))
    passed = density_equal and all(r['bitwise_identical'] and r['same'] and r['mode'] == r['m14_mode'] for r in rows)
    write_json(HERE / 'reproduction.json', dict(density_equals_m13_for_m14_scene=density_equal, attempts=rows, passed=bool(passed)))
    print(f'reproduce: passed={passed}; {rows}', flush=True)
    return passed


# ---------------------------------------------------------------- pilot report
def report():
    data = load_npz(OUT / 'dataset.npz')
    scenes = {s['phi_id']: s for s in read_json(OUT / 'manifest.json')}
    complete = sorted(OUT.glob('COMPLETE_*.json'))
    elapsed = read_json(complete[-1])['elapsed_seconds'] if complete else np.nan
    per_k, mode_rows = [], []
    for K in fam.KS:
        m = data['K'] == K
        valid = m & data['valid']
        phis = sorted(set(data['phi_id'][m]))
        counts = {key: [] for key in ('mode_r0_5', 'mode', 'mode_r1_5')}
        distances = []
        for p in phis:
            rows = np.flatnonzero((data['phi_id'] == p) & data['valid'])
            for key in counts:
                counts[key].append(len({str(data[key][i]) for i in rows}))
            for a in range(len(rows)):
                for b in range(a + 1, len(rows)):
                    i, j = rows[a], rows[b]
                    distances.append(fam.trajectory_l2(data['positions'][i], data['tf'][i], data['positions'][j], data['tf'][j]))
            mode_rows.append(dict(K=K, phi_id=p, valid=len(rows), **{f'distinct_{k}': counts[k][-1] for k in counts},
                                  modes_r1='; '.join(sorted({str(data['mode'][i]) for i in rows}))))
        tf, sec, it = data['tf'][valid], data['solve_seconds'][m], data['iterations'][valid]
        e_gap = np.abs(data['E'][valid] - GAMMA)
        per_k.append(dict(K=K, phi=len(phis), attempts=int(m.sum()), valid=int(valid.sum()), success_rate=float(valid.sum() / m.sum()),
                          solve_mean=float(np.nanmean(sec)), solve_median=float(np.nanmedian(sec)), solve_p90=float(np.nanpercentile(sec, 90)),
                          solve_max=float(np.nanmax(sec)), iterations_mean=float(it.mean()) if len(it) else np.nan,
                          tf_mean=float(tf.mean()), tf_min=float(tf.min()), tf_max=float(tf.max()), E_max_abs_gap=float(e_gap.max()),
                          E_below=int(np.sum(data['E'][valid] < GAMMA - 1e-6)),
                          distinct_r1=np.bincount(counts['mode'], minlength=5)[1:].tolist(),
                          distinct_r0_5=np.bincount(counts['mode_r0_5'], minlength=5)[1:].tolist(),
                          distinct_r1_5=np.bincount(counts['mode_r1_5'], minlength=5)[1:].tolist(),
                          solutions_with_unvisited=int(np.sum(data['unvisited'][valid] > 0)), solutions_with_ties=int(np.sum(data['ties'][valid] > 0)),
                          l2_median=float(np.median(distances)) if distances else np.nan, l2_p90=float(np.percentile(distances, 90)) if distances else np.nan))
    write_csv(OUT / 'pilot_per_phi.csv', mode_rows)
    attempt_total = float(np.nansum(data['attempt_wall_seconds']))
    efficiency = attempt_total / (WORKERS * elapsed) if np.isfinite(elapsed) else np.nan
    remaining = {K: fam.N_TOTAL * len(INIT_IDS) - int((data['K'] == K).sum()) for K in fam.KS}
    estimate = sum(remaining[K] * next(r['solve_mean'] for r in per_k if r['K'] == K) for K in fam.KS)
    attempt_overhead = float(np.nanmean(data['attempt_wall_seconds'] - data['solve_seconds']))
    estimate_wall = (estimate + attempt_overhead * sum(remaining.values())) / (WORKERS * efficiency)
    summary = dict(per_k=per_k, elapsed_seconds=elapsed, attempt_seconds_total=attempt_total, parallel_efficiency=efficiency,
                   remaining_attempts=remaining, estimate_solve_seconds=estimate, estimate_wall_hours=estimate_wall / 3600, workers=WORKERS)
    write_json(OUT / 'pilot_summary.json', summary)
    lines = ['# M22 阶段 1：试点汇总（自动生成）', '',
             f"试点 {int(len(data['K']))} 次求解，用时 {elapsed / 60:.1f} 分钟（{WORKERS} 个 worker，并行效率 {efficiency:.2f}）。", '',
             '|K|φ|尝试|有效|成功率|单次求解 s 均值 / 中位数 / p90 / 最大|迭代均值|tf 均值 [最小, 最大]|max\\|E−0.05\\||E<0.05−1e-6|', '|---:|---:|---:|---:|---:|---|---:|---|---:|---:|']
    for r in per_k:
        lines.append(f"|{r['K']}|{r['phi']}|{r['attempts']}|{r['valid']}|{100 * r['success_rate']:.1f}%|{r['solve_mean']:.1f} / {r['solve_median']:.1f} / {r['solve_p90']:.1f} / {r['solve_max']:.1f}|"
                     f"{r['iterations_mean']:.0f}|{r['tf_mean']:.2f} [{r['tf_min']:.2f}, {r['tf_max']:.2f}]|{r['E_max_abs_gap']:.1e}|{r['E_below']}|")
    lines += ['', '每个 φ 的不同访问顺序数（有效解；列为 1/2/3/4 种的 φ 数）：', '', '|K|r = 0.5σ|r = σ（主）|r = 1.5σ|有未访问峰的解|有并列的解|同 φ 轨迹 L2 中位数 / p90|', '|---:|---|---|---|---:|---:|---|']
    for r in per_k:
        lines.append(f"|{r['K']}|{'/'.join(map(str, r['distinct_r0_5']))}|{'/'.join(map(str, r['distinct_r1']))}|{'/'.join(map(str, r['distinct_r1_5']))}|"
                     f"{r['solutions_with_unvisited']}|{r['solutions_with_ties']}|{r['l2_median']:.3f} / {r['l2_p90']:.3f}|")
    lines += ['', f"正式运行剩余 {sum(remaining.values())} 次求解，按各 K 的平均求解时间与本次并行效率估计约 {estimate_wall / 3600:.1f} 小时（{WORKERS} 个 worker）。", '']
    (OUT / 'pilot_tables.md').write_text('\n'.join(lines))
    print(f"report: estimate {estimate_wall / 3600:.2f} h for {sum(remaining.values())} remaining attempts", flush=True)


def full_report():
    # 全量汇总：只用 train 与 val（test 留到最终方法确定后才用，这里只报有效数）。
    data = load_npz(OUT / 'dataset.npz')
    complete = read_json(OUT / f'COMPLETE_{fam.N_TOTAL * len(fam.KS) * len(INIT_IDS)}.json')
    per_k = []
    for K in fam.KS:
        test = (data['K'] == K) & (data['split'] == 'test')
        m = (data['K'] == K) & (data['split'] != 'test')
        valid = m & data['valid']
        counts = {key: [] for key in ('mode_r0_5', 'mode', 'mode_r1_5')}
        distances = []
        for p in sorted(set(data['phi_id'][m])):
            rows = np.flatnonzero((data['phi_id'] == p) & data['valid'])
            for key in counts:
                counts[key].append(len({str(data[key][i]) for i in rows}))
            for a in range(len(rows)):
                for b in range(a + 1, len(rows)):
                    i, j = rows[a], rows[b]
                    distances.append(fam.trajectory_l2(data['positions'][i], data['tf'][i], data['positions'][j], data['tf'][j]))
        sec, tf = data['solve_seconds'][m], data['tf'][valid]
        per_k.append(dict(K=K, phi=len(counts['mode']), attempts=int(m.sum()), valid=int(valid.sum()),
                          test_attempts=int(test.sum()), test_valid=int((test & data['valid']).sum()),
                          solve_mean=float(np.nanmean(sec)), solve_p90=float(np.nanpercentile(sec, 90)), solve_max=float(np.nanmax(sec)),
                          iterations_mean=float(np.mean(data['iterations'][valid])), tf_mean=float(tf.mean()), tf_min=float(tf.min()), tf_max=float(tf.max()),
                          E_max_abs_gap=float(np.max(np.abs(data['E'][valid] - GAMMA))), E_below=int(np.sum(data['E'][valid] < GAMMA - 1e-6)),
                          **{f'distinct_{k}': np.bincount(v, minlength=5)[1:].tolist() for k, v in counts.items()},
                          multimodal_share_r1=float(np.mean(np.array(counts['mode']) >= 2)),
                          solutions_with_unvisited=int(np.sum(data['unvisited'][valid] > 0)), solutions_with_ties=int(np.sum(data['ties'][valid] > 0)),
                          l2_median=float(np.median(distances)), l2_p90=float(np.percentile(distances, 90))))
    # 可分辨峰数（family.resolvable_peaks，事先固定的规则）：每个 φ 一行，供以后分组；分布只统计 train 与 val。
    scenes = read_json(OUT / 'manifest.json')
    resolvable = [dict(phi_id=s['phi_id'], K=s['K'], split=s['split'], resolvable_peaks=fam.resolvable_peaks(s)) for s in scenes]
    write_csv(OUT / 'resolvable_peaks.csv', resolvable)
    for r in per_k:
        r['resolvable_distribution'] = [sum(1 for x in resolvable if x['K'] == r['K'] and x['split'] != 'test' and x['resolvable_peaks'] == n)
                                        for n in range(1, 5)]
    summary = dict(per_k=per_k, elapsed_seconds=complete['elapsed_seconds'], workers=complete['workers'], note='train + val only; test rows: validity count only',
                   resolvable_rule='peaks a, b overlap if centre distance < sigma_a + sigma_b; resolvable peaks = connected components of the overlap graph')
    write_json(OUT / 'full_summary.json', summary)
    lines = ['# M22 正式运行汇总（自动生成；只用 train 与 val，test 只报有效数）', '',
             f"共 {int(len(data['K']))} 次求解（含复用的 320 次试点），正式运行用时 {complete['elapsed_seconds'] / 3600:.2f} 小时（{complete['workers']} 个 worker）。", '',
             '|K|φ（train+val）|尝试|有效|test 有效/尝试|单次求解 s 均值 / p90 / 最大|迭代均值|tf 均值 [范围]|max\\|E−0.05\\||E<0.05−1e-6|',
             '|---:|---:|---:|---:|---:|---|---:|---|---:|---:|']
    for r in per_k:
        lines.append(f"|{r['K']}|{r['phi']}|{r['attempts']}|{r['valid']}|{r['test_valid']}/{r['test_attempts']}|{r['solve_mean']:.1f} / {r['solve_p90']:.1f} / {r['solve_max']:.1f}|"
                     f"{r['iterations_mean']:.0f}|{r['tf_mean']:.2f} [{r['tf_min']:.2f}, {r['tf_max']:.2f}]|{r['E_max_abs_gap']:.1e}|{r['E_below']}|")
    lines += ['', '每个 φ 的不同访问顺序数（4 个初猜；1/2/3/4 种的 φ 数）：', '',
              '|K|r = 0.5σ|r = σ（主）|r = 1.5σ|≥ 2 种（r = σ）|有未访问峰的解|有并列的解|同 φ 轨迹 L2 中位数 / p90|', '|---:|---|---|---|---:|---:|---:|---|']
    for r in per_k:
        lines.append(f"|{r['K']}|{'/'.join(map(str, r['distinct_mode_r0_5']))}|{'/'.join(map(str, r['distinct_mode']))}|{'/'.join(map(str, r['distinct_mode_r1_5']))}|"
                     f"{100 * r['multimodal_share_r1']:.0f}%|{r['solutions_with_unvisited']}|{r['solutions_with_ties']}|{r['l2_median']:.3f} / {r['l2_p90']:.3f}|")
    lines += ['', '可分辨峰数（中心距 < σ_a + σ_b 视为重叠，取重叠图的连通分量数；train + val；列为 1/2/3/4 个可分辨峰的 φ 数）：', '',
              '|K|1|2|3|4|', '|---:|---:|---:|---:|---:|']
    for r in per_k:
        lines.append(f"|{r['K']}|" + '|'.join(map(str, r['resolvable_distribution'])) + '|')
    (OUT / 'full_tables.md').write_text('\n'.join(lines) + '\n')
    print('full report written', flush=True)


def pilot_ids():
    return [s['phi_id'] for K in fam.KS for s in fam.design(K, PILOT_PER_K)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', choices=('precheck', 'reproduce', 'smoke', 'pilot', 'full', 'report', 'full_report'))
    parser.add_argument('--workers', type=int, default=WORKERS)
    parser.add_argument('--confirm', action='store_true', help='required for --phase smoke/pilot')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--worker', nargs=2, metavar=('PHI_ID', 'INIT_ID'))
    args = parser.parse_args()
    OUT = args.out or dict(smoke=HERE / 'smoke', reproduce=HERE / 'reproduction').get(args.phase, HERE / 'data')
    if args.worker:
        worker(args.worker[0], int(args.worker[1]))
    elif args.phase == 'precheck':
        precheck()
    elif args.phase == 'reproduce':
        assert reproduce(), 'reproduction failed'
    elif args.phase in ('smoke', 'pilot', 'full'):
        assert args.confirm, 'Data generation not confirmed; pass --confirm only after user approval.'
        assert read_json(HERE / 'reproduction.json')['passed'], 'reproduction gate not passed'
        if args.phase == 'smoke':
            run(args.workers, ['K4_000'])
        elif args.phase == 'pilot':
            assert read_json(HERE / 'smoke/verification.json')['passed'], 'smoke not passed'
            run(args.workers, pilot_ids())
            report()
        else:
            # 正式运行：全部 4 × 560 个 φ × 4 个初猜，续用 data/；已完成的试点尝试直接复用，中断的记为失败、不重试。
            assert read_json(OUT / f'COMPLETE_{len(pilot_ids()) * len(INIT_IDS)}.json')['verification_passed'], 'pilot not passed'
            run(args.workers, [s['phi_id'] for s in all_scenes()])
    elif args.phase == 'report':
        report()
    elif args.phase == 'full_report':
        full_report()
    else:
        parser.print_help()
