"""M23：学习 vs 检索 vs 纯优化，随 φ 复杂度（M22 的 K ∈ {1,2,3,4}）的变化。不读 test、不跑 ETO。

数据：M22 的 dataset.npz 只抽取 train 与 val 行（test 行在 prep 中丢弃，之后各阶段断言不存在）。
每个 K 分开训练、分开评测；每个 val φ 统一时长 T = 该 φ 最短老师 tf。方法（每个 val φ 的候选）：
  teacher   最短 tf 的老师解（参照，E = 0.05）
  default   ETO 的 4 条 Bezier 初猜 {0,1,4,5} + 12 条新 Bezier（M13 生成规则、seed 2026121701、6 条在对角线上方 6 条在下方），
            tf 取 T，用 M14 的差分约定转成 û
  kNN       Λ 加权距离最近的 16 个 train φ（同一 K），各取 tf 最短的老师解（M20/M21 规则）
  TrajRet   该 K 的 1920 条 train 老师轨迹中对目标 φ 的 E 最小的 16 条（M21 规则）
  regression 3 个隐藏层、宽 283（与 diffusion 参数量对齐）的 MLP，φ_k → (u, tf)，MSE，Adam 1e-3、batch 64、8000 次更新、取最后权重；3 个 seed；每个 φ 1 条
  diffusion M15/M17 配方（3×256、8000 次更新、100 步 DDPM、u + tf），每个 φ 16 条；3 个 seed（初始化 SEED+1000r、取 batch DIFFUSION_RNG+1000r）
统一后处理（同 M21）：节点不变按 (tf/T)² 缩放 u → T 下 M15 全约束投影 → M19 的 (b) PGD（K = 50，取 E 最低一步）；
  η：diffusion / regression 用 M19 为 diffusion 选的值，teacher 类（kNN、TrajRet）与 default 用为最近邻选的值。
  次要检查：全部统一用 2.02、再统一用 11.1，只看排序（与主结果相同的计算直接复用）。
复现门槛：整套流程先用在 M17 的数据上（n480_r0 配置）：训练出的权重与采样须与 M17 逐位相同；修正后的 diffusion 与 kNN
  候选须与 M21 的 main（K = 50）逐位相同（u 差 ≤ 1e-9），每个 φ 的 best planner E 与 M21 一致（≤ 1e-12）。不过就停。
判读规则见 protocol.json（prep 时写入）。

阶段：prep (erg) → train (ai) → post (ai，6 进程) → evaluate (erg) → report (erg)；all 依次运行。
--smoke：每个 K 前 2 个 val φ；门槛照常完整执行；输出 smoke/。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import HERE, ROOT, THREADS, M15, M17, M19, M20, M21, M22
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os
import subprocess
import time
import traceback
import numpy as np
import common as c
from common import (K as NK, N, D, GAMMA, INEQ_TOL, SEED, SAMPLES, write_json, read_json, write_csv, load_npz, sha256, inventory,
                    check, integrate, positions_to_u, split_output)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m20 = _load('m20_bestofn', M20 / 'bestofn.py')
m19 = m20.m19
m17 = m20.m17
fam = _load('m22_family', M22 / 'family.py')
KS = (1, 2, 3, 4)
RS = (0, 1, 2)
N_CAND = 16
N_GRID = (1, 4, 16)
REG_WIDTH = 283
BEZIER_SEED, BEZIER_NEW = 2026121701, 12
BOOT, BOOT_SEED = 10000, 20261222
M22_DATA, M22_MANIFEST = M22 / 'data/dataset.npz', M22 / 'data/manifest.json'
GATE = dict(data=M17 / 'results/data.npz', models=M17 / 'results/models.json', weights=M17 / 'results/n480_r0_u8000/u_diffusion.pt',
            samples=M17 / 'results/n480_r0_u8000/samples.npz', m21_candidates=M21 / 'results/candidates.json', m21_main=M21 / 'results/main.npz',
            m21_main_results=M21 / 'results/main_results.json')
INPUTS = dict(m22_dataset=M22_DATA, m22_manifest=M22_MANIFEST, m19_tuning=M19 / 'results/tuning.json', m19_basis=M19 / 'results/basis.npz', **GATE)
METHODS = ('default', 'kNN', 'TrajRet', 'regression', 'diffusion')
LEARNED = ('regression', 'diffusion')


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'smoke', val_per_k=2, workers=6, smoke=True)
    return dict(out=HERE / 'results', val_per_k=40, workers=6, smoke=False)


def etas():
    chosen = read_json(INPUTS['m19_tuning'])['chosen']
    return dict(learned=chosen['eta_b_diffusion'], teacher=chosen['eta_b_nearest'])


def eta_main(method, eta):
    return eta['learned'] if method in LEARNED else eta['teacher']


def bezier_curves(seed, count, above):
    # M13 initial_guesses 的生成规则（起终点固定、两个内部控制点在 [0,1]² 均匀抽取、按对角线上下方拒绝），只换 seed 与条数。
    m13 = fam.m13
    rng = np.random.default_rng(seed)
    curves = []
    t = np.linspace(0, 1, m13.N)[:, None]
    for i in range(count):
        interior = []
        while len(interior) < 2:
            point = rng.uniform(0, 1, 2)
            if (point[1] > point[0]) == (i < above):
                interior.append(point)
        cp = np.vstack((m13.START, interior, m13.END))
        curves.append((1 - t)**3 * cp[0] + 3 * (1 - t)**2 * t * cp[1] + 3 * (1 - t) * t**2 * cp[2] + t**3 * cp[3])
    return np.array(curves)


def default_curves():
    _, eto = fam.m13.initial_guesses()
    return np.concatenate([eto[[0, 1, 4, 5]], bezier_curves(BEZIER_SEED, BEZIER_NEW, BEZIER_NEW // 2)])


def protocol(cfg, eta):
    return dict(
        question='Learning vs retrieval vs pure optimisation as prior complexity grows (M22, K = 1..4)',
        data='M22 dataset.npz train and val rows only; test rows dropped at prep',
        methods=dict(teacher='shortest-tf teacher solution (reference)',
                     default='ETO Bezier ids 0,1,4,5 + 12 new Bezier (M13 rule, seed %d, 6 above / 6 below the diagonal), tf = T, M14 differencing to u' % BEZIER_SEED,
                     kNN='16 nearest train phi of the same K (Lambda-weighted), shortest-tf teacher each', TrajRet='16 lowest-E train teacher trajectories of the same K',
                     regression=f'MLP 3x{REG_WIDTH} (parameter-matched), phi_k -> u+tf, MSE, Adam 1e-3, batch 64, 8000 updates, final weights; seeds r = 0,1,2; 1 per phi',
                     diffusion='M15/M17 recipe (3x256, 8000 updates, 100-step DDPM, u+tf); seeds r = 0,1,2; 16 per phi'),
        postprocess="u' = u (tf/T)^2 with nodes kept; M15 full-constraint projection at T; M19 (b) PGD K = 50, lowest-E iterate; T = shortest teacher tf",
        eta=dict(main=dict(learned=eta['learned'], teacher_and_default=eta['teacher']), secondary=['all %g' % eta['learned'], 'all %g' % eta['teacher']]),
        metrics=dict(best_of_n=list(N_GRID), order=dict(default='ETO Beziers first, then new', kNN='distance', TrajRet='retrieval E', diffusion='sample_id'),
                     pre_pgd='E after projection, before PGD (torch E aligned with planner)', missed_peaks='unvisited peaks at r = sigma_j',
                     diversity='distinct visit orders among the 16 candidates', grouping=['K', 'resolvable peaks (M22 rule), val phi pooled across K']),
        decisions=dict(
            statistics=f'paired bootstrap over val phi ({BOOT} resamples, seed {BOOT_SEED}, 95% percentile); unpaired between K',
            diffusion='per phi, mean over the 3 seeds; best-of-16 unless stated', best_retrieval='per K, kNN or TrajRet with the lower best-of-16 mean',
            crossing='per K: interval of (diffusion best-of-16 - best retrieval) entirely < 0 -> learning beats retrieval at that K; report the set of K',
            trend='unpaired: mean(d_4) - mean(d_1) with d_K = diffusion - best retrieval; interval entirely < 0 -> relative advantage of learning grows with complexity',
            pure_optimisation='per K: best method = lowest mean among diffusion (best-of-16), regression (N = 1), kNN and TrajRet (best-of-16); '
                              'interval of (default best-of-16 - best method) contains 0 -> pure optimisation suffices at that K',
            multimodality='m_K = regression (N = 1) - diffusion mean over its 16 samples (after PGD), both seed-averaged; '
                          'unpaired mean(m_4) - mean(m_1) interval > 0 AND m_4 interval > 0 -> value of multimodal learning grows with complexity; '
                          'secondary (not used): regression - diffusion best-of-16, and the same comparison before PGD',
            seeds='each rule re-evaluated per seed r (diffusion and regression seed r); any verdict differing from the seed-mean verdict -> seed sensitive'),
        reproduction='on M17 data: diffusion n480_r0 weights and samples bitwise equal M17; refined diffusion r0 and kNN candidates equal M21 main K = 50 '
                     '(u difference <= 1e-9) and per-phi best planner E equal M21 (<= 1e-12)',
        smoke=cfg['smoke'], test_used=False, eto_solved=False)


# ---------------------------------------------------------------- prep (erg)
def prep(cfg):
    from milestone_3 import planner
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    write_json(out / 'inputs.json', {k: dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)) for k, p in INPUTS.items()})
    eta = etas()
    write_json(out / 'protocol.json', protocol(cfg, eta))
    source = load_npz(M22_DATA)
    keep = np.isin(source['split'], ['train', 'val'])
    assert source['valid'][keep].all()
    keys = ('positions', 'velocities', 'controls', 'phi_k', 'phi_id', 'split', 'K', 'init_id', 'tf', 'E', 'mode', 'unvisited')
    data = {k: source[k][keep].copy() for k in keys}
    del source
    assert not np.any(data['split'] == 'test')
    data['u'] = data.pop('controls')[:, :NK].copy()
    for row in range(len(data['tf'])):
        p, v = integrate(data['u'][row], data['tf'][row])
        assert max(np.abs(p - data['positions'][row]).max(), np.abs(v - data['velocities'][row]).max()) < c.ROUNDTRIP_TOL
        assert check(data['u'][row], data['tf'][row])['dyn_feasible'], row
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    data['lamk'] = np.asarray(metric.lamk)
    data.pop('velocities')
    scenes = {s['phi_id']: s for s in read_json(M22_MANIFEST)}
    data['phi_index'] = np.array([1000 * int(k) + scenes[str(p)]['index'] for p, k in zip(data['phi_id'], data['K'])])
    np.savez_compressed(out / 'data.npz', **data)
    curves = default_curves()
    np.save(out / 'default_curves.npy', curves)
    cand = dict(per_k={})
    for K in KS:
        mk = data['K'] == K
        view = {k: (v[mk] if isinstance(v, np.ndarray) and v.shape[:1] == data['K'].shape else v) for k, v in data.items()}
        idx = np.flatnonzero(mk)
        train_local = np.flatnonzero(view['split'] == 'train')
        ck = np.array([np.asarray(planner.get_ck(planner.jnp.array(integrate(view['u'][r], view['tf'][r])[0]), basis, float(view['tf'][r]),
                                                 float(view['tf'][r]) / N)) for r in train_local])
        val_phi = sorted(set(view['phi_id'][view['split'] == 'val']), key=lambda p: scenes[p]['index'])[:cfg['val_per_k']]
        entries = []
        for phi in val_phi:
            rows_val = np.flatnonzero((view['phi_id'] == phi) & (view['split'] == 'val'))
            teacher = int(rows_val[np.argmin(view['tf'][rows_val])])
            query = view['phi_k'][teacher]
            energies = np.sum(data['lamk'] * (ck - query)**2, axis=1)
            order = np.lexsort((train_local, energies))[:N_CAND]
            ranked = m20.neighbours(view, query, N_CAND)
            entries.append(dict(phi_id=phi, K=K, index=scenes[phi]['index'], teacher_row=int(idx[teacher]), T=float(view['tf'][teacher]),
                                teacher_tf_mean=float(view['tf'][rows_val].mean()), knn_rows=[int(idx[r]) for _, r, _ in ranked],
                                trajret_rows=[int(idx[train_local[j]]) for j in order], trajret_E=[float(energies[j]) for j in order],
                                resolvable=fam.resolvable_peaks(scenes[phi]), centers=scenes[phi]['centers'], sigmas=scenes[phi]['sigmas']))
        cand['per_k'][str(K)] = entries
    # 门槛：在 M17 数据上重新求 kNN，须与 M21 相同。
    gdata = load_npz(GATE['data'])
    m21 = read_json(GATE['m21_candidates'])
    for e in m21['phis']:
        ranked = m20.neighbours(gdata, gdata['phi_k'][e['source_row']], N_CAND)
        assert [r for _, r, _ in ranked] == e['knn_rows'], e['phi_id']
    cand['gate'] = [dict(phi_id=e['phi_id'], source_row=e['source_row'], T=e['T_min'], knn_rows=e['knn_rows']) for e in m21['phis']]
    write_json(out / 'candidates.json', cand)
    print(f"prep: {sum(len(v) for v in cand['per_k'].values())} val phi over K = 1..4; {len(data['tf'])} train/val rows; gate kNN rows match M21.", flush=True)


# ---------------------------------------------------------------- train (ai)
def train(cfg):
    import torch
    import students_u as su
    out = cfg['out']
    with (out / 'train_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    su.configure()
    info = {}
    # 门槛：复现 M17 的 n480_r0（权重与 val 样本逐位相同）。
    g = load_npz(GATE['data'])
    m = next(x for x in read_json(GATE['models']) if x['name'] == 'n480_r0_u8000')
    su.SEED, su.DIFFUSION_RNG, su.VAL_NOISE_SEED, su.WIDTH = m['init_seed'], m['diffusion_rng'], m['val_noise_seed'], 256
    rows = np.flatnonzero((g['split'] == 'train') & np.isin(g['phi_id'], m['phi']))
    model, sampler, cond = fit_diffusion(su, torch, g, rows, np.flatnonzero(g['split'] == 'val'), m['updates'])
    reference = torch.load(GATE['weights'])
    weights_equal = all(torch.equal(reference[k], v) for k, v in model.state_dict().items())
    stored = load_npz(GATE['samples'])
    values = []
    with torch.inference_mode():
        for phi, sid, seed, srow in zip(stored['phi_id'], stored['sample_id'], stored['sample_seed'], stored['source_row']):
            if str(stored['kind'][len(values)]) != 'val':
                break
            values.append(sampler(cond[int(srow):int(srow) + 1], int(seed))[0])
    n_val = len(values)
    samples_equal = bool(np.array_equal(np.asarray(values), stored['values'][:n_val]))
    info['gate'] = dict(weights_bitwise_equal_m17=bool(weights_equal), val_samples_bitwise_equal_m17=samples_equal, samples=n_val)
    write_json(out / 'train.json', info)
    assert weights_equal and samples_equal, 'gate: M17 n480_r0 not reproduced'
    np.savez_compressed(out / 'gate_samples.npz', values=np.asarray(values), phi_id=stored['phi_id'][:n_val], sample_id=stored['sample_id'][:n_val])
    print('train: gate reproduced M17 n480_r0 (weights and val samples bitwise)', flush=True)
    data = load_npz(out / 'data.npz')
    cand = read_json(out / 'candidates.json')
    for K in KS:
        rows = np.flatnonzero((data['K'] == K) & (data['split'] == 'train'))
        val_rows = np.flatnonzero((data['K'] == K) & (data['split'] == 'val'))
        entries = cand['per_k'][str(K)]
        for r in RS:
            started = time.perf_counter()
            su.SEED, su.DIFFUSION_RNG, su.VAL_NOISE_SEED, su.WIDTH = c.SEED + 1000 * r, c.DIFFUSION_RNG + 1000 * r, c.VAL_NOISE_SEED + 1000 * r, 256
            model, sampler, cond = fit_diffusion(su, torch, data, rows, val_rows, c.UPDATES)
            torch.save(model.state_dict(), out / f'diffusion_K{K}_r{r}.pt')
            records, values = [], []
            with torch.inference_mode():
                for e in entries:
                    t = e['teacher_row']
                    for sid in range(N_CAND):
                        seed = SEED + 10000 + int(data['phi_index'][t]) * SAMPLES + sid
                        records.append(dict(phi_id=e['phi_id'], sample_id=sid, sample_seed=seed))
                        values.append(sampler(cond[t:t + 1], seed)[0])
            np.savez_compressed(out / f'diffusion_K{K}_r{r}.npz', values=np.asarray(values), **{k: np.asarray([x[k] for x in records]) for k in records[0]})
            reg, reg_values, reg_params = fit_regression(torch, su, data, rows, r, entries)
            torch.save(reg.state_dict(), out / f'regression_K{K}_r{r}.pt')
            np.savez_compressed(out / f'regression_K{K}_r{r}.npz', values=np.asarray(reg_values), phi_id=np.array([e['phi_id'] for e in entries]))
            info[f'K{K}_r{r}'] = dict(seconds=time.perf_counter() - started, diffusion_parameters=sum(p.numel() for p in model.parameters()),
                                      regression_parameters=reg_params, train_rows=len(rows))
            print(f"train: K{K} r{r} done in {info[f'K{K}_r{r}']['seconds']:.0f} s", flush=True)
    write_json(out / 'train.json', info)


def fit_diffusion(su, torch, data, rows, val_rows, updates):
    targets = np.column_stack((data['u'].reshape(len(data['tf']), 2 * NK), data['tf']))
    cs = c.condition_scaling(data['phi_k'][rows])
    ys = c.u_scaling(data['tf'][rows])
    cond = torch.tensor((data['phi_k'] - cs['c_mean']) / cs['c_std'], dtype=torch.float32)
    scaled = (targets - ys['y_mean']) / ys['y_std']
    model = su.build_diffusion()
    su.fit_diffusion(model, su.schedule(), torch.tensor(scaled[rows], dtype=torch.float32), cond[rows],
                     torch.tensor(scaled[val_rows], dtype=torch.float32), cond[val_rows], updates)
    model.eval()
    return model, su.sampler(model, su.schedule(), ys), cond


def fit_regression(torch, su, data, rows, r, entries):
    # φ_k（train z-score）→ (u, tf)（与 diffusion 相同的线性 [-1,1] 缩放）；MSE；输出不裁剪（投影负责可行性）。
    targets = np.column_stack((data['u'].reshape(len(data['tf']), 2 * NK), data['tf']))
    cs = c.condition_scaling(data['phi_k'][rows])
    ys = c.u_scaling(data['tf'][rows])
    cond = torch.tensor((data['phi_k'] - cs['c_mean']) / cs['c_std'], dtype=torch.float32)
    scaled = torch.tensor((targets - ys['y_mean']) / ys['y_std'], dtype=torch.float32)
    torch.manual_seed(c.SEED + 1000 * r)
    model = su.mlp(64, REG_WIDTH, D)
    generator = torch.Generator().manual_seed(c.SEED + 2 + 1000 * r)
    optimizer = torch.optim.Adam(model.parameters(), lr=c.LR)
    train_ids = torch.tensor(rows)
    for _ in range(c.UPDATES):
        ids = train_ids[torch.randint(len(rows), (c.BATCH,), generator=generator)]
        loss = (model(cond[ids]) - scaled[ids]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        values = [model(cond[e['teacher_row']:e['teacher_row'] + 1])[0].numpy().astype(np.float64) * ys['y_std'] + ys['y_mean'] for e in entries]
    return model, values, sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- post (ai, parallel)
_WORKER = {}


def _init_worker(basis_path):
    import torch
    from ergodic_torch import TorchErgodic
    from projection import Projector
    torch.set_num_threads(1)
    _WORKER['erg'] = TorchErgodic(load_npz(basis_path))
    _WORKER['projector'] = Projector()
    _WORKER['projector'].solve(np.zeros((NK, 2)), 5.0)       # 首次求解走另一条数值路径（见 M21）；先做一次固定的空求解


def _task(task):
    erg, projector = _WORKER['erg'], _WORKER['projector']
    started = time.perf_counter()
    u0, tf0, T, phi_k = np.asarray(task['u0'], dtype=float), float(task['tf0']), float(task['T']), np.asarray(task['phi_k'])
    out = dict(key=task['key'])
    try:
        scaled = u0 * (tf0 / T)**2
        out['E_raw'] = erg.value(u0, tf0, phi_k)
        result = projector.project(scaled, T)
        if not result['ok'] or result['factor'] != 1.0:
            raise RuntimeError(f"projection at T failed or changed tf: {result['final_status']} factor {result['factor']}")
        out['E_proj'] = erg.value(result['u'], T, phi_k)
        by_k, trace, failed = m19.pgd(erg, projector, result['u'], T, phi_k, float(task['eta']), (50,))
        e, u, step = by_k[50]
        out.update(E_torch=float(e), u=np.asarray(u), best_step=int(step), pgd_failed=bool(failed), error='')
    except Exception:
        out['error'] = traceback.format_exc()
    out['seconds'] = time.perf_counter() - started
    return out


def build_tasks(cfg, condition, eta):
    out = cfg['out']
    data = load_npz(out / 'data.npz')
    cand = read_json(out / 'candidates.json')
    curves = np.load(out / 'default_curves.npy')
    tasks = []
    methods = dict(main=METHODS, eta2=('default', 'kNN', 'TrajRet'), eta11=LEARNED)[condition]
    eta_for = lambda method: dict(main=eta_main(method, eta), eta2=eta['learned'], eta11=eta['teacher'])[condition]
    for K in KS:
        learned = {(m, r): load_npz(out / f'{m}_K{K}_r{r}.npz') for m in LEARNED for r in RS} if any(m in methods for m in LEARNED) else {}
        for e in cand['per_k'][str(K)]:
            base = dict(T=e['T'], phi_k=data['phi_k'][e['teacher_row']])
            add = lambda method, seed, rank, u0, tf0: tasks.append(dict(base, key=(condition, K, method, seed, e['phi_id'], rank), u0=u0, tf0=tf0, eta=eta_for(method)))
            if 'default' in methods:
                for rank, curve in enumerate(curves, start=1):
                    add('default', -1, rank, positions_to_u(curve, e['T']), e['T'])
            for method, rows in (('kNN', e['knn_rows']), ('TrajRet', e['trajret_rows'])):
                if method in methods:
                    for rank, row in enumerate(rows, start=1):
                        add(method, -1, rank, data['u'][row], float(data['tf'][row]))
            for r in RS:
                if 'diffusion' in methods:
                    s = learned[('diffusion', r)]
                    for i in np.flatnonzero(s['phi_id'] == e['phi_id']):
                        u, tf = split_output(s['values'][i])
                        add('diffusion', r, int(s['sample_id'][i]) + 1, u, tf)
                if 'regression' in methods:
                    s = learned[('regression', r)]
                    i = int(np.flatnonzero(s['phi_id'] == e['phi_id'])[0])
                    u, tf = split_output(s['values'][i])
                    add('regression', r, 1, u, tf)
    return tasks


def gate_tasks(cfg, eta):
    out = cfg['out']
    g = load_npz(GATE['data'])
    cand = read_json(out / 'candidates.json')['gate']
    samples = load_npz(out / 'gate_samples.npz')
    tasks = []
    for e in cand:
        phi_k = g['phi_k'][e['source_row']]
        for i in np.flatnonzero(samples['phi_id'] == e['phi_id']):
            u, tf = split_output(samples['values'][i])
            tasks.append(dict(key=('gate', 0, 'diffusion', 0, e['phi_id'], int(samples['sample_id'][i]) + 1), u0=u, tf0=tf, T=e['T'], phi_k=phi_k, eta=eta['learned']))
        for rank, row in enumerate(e['knn_rows'], start=1):
            tasks.append(dict(key=('gate', 0, 'kNN', -1, e['phi_id'], rank), u0=g['u'][row], tf0=float(g['tf'][row]), T=e['T'], phi_k=phi_k, eta=eta['teacher']))
    return tasks


def post(cfg):
    out = cfg['out']
    with (out / 'post_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    eta = etas()
    os.environ['M23_THREADS'] = '1'
    m21 = load_npz(GATE['m21_main'])
    m21_u = {(str(s), int(seed), str(p), int(rank)): u for s, seed, p, rank, u in
             zip(m21['source'], m21['seed'], m21['phi_id'], m21['rank'], m21['u_K50'])}
    summary = {}
    with ProcessPoolExecutor(max_workers=cfg['workers'], initializer=_init_worker, initargs=(str(INPUTS['m19_basis']),)) as pool:
        for condition in ('gate', 'main', 'eta2', 'eta11'):
            tasks = gate_tasks(cfg, eta) if condition == 'gate' else build_tasks(cfg, condition, eta)
            started = time.perf_counter()
            results = list(pool.map(_task, tasks, chunksize=4))
            errors = [r for r in results if r['error']]
            assert not errors, errors[0]['error']
            if condition == 'gate':
                diff = max(float(np.abs(r['u'] - m21_u[(k[2], k[3], k[4], k[5])]).max()) for r, k in ((r, r['key']) for r in results))
                summary['gate_max_abs_u_difference_vs_m21'] = diff
                assert diff <= 1e-9, f'gate: refined candidates differ from M21 by {diff}'
            save(out, condition, tasks, results)
            summary[condition] = dict(tasks=len(results), seconds=time.perf_counter() - started)
            print(f"post: {condition} {len(results)} candidates in {summary[condition]['seconds']:.0f} s", flush=True)
    write_json(out / 'post.json', dict(summary, workers=cfg['workers'], eta=eta))


def save(out, condition, tasks, results):
    meta = [dict(condition=t['key'][0], K=t['key'][1], method=t['key'][2], seed=t['key'][3], phi_id=t['key'][4], rank=t['key'][5], T=float(t['T']),
                 tf0=float(t['tf0']), eta=float(t['eta']), E_raw=r['E_raw'], E_proj=r['E_proj'], E_torch=r['E_torch'], best_step=r['best_step'],
                 pgd_failed=r['pgd_failed'], seconds=r['seconds']) for t, r in zip(tasks, results)]
    np.savez_compressed(out / f'{condition}.npz', u=np.asarray([r['u'] for r in results]), **{k: np.asarray([m[k] for m in meta]) for k in meta[0]})


# ---------------------------------------------------------------- evaluate (erg)
def evaluate(cfg):
    from milestone_3 import planner
    out = cfg['out']
    with (out / 'evaluation_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    data = load_npz(out / 'data.npz')
    cand = read_json(out / 'candidates.json')
    entries = {e['phi_id']: e for K in KS for e in cand['per_k'][str(K)]}
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    E_of = lambda u, T, phi_k: float(metric(planner.get_ck(planner.jnp.array(integrate(u, T)[0]), basis, T, T / N), planner.jnp.array(phi_k)))
    # 门槛：每个 φ 的 best planner E 与 M21 相同。
    g = load_npz(GATE['data'])
    gate_src = {e['phi_id']: e['source_row'] for e in cand['gate']}
    s = load_npz(out / 'gate.npz')
    best = {}
    for i in range(len(s['phi_id'])):
        key = (str(s['method'][i]), str(s['phi_id'][i]))
        best[key] = min(best.get(key, np.inf), E_of(s['u'][i], float(s['T'][i]), g['phi_k'][gate_src[key[1]]]))
    m21_best = {}
    for r in read_json(GATE['m21_main_results']):
        if r['K'] == 50 and ((r['source'] == 'diffusion' and r['seed'] == 0) or r['source'] == 'kNN'):
            key = (r['source'], r['phi_id'])
            m21_best[key] = min(m21_best.get(key, np.inf), r['E'])
    gate_diff = max(abs(best[k] - m21_best[k]) for k in best)
    write_json(out / 'gate.json', dict(per_phi_best_max_abs_difference_vs_m21=gate_diff, pairs=len(best), passed=bool(gate_diff <= 1e-12)))
    assert gate_diff <= 1e-12, f'gate: best planner E differs from M21 by {gate_diff}'
    print(f'evaluate: gate passed (max |best E - M21| = {gate_diff:.1e})', flush=True)
    teacher = []
    for phi, e in entries.items():
        t = e['teacher_row']
        v = fam.visit_order(integrate(data['u'][t], data['tf'][t])[0], e['T'], e['centers'], e['sigmas'], 1.0)
        teacher.append(dict(phi_id=phi, K=e['K'], E=E_of(data['u'][t], e['T'], data['phi_k'][t]), unvisited=v['unvisited'], mode=v['label'], resolvable=e['resolvable']))
    write_json(out / 'teacher.json', teacher)
    for condition in ('main', 'eta2', 'eta11'):
        s = load_npz(out / f'{condition}.npz')
        rows = []
        for i in range(len(s['phi_id'])):
            phi, T = str(s['phi_id'][i]), float(s['T'][i])
            e = entries[phi]
            row = dict(condition=condition, K=int(s['K'][i]), method=str(s['method'][i]), seed=int(s['seed'][i]), phi_id=phi, rank=int(s['rank'][i]),
                       E_proj=float(s['E_proj'][i]), E_raw=float(s['E_raw'][i]), best_step=int(s['best_step'][i]), resolvable=e['resolvable'],
                       tf_ratio=T / e['teacher_tf_mean'])
            u = s['u'][i]
            row['feasible'] = bool(check(u, T)['dyn_feasible'])
            row['E'] = E_of(u, T, data['phi_k'][e['teacher_row']])
            if condition == 'main':
                v = fam.visit_order(integrate(u, T)[0], T, e['centers'], e['sigmas'], 1.0)
                row.update(mode=v['label'], unvisited=v['unvisited'])
            rows.append(row)
        write_json(out / f'{condition}_results.json', rows)
        print(f"evaluate: {condition} {len(rows)} rows; infeasible {sum(not r['feasible'] for r in rows)}", flush=True)


# ---------------------------------------------------------------- report (erg)
def index(rows):
    table = {}
    for r in rows:
        table.setdefault((r['K'], r['method'], r['seed'], r['phi_id']), []).append(r)
    return table


def best(rows, n, key='E'):
    return min(r[key] for r in rows if r['rank'] <= n)


def per_phi(table, K, method, phis, n=16, key='E', how='best'):
    # 返回每个 φ 的值；learned 方法对 3 个 seed 取均值（how='best'：best-of-n；how='mean'：所有候选的均值）。
    seeds = RS if method in LEARNED else (-1,)
    values = []
    for p in phis:
        per_seed = []
        for s in seeds:
            rows = table[(K, method, s, p)]
            per_seed.append(best(rows, n, key) if how == 'best' else float(np.mean([r[key] for r in rows])))
        values.append(np.mean(per_seed))
    return np.array(values)


def per_phi_seed(table, K, method, phis, seed, n=16, key='E', how='best'):
    vals = []
    for p in phis:
        rows = table[(K, method, seed, p)]
        vals.append(best(rows, n, key) if how == 'best' else float(np.mean([r[key] for r in rows])))
    return np.array(vals)


def boot_paired(d, rng):
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(BOOT)])
    return dict(mean=float(d.mean()), ci=np.percentile(b, [2.5, 97.5]).tolist())


def boot_unpaired(a, b, rng):
    s = np.array([a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(BOOT)])
    return dict(mean=float(a.mean() - b.mean()), ci=np.percentile(s, [2.5, 97.5]).tolist())


def below(res):
    return res['ci'][1] < 0


def above(res):
    return res['ci'][0] > 0


def contains0(res):
    return res['ci'][0] <= 0 <= res['ci'][1]


def decide(table, phis_by_k, rng, seed=None):
    # seed=None：learned 方法用 3 个 seed 的均值；否则只用 seed r。
    get = lambda K, m, n=16, how='best', key='E': (per_phi(table, K, m, phis_by_k[K], n, key, how) if (m not in LEARNED or seed is None)
                                                   else per_phi_seed(table, K, m, phis_by_k[K], seed, n, key, how))
    result = dict(crossing={}, retrieval={}, pure_opt={}, best_method={})
    d = {}
    for K in KS:
        retrieval = min(('kNN', 'TrajRet'), key=lambda m: get(K, m).mean())
        result['retrieval'][K] = retrieval
        d[K] = get(K, 'diffusion') - get(K, retrieval)
        res = boot_paired(d[K], rng)
        result['crossing'][K] = dict(res, learning_beats_retrieval=below(res))
        candidates = dict(diffusion=get(K, 'diffusion'), regression=get(K, 'regression', 1), kNN=get(K, 'kNN'), TrajRet=get(K, 'TrajRet'))
        best_method = min(candidates, key=lambda m: candidates[m].mean())
        result['best_method'][K] = best_method
        res = boot_paired(get(K, 'default') - candidates[best_method], rng)
        result['pure_opt'][K] = dict(res, pure_optimisation_suffices=contains0(res))
    trend = boot_unpaired(d[4], d[1], rng)
    result['trend'] = dict(trend, learning_advantage_grows=below(trend))
    m = {K: get(K, 'regression', 1) - get(K, 'diffusion', how='mean') for K in KS}
    inc, m4 = boot_unpaired(m[4], m[1], rng), boot_paired(m[4], rng)
    result['multimodal'] = dict(increase=inc, K4=m4, value_grows=bool(above(inc) and above(m4)),
                                per_k={K: boot_paired(m[K], rng) for K in KS})
    sec_a = {K: boot_paired(get(K, 'regression', 1) - get(K, 'diffusion'), rng) for K in KS}
    sec_b = {K: boot_paired(get(K, 'regression', 1, key='E_proj') - get(K, 'diffusion', how='mean', key='E_proj'), rng) for K in KS}
    result['multimodal_secondary'] = dict(regression_minus_diffusion_best16=sec_a, pre_pgd_regression_minus_diffusion_mean=sec_b)
    result['crossing_set'] = [K for K in KS if result['crossing'][K]['learning_beats_retrieval']]
    return result


def verdict_key(res):
    return dict(crossing=tuple(res['crossing_set']), trend=res['trend']['learning_advantage_grows'],
                pure_opt=tuple(K for K in KS if res['pure_opt'][K]['pure_optimisation_suffices']), multimodal=res['multimodal']['value_grows'])


def report(cfg):
    out = cfg['out']
    main = read_json(out / 'main_results.json')
    table = index(main)
    teacher = {t['phi_id']: t for t in read_json(out / 'teacher.json')}
    phis_by_k = {K: sorted({r['phi_id'] for r in main if r['K'] == K}) for K in KS}
    rng = np.random.default_rng(BOOT_SEED)
    decision = decide(table, phis_by_k, rng)
    per_seed = {r: decide(table, phis_by_k, rng, seed=r) for r in RS}
    seed_sensitive = {k: any(verdict_key(per_seed[r])[k] != verdict_key(decision)[k] for r in RS) for k in verdict_key(decision)}
    # 描述性汇总：按 K、按可分辨峰数。
    groups = dict(**{f'K{K}': (lambda r, K=K: r['K'] == K) for K in KS}, **{f'R{n}': (lambda r, n=n: r['resolvable'] == n) for n in (1, 2, 3, 4)})
    summary_rows = []
    for gname, gfilter in groups.items():
        phis = sorted({r['phi_id'] for r in main if gfilter(r)})
        if not phis:
            continue
        kmap = {p: next(r['K'] for r in main if r['phi_id'] == p) for p in phis}
        tvals = [teacher[p] for p in phis]
        summary_rows.append(dict(group=gname, method='teacher', N=1, phi=len(phis), E=float(np.mean([t['E'] for t in tvals])), E050=float(np.mean([t['E'] <= GAMMA + INEQ_TOL for t in tvals])),
                                 E055=float(np.mean([t['E'] <= .055 for t in tvals])), unvisited=float(np.mean([t['unvisited'] for t in tvals])),
                                 missed_share=float(np.mean([t['unvisited'] > 0 for t in tvals]))))
        for method in METHODS:
            for n in (N_GRID if method != 'regression' else (1,)):
                seeds = RS if method in LEARNED else (-1,)
                vals, proj_best, proj_mean, unvisited, missed, diversity, feasible = [], [], [], [], [], [], []
                for p in phis:
                    for s in seeds:
                        rows = table[(kmap[p], method, s, p)]
                        chosen = min((r for r in rows if r['rank'] <= n), key=lambda r: (r['E'], r['rank']))
                        vals.append(chosen['E'])
                        feasible.append(chosen['feasible'])
                        proj_best.append(best(rows, n, 'E_proj'))
                        proj_mean.append(np.mean([r['E_proj'] for r in rows if r['rank'] <= n]))
                        unvisited.append(chosen['unvisited'])
                        missed.append(chosen['unvisited'] > 0)
                        diversity.append(len({r['mode'] for r in rows if r['rank'] <= n}))
                vals = np.array(vals)
                summary_rows.append(dict(group=gname, method=method, N=n, phi=len(phis), E=float(vals.mean()), E050=float(np.mean(vals <= GAMMA + INEQ_TOL)),
                                         E055=float(np.mean(vals <= .055)), feasible=float(np.mean(feasible)), E_proj_best=float(np.mean(proj_best)),
                                         E_proj_mean=float(np.mean(proj_mean)), unvisited=float(np.mean(unvisited)), missed_share=float(np.mean(missed)),
                                         distinct_orders=float(np.mean(diversity))))
    write_csv(out / 'summary.csv', summary_rows)
    # 次要：统一 η 下的排序。
    ranking = {}
    for condition, reuse in (('eta2', LEARNED), ('eta11', ('default', 'kNN', 'TrajRet'))):
        rows = read_json(out / f'{condition}_results.json') + [r for r in main if r['method'] in reuse]
        t2 = index(rows)
        ranking[condition] = {K: sorted(METHODS, key=lambda m: per_phi(t2, K, m, phis_by_k[K], 1 if m == 'regression' else 16).mean()) for K in KS}
    ranking['main'] = {K: sorted(METHODS, key=lambda m: per_phi(table, K, m, phis_by_k[K], 1 if m == 'regression' else 16).mean()) for K in KS}
    same_order = {cond: {K: ranking[cond][K] == ranking['main'][K] for K in KS} for cond in ('eta2', 'eta11')}
    summary = dict(decision=decision, per_seed=per_seed, seed_sensitive=seed_sensitive, ranking=ranking, same_order_as_main=same_order,
                   resolvable_counts={n: sum(1 for t in teacher.values() if t['resolvable'] == n) for n in (1, 2, 3, 4)})
    write_json(out / 'summary.json', summary)
    figures(out, summary_rows, decision)
    before = read_json(out / 'protected_before.json')
    after = inventory()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    inputs_ok = all(sha256(ROOT / v['path']) == v['sha256'] for v in read_json(out / 'inputs.json').values())
    infeasible = sum(not r['feasible'] for cond in ('main', 'eta2', 'eta11') for r in read_json(out / f'{cond}_results.json'))
    write_json(out / 'integrity.json', dict(unchanged=not changed and inputs_ok, protected_files=len(before), changed_paths=changed,
                                            inputs_unchanged=inputs_ok, infeasible_finals=infeasible))
    tables(out, summary_rows, summary)
    print(f"report: crossing {decision['crossing_set']}; trend {decision['trend']['learning_advantage_grows']}; "
          f"multimodal {decision['multimodal']['value_grows']}; seed sensitive {seed_sensitive}; integrity unchanged={not changed and inputs_ok}.", flush=True)


def figures(out, rows, decision):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    (out / 'figures').mkdir(exist_ok=True)
    colors = dict(teacher='#1a1a19', default='#8a8a85', kNN='#eda100', TrajRet='#6250d6', regression='#d03b3b', diffusion='#1baf7a')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method, color in colors.items():
        for ax, prefix, xs in ((axes[0], 'K', KS), (axes[1], 'R', (1, 2, 3, 4))):
            n = 1 if method in ('teacher', 'regression') else 16
            pts = [(x, next((r['E'] for r in rows if r['group'] == f'{prefix}{x}' and r['method'] == method and r['N'] == n), np.nan)) for x in xs]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', color=color, label=method + ('' if n == 1 else ' (best of 16)'))
    axes[0].set_xlabel('K (peaks drawn)')
    axes[1].set_xlabel('resolvable peaks (M22 rule)')
    for ax in axes[:2]:
        ax.axhline(GAMMA, color='#c3c2b7', lw=0.6, ls=':')
        ax.set_ylabel('mean E at T = shortest teacher tf')
    axes[0].legend(frameon=False, fontsize=7)
    for name, values, color in (('diffusion − best retrieval', decision['crossing'], '#1baf7a'), ('regression − diffusion (mean of 16)', decision['multimodal']['per_k'], '#d03b3b')):
        means = [values[K]['mean'] for K in KS]
        lo = [values[K]['mean'] - values[K]['ci'][0] for K in KS]
        hi = [values[K]['ci'][1] - values[K]['mean'] for K in KS]
        axes[2].errorbar(KS, means, yerr=[lo, hi], fmt='o-', color=color, capsize=3, label=name)
    axes[2].axhline(0, color='#1a1a19', lw=0.6)
    axes[2].set_xlabel('K')
    axes[2].set_title('paired differences, 95% interval', fontsize=9)
    axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'figures/complexity.png', dpi=160)
    plt.close(fig)


def tables(out, rows, summary):
    f = lambda x, d=4: '—' if x is None or not np.isfinite(x) else f'{x:.{d}f}'
    pct = lambda x: '—' if x is None or not np.isfinite(x) else f'{100 * x:.0f}%'
    ci = lambda r: f"{r['mean']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]"
    d = summary['decision']
    lines = ['# M23 学习 vs 检索 vs 纯优化（自动生成）', '', 'T = 每个 val φ 最短的老师 tf；E 为 planner E；learned 方法为 3 个 seed 的均值。', '']
    for prefix, title in (('K', '按 K'), ('R', '按可分辨峰数（M22 规则，各 K 的 val φ 合并）')):
        lines += [f'## {title}', '', '|组|方法|N|φ|E 均值|E≤0.05|E≤0.055|可行|PGD 前 best|PGD 前均值|平均漏峰|漏峰比例|不同顺序数|',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['group'].startswith(prefix):
                lines.append(f"|{r['group']}|{r['method']}|{r['N']}|{r['phi']}|{f(r['E'])}|{pct(r['E050'])}|{pct(r['E055'])}|{pct(r.get('feasible', 1.0))}|"
                             f"{f(r.get('E_proj_best', np.nan))}|{f(r.get('E_proj_mean', np.nan))}|{f(r['unvisited'], 2)}|{pct(r['missed_share'])}|{f(r.get('distinct_orders', np.nan), 1)}|")
        lines.append('')
    lines += ['## 判读（规则运行前固定）', '', '|K|最好检索|diffusion − 最好检索|学习胜过检索|最好方法|default − 最好方法|纯优化已足够|回归 − diffusion（16 条均值）|',
              '|---:|---|---|---|---|---|---|---|']
    for K in KS:
        lines.append(f"|{K}|{d['retrieval'][K]}|{ci(d['crossing'][K])}|{d['crossing'][K]['learning_beats_retrieval']}|{d['best_method'][K]}|"
                     f"{ci(d['pure_opt'][K])}|{d['pure_opt'][K]['pure_optimisation_suffices']}|{ci(d['multimodal']['per_k'][K])}|")
    lines += ['', f"- 交叉：学习显著胜过检索的 K = {d['crossing_set'] or '无'}",
              f"- 趋势：mean(d_4) − mean(d_1) = {ci(d['trend'])} → 学习的相对优势随复杂度增大：{d['trend']['learning_advantage_grows']}",
              f"- 多模态：mean(m_4) − mean(m_1) = {ci(d['multimodal']['increase'])}，m_4 = {ci(d['multimodal']['K4'])} → 多模态学习的价值随复杂度增大：{d['multimodal']['value_grows']}",
              f"- seed 敏感：{summary['seed_sensitive']}", '',
              '次要（不用于判读）：回归 − diffusion best-of-16：' + '，'.join(f"K{K} {ci(v)}" for K, v in d['multimodal_secondary']['regression_minus_diffusion_best16'].items()),
              '；PGD 前 回归 − diffusion 16 条均值：' + '，'.join(f"K{K} {ci(v)}" for K, v in d['multimodal_secondary']['pre_pgd_regression_minus_diffusion_mean'].items()), '',
              '统一 η 下的排序（低 → 高）与主结果是否一致：']
    for cond in ('eta2', 'eta11'):
        lines.append(f"- {cond}：" + '；'.join(f"K{K} {summary['ranking'][cond][K]}（一致 {summary['same_order_as_main'][cond][K]}）" for K in KS))
    lines.append(f"- main：" + '；'.join(f"K{K} {summary['ranking']['main'][K]}" for K in KS))
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')


def run_all(smoke):
    flag = ['--smoke'] if smoke else []
    for phase, python in (('prep', c.ERG), ('train', c.AI), ('post', c.AI), ('evaluate', c.ERG), ('report', c.ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'comparison.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', required=True, choices=('all', 'prep', 'train', 'post', 'evaluate', 'report'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.phase == 'all':
        run_all(args.smoke)
    else:
        cfg = settings(args.smoke)
        dict(prep=prep, train=train, post=post, evaluate=evaluate, report=report)[args.phase](cfg)
