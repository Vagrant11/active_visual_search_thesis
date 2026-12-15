"""M21：固定时长的公平对照（给 M15–M20 收尾）。不重训、不跑 ETO、不读 test。

每个 val φ 统一时长 T，三种来源各 16 个候选，都在 T 下修正后取 E 最低者比较：
  Diffusion：M17 n480_r{0,1,2}_u8000 已存的 16 条原始样本（u_raw, tf_raw），三个 seed 分开。
  Prior-kNN：480 个 train φ 中按 M17 的 Λ 加权 φ 距离最近的 16 个不同 φ，各取 tf 最短的老师解（同 M20）。
  TrajRet：1920 条老师轨迹，用 planner get_ck 由积分节点算 c_k，对目标 φ 求 E = Σ λ (c − φ_k)²，取最小的 16 条（按轨迹）。
统一到 T：节点位置不变，u′ = u·(tf/T)²（Euler 下 p = p0 + dt²·M u 不变，v 乘 tf/T）→ T 下 M15 全约束投影 →
  M19 的 (b) PGD（取起点与前 K 步中 E 最低一步）；η：diffusion 用 M19 为 diffusion 选的值，kNN / TrajRet 用为最近邻选的值。
条件：
  main   T = 该 φ 有效老师解中最短的 tf；各来源自己的 η；PGD 100 步，K = 50（主）与 K = 100（次要，事先登记，不下结论）
  sens   T = train 最大 tf；各来源自己的 η；K = 50（敏感性，只作参照）
  eta2 / eta11  T = 最短老师 tf；所有来源统一用 diffusion / 最近邻的 η；K = 50（次要检查：排序是否与主结果一致）。
         与 main 相同的计算（eta2 中的 diffusion、eta11 中的 kNN / TrajRet）直接取 main 的 K = 50：PGD 记录"截至第 K 步最低"，
         100 步轨迹的前 50 步与单独跑 50 步相同。
  gate   复现门槛：T = 候选自身 tf（缩放系数 1.0，u 逐位不变），kNN 第 1 个邻居须与 M19 的 Nb 一致（planner E ≤ 1e-12）。
判读（main，K = 50，N = 16，40 个 φ 配对 bootstrap 10000 次，seed 20261221）：
  最好的检索方法 = kNN-best 与 TrajRet-best 中 E 均值较低者；Diffusion-best = 三个 seed 的 best 在每个 φ 上取均值。
  Diffusion-best − 最好检索的区间含 0 → 固定时长后 diffusion 与检索无差别；不含 0 且检索更低 → M20 结论在公平时长下成立；
  不含 0 且 diffusion 更低 → M20 的劣势来自时长混杂。三个 seed 各按同一规则判读，若与均值的判读不一致 → seed 敏感。

阶段：prep (erg) → run (ai，6 进程) → evaluate (erg) → report (erg)；all 依次运行。
--smoke：每组 1 个 val φ、每种来源 4 个候选、K = 5 / 10、2 进程（门槛仍用 K = 50），输出 smoke/。
"""
import sys
from pathlib import Path
# spawn 的 worker 继承父进程的 sys.path（M15 在前）；先放回本目录，确保导入的是 M21 的 runtime。
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import HERE, ROOT, THREADS, M15, M17, M19, M20
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os
import subprocess
import time
import traceback
import numpy as np
import common as c
from common import K, N, GAMMA, INEQ_TOL, write_json, read_json, write_csv, load_npz, sha256, inventory, check, integrate, split_output


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m20 = _load('m20_bestofn', M20 / 'bestofn.py')
m19 = m20.m19
m17 = m20.m17
DATA = M17 / 'results/data.npz'
SEEDS = (0, 1, 2)
MODEL_SAMPLES = {r: M17 / f'results/n480_r{r}_u8000/samples.npz' for r in SEEDS}
M19_RESULTS = M19 / 'results'
INPUTS = dict(data=DATA, m19_tuning=M19_RESULTS / 'tuning.json', m19_basis=M19_RESULTS / 'basis.npz',
              m19_samples=M19_RESULTS / 'val_samples.npz', m19_results=M19_RESULTS / 'val_results.json',
              m15_distance=M15 / 'distance_analysis/results.json', **{f'm17_r{r}_samples': p for r, p in MODEL_SAMPLES.items()})
SOURCES = ('diffusion', 'kNN', 'TrajRet')
BOOT, BOOT_SEED = 10000, 20261221


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'smoke', candidates=4, n_grid=(1, 2, 4), k_main=5, k_second=10, workers=2, smoke=True)
    return dict(out=HERE / 'results', candidates=16, n_grid=(1, 2, 4, 8, 16), k_main=50, k_second=100, workers=6, smoke=False)


def etas():
    chosen = read_json(INPUTS['m19_tuning'])['chosen']
    return dict(diffusion=chosen['eta_b_diffusion'], nearest=chosen['eta_b_nearest'])


# ---------------------------------------------------------------- prep (erg)
def prep(cfg):
    from milestone_3 import planner
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    write_json(out / 'inputs.json', {k: dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)) for k, p in INPUTS.items()})
    data = load_npz(DATA)
    train = np.flatnonzero(data['split'] == 'train')
    t_sens = float(data['tf'][train].max())
    eta = etas()
    write_json(out / 'protocol.json', dict(
        question='Fixed-duration comparison of diffusion, prior-kNN and trajectory retrieval (closes M15-M20)',
        rescale="positions kept: u' = u (tf/T)^2; then M15 full-constraint projection at T; then M19 (b) PGD (lowest-E iterate)",
        candidates=dict(diffusion='M17 n480_r{0,1,2}_u8000 stored raw val samples (u_raw, tf_raw), sample_id 0..15, seeds separately',
                        kNN='16 nearest distinct train phi by the M17 Lambda-weighted rule, shortest-tf teacher solution each (as M20)',
                        TrajRet='16 lowest-E train teacher trajectories for the target phi (E from planner get_ck on integrated nodes; by trajectory)'),
        eta=dict(diffusion=eta['diffusion'], kNN=eta['nearest'], TrajRet=eta['nearest']),
        conditions=dict(main=f'T = shortest valid teacher tf of the phi; per-source eta; K = {cfg["k_main"]} (primary) and {cfg["k_second"]} (secondary)',
                        sens=f'T = train max tf ({t_sens:.4f} s); per-source eta; K = {cfg["k_main"]}; reference only',
                        eta2=f'T = shortest teacher tf; eta = {eta["diffusion"]:.4g} for all sources; K = {cfg["k_main"]}; secondary',
                        eta11=f'T = shortest teacher tf; eta = {eta["nearest"]:.4g} for all sources; K = {cfg["k_main"]}; secondary',
                        reuse='eta2 diffusion and eta11 kNN/TrajRet are identical to main K = %d (PGD best-so-far prefix) and are taken from main' % cfg['k_main']),
        best_of_n=dict(N=list(cfg['n_grid']), diffusion='sample_id 0..N-1', kNN='nearest N', TrajRet='lowest retrieval E first'),
        decision=dict(best_retrieval='kNN-best or TrajRet-best, whichever has the lower main K=%d mean E' % cfg['k_main'],
                      diffusion_best='per phi, mean over the three seeds of the best-of-16 E',
                      interval='paired bootstrap over val phi, %d resamples, seed %d, 95%% percentile' % (BOOT, BOOT_SEED),
                      contains_0='no difference after fixing duration', retrieval_lower='M20 conclusion holds at fair duration: retrieval + optimisation is enough',
                      diffusion_lower='M20 disadvantage came from duration confounding', seeds='per-seed verdict differs from the seed-mean verdict -> seed sensitive'),
        secondary='K = 100 (main T); T = train max tf; unified eta rankings -- none used for the verdict',
        reproduction='T = own tf (factor 1.0): kNN neighbour 1 must equal M19 Nb (planner E <= 1e-12); run also stops if refined u differs by > 1e-9',
        incident=('first formal run stopped at the gate (u differed from M19 Nb by 1.08e-8): the first solve on a freshly built cvxpy problem '
                  'takes a different numerical path; each worker now makes one fixed dummy solve at start-up, after which results are '
                  'independent of solve order and match M19 Nb bitwise. Method, eta, K and gates unchanged.'),
        smoke=cfg['smoke'], test_used=False, eto_solved=False, retrained=False))
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    lamk = np.asarray(metric.lamk)
    ck = np.array([np.asarray(planner.get_ck(planner.jnp.array(integrate(data['u'][r], data['tf'][r])[0]), basis, float(data['tf'][r]),
                                             float(data['tf'][r]) / N)) for r in train])
    phis = m17.selected_val(data, cfg)
    candidates = []
    for phi in phis:
        source = m17.first_row(data, phi, 'val')
        rows_val = np.flatnonzero((data['phi_id'] == phi) & (data['split'] == 'val'))
        energies = np.sum(lamk * (ck - data['phi_k'][source])**2, axis=1)
        order = np.lexsort((train, energies))[:cfg['candidates']]
        for j in (order[0], order[-1]):    # 检索 E 与 planner ErgodicMetric 一致
            assert abs(float(metric(planner.jnp.array(ck[j]), planner.jnp.array(data['phi_k'][source]))) - energies[j]) <= 1e-12
        ranked = m20.neighbours(data, data['phi_k'][source], cfg['candidates'])
        candidates.append(dict(phi_id=phi, source_row=source, group=str(data['eval_group'][source]), T_min=float(data['tf'][rows_val].min()),
                               teacher_tf_mean=float(data['tf'][rows_val].mean()), knn_rows=[r for _, r, _ in ranked],
                               trajret_rows=[int(train[j]) for j in order], trajret_E=[float(energies[j]) for j in order]))
    write_json(out / 'candidates.json', dict(T_sens=t_sens, phis=candidates))
    print(f'prep: {len(candidates)} val phi; T_sens = {t_sens:.4f} s; candidates per source {cfg["candidates"]}.', flush=True)


# ---------------------------------------------------------------- run (ai, parallel)
_WORKER = {}


def _init_worker(basis_path):
    import torch
    from ergodic_torch import TorchErgodic
    from projection import Projector
    torch.set_num_threads(1)
    _WORKER['erg'] = TorchErgodic(load_npz(basis_path))
    _WORKER['projector'] = Projector()
    # 新建的 cvxpy 问题第一次求解走另一条数值路径（≈1e-10 的差异，经 PGD 放大到 1e-8–1e-6）；
    # 先做一次固定的空求解，之后的结果与求解顺序无关，并与 M19 逐位一致（第一次正式运行的门槛失败即由此引起）。
    _WORKER['projector'].solve(np.zeros((K, 2)), 5.0)


def _task(task):
    erg, projector = _WORKER['erg'], _WORKER['projector']
    started = time.perf_counter()
    u0, tf0, T, phi_k = np.asarray(task['u0'], dtype=float), float(task['tf0']), float(task['T']), np.asarray(task['phi_k'])
    out = dict(key=task['key'])
    try:
        scaled = u0 * (tf0 / T)**2
        out['E_raw'] = erg.value(u0, tf0, phi_k)
        out['E_scaled'] = erg.value(scaled, T, phi_k)
        result = projector.project(scaled, T)
        out.update(projection_ok=bool(result['ok']), projection_factor=float(result['factor']), projection_status=result['final_status'])
        if not result['ok'] or result['factor'] != 1.0:
            raise RuntimeError(f"projection at T failed or changed tf: {result['final_status']} factor {result['factor']}")
        out['E_proj'] = erg.value(result['u'], T, phi_k)
        by_k, trace, failed = m19.pgd(erg, projector, result['u'], T, phi_k, float(task['eta']), tuple(task['ks']))
        out.update(pgd_failed=bool(failed), pgd_steps=len(trace) - 1,
                   final={k: dict(E=float(v[0]), u=np.asarray(v[1]), step=int(v[2])) for k, v in by_k.items()})
        out['error'] = ''
    except Exception:
        out['error'] = traceback.format_exc()
    out['seconds'] = time.perf_counter() - started
    return out


def build_tasks(cfg, data, cand, eta, condition):
    tasks = []
    k_list = (cfg['k_main'], cfg['k_second']) if condition == 'main' else (cfg['k_main'],)
    samples = {r: load_npz(MODEL_SAMPLES[r]) for r in SEEDS}
    for entry in cand['phis']:
        phi, source = entry['phi_id'], entry['source_row']
        T = entry['T_min'] if condition in ('main', 'eta2', 'eta11') else cand['T_sens']
        phi_k = data['phi_k'][source]
        sources = dict(main=SOURCES, sens=SOURCES, eta2=('kNN', 'TrajRet'), eta11=('diffusion',))[condition]
        eta_for = lambda src: dict(main=eta['diffusion'] if src == 'diffusion' else eta['nearest'], sens=eta['diffusion'] if src == 'diffusion' else eta['nearest'],
                                   eta2=eta['diffusion'], eta11=eta['nearest'])[condition]
        if 'diffusion' in sources:
            for r in SEEDS:
                s = samples[r]
                for i in np.flatnonzero((s['kind'] == 'val') & (s['phi_id'] == phi) & (s['sample_id'] < cfg['candidates'])):
                    u, tf = split_output(s['values'][i])
                    tasks.append(dict(key=(condition, 'diffusion', r, phi, int(s['sample_id'][i]) + 1), u0=u, tf0=tf, T=T, phi_k=phi_k,
                                      eta=eta_for('diffusion'), ks=k_list))
        for src, rows in (('kNN', entry['knn_rows']), ('TrajRet', entry['trajret_rows'])):
            if src in sources:
                for rank, row in enumerate(rows, start=1):
                    tasks.append(dict(key=(condition, src, -1, phi, rank), u0=data['u'][row], tf0=float(data['tf'][row]), T=T, phi_k=phi_k,
                                      eta=eta_for(src), ks=k_list, row=row))
    return tasks


def run(cfg):
    out = cfg['out']
    with (out / 'run_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    data = load_npz(DATA)
    cand = read_json(out / 'candidates.json')
    eta = etas()
    os.environ['M21_THREADS'] = '1'
    # 复现门槛先跑：T = 自身 tf，kNN 第 1 个邻居 = M19 Nb。
    gate = [dict(key=('gate', 'kNN', -1, e['phi_id'], 1), u0=data['u'][e['knn_rows'][0]], tf0=float(data['tf'][e['knn_rows'][0]]),
                 T=float(data['tf'][e['knn_rows'][0]]), phi_k=data['phi_k'][e['source_row']], eta=eta['nearest'], ks=(50,), row=e['knn_rows'][0])
            for e in cand['phis']]
    tasks = {'gate': gate, **{cond: build_tasks(cfg, data, cand, eta, cond) for cond in ('main', 'sens', 'eta2', 'eta11')}}
    m19s = load_npz(INPUTS['m19_samples'])
    nb_u = {str(p): u for p, u, cell in zip(m19s['phi_id'], m19s['u'], m19s['cell']) if cell == 'Nb'}
    summary = {}
    with ProcessPoolExecutor(max_workers=cfg['workers'], initializer=_init_worker, initargs=(str(INPUTS['m19_basis']),)) as pool:
        for cond in ('gate', 'main', 'sens', 'eta2', 'eta11'):
            started = time.perf_counter()
            results = list(pool.map(_task, tasks[cond], chunksize=4))
            errors = [r for r in results if r['error']]
            assert not errors, errors[0]['error']
            if cond == 'gate':
                diff = max(float(np.abs(r['final'][50]['u'] - nb_u[r['key'][3]]).max()) for r in results)
                summary['gate_max_abs_u_difference_vs_m19_nb'] = diff
                assert diff <= 1e-9, f'gate: refined u differs from M19 Nb by {diff}'
            save(out, cond, tasks[cond], results)
            summary[cond] = dict(tasks=len(results), seconds=time.perf_counter() - started)
            print(f"run: {cond} {len(results)} candidates in {summary[cond]['seconds']:.0f} s", flush=True)
    write_json(out / 'run.json', dict(summary, workers=cfg['workers'], eta=eta))


def save(out, cond, tasks, results):
    meta = []
    finals = {}
    for task, r in zip(tasks, results):
        condition, source, seed, phi, rank = task['key']
        meta.append(dict(condition=condition, source=source, seed=seed, phi_id=phi, rank=rank, row=task.get('row', -1), tf0=float(task['tf0']),
                         T=float(task['T']), eta=float(task['eta']), E_raw=r['E_raw'], E_scaled=r['E_scaled'], E_proj=r['E_proj'],
                         pgd_failed=r['pgd_failed'], seconds=r['seconds'],
                         **{f'E_torch_K{k}': v['E'] for k, v in r['final'].items()}, **{f'best_step_K{k}': v['step'] for k, v in r['final'].items()}))
        for k, v in r['final'].items():
            finals.setdefault(k, []).append(v['u'])
    np.savez_compressed(out / f'{cond}.npz', **{f'u_K{k}': np.asarray(v) for k, v in finals.items()},
                        **{k: np.asarray([m[k] for m in meta]) for k in meta[0]})


# ---------------------------------------------------------------- evaluate (erg)
def evaluate(cfg):
    from milestone_3 import planner
    from pipeline import m13_functions
    out = cfg['out']
    with (out / 'evaluation_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    m13 = m13_functions()
    data = load_npz(DATA)
    cand = {e['phi_id']: e for e in read_json(out / 'candidates.json')['phis']}
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    nb = {r['phi_id']: r['E'] for r in read_json(INPUTS['m19_results']) if r['cell'] == 'Nb'}
    for cond in ('gate', 'main', 'sens', 'eta2', 'eta11'):
        s = load_npz(out / f'{cond}.npz')
        ks = sorted(int(k[3:]) for k in s if k.startswith('u_K'))
        rows = []
        for i in range(len(s['phi_id'])):
            phi = str(s['phi_id'][i])
            entry = cand[phi]
            T = float(s['T'][i])
            for k in ks:
                u = s[f'u_K{k}'][i]
                row = dict(condition=cond, K=k, source=str(s['source'][i]), seed=int(s['seed'][i]), phi_id=phi, rank=int(s['rank'][i]),
                           group=entry['group'], T=T, tf_ratio=T / entry['teacher_tf_mean'], E_raw=float(s['E_raw'][i]), E_proj=float(s['E_proj'][i]),
                           best_step=int(s[f'best_step_K{k}'][i]), seconds=float(s['seconds'][i]))
                row.update(check(u, T))
                xy, _ = integrate(u, T)
                row['E'] = float(metric(planner.get_ck(planner.jnp.array(xy), basis, T, T / N), planner.jnp.array(data['phi_k'][entry['source_row']])))
                row['mode'] = m13.mode_at_sigma(xy, T, data['centers'][entry['source_row']])['mode'] if (cond == 'main' and k == cfg['k_main']) else ''
                row['E_le_050'] = bool(row['E'] <= GAMMA + INEQ_TOL)
                row['E_le_055'] = bool(row['E'] <= .055)
                if cond == 'gate':
                    assert abs(row['E'] - nb[phi]) <= 1e-12, (phi, row['E'], nb[phi])        # 复现 M19 的 Nb
                rows.append(row)
        write_json(out / f'{cond}_results.json', rows)
        print(f"evaluate: {cond} {len(rows)} rows; infeasible {sum(not r['dyn_feasible'] for r in rows)}", flush=True)


# ---------------------------------------------------------------- report (erg)
def load_rows(out, cond, k):
    return [r for r in read_json(out / f'{cond}_results.json') if r['K'] == k]


def best_of(rows, n):
    best = {}
    for r in rows:
        if r['rank'] <= n:
            key = (r['source'], r['seed'], r['phi_id'])
            if key not in best or (r['E'], r['rank']) < (best[key]['E'], best[key]['rank']):
                best[key] = r
    return best


def table_of(best, phis):
    # 每种来源每个 φ 的 best；diffusion 另给三个 seed 的均值（每 φ 平均）。
    out = {}
    for (source, seed, phi), r in best.items():
        name = source if source != 'diffusion' else f'diffusion_r{seed}'
        out.setdefault(name, {})[phi] = r
    seeds = [f'diffusion_r{s}' for s in SEEDS if f'diffusion_r{s}' in out]
    if seeds:
        out['diffusion_mean'] = {p: dict(E=float(np.mean([out[s][p]['E'] for s in seeds])),
                                         E_le_050=float(np.mean([out[s][p]['E_le_050'] for s in seeds])),
                                         E_le_055=float(np.mean([out[s][p]['E_le_055'] for s in seeds])),
                                         dyn_feasible=float(np.mean([out[s][p]['dyn_feasible'] for s in seeds])),
                                         tf_ratio=out[seeds[0]][p]['tf_ratio'], group=out[seeds[0]][p]['group'],
                                         E_raw=float(np.mean([out[s][p]['E_raw'] for s in seeds])),
                                         E_proj=float(np.mean([out[s][p]['E_proj'] for s in seeds]))) for p in phis}
    return out


def stats(table, phis, groups=None):
    sel = [table[p] for p in phis if p in table and (groups is None or table[p]['group'] in groups)]
    if not sel:
        return None
    return dict(phi=len(sel), E=float(np.mean([r['E'] for r in sel])), E050=float(np.mean([r['E_le_050'] for r in sel])),
                E055=float(np.mean([r['E_le_055'] for r in sel])), feasible=float(np.mean([r['dyn_feasible'] for r in sel])),
                tf_ratio=float(np.mean([r['tf_ratio'] for r in sel])), E_raw=float(np.mean([r['E_raw'] for r in sel])),
                E_proj=float(np.mean([r['E_proj'] for r in sel])))


def bootstrap(a, b, phis, rng):
    d = np.array([a[p]['E'] - b[p]['E'] for p in phis])
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(BOOT)])
    return dict(mean=float(d.mean()), ci=np.percentile(boots, [2.5, 97.5]).tolist())


def verdict(pair):
    lo, hi = pair['ci']
    if lo <= 0 <= hi:
        return 'no_difference'
    return 'diffusion_lower' if pair['mean'] < 0 else 'retrieval_lower'


VERDICT_TEXT = dict(no_difference='固定时长后 diffusion 与检索无差别', retrieval_lower='M20 结论在公平时长下成立：该设定下检索 + 优化足够',
                    diffusion_lower='M20 的劣势来自时长混杂')
GROUPS = dict(all=None, general=('general_1', 'general_2'), symmetric=('symmetric',))


def report(cfg):
    out = cfg['out']
    cand = read_json(out / 'candidates.json')
    phis = [e['phi_id'] for e in cand['phis']]
    n_max, k_main = max(cfg['n_grid']), cfg['k_main']
    main = load_rows(out, 'main', k_main)
    curves = []
    for n in cfg['n_grid']:
        table = table_of(best_of(main, n), phis)
        for name, t in table.items():
            for g, members in GROUPS.items():
                s = stats(t, phis, members)
                if s:
                    curves.append(dict(N=n, source=name, group=g, **s))
    best = table_of(best_of(main, n_max), phis)
    rng = np.random.default_rng(BOOT_SEED)
    retrieval = min(('kNN', 'TrajRet'), key=lambda name: stats(best[name], phis)['E'])
    pairs = dict(diffusion_vs_kNN=bootstrap(best['diffusion_mean'], best['kNN'], phis, rng),
                 diffusion_vs_TrajRet=bootstrap(best['diffusion_mean'], best['TrajRet'], phis, rng),
                 kNN_vs_TrajRet=bootstrap(best['kNN'], best['TrajRet'], phis, rng),
                 **{f'diffusion_r{s}_vs_{retrieval}': bootstrap(best[f'diffusion_r{s}'], best[retrieval], phis, rng) for s in SEEDS})
    primary = pairs[f'diffusion_vs_{retrieval}']
    seed_verdicts = {s: verdict(pairs[f'diffusion_r{s}_vs_{retrieval}']) for s in SEEDS}
    decision = dict(best_retrieval=retrieval, primary=primary, verdict=verdict(primary), text=VERDICT_TEXT[verdict(primary)],
                    seed_verdicts=seed_verdicts, seed_sensitive=any(v != verdict(primary) for v in seed_verdicts.values()))
    # 三阶段 E：全部候选（每 φ 平均后对 φ 平均）与 best-of-16。
    stages = []
    for name, filt in (('diffusion_mean', lambda r: r['source'] == 'diffusion'), ('kNN', lambda r: r['source'] == 'kNN'),
                       ('TrajRet', lambda r: r['source'] == 'TrajRet')):
        sel = [r for r in main if filt(r)]
        per = lambda key: float(np.mean([np.mean([r[key] for r in sel if r['phi_id'] == p]) for p in phis]))
        stages.append(dict(source=name, all_E_raw=per('E_raw'), all_E_proj=per('E_proj'), all_E_final=per('E'),
                           best_E_raw=stats(best[name], phis)['E_raw'], best_E_proj=stats(best[name], phis)['E_proj'], best_E_final=stats(best[name], phis)['E']))
    # 访问顺序多样性（main，K 主）。
    diversity = []
    for source, seed in [('diffusion', s) for s in SEEDS] + [('kNN', -1), ('TrajRet', -1)]:
        for g, members in GROUPS.items():
            count = 0
            total = 0
            for p in phis:
                rows = [r for r in main if r['source'] == source and r['seed'] == seed and r['phi_id'] == p]
                if rows and (members is None or rows[0]['group'] in members):
                    total += 1
                    count += {'1→2', '2→1'} <= {r['mode'] for r in rows}
            diversity.append(dict(source=source if seed < 0 else f'diffusion_r{seed}', group=g, phi=total, both_orders=count))
    # diffusion 赢的 φ 及其特征。
    distance = {r['phi_id']: r for r in read_json(INPUTS['m15_distance'])['per_phi']}
    wins = []
    for p in phis:
        margin = best['diffusion_mean'][p]['E'] - best[retrieval][p]['E']
        d = distance.get(p, {})
        wins.append(dict(phi_id=p, group=best[retrieval][p]['group'], diffusion_best=best['diffusion_mean'][p]['E'], retrieval_best=best[retrieval][p]['E'],
                         margin=margin, diffusion_wins=bool(margin < 0), peak_distance=d.get('peak_distance'), d_z=d.get('d_z'),
                         boundary_distance=d.get('boundary_distance'), diagonal_sides=d.get('diagonal_sides')))
    write_csv(out / 'per_phi_wins.csv', wins)
    # 次要结果。
    secondary = {}
    k2 = load_rows(out, 'main', cfg['k_second'])
    t2 = table_of(best_of(k2, n_max), phis)
    secondary['main_K%d' % cfg['k_second']] = {name: stats(t, phis) for name, t in t2.items()}
    ts = table_of(best_of(load_rows(out, 'sens', k_main), n_max), phis)
    secondary['sens_T%.3f' % cand['T_sens']] = {name: stats(t, phis) for name, t in ts.items()}
    order = lambda t: sorted(['diffusion_mean', 'kNN', 'TrajRet'], key=lambda name: stats(t[name], phis)['E'])
    main_order = order(best)
    for cond, reuse in (('eta2', 'diffusion'), ('eta11', 'retrieval')):
        rows = load_rows(out, cond, k_main) + [r for r in main if (r['source'] == 'diffusion') == (reuse == 'diffusion')]
        t = table_of(best_of(rows, n_max), phis)
        secondary[cond] = dict(stats={name: stats(t[name], phis) for name in ('diffusion_mean', 'kNN', 'TrajRet')}, order=order(t),
                               same_order_as_main=order(t) == main_order)
    secondary['main_order'] = main_order
    summary = dict(curves=curves, best={name: stats(t, phis) for name, t in best.items()}, pairs=pairs, decision=decision if not cfg['smoke'] else dict(note='smoke', **decision),
                   stages=stages, diversity=diversity, wins=dict(count=sum(w['diffusion_wins'] for w in wins), phi=len(wins)), secondary=secondary,
                   T=dict(main_T_over_teacher_mean=float(np.mean([e['T_min'] / e['teacher_tf_mean'] for e in cand['phis']])), sens=cand['T_sens']))
    write_json(out / 'summary.json', summary)
    write_csv(out / 'best_of_n.csv', curves)
    figures(out, curves, stages, cfg)
    before = read_json(out / 'protected_before.json')
    after = inventory()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    inputs_ok = all(sha256(ROOT / v['path']) == v['sha256'] for v in read_json(out / 'inputs.json').values())
    infeasible = sum(not r['dyn_feasible'] for cond in ('gate', 'main', 'sens', 'eta2', 'eta11') for r in read_json(out / f'{cond}_results.json'))
    write_json(out / 'integrity.json', dict(unchanged=not changed and inputs_ok, protected_files=len(before), changed_paths=changed,
                                            inputs_unchanged=inputs_ok, infeasible_finals=infeasible))
    tables(out, summary, wins, cfg)
    print(f"report: verdict {decision['verdict']} (best retrieval {retrieval}); seed sensitive {decision['seed_sensitive']}; "
          f"integrity unchanged={not changed and inputs_ok}.", flush=True)


def figures(out, curves, stages, cfg):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    (out / 'figures').mkdir(exist_ok=True)
    colors = dict(diffusion_mean='#1baf7a', diffusion_r0='#1baf7a', diffusion_r1='#1baf7a', diffusion_r2='#1baf7a', kNN='#eda100', TrajRet='#6250d6')
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), gridspec_kw=dict(width_ratios=(1, 1, 1, 0.9)))
    for ax, g in zip(axes[:3], ('all', 'general', 'symmetric')):
        for name in ('diffusion_r0', 'diffusion_r1', 'diffusion_r2', 'diffusion_mean', 'kNN', 'TrajRet'):
            sel = [r for r in curves if r['source'] == name and r['group'] == g]
            if sel:
                faint = name.startswith('diffusion_r')
                ax.plot([r['N'] for r in sel], [r['E'] for r in sel], 'o-' if not faint else '-', color=colors[name], lw=0.8 if faint else 1.8,
                        alpha=0.35 if faint else 1, ms=4, label=None if faint else name)
        ax.axhline(GAMMA, color='#8a8a85', lw=0.6, ls=':')
        ax.set_xscale('log', base=2)
        ax.set_xticks(list(cfg['n_grid']))
        ax.set_xticklabels([str(n) for n in cfg['n_grid']])
        ax.set_xlabel('candidates per φ (N)')
        ax.set_title(f'fixed T = shortest teacher tf, {g}', fontsize=9)
    axes[0].set_ylabel('mean E of the best candidate')
    axes[0].legend(frameon=False, fontsize=8)
    x = np.arange(len(stages))
    for j, (key, label) in enumerate((('all_E_raw', 'before projection'), ('all_E_proj', 'after projection at T'), ('all_E_final', 'after PGD'))):
        axes[3].bar(x + (j - 1) * 0.27, [s[key] for s in stages], 0.27, label=label)
    axes[3].set_xticks(x)
    axes[3].set_xticklabels([s['source'] for s in stages], fontsize=8)
    axes[3].set_title('mean E over all 16 candidates', fontsize=9)
    axes[3].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'figures/fixed_T.png', dpi=160)
    plt.close(fig)


def tables(out, summary, wins, cfg):
    f = lambda x, d=4: '—' if x is None or not np.isfinite(x) else f'{x:.{d}f}'
    pct = lambda x: f'{100 * x:.1f}%'
    d = summary['decision']
    lines = ['# M21 固定时长对照（自动生成）', '',
             f"主设定 T = 每个 φ 最短的老师 tf（平均为老师 tf 均值的 {summary['T']['main_T_over_teacher_mean']:.3f} 倍），K = {cfg['k_main']}。", '',
             '## best-of-16（主设定）', '', '|来源|E 均值|E≤0.05|E≤0.055|可行|投影前 E|投影后 E|', '|---|---:|---:|---:|---:|---:|---:|']
    for name, s in summary['best'].items():
        lines.append(f"|{name}|{f(s['E'])}|{pct(s['E050'])}|{pct(s['E055'])}|{pct(s['feasible'])}|{f(s['E_raw'])}|{f(s['E_proj'])}|")
    lines += ['', '|配对比较（N = 16）|差的均值|95% 区间|', '|---|---:|---|']
    for name, p in summary['pairs'].items():
        lines.append(f"|{name}|{p['mean']:+.4f}|[{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}]|")
    lines += ['', f"最好的检索方法：{d['best_retrieval']}。各 seed 判读：{d['seed_verdicts']}；seed 敏感：{d['seed_sensitive']}。", '',
              f"**判读（规则运行前固定）：{d['text']}。**", '', '## best-of-N 曲线（全部 val，E 均值）', '',
              '|N|' + '|'.join(['diffusion_mean', 'diffusion_r0', 'diffusion_r1', 'diffusion_r2', 'kNN', 'TrajRet']) + '|', '|---:|' + '---:|' * 6]
    for n in cfg['n_grid']:
        cells = [next((f(r['E']) for r in summary['curves'] if r['N'] == n and r['source'] == name and r['group'] == 'all'), '—')
                 for name in ('diffusion_mean', 'diffusion_r0', 'diffusion_r1', 'diffusion_r2', 'kNN', 'TrajRet')]
        lines.append(f'|{n}|' + '|'.join(cells) + '|')
    lines += ['', '## 三阶段 E（主设定）', '', '|来源|全部候选：投影前|投影后|PGD 后|best：投影前|投影后|PGD 后|', '|---|---:|---:|---:|---:|---:|---:|']
    for s in summary['stages']:
        lines.append(f"|{s['source']}|{f(s['all_E_raw'])}|{f(s['all_E_proj'])}|{f(s['all_E_final'])}|{f(s['best_E_raw'])}|{f(s['best_E_proj'])}|{f(s['best_E_final'])}|")
    lines += ['', '## 16 个候选中两种访问顺序都出现的 φ', '', '|来源|全部|一般|对称|', '|---|---:|---:|---:|']
    for source in sorted({x['source'] for x in summary['diversity']}):
        cell = {x['group']: f"{x['both_orders']}/{x['phi']}" for x in summary['diversity'] if x['source'] == source}
        lines.append(f"|{source}|{cell.get('all')}|{cell.get('general')}|{cell.get('symmetric')}|")
    won = [w for w in wins if w['diffusion_wins']]
    lost = [w for w in wins if not w['diffusion_wins']]
    med = lambda rows, key: f(float(np.median([r[key] for r in rows if r[key] is not None])), 3) if any(r[key] is not None for r in rows) else '—'
    lines += ['', f"## diffusion（三 seed 均值）赢最好检索方法的 φ：{len(won)}/{len(wins)}", '',
              '|φ|组|diffusion best|检索 best|差|峰间距|d_z|两峰与 y=x|', '|---|---|---:|---:|---:|---:|---:|---|']
    for w in sorted(won, key=lambda w: w['margin']):
        lines.append(f"|{w['phi_id']}|{w['group']}|{f(w['diffusion_best'])}|{f(w['retrieval_best'])}|{w['margin']:+.4f}|{f(w['peak_distance'], 3)}|{f(w['d_z'], 2)}|{w['diagonal_sides']}|")
    lines += ['', f"中位数（赢 / 输）：峰间距 {med(won, 'peak_distance')} / {med(lost, 'peak_distance')}；d_z {med(won, 'd_z')} / {med(lost, 'd_z')}；"
              f"对称 φ 占比 {sum(w['group'] == 'symmetric' for w in won)}/{len(won)} 对 {sum(w['group'] == 'symmetric' for w in lost)}/{len(lost)}。", '',
              '## 次要结果（事先登记，不用于判读）', '']
    sec = summary['secondary']
    for key in [k for k in sec if k.startswith('main_K') or k.startswith('sens_T')]:
        lines.append(f"- {key}：" + '，'.join(f"{name} {f(s['E'])}" for name, s in sec[key].items() if name in ('diffusion_mean', 'kNN', 'TrajRet')))
    for cond in ('eta2', 'eta11'):
        lines.append(f"- {cond}：" + '，'.join(f"{name} {f(s['E'])}" for name, s in sec[cond]['stats'].items())
                     + f"；排序 {sec[cond]['order']}，与主结果 {sec['main_order']} 一致：{sec[cond]['same_order_as_main']}")
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')


def run_all(smoke):
    flag = ['--smoke'] if smoke else []
    for phase, python in (('prep', c.ERG), ('run', c.AI), ('evaluate', c.ERG), ('report', c.ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'fixedT.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', required=True, choices=('all', 'prep', 'run', 'evaluate', 'report'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.phase == 'all':
        run_all(args.smoke)
    else:
        cfg = settings(args.smoke)
        dict(prep=prep, run=run, evaluate=evaluate, report=report)[args.phase](cfg)
