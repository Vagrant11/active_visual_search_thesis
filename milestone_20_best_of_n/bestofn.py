"""M20：best-of-N——每个 val φ 有 16 个候选时，diffusion 的多样性是否比"最近 16 个邻居"更有价值？
不重训、不跑 ETO、不读 test；沿用 M19 选定的 η_b、K = 50 与"取起点与 K 步中 E 最低一步"规则。

候选（每个 val φ 16 条，最后都是 M15 全约束投影后的可行轨迹）：
  Db：M19 已有的 16 条 diffusion + (b) 样本（η_b = M19 为 diffusion 选定的值），零计算。
  kNN：按 M17 规则（Λ 加权 φ_k 距离）取最近的 16 个不同 train φ（480 个中），每个 φ 取 tf 最短的老师解（再按行号），
       做与 M19 Nb 相同的修正（η_b = M19 为最近邻选定的值，K = 50），第 1 个邻居即 M19 的 N0/Nb。
best-of-N：N ∈ {1, 2, 4, 8, 16}；diffusion 取 sample_id 0…N−1，kNN 取距离最近的前 N 个邻居；按 planner E 取最低者。
主比较：Db-best − kNN-best（N = 16），按 40 个 val φ 配对 bootstrap（10000 次，seed 20261220）。
判读（运行前固定）：区间不含 0 且 Db-best 更低 → 多样性有价值；区间含 0 → 无差别；区间不含 0 且 kNN-best 更低 →
  该设定下查表 + 优化已足够。
复现门槛：kNN 第 1 个邻居的起点行与 M19 N0 相同，修正后的 planner E 与 M19 Nb 逐 φ 相同（≤ 1e-12）。

阶段：run (ai) → evaluate (erg) → report (erg)；all 依次运行。
--smoke：每组 1 个 val φ、4 个邻居、K = 5、N ∈ {1, 2, 4}，输出 smoke/，不作为结果。
"""
from runtime import HERE, ROOT, THREADS, M15, M17, M19
import argparse
import importlib.util
import subprocess
import time
import traceback
import numpy as np
import common as c
from common import K, N, GAMMA, INEQ_TOL, write_json, read_json, write_csv, load_npz, sha256, inventory, check, integrate


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m19 = _load('m19_guidance', M19 / 'guidance.py')
m17 = m19.m17
DATA = M17 / 'results/data.npz'
M19_RESULTS = M19 / 'results'
INPUTS = dict(data=DATA, m19_samples=M19_RESULTS / 'val_samples.npz', m19_results=M19_RESULTS / 'val_results.json',
              m19_tuning=M19_RESULTS / 'tuning.json', m19_basis=M19_RESULTS / 'basis.npz', m19_protocol=M19_RESULTS / 'protocol.json')
BOOT, BOOT_SEED = 10000, 20261220


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'smoke', neighbours=4, steps=5, n_grid=(1, 2, 4), smoke=True)
    return dict(out=HERE / 'results', neighbours=16, steps=50, n_grid=(1, 2, 4, 8, 16), smoke=False)


def neighbours(data, query, k):
    # M17 规则推广到 k 个不同 φ：按 Λ 加权距离对 train φ 排序；每个 φ 取 tf 最短的行（再取行号最小）。
    train = np.flatnonzero(data['split'] == 'train')
    d = np.sum(data['lamk'] * (data['phi_k'][train] - query)**2, axis=1)
    best = {}
    for row, dist in zip(train, d):
        phi = str(data['phi_id'][row])
        key = (dist, data['tf'][row], row)
        if phi not in best or key[1:] < best[phi][1:]:
            best[phi] = key
    ranked = sorted(best.items(), key=lambda item: (item[1][0], item[1][1], item[1][2]))
    return [(phi, int(key[2]), float(key[0])) for phi, key in ranked[:k]]


# ---------------------------------------------------------------- run (ai)
def run(cfg):
    from ergodic_torch import TorchErgodic
    from projection import Projector
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    write_json(out / 'inputs.json', {k: dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)) for k, p in INPUTS.items()})
    chosen = read_json(INPUTS['m19_tuning'])['chosen']
    write_json(out / 'protocol.json', dict(
        question='With 16 candidates per val phi, is diffusion diversity worth more than the 16 nearest teacher solutions?',
        candidates=dict(Db='M19 Db samples (16 per phi; eta_b = %g, K = %d, lowest-E iterate)' % (chosen['eta_b_diffusion'], chosen['K_diffusion']),
                        kNN='16 nearest distinct train phi by the M17 Lambda-weighted rule; shortest-tf teacher solution per phi; '
                            'M19 (b) refinement with eta_b = %g, K = %d, lowest-E iterate; final M15 projection' % (chosen['eta_b_nearest'], cfg['steps'])),
        best_of_n=dict(N=list(cfg['n_grid']), diffusion='sample_id 0..N-1', kNN='nearest N neighbours', selection='lowest planner E'),
        primary='Db-best - kNN-best at N = 16, paired over val phi, bootstrap %d, seed %d, 95%% percentile interval' % (BOOT, BOOT_SEED),
        decision=dict(diversity_valuable='interval excludes 0 and Db-best lower', no_difference='interval contains 0',
                      lookup_enough='interval excludes 0 and kNN-best lower'),
        reproduction='kNN neighbour 1 = M19 N0 start row; its refined planner E equals M19 Nb per phi (<= 1e-12)',
        limitations=['K = 50 is the upper end of the M19 tuning grid', 'best-of-N selects on E, the evaluation metric itself (computable from phi alone)'],
        smoke=cfg['smoke'], test_used=False, eto_solved=False, retrained=False))
    erg = TorchErgodic(load_npz(INPUTS['m19_basis']))
    projector = Projector()
    data = load_npz(DATA)
    m19s = load_npz(INPUTS['m19_samples'])
    n0_row = {str(p): int(r) for p, r, cell in zip(m19s['phi_id'], m19s['nn_row'], m19s['cell']) if cell == 'N0'}
    val_phi = m17.selected_val(data, cfg)
    records, finals = [], []
    for phi in val_phi:
        source = m17.first_row(data, phi, 'val')
        ranked = neighbours(data, data['phi_k'][source], cfg['neighbours'])
        assert ranked[0][1] == n0_row[phi], (phi, ranked[0], n0_row[phi])     # 第 1 个邻居即 M19 的最近邻
        for rank, (nphi, row, dist) in enumerate(ranked, start=1):
            started = time.perf_counter()
            result = projector.project(data['u'][row], data['tf'][row])
            projection = time.perf_counter() - started
            started = time.perf_counter()
            by_k, trace, failed = m19.pgd(erg, projector, result['u'], result['tf'], data['phi_k'][source], chosen['eta_b_nearest'], (cfg['steps'],))
            e, best_u, step = by_k[cfg['steps']]
            records.append(dict(phi_id=phi, source_row=source, rank=rank, neighbour_phi=nphi, neighbour_row=row, distance=dist,
                                tf=float(result['tf']), projection_ok=bool(result['ok']), E_torch=e, pgd_best_step=step, pgd_failed=failed,
                                seconds_projection=projection, seconds_pgd=time.perf_counter() - started))
            finals.append(best_u)
        print(f"run: {phi} {len(ranked)} neighbours, best torch E {min(r['E_torch'] for r in records if r['phi_id'] == phi):.5f}", flush=True)
    np.savez_compressed(out / 'knn_candidates.npz', u=np.asarray(finals), **{k: np.asarray([r[k] for r in records]) for k in records[0]})
    write_csv(out / 'knn_candidates.csv', records)


# ---------------------------------------------------------------- evaluate (erg)
def evaluate(cfg):
    from milestone_3 import planner
    from pipeline import m13_functions
    out = cfg['out']
    with (out / 'evaluation_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    m13 = m13_functions()
    data = load_npz(DATA)
    s = load_npz(out / 'knn_candidates.npz')
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    teacher_tf = {p: float(data['tf'][data['phi_id'] == p].mean()) for p in np.unique(data['phi_id'])}
    nb = {r['phi_id']: r['E'] for r in read_json(INPUTS['m19_results']) if r['cell'] == 'Nb'}
    rows = []
    for i in range(len(s['phi_id'])):
        phi, source, tf = str(s['phi_id'][i]), int(s['source_row'][i]), float(s['tf'][i])
        row = dict(method='kNN', phi_id=phi, rank=int(s['rank'][i]), neighbour_phi=str(s['neighbour_phi'][i]),
                   group=str(data['eval_group'][source]), seconds=float(s['seconds_projection'][i] + s['seconds_pgd'][i]),
                   pgd_best_step=int(s['pgd_best_step'][i]))
        row.update(check(s['u'][i], tf))
        row.update(E=np.nan, mode='', evaluation_error='')
        try:
            xy, _ = integrate(s['u'][i], tf)
            row['E'] = float(metric(planner.get_ck(planner.jnp.array(xy), basis, tf, tf / N), planner.jnp.array(data['phi_k'][source])))
            row['mode'] = m13.mode_at_sigma(xy, tf, data['centers'][source])['mode']
        except Exception:
            row['evaluation_error'] = traceback.format_exc()
        row['tf_ratio'] = tf / teacher_tf[phi]
        if row['rank'] == 1 and not cfg['smoke']:
            assert abs(row['E'] - nb[phi]) <= 1e-12, (phi, row['E'], nb[phi])      # 复现 M19 的 Nb
        rows.append(row)
    write_json(out / 'knn_results.json', rows)
    print(f"evaluate: {len(rows)} kNN candidates, {sum(bool(r['evaluation_error']) for r in rows)} errors", flush=True)


# ---------------------------------------------------------------- report (erg)
def candidates(out, cfg):
    knn = read_json(out / 'knn_results.json')
    phis = sorted({r['phi_id'] for r in knn})
    m19 = read_json(INPUTS['m19_results'])
    db = [dict(r, method='Db', rank=r['sample_id'] + 1, seconds=r['seconds_sampling'] + r['seconds_projection'] + r['seconds_pgd'])
          for r in m19 if r['cell'] == 'Db' and r['kind'] == 'val' and r['phi_id'] in phis and r['sample_id'] < cfg['neighbours']]
    refs = {cell: {r['phi_id']: r for r in m19 if r['cell'] == cell and r['kind'] == 'val' and r['phi_id'] in phis} for cell in ('N0', 'Nb')}
    return db, knn, phis, refs


def best_of(rows, phis, n):
    return {p: min((r for r in rows if r['phi_id'] == p and r['rank'] <= n), key=lambda r: (r['E'], r['rank'])) for p in phis}


def summarize(selected, phis, groups=None):
    sel = [selected[p] for p in phis if groups is None or selected[p]['group'] in groups]
    if not sel:
        return None
    return dict(phi=len(sel), E=float(np.mean([r['E'] for r in sel])), E050=float(np.mean([r['E'] <= GAMMA + INEQ_TOL for r in sel])),
                E055=float(np.mean([r['E'] <= .055 for r in sel])), tf_ratio=float(np.mean([r['tf_ratio'] for r in sel])),
                feasible=float(np.mean([r['dyn_feasible'] for r in sel])), best_rank_mean=float(np.mean([r['rank'] for r in sel])))


def bootstrap(a, b, phis, rng):
    d = np.array([a[p]['E'] - b[p]['E'] for p in phis])
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(BOOT)])
    return dict(mean=float(d.mean()), ci=np.percentile(boots, [2.5, 97.5]).tolist())


def report(cfg):
    out = cfg['out']
    db, knn, phis, refs = candidates(out, cfg)
    groups = dict(all=None, general=('general_1', 'general_2'), symmetric=('symmetric',))
    curves = []
    for n in cfg['n_grid']:
        for method, rows in (('Db', db), ('kNN', knn)):
            selected = best_of(rows, phis, n)
            for g, members in groups.items():
                s = summarize(selected, phis, members)
                if s:
                    curves.append(dict(N=n, method=method, group=g, **s))
    write_csv(out / 'best_of_n.csv', curves)
    n_max = max(cfg['n_grid'])
    db_best, knn_best = best_of(db, phis, n_max), best_of(knn, phis, n_max)
    for cell in ('N0', 'Nb'):
        for p in phis:
            refs[cell][p] = dict(refs[cell][p], rank=1)
    rng = np.random.default_rng(BOOT_SEED)
    pairs = dict(primary=bootstrap(db_best, knn_best, phis, rng), db_minus_nb=bootstrap(db_best, refs['Nb'], phis, rng),
                 knn_minus_nb=bootstrap(knn_best, refs['Nb'], phis, rng))
    ci = pairs['primary']['ci']
    if ci[0] <= 0 <= ci[1]:
        decision = ('no_difference', '无差别')
    elif pairs['primary']['mean'] < 0:
        decision = ('diversity_valuable', '多样性有价值')
    else:
        decision = ('lookup_enough', '该设定下查表 + 优化已足够')
    diversity = []
    for method, rows in (('Db', db), ('kNN', knn)):
        for p in phis:
            modes = {r['mode'] for r in rows if r['phi_id'] == p}
            group = next(r['group'] for r in rows if r['phi_id'] == p)
            diversity.append(dict(method=method, phi_id=p, group=group, distinct_orders=len(modes & {'1→2', '2→1'}),
                                  other_modes=len(modes - {'1→2', '2→1'}), both_orders=bool({'1→2', '2→1'} <= modes)))
    write_csv(out / 'diversity.csv', diversity)
    cost = {method: float(np.mean([sum(r['seconds'] for r in rows if r['phi_id'] == p) for p in phis])) for method, rows in (('Db', db), ('kNN', knn))}
    summary = dict(curves=curves, pairs=pairs, decision=dict(label=decision[0], text=decision[1]) if not cfg['smoke'] else dict(label='smoke'),
                   best=dict(Db=summarize(db_best, phis), kNN=summarize(knn_best, phis), N0=summarize(refs['N0'], phis), Nb=summarize(refs['Nb'], phis)),
                   diversity={m: {g: dict(phi=sum(1 for d in diversity if d['method'] == m and (members is None or d['group'] in members)),
                                          both_orders=sum(d['both_orders'] for d in diversity if d['method'] == m and (members is None or d['group'] in members)))
                                  for g, members in groups.items()} for m in ('Db', 'kNN')},
                   seconds_per_phi_16_candidates=cost)
    write_json(out / 'summary.json', summary)
    figure(out, curves, refs, phis, cfg)
    before = read_json(out / 'protected_before.json')
    after = inventory()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    inputs_ok = all(sha256(ROOT / v['path']) == v['sha256'] for v in read_json(out / 'inputs.json').values())
    write_json(out / 'integrity.json', dict(unchanged=not changed and inputs_ok, protected_files=len(before), changed_paths=changed,
                                            inputs_unchanged=inputs_ok, evaluation_errors=sum(bool(r['evaluation_error']) for r in knn)))
    tables(out, summary, cfg)
    print(f"report: decision {summary['decision']}; integrity unchanged={not changed and inputs_ok}.", flush=True)


def figure(out, curves, refs, phis, cfg):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    (out / 'figures').mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, g in zip(axes, ('all', 'general', 'symmetric')):
        for method, color in (('Db', '#1baf7a'), ('kNN', '#eda100')):
            sel = [r for r in curves if r['method'] == method and r['group'] == g]
            ax.plot([r['N'] for r in sel], [r['E'] for r in sel], 'o-', color=color, label=f'best of N: {method}')
        members = dict(all=None, general=('general_1', 'general_2'), symmetric=('symmetric',))[g]
        for cell, ls in (('N0', ':'), ('Nb', '--')):
            vals = [refs[cell][p]['E'] for p in phis if members is None or refs[cell][p]['group'] in members]
            if vals:
                ax.axhline(np.mean(vals), color='#8a8a85', ls=ls, lw=1, label=cell)
        ax.axhline(GAMMA, color='#c3c2b7', lw=0.6, ls=':')
        ax.set_xscale('log', base=2)
        ax.set_xticks(list(cfg['n_grid']))
        ax.set_xticklabels([str(n) for n in cfg['n_grid']])
        ax.set_xlabel('candidates per φ (N)')
        ax.set_title(f'val, {g}', fontsize=10)
    axes[0].set_ylabel('mean E of the best candidate')
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'figures/best_of_n.png', dpi=160)
    plt.close(fig)


def tables(out, summary, cfg):
    f = lambda x, d=4: '—' if x is None or not np.isfinite(x) else f'{x:.{d}f}'
    pct = lambda x: f'{100 * x:.1f}%'
    lines = ['# M20 best-of-N（自动生成）', '', '## best-of-16 与参照（val）', '',
             '|方法|φ|E 均值|E≤0.05|E≤0.055|被选中的 tf/老师|可行|被选中者的平均序号|', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, s in summary['best'].items():
        lines.append(f"|{name}|{s['phi']}|{f(s['E'])}|{pct(s['E050'])}|{pct(s['E055'])}|{f(s['tf_ratio'], 3)}|{pct(s['feasible'])}|{s['best_rank_mean']:.1f}|")
    p = summary['pairs']
    lines += ['', '|对比（按 φ 配对）|差的均值|95% 区间|', '|---|---:|---|',
              f"|Db-best − kNN-best（主）|{p['primary']['mean']:+.4f}|[{p['primary']['ci'][0]:+.4f}, {p['primary']['ci'][1]:+.4f}]|",
              f"|Db-best − Nb|{p['db_minus_nb']['mean']:+.4f}|[{p['db_minus_nb']['ci'][0]:+.4f}, {p['db_minus_nb']['ci'][1]:+.4f}]|",
              f"|kNN-best − Nb|{p['knn_minus_nb']['mean']:+.4f}|[{p['knn_minus_nb']['ci'][0]:+.4f}, {p['knn_minus_nb']['ci'][1]:+.4f}]|", '']
    if summary['decision'].get('text'):
        lines += [f"**判读（规则运行前固定）：{summary['decision']['text']}。**", '']
    lines += ['## best-of-N 曲线（E 均值）', '', '|N|' + '|'.join(f'{m} {g}' for m in ('Db', 'kNN') for g in ('all', 'general', 'symmetric')) + '|',
              '|---:|' + '---:|' * 6]
    for n in cfg['n_grid']:
        cells = []
        for m in ('Db', 'kNN'):
            for g in ('all', 'general', 'symmetric'):
                r = next((x for x in summary['curves'] if x['N'] == n and x['method'] == m and x['group'] == g), None)
                cells.append(f(r['E']) if r else '—')
        lines.append(f'|{n}|' + '|'.join(cells) + '|')
    lines += ['', '## 16 条候选中的访问顺序', '', '|方法|组|φ|两种顺序都出现的 φ|', '|---|---|---:|---:|']
    for m, by_group in summary['diversity'].items():
        for g, d in by_group.items():
            lines.append(f"|{m}|{g}|{d['phi']}|{d['both_orders']}|")
    lines += ['', '每个 φ 生成并修正 16 条候选的平均耗时：' + '，'.join(f'{m} {s:.1f} s' for m, s in summary['seconds_per_phi_16_candidates'].items()) + '。', '']
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')


def run_all(smoke):
    flag = ['--smoke'] if smoke else []
    for phase, python in (('run', c.AI), ('evaluate', c.ERG), ('report', c.ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'bestofn.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', required=True, choices=('all', 'run', 'evaluate', 'report'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.phase == 'all':
        run_all(args.smoke)
    else:
        cfg = settings(args.smoke)
        dict(run=run, evaluate=evaluate, report=report)[args.phase](cfg)
