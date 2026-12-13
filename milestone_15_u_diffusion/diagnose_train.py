"""M15 诊断：train φ 与 val φ 上的 E 差距来自泛化还是模型本身。

同一个 u-diffusion（results/u_diffusion.pt，不重训）在 40 个随机 train φ 上采样（每 φ 16 条，seed 规则同 val），
做与 M15 完全相同的投影和评测，再与 results/ 中的 val 结果并列。不读 test。

主对比：train 40 个 φ（全是一般 φ）vs val 30 个一般 φ；按老师模态数（1 种 / 2 种）分开再看一遍。对称 φ 只在 val 中存在，单独列出。
超额 E = E − 0.05；比例 = train 超额 / val 超额（val 的差距中有多少在 train 上已存在）。
bootstrap：按 φ 非配对重采样 10000 次（seed 20261214），给出 val − train 的 E 均值差和比例的 95% 区间。

阶段（排他标记，不自动重跑）：
  sample   (ai)  抽 φ、复现一条已存 val 样本以确认模型加载、采样、投影
  evaluate (erg) E、可行性、模态；汇总、bootstrap、图、完整性检查
  all      依次运行
--smoke 仅做运行检查：所选 40 个中的前 2 个 φ × 2 条，输出到 train_diagnosis_smoke/。
"""
from runtime import HERE, ROOT, THREADS
import argparse
import subprocess
import time
import traceback
import numpy as np
import common as c
from common import K, N, GAMMA, INEQ_TOL, SEED, SAMPLES, write_json, read_json, write_csv, load_npz, sha256, inventory, check, \
    integrate, split_output

RESULTS = HERE / 'results'
FROZEN = ('u_diffusion.pt', 'scaling.npz', 'train_val_u.npz', 'u_samples.npz', 'val_results.json', 'protocol.json')
SELECT_SEED = 20261213
N_PHI = 40
BOOT_SEED = 20261214
BOOT = 10000


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'train_diagnosis_smoke', n_phi=2, samples=2, smoke=True)
    return dict(out=HERE / 'train_diagnosis', n_phi=N_PHI, samples=SAMPLES, smoke=False)


def teacher_group(data, phi):
    rows = data['phi_id'] == phi
    return 'symmetric' if data['group'][rows][0] == 'symmetric' else f"general_{len(set(data['mode'][rows]))}"


def selected_train_phi(data, cfg):
    train_phi = sorted(set(data['phi_id'][data['split'] == 'train']))
    picks = np.random.default_rng(SELECT_SEED).choice(len(train_phi), N_PHI, replace=False)
    chosen = sorted(train_phi[i] for i in picks)
    return chosen[:cfg['n_phi']]


# ---------------------------------------------------------------- sample + project (ai)
def sample(cfg):
    import torch
    import students_u as su
    from projection import Projector
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    frozen = {name: sha256(RESULTS / name) for name in FROZEN}
    write_json(out / 'frozen_results.json', frozen)
    data = load_npz(RESULTS / 'train_val_u.npz')
    chosen = selected_train_phi(data, cfg)
    groups = {p: teacher_group(data, p) for p in chosen}
    write_json(out / 'protocol.json', dict(
        question='E gap of u-diffusion + projection: generalisation (train good, val bad) or model (train also bad)?',
        model='results/u_diffusion.pt, final M15 weights, no retraining', selection=f'default_rng({SELECT_SEED}).choice(240 train phi sorted by id, {N_PHI}, replace=False), sorted',
        chosen=chosen, chosen_groups={g: sum(v == g for v in groups.values()) for g in sorted(set(groups.values()))},
        samples_per_phi=cfg['samples'], sample_seed='20261009+10000+phi_index*16+sample_id (same rule as val)',
        projection='identical to M15 (projection.py, common.CLARABEL_SETTINGS, acceptance rule)', evaluation='identical to M15',
        comparison='train 40 phi (all general) vs val 30 general phi; also by teacher mode count; symmetric val listed separately',
        excess='E - 0.05; ratio = train excess / val excess, per-phi means then mean over phi',
        bootstrap=f'unpaired over phi, {BOOT} resamples, seed {BOOT_SEED}; 95% percentile intervals for val - train and for the ratio',
        interpretation='ratio near 1 and interval for val - train covering 0 -> model-limited; train near 0.05 and interval excluding 0 '
                       '-> generalisation; otherwise both, quantified by the ratio',
        nearest_neighbour='not a reference on train phi (its nearest neighbour is itself, E = 0.05 by construction)',
        smoke=cfg['smoke'], test_used=False))
    su.configure()
    model = su.build_diffusion()
    model.load_state_dict(torch.load(RESULTS / 'u_diffusion.pt'))
    model.eval()
    scaling = load_npz(RESULTS / 'scaling.npz')
    ys = {k: scaling[k] for k in ('y_mean', 'y_std', 'lower_physical', 'upper_physical')}
    sampler = su.sampler(model, su.schedule(), ys)

    def condition(row):
        return torch.tensor((data['phi_k'][row:row + 1] - scaling['c_mean']) / scaling['c_std'], dtype=torch.float32)

    with torch.inference_mode():
        # 加载检查：重新生成 results 中的第一条 val 样本，须与已存值一致。
        stored = load_npz(RESULTS / 'u_samples.npz')
        value, _ = sampler(condition(int(stored['source_row'][0])), int(stored['sample_seed'][0]))
        reproduction = float(np.abs(value - stored['values'][0]).max())
        assert reproduction <= 1e-6, f'loaded model does not reproduce a stored val sample ({reproduction})'
        records, values = [], []
        for phi in chosen:
            source = int(np.flatnonzero((data['phi_id'] == phi) & (data['split'] == 'train'))[0])
            index = int(data['phi_index'][source])
            for sid in range(cfg['samples']):
                seed = SEED + 10000 + index * SAMPLES + sid
                started = time.perf_counter()
                value, info = sampler(condition(source), seed)
                records.append(dict(phi_id=phi, group=groups[phi], phi_index=index, sample_id=sid, sample_seed=seed,
                                    source_row=source, generation_seconds=time.perf_counter() - started, **info))
                values.append(value)
    projector = Projector()
    u_raw, u_proj = [], []
    for record, value in zip(records, values):
        u, tf = split_output(value)
        try:
            result = projector.project(u, tf)
        except Exception:
            result = dict(ok=False, factor=np.nan, tf=np.nan, u=None, initial_status='exception', final_status='exception',
                          solves=0, seconds=np.nan, bisection=False)
            record['projection_error'] = traceback.format_exc()
        u_raw.append(u)
        u_proj.append(result['u'] if result['u'] is not None else np.full((K, 2), np.nan))
        record.update(tf_raw=tf, projection_ok=result['ok'], tf_factor=result['factor'], tf_proj=result['tf'],
                      projection_status=result['final_status'], projection_initial_status=result['initial_status'],
                      projection_bisection=result['bisection'], projection_solves=result['solves'],
                      projection_seconds=result['seconds'])
    np.savez_compressed(out / 'samples.npz', values=np.asarray(values), u_raw=np.asarray(u_raw), u_proj=np.asarray(u_proj),
                        **{k: np.asarray([r.get(k, '') if k == 'projection_error' else r[k] for r in records])
                           for k in dict.fromkeys(k for r in records for k in r)})
    write_csv(out / 'samples.csv', records)
    write_json(out / 'sampling.json', dict(reproduced_val_sample_max_abs_diff=reproduction, samples=len(records),
                                           projections_failed=sum(not r['projection_ok'] for r in records),
                                           tf_increased=sum(r['projection_bisection'] for r in records), threads=THREADS))
    print(f'sample: {len(chosen)} train phi, {len(records)} samples; val reproduction diff {reproduction:.1e}; '
          f'{sum(not r["projection_ok"] for r in records)} projections failed.', flush=True)


# ---------------------------------------------------------------- evaluate + report (erg)
def evaluate(cfg):
    from milestone_3 import planner
    from pipeline import m13_functions, MODES
    out = cfg['out']
    with (out / 'evaluation_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    m13 = m13_functions()
    data = load_npz(RESULTS / 'train_val_u.npz')
    s = load_npz(out / 'samples.npz')
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    np.testing.assert_array_equal(np.asarray(metric.lamk), data['lamk'])
    chosen = sorted(set(s['phi_id']))

    def assess(method, phi, u, tf, **fields):
        source = int(np.flatnonzero((data['phi_id'] == phi) & (data['split'] == 'train'))[0])
        teacher = np.flatnonzero(data['phi_id'] == phi)
        row = dict(split='train', method=method, phi_id=phi, group=teacher_group(data, phi), **fields)
        row.update(check(u, tf))
        row.update(E=np.nan, mode='', evaluation_error='')
        try:
            if row['finite'] and tf > 0:
                xy, _ = integrate(u, tf)
                ck = planner.get_ck(planner.jnp.array(xy), basis, tf, tf / N)
                row['E'] = float(metric(ck, planner.jnp.array(data['phi_k'][source])))
                row['mode'] = m13.mode_at_sigma(xy, tf, data['centers'][source])['mode']
        except Exception:
            row['evaluation_error'] = traceback.format_exc()
        E = row['E']
        ok = bool(np.isfinite(E))
        row.update(E_le_050_tol=bool(ok and E <= GAMMA + INEQ_TOL), E_le_055=bool(ok and E <= .055),
                   eto_valid=bool(row['dyn_feasible'] and ok and E <= GAMMA + INEQ_TOL), incomplete=row['mode'] in MODES[2:],
                   tf_ratio=tf / float(data['tf'][teacher].mean()))
        return row

    rows = []
    for phi in chosen:
        for row in np.flatnonzero((data['phi_id'] == phi) & (data['split'] == 'train')):
            r = assess('eto', phi, data['u'][row], data['tf'][row], sample_id=int(data['init_id'][row]))
            assert abs(r['E'] - data['E'][row]) <= 1e-9 and r['mode'] == data['mode'][row]   # 老师 E 与模态复现
            rows.append(r)
    for i in range(len(s['phi_id'])):
        phi, sid = str(s['phi_id'][i]), int(s['sample_id'][i])
        raw = assess('u_raw', phi, s['u_raw'][i], s['tf_raw'][i], sample_id=sid)
        tf = s['tf_proj'][i] if s['projection_ok'][i] else s['tf_raw'][i]
        proj = assess('u_proj', phi, s['u_proj'][i], tf, sample_id=sid, projection_ok=bool(s['projection_ok'][i]),
                      tf_factor=float(s['tf_factor'][i]), projection_status=str(s['projection_status'][i]),
                      du_fro=float(np.linalg.norm(s['u_proj'][i] - s['u_raw'][i])))
        proj.update(E_before=raw['E'], dE=proj['E'] - raw['E'], mode_changed=bool(proj['mode'] != raw['mode']))
        rows += [raw, proj]
    write_csv(out / 'train_results.csv', rows)
    write_json(out / 'train_results.json', rows)
    report(cfg, rows)


def per_phi_mean(rows, key):
    phis = sorted({r['phi_id'] for r in rows})
    return np.array([np.mean([r[key] for r in rows if r['phi_id'] == p]) for p in phis], dtype=float)


def report(cfg, train_rows=None):
    from pipeline import MODES, mean, quantile
    out = cfg['out']
    train_rows = train_rows if train_rows is not None else read_json(out / 'train_results.json')
    val_rows = [dict(r, split='val') for r in read_json(RESULTS / 'val_results.json')]
    if cfg['smoke']:
        val_rows = [r for r in val_rows if r['phi_id'] in sorted({v['phi_id'] for v in val_rows})[:3]]
    general = ('general_1', 'general_2')
    sets = {('train', 'general'): [r for r in train_rows if r['group'] in general],
            ('val', 'general'): [r for r in val_rows if r['group'] in general]}
    for g in general:
        sets[('train', g)] = [r for r in train_rows if r['group'] == g]
        sets[('val', g)] = [r for r in val_rows if r['group'] == g]
    sets[('val', 'symmetric')] = [r for r in val_rows if r['group'] == 'symmetric']
    summary = []
    for (split, group), sel in sets.items():
        for method in ('u_proj', 'u_raw', 'eto', 'nn'):
            m = [r for r in sel if r['method'] == method]
            if not m:
                continue
            excess = per_phi_mean(m, 'E') - GAMMA
            summary.append(dict(split=split, group=group, method=method, n=len(m), phi=len({r['phi_id'] for r in m}),
                                E=float(np.mean(per_phi_mean(m, 'E'))), excess=float(np.mean(excess)),
                                E_le_050_tol=mean(m, 'E_le_050_tol'), E_le_055=mean(m, 'E_le_055'),
                                dyn_feasible=mean(m, 'dyn_feasible') if method != 'u_raw' else np.nan,
                                eto_valid=mean(m, 'eto_valid') if method != 'u_raw' else np.nan,
                                dE=mean(m, 'dE') if method == 'u_proj' else np.nan,
                                terminal_error_median=quantile(m, 'terminal_error', .5) if method == 'u_raw' else np.nan,
                                tf_ratio=mean(m, 'tf_ratio'), incomplete=mean(m, 'incomplete'),
                                **{f'mode_{k}': sum(r['mode'] == k for r in m) for k in MODES}))
    write_csv(out / 'summary.csv', summary)
    write_json(out / 'summary.json', summary)
    rng = np.random.default_rng(BOOT_SEED)
    boot = {}
    for group in ('general',) + general:
        for method in ('u_proj', 'u_raw'):
            t = per_phi_mean([r for r in sets[('train', group)] if r['method'] == method], 'E')
            v = per_phi_mean([r for r in sets[('val', group)] if r['method'] == method], 'E')
            if len(t) == 0 or len(v) == 0:
                continue
            tb = np.array([rng.choice(t, len(t)).mean() for _ in range(BOOT)])
            vb = np.array([rng.choice(v, len(v)).mean() for _ in range(BOOT)])
            ratio = (tb - GAMMA) / (vb - GAMMA)
            boot[f'{group}/{method}'] = dict(train_phi=len(t), val_phi=len(v), train_E=float(t.mean()), val_E=float(v.mean()),
                                             difference=float(v.mean() - t.mean()),
                                             difference_ci=np.percentile(vb - tb, [2.5, 97.5]).tolist(),
                                             ratio=float((t.mean() - GAMMA) / (v.mean() - GAMMA)),
                                             ratio_ci=np.percentile(ratio, [2.5, 97.5]).tolist())
    write_json(out / 'bootstrap.json', boot)
    figure(out, sets)
    before = read_json(out / 'protected_before.json')
    after = inventory()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    frozen = read_json(out / 'frozen_results.json')
    frozen_ok = all(sha256(RESULTS / k) == v for k, v in frozen.items())
    write_json(out / 'integrity.json', dict(unchanged=not changed and frozen_ok, protected_files=len(before), changed_paths=changed,
                                            m15_results_unchanged=frozen_ok,
                                            evaluation_errors=sum(bool(r['evaluation_error']) for r in train_rows)))
    write_tables(out, summary, boot)
    print(f'evaluate: {len(train_rows)} train rows; integrity unchanged={not changed and frozen_ok}.', flush=True)


def figure(out, sets):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    columns = [('train', 'general_1'), ('val', 'general_1'), ('train', 'general_2'), ('val', 'general_2'), ('val', 'symmetric')]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    rng = np.random.default_rng(0)     # 仅用于点的水平抖动
    for j, key in enumerate(columns):
        for offset, method, color in ((-0.15, 'u_raw', '#eb6834'), (0.15, 'u_proj', '#2a78d6')):
            values = per_phi_mean([r for r in sets.get(key, []) if r['method'] == method], 'E')
            if len(values):
                ax.scatter(j + offset + rng.uniform(-0.05, 0.05, len(values)), values, s=12, color=color, alpha=0.75,
                           label=None if j else ('u-diffusion raw' if method == 'u_raw' else 'u-diffusion + projection'))
                ax.plot([j + offset - 0.1, j + offset + 0.1], [values.mean()] * 2, color='#1a1a19', lw=1.4)
    ax.axhline(GAMMA, color='#8a8a85', lw=0.8, ls=':')
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([f'{s}\n{g}' for s, g in columns])
    ax.set_ylabel('per-φ mean E (16 samples)')
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    (out / 'figures').mkdir(exist_ok=True)
    fig.savefig(out / 'figures/per_phi_E.png', dpi=160)
    plt.close(fig)


def write_tables(out, summary, boot):
    f = lambda x, d=4: '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'
    pct = lambda x: '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{100 * x:.1f}%'
    names = dict(u_proj='u-diffusion + 投影', u_raw='u-diffusion（不投影）', eto='ETO 老师', nn='最近邻 Λ')
    groups = dict(general='一般（全部）', general_1='一般·1 种模态', general_2='一般·2 种模态', symmetric='对称（仅 val）')
    lines = ['# M15 诊断：train φ vs val φ（自动生成）', '',
             '|组|split|方法|φ|n|E 均值|超额 E|E≤0.05|E≤0.055|动力学可行|ΔE（投影）|终点误差中位数（不投影）|',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f"|{groups[s['group']]}|{s['split']}|{names[s['method']]}|{s['phi']}|{s['n']}|{f(s['E'])}|{f(s['excess'])}|"
                     f"{pct(s['E_le_050_tol'])}|{pct(s['E_le_055'])}|{pct(s['dyn_feasible'])}|{f(s['dE'])}|"
                     f"{'—' if not np.isfinite(s['terminal_error_median']) else format(s['terminal_error_median'], '.1e')}|")
    lines += ['', '|组/方法|train φ|val φ|train E|val E|val − train [95% CI]|train 超额 / val 超额 [95% CI]|',
              '|---|---:|---:|---:|---:|---:|---:|']
    for key, b in boot.items():
        g, m = key.split('/')
        lines.append(f"|{groups[g]} / {names[m]}|{b['train_phi']}|{b['val_phi']}|{f(b['train_E'])}|{f(b['val_E'])}|"
                     f"{f(b['difference'])} [{f(b['difference_ci'][0])}, {f(b['difference_ci'][1])}]|"
                     f"{f(b['ratio'], 2)} [{f(b['ratio_ci'][0], 2)}, {f(b['ratio_ci'][1], 2)}]|")
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')


def run_all(smoke):
    flag = ['--smoke'] if smoke else []
    for phase, python in (('sample', c.AI), ('evaluate', c.ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'diagnose_train.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', required=True, choices=('all', 'sample', 'evaluate', 'report'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.phase == 'all':
        run_all(args.smoke)
    else:
        cfg = settings(args.smoke)
        dict(sample=sample, evaluate=evaluate, report=report)[args.phase](cfg)
