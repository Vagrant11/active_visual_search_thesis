"""M17：data scaling——train φ 数量对 u-diffusion + 投影的影响。只用 val 与 train；test 不读取；不跑 ETO。

数据：M14 的 240 个 train φ（经 M15 的 train_val_u.npz，u = ETO 保存的 u_0…u_48）+ M16 的 240 个新 train φ，每个 φ 4 条老师解。
规模：60 / 120 / 240 / 480 个 φ，每个规模 3 次重复 r=0,1,2：
  1/4、1/2 每次用 default_rng(SUBSET_SEED + r) 置换 M14 的 240 个 train φ（按编号排序）后取前 60 / 120（同一 r 内嵌套）；
  240 = M14 全部，480 = M14 全部 + M16 全部（数据固定）；所有规模的 r 都改变训练 seed：
  网络初始化 SEED + 1000r、取 batch 的随机流 DIFFUSION_RNG + 1000r、val 曲线噪声 VAL_NOISE_SEED + 1000r。
  另加 480 个 φ、r=0、16000 次更新一次。共 13 个模型。r=0 用 M15 原 seed，因此 n240_r0 必须逐位复现 M15 的权重与 val 样本。
配方：M15 不变（common / students_u / projection 直接复用，不复制）；φ_k z-score 与 tf 缩放范围只用该模型自己的训练行拟合。
训练行顺序：M14 train 行按 train_val_u.npz 顺序，其后是 M16 行（数据集顺序）。
评测：40 个 val φ × 16 条（seed 规则同 M15，与模型无关，各模型共用同一组采样噪声）；投影与评测同 M15。
  train 诊断：每个模型从自己的训练 φ 中随机抽 40 个（default_rng(DIAG_SEED + 1000r + size)）× 16 条。
  最近邻对照：每个模型在自己的训练行里按 M14 规则（Λ 加权、并列取 tf 最短再取行号最小）为每个 val φ 找一条老师解。
  M16 φ 的 phi_index（用于采样 seed）= 320 + (编号 − 300)，与 M14 的 0–319 不重叠。

阶段（排他标记，不自动重跑）：
  prepare  (ai)  拼数据、验证 M16 行往返与可行性、写模型清单与协议
  run      (ai)  逐个模型：训练、采样（val + train 诊断）、投影；先跑 n240_r0 并核对它逐位复现 M15
  evaluate (erg) 每个模型的 E、可行性、模态；最近邻对照；n240_r0 的 val E 须与 M15 逐条相同
  report   (erg) 汇总表、图、完整性检查（可重建）
  all      依次运行
--smoke：n60_r0 与 n480_r0，200 次更新，每组 1 个 val φ × 2 条，train 诊断 2 φ × 2 条，输出 smoke/，不作为结果。
"""
from runtime import HERE, ROOT, THREADS, M15
import argparse
import subprocess
import time
import traceback
import numpy as np
import common as c
from common import (K, N, GAMMA, INEQ_TOL, SEED, SAMPLES, GROUPS, write_json, read_json, write_csv, load_npz, sha256, inventory,
                    check, integrate, positions_to_u, split_output)

M15_RESULTS = M15 / 'results'
M16_DATA = ROOT / 'milestone_16_scaling_data/data/dataset.npz'
SIZES = (60, 120, 240, 480)
REPLICATES = (0, 1, 2)
SUBSET_SEED = 20261217
DIAG_SEED = 20261218
DIAG_PHI = 40
EXTRA = dict(size=480, replicate=0, updates=16000)
REPLICA = 'n240_r0_u8000'
INPUTS = dict(train_val_u=M15_RESULTS / 'train_val_u.npz', m15_weights=M15_RESULTS / 'u_diffusion.pt',
              m15_samples=M15_RESULTS / 'u_samples.npz', m15_val_results=M15_RESULTS / 'val_results.json', m16_dataset=M16_DATA,
              m15_worst=M15 / 'distance_analysis/results.json')


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'smoke', updates=200, samples=2, diag_phi=2, smoke=True)
    return dict(out=HERE / 'results', updates=c.UPDATES, samples=SAMPLES, diag_phi=DIAG_PHI, smoke=False)


def model_name(size, replicate, updates):
    return f'n{size}_r{replicate}_u{updates}'


# ---------------------------------------------------------------- prepare (ai)
def prepare(cfg):
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    write_json(out / 'inputs.json', {k: dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)) for k, p in INPUTS.items()})
    tv = load_npz(INPUTS['train_val_u'])
    assert set(np.unique(tv['split'])) == {'train', 'val'}
    new = load_npz(M16_DATA)
    assert new['valid'].all() and set(np.unique(new['split'])) == {'train'}
    new_u = new['controls'][:, :K].copy()
    roundtrip = []
    for row in range(len(new_u)):
        p, v = integrate(new_u[row], new['tf'][row])
        roundtrip.append(max(np.abs(p - new['positions'][row]).max(), np.abs(v - new['velocities'][row]).max()))
        assert check(new_u[row], new['tf'][row])['dyn_feasible'], row
    assert max(roundtrip) < c.ROUNDTRIP_TOL, max(roundtrip)
    n_new = len(new_u)
    data = dict(u=np.concatenate([tv['u'], new_u]), tf=np.concatenate([tv['tf'], new['tf']]),
                phi_k=np.concatenate([tv['phi_k'], new['phi_k']]), centers=np.concatenate([tv['centers'], new['centers']]),
                phi_grid=np.concatenate([tv['phi_grid'], new['phi_grid']]), positions=np.concatenate([tv['positions'], new['positions']]),
                phi_id=np.concatenate([tv['phi_id'], new['phi_id']]), split=np.concatenate([tv['split'], new['split']]),
                mode=np.concatenate([tv['mode'], new['mode']]), E=np.concatenate([tv['E'], new['E']]),
                init_id=np.concatenate([tv['init_id'], new['init_id']]),
                eval_group=np.concatenate([tv['eval_group'], np.full(n_new, '', dtype=tv['eval_group'].dtype)]),
                phi_index=np.concatenate([tv['phi_index'], np.array([320 + int(p[2:]) - 300 for p in new['phi_id']])]),
                source=np.concatenate([np.full(len(tv['tf']), 'm14'), np.full(n_new, 'm16')]), lamk=tv['lamk'])
    assert len(np.unique(data['phi_index'][data['split'] == 'train'])) == 480
    np.savez_compressed(out / 'data.npz', **data)
    m14_phi = sorted(set(tv['phi_id'][tv['split'] == 'train']))
    m16_phi = sorted(set(new['phi_id']))
    models = []
    for replicate in REPLICATES:
        order = [m14_phi[i] for i in np.random.default_rng(SUBSET_SEED + replicate).permutation(len(m14_phi))]
        for size in SIZES:
            phis = sorted(order[:size]) if size <= len(m14_phi) else m14_phi + m16_phi
            models.append(dict(size=size, replicate=replicate, updates=cfg['updates'], phi=phis))
    models.append(dict(EXTRA, updates=2 * cfg['updates'], phi=m14_phi + m16_phi))
    if cfg['smoke']:
        models = [m for m in models if m['replicate'] == 0 and m['size'] in (60, 480) and m['updates'] == cfg['updates']]
    for m in models:
        m['name'] = model_name(m['size'], m['replicate'], m['updates'])
        m.update(init_seed=c.SEED + 1000 * m['replicate'], diffusion_rng=c.DIFFUSION_RNG + 1000 * m['replicate'],
                 val_noise_seed=c.VAL_NOISE_SEED + 1000 * m['replicate'])
        pool = sorted(m['phi'])
        pick = np.random.default_rng(DIAG_SEED + 1000 * m['replicate'] + m['size']).choice(len(pool), DIAG_PHI, replace=False)
        m['diag_phi'] = sorted(pool[i] for i in pick)[:cfg['diag_phi']]
    # 先跑复现 M15 的模型。
    models.sort(key=lambda m: (m['name'] != REPLICA, m['replicate'], m['size'], m['updates']))
    write_json(out / 'models.json', models)
    write_json(out / 'protocol.json', dict(
        question='How does the number of training priors change E of u-diffusion + projection, and its gap to nearest neighbour?',
        sizes=list(SIZES), replicates=list(REPLICATES), extra=EXTRA, models=[m['name'] for m in models],
        subsets=f'default_rng({SUBSET_SEED} + r).permutation(240 M14 train phi sorted by id); first 60 / 120 (nested within r)',
        seeds='init SEED+1000r, batch DIFFUSION_RNG+1000r, val-curve VAL_NOISE_SEED+1000r; sample seeds as M15 (shared by all models)',
        recipe='M15 unchanged (common, students_u, projection reused from milestone_15_u_diffusion); scaling fit on each model\'s own rows',
        reproduction=f'{REPLICA} must reproduce M15 weights and val samples bitwise and val E per sample',
        train_diagnosis=f'{DIAG_PHI} phi from the model\'s own training phi, default_rng({DIAG_SEED} + 1000r + size), 16 samples each',
        nearest_neighbour='per model, M14 rule over its own training rows (Lambda-weighted, tie -> shortest tf, then row)',
        m16_phi_index='320 + (id - 300)', new_rows_roundtrip_max=float(max(roundtrip)), smoke=cfg['smoke'], test_used=False))
    print(f'prepare: {len(models)} models; M16 rows round trip max {max(roundtrip):.1e}.', flush=True)


# ---------------------------------------------------------------- run (ai)
def first_row(data, phi, split):
    return int(np.flatnonzero((data['phi_id'] == phi) & (data['split'] == split))[0])


def selected_val(data, cfg):
    val = data['split'] == 'val'
    phis = sorted(set(data['phi_id'][val]))
    if cfg['smoke']:
        group = {p: data['eval_group'][first_row(data, p, 'val')] for p in phis}
        phis = [next(p for p in phis if group[p] == g) for g in GROUPS]
    return phis


def run(cfg):
    import torch
    import students_u as su
    from projection import Projector
    out = cfg['out']
    data = load_npz(out / 'data.npz')
    models = read_json(out / 'models.json')
    su.configure()
    projector = Projector()
    targets = np.column_stack((data['u'].reshape(len(data['tf']), 2 * K), data['tf']))
    val_rows = np.flatnonzero(data['split'] == 'val')
    val_phi = selected_val(data, cfg)
    for m in models:
        directory = out / m['name']
        directory.mkdir(exist_ok=False)
        started = time.perf_counter()
        su.SEED, su.DIFFUSION_RNG, su.VAL_NOISE_SEED = m['init_seed'], m['diffusion_rng'], m['val_noise_seed']
        rows = np.flatnonzero((data['split'] == 'train') & np.isin(data['phi_id'], m['phi']))
        assert len(np.unique(data['phi_id'][rows])) == m['size']
        cs = c.condition_scaling(data['phi_k'][rows])
        ys = c.u_scaling(data['tf'][rows])
        np.savez_compressed(directory / 'scaling.npz', **cs, **ys)
        cond = torch.tensor((data['phi_k'] - cs['c_mean']) / cs['c_std'], dtype=torch.float32)
        scaled = (targets - ys['y_mean']) / ys['y_std']
        model = su.build_diffusion()
        curves, seconds = su.fit_diffusion(model, su.schedule(), torch.tensor(scaled[rows], dtype=torch.float32), cond[rows],
                                           torch.tensor(scaled[val_rows], dtype=torch.float32), cond[val_rows], m['updates'])
        torch.save(model.state_dict(), directory / 'u_diffusion.pt')
        write_csv(directory / 'training_curve.csv', curves)
        model.eval()
        sampler = su.sampler(model, su.schedule(), ys)
        jobs = [('val', p, first_row(data, p, 'val')) for p in val_phi] + [('train', p, first_row(data, p, 'train')) for p in m['diag_phi']]
        records, values = [], []
        with torch.inference_mode():
            for kind, phi, source in jobs:
                index = int(data['phi_index'][source])
                for sid in range(cfg['samples']):
                    seed = SEED + 10000 + index * SAMPLES + sid
                    value, info = sampler(cond[source:source + 1], seed)
                    records.append(dict(kind=kind, phi_id=phi, phi_index=index, sample_id=sid, sample_seed=seed, source_row=source, **info))
                    values.append(value)
        u_raw, u_proj = [], []
        for record, value in zip(records, values):
            u, tf = split_output(value)
            try:
                result = projector.project(u, tf)
            except Exception:
                result = dict(ok=False, factor=np.nan, tf=np.nan, u=None, final_status='exception', bisection=False, solves=0)
            u_raw.append(u)
            u_proj.append(result['u'] if result['u'] is not None else np.full((K, 2), np.nan))
            record.update(tf_raw=tf, projection_ok=result['ok'], tf_factor=result['factor'], tf_proj=result['tf'],
                          projection_status=result['final_status'], projection_bisection=result['bisection'])
        np.savez_compressed(directory / 'samples.npz', values=np.asarray(values), u_raw=np.asarray(u_raw), u_proj=np.asarray(u_proj),
                            **{k: np.asarray([r[k] for r in records]) for k in records[0]})
        info = dict(name=m['name'], rows=len(rows), seconds_training=seconds, seconds_total=time.perf_counter() - started,
                    projections_failed=sum(not r['projection_ok'] for r in records),
                    tf_increased=sum(bool(r['projection_bisection']) for r in records), torch_version=torch.__version__, threads=THREADS)
        if m['name'] == REPLICA and not cfg['smoke']:
            # 复现门槛：权重与 val 样本须与 M15 逐位相同。
            reference = torch.load(INPUTS['m15_weights'])
            mine = model.state_dict()
            info['weights_bitwise_equal_m15'] = set(reference) == set(mine) and all(torch.equal(reference[k], mine[k]) for k in mine)
            stored = load_npz(INPUTS['m15_samples'])
            mine_val = {(r['phi_id'], r['sample_id']): v for r, v in zip(records, values) if r['kind'] == 'val'}
            info['val_samples_bitwise_equal_m15'] = all(np.array_equal(mine_val[(str(p), int(s))], v)
                                                        for p, s, v in zip(stored['phi_id'], stored['sample_id'], stored['values']))
            write_json(directory / 'training.json', info)
            assert info['weights_bitwise_equal_m15'] and info['val_samples_bitwise_equal_m15'], 'M15 reproduction failed; stop'
        write_json(directory / 'training.json', info)
        print(f"run: {m['name']} rows={len(rows)} train {seconds:.1f}s total {info['seconds_total']:.1f}s "
              f"failed projections {info['projections_failed']}" + (f" | M15 reproduced" if m['name'] == REPLICA and not cfg['smoke'] else ''),
              flush=True)


# ---------------------------------------------------------------- evaluate (erg)
def nearest_lambda(lamk, phi_k, tf, train, query):
    # M14 common.nearest_lambda 的同一规则（Λ 加权；并列取 tf 最短，再取行号最小）。
    d = np.sum(lamk * (phi_k[train] - query)**2, axis=1)
    candidates = train[d == d.min()]
    return int(candidates[np.lexsort((candidates, tf[candidates]))[0]])


def evaluate(cfg):
    from milestone_3 import planner
    from pipeline import m13_functions, MODES
    out = cfg['out']
    with (out / 'evaluation_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    m13 = m13_functions()
    data = load_npz(out / 'data.npz')
    models = read_json(out / 'models.json')
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    np.testing.assert_array_equal(np.asarray(metric.lamk), data['lamk'])
    m15 = {(r['phi_id'], r['sample_id']): r['E'] for r in read_json(INPUTS['m15_val_results']) if r['method'] == 'u_proj'}
    teacher_tf = {p: float(data['tf'][data['phi_id'] == p].mean()) for p in np.unique(data['phi_id'])}

    def assess(u, tf, phi, source, **fields):
        row = dict(fields, phi_id=phi)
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
                   eto_valid=bool(row['dyn_feasible'] and ok and E <= GAMMA + INEQ_TOL), tf_ratio=tf / teacher_tf[phi])
        return row

    for m in models:
        directory = out / m['name']
        s = load_npz(directory / 'samples.npz')
        rows = []
        for i in range(len(s['phi_id'])):
            phi, kind, source = str(s['phi_id'][i]), str(s['kind'][i]), int(s['source_row'][i])
            group = str(data['eval_group'][source]) if kind == 'val' else 'train'
            fields = dict(model=m['name'], size=m['size'], replicate=m['replicate'], updates=m['updates'], kind=kind, group=group,
                          sample_id=int(s['sample_id'][i]))
            raw = assess(s['u_raw'][i], s['tf_raw'][i], phi, source, method='u_raw', **fields)
            tf = s['tf_proj'][i] if s['projection_ok'][i] else s['tf_raw'][i]
            proj = assess(s['u_proj'][i], tf, phi, source, method='u_proj', projection_ok=bool(s['projection_ok'][i]),
                          tf_factor=float(s['tf_factor'][i]), **fields)
            proj.update(E_before=raw['E'], dE=proj['E'] - raw['E'])
            if m['name'] == REPLICA and kind == 'val' and not cfg['smoke']:
                assert abs(proj['E'] - m15[(phi, proj['sample_id'])]) <= 1e-12, (phi, proj['sample_id'])
            rows += [raw, proj]
        train = np.flatnonzero((data['split'] == 'train') & np.isin(data['phi_id'], m['phi']))
        for phi in sorted({str(p) for p, k in zip(s['phi_id'], s['kind']) if k == 'val'}):
            source = first_row(data, phi, 'val')
            nn = nearest_lambda(data['lamk'], data['phi_k'], data['tf'], train, data['phi_k'][source])
            rows.append(assess(data['u'][nn], data['tf'][nn], phi, source, method='nn', model=m['name'], size=m['size'],
                               replicate=m['replicate'], updates=m['updates'], kind='val', group=str(data['eval_group'][source]),
                               sample_id=0, nn_phi=str(data['phi_id'][nn]), nn_init=int(data['init_id'][nn])))
        write_json(directory / 'results.json', rows)
        errors = sum(bool(r['evaluation_error']) for r in rows)
        print(f"evaluate: {m['name']} {len(rows)} rows, {errors} errors", flush=True)


# ---------------------------------------------------------------- report (erg)
def phi_mean(rows, key):
    phis = sorted({r['phi_id'] for r in rows})
    return float(np.mean([np.mean([r[key] for r in rows if r['phi_id'] == p]) for p in phis])) if phis else np.nan


def report(cfg):
    out = cfg['out']
    models = read_json(out / 'models.json')
    worst = [w['phi_id'] for w in read_json(INPUTS['m15_worst'])['worst']]
    per_model = []
    for m in models:
        rows = read_json(out / m['name'] / 'results.json')
        sel = lambda method, kind, groups=None: [r for r in rows if r['method'] == method and r['kind'] == kind
                                                 and (groups is None or r['group'] in groups)]
        entry = dict(model=m['name'], size=m['size'], replicate=m['replicate'], updates=m['updates'])
        for label, method, kind, groups in (('val', 'u_proj', 'val', None), ('val_general', 'u_proj', 'val', ('general_1', 'general_2')),
                                            ('val_symmetric', 'u_proj', 'val', ('symmetric',)), ('val_raw', 'u_raw', 'val', None),
                                            ('train', 'u_proj', 'train', None), ('nn', 'nn', 'val', None),
                                            ('nn_general', 'nn', 'val', ('general_1', 'general_2'))):
            r = sel(method, kind, groups)
            entry[f'{label}_E'] = phi_mean(r, 'E')
            entry[f'{label}_E050'] = phi_mean(r, 'E_le_050_tol')
            entry[f'{label}_E055'] = phi_mean(r, 'E_le_055')
        entry['val_feasible'] = phi_mean(sel('u_proj', 'val'), 'dyn_feasible')
        entry['val_terminal_error_raw'] = float(np.median([r['terminal_error'] for r in sel('u_raw', 'val')]))
        entry['diffusion_minus_nn'] = entry['val_E'] - entry['nn_E']
        entry['val_minus_train'] = entry['val_general_E'] - entry['train_E']
        entry['excess_ratio'] = (entry['train_E'] - GAMMA) / (entry['val_general_E'] - GAMMA)
        for p in worst:
            entry[f'worst_{p}'] = phi_mean([r for r in sel('u_proj', 'val') if r['phi_id'] == p], 'E')
        entry['evaluation_errors'] = sum(bool(r['evaluation_error']) for r in rows)
        per_model.append(entry)
    write_csv(out / 'per_model.csv', per_model)
    keys = [k for k in per_model[0] if k not in ('model', 'size', 'replicate', 'updates')]
    per_size = []
    for size in SIZES:
        for updates in sorted({m['updates'] for m in models}):
            group = [e for e in per_model if e['size'] == size and e['updates'] == updates]
            if group:
                per_size.append(dict(size=size, updates=updates, replicates=len(group),
                                     **{f'{k}_mean': float(np.mean([e[k] for e in group])) for k in keys},
                                     **{f'{k}_min': float(np.min([e[k] for e in group])) for k in keys},
                                     **{f'{k}_max': float(np.max([e[k] for e in group])) for k in keys}))
    write_csv(out / 'per_size.csv', per_size)
    write_json(out / 'summary.json', dict(per_model=per_model, per_size=per_size, worst=worst))
    figure(out, per_model, worst)
    before = read_json(out / 'protected_before.json')
    after = inventory()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    inputs_ok = all(sha256(ROOT / v['path']) == v['sha256'] for v in read_json(out / 'inputs.json').values())
    write_json(out / 'integrity.json', dict(unchanged=not changed and inputs_ok, protected_files=len(before), changed_paths=changed,
                                            inputs_unchanged=inputs_ok, evaluation_errors=sum(e['evaluation_errors'] for e in per_model)))
    tables(out, per_model, per_size, worst)
    print(f'report: {len(per_model)} models; integrity unchanged={not changed and inputs_ok}.', flush=True)


def figure(out, per_model, worst):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    (out / 'figures').mkdir(exist_ok=True)
    main = [e for e in per_model if e['updates'] == min(x['updates'] for x in per_model)]
    sizes = sorted({e['size'] for e in main})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    series = (('val_E', 'u-diffusion + projection, val', '#2a78d6', '-'), ('train_E', 'u-diffusion + projection, own train φ', '#8a8a85', '--'),
              ('nn_E', 'nearest neighbour, val', '#eb6834', '-'))
    for key, label, color, ls in series:
        for e in main:
            axes[0].scatter(e['size'], e[key], color=color, s=14, alpha=0.6)
        axes[0].plot(sizes, [np.mean([e[key] for e in main if e['size'] == s]) for s in sizes], color=color, ls=ls, label=label)
    extra = [e for e in per_model if e['updates'] != min(x['updates'] for x in per_model)]
    for e in extra:
        axes[0].scatter(e['size'], e['val_E'], marker='*', s=90, color='#6250d6', label=f"val, {e['updates']} updates", zorder=5)
    axes[0].axhline(GAMMA, color='#8a8a85', lw=0.6, ls=':')
    axes[0].set_xscale('log', base=2)
    axes[0].set_xticks(sizes)
    axes[0].set_xticklabels([str(s) for s in sizes])
    axes[0].set_xlabel('training priors (φ), 4 teacher solutions each')
    axes[0].set_ylabel('mean E (per-φ mean, then over φ)')
    axes[0].legend(frameon=False, fontsize=8)
    plotted = 0
    for p in worst:
        values = [np.mean([e[f'worst_{p}'] for e in main if e['size'] == s]) for s in sizes]
        if np.isfinite(values).any():      # smoke 不评测这些 φ
            axes[1].plot(sizes, values, marker='o', ms=3, label=p)
            plotted += 1
    axes[1].axhline(GAMMA, color='#8a8a85', lw=0.6, ls=':')
    if plotted:
        axes[1].set_xscale('log', base=2)
        axes[1].set_xticks(sizes)
        axes[1].set_xticklabels([str(s) for s in sizes])
    axes[1].set_xlabel('training priors (φ)')
    axes[1].set_title('M15 worst-5 val φ (mean over replicates)', fontsize=9)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'figures/scaling.png', dpi=160)
    plt.close(fig)


def tables(out, per_model, per_size, worst):
    f = lambda x, d=4: '—' if x is None or not np.isfinite(x) else f'{x:.{d}f}'
    pct = lambda x: '—' if x is None or not np.isfinite(x) else f'{100 * x:.1f}%'
    rng = lambda s, k, d=4: f"{f(s[f'{k}_mean'], d)} [{f(s[f'{k}_min'], d)}, {f(s[f'{k}_max'], d)}]" if s['replicates'] > 1 else f(s[f'{k}_mean'], d)
    lines = ['# M17 data scaling（自动生成）', '', '每格为 3 次重复的均值 [最小, 最大]；E 先在每个 φ 内平均再对 φ 平均。', '',
             '|train φ|更新|u+投影 val E|最近邻 val E|差（diffusion − 最近邻）|val 一般 E|val 对称 E|自身 train φ E|val一般 − train|超额比|',
             '|---:|---:|---|---|---|---|---|---|---|---|']
    for s in per_size:
        lines.append(f"|{s['size']}|{s['updates']}|{rng(s, 'val_E')}|{rng(s, 'nn_E')}|{rng(s, 'diffusion_minus_nn')}|{rng(s, 'val_general_E')}|"
                     f"{rng(s, 'val_symmetric_E')}|{rng(s, 'train_E')}|{rng(s, 'val_minus_train')}|{rng(s, 'excess_ratio', 2)}|")
    lines += ['', '|train φ|更新|u+投影 E≤0.05|E≤0.055|最近邻 E≤0.055|动力学可行|不投影 E|不投影终点误差中位数|',
              '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in per_size:
        lines.append(f"|{s['size']}|{s['updates']}|{pct(s['val_E050_mean'])}|{pct(s['val_E055_mean'])}|{pct(s['nn_E055_mean'])}|"
                     f"{pct(s['val_feasible_mean'])}|{f(s['val_raw_E_mean'])}|{s['val_terminal_error_raw_mean']:.1e}|")
    lines += ['', '## M15 最差 5 个 val φ（u+投影 E，重复均值）', '', '|train φ|更新|' + '|'.join(worst) + '|', '|---:|---:|' + '---:|' * len(worst)]
    for s in per_size:
        lines.append(f"|{s['size']}|{s['updates']}|" + '|'.join(f(s[f'worst_{p}_mean']) for p in worst) + '|')
    lines += ['', '## 每个模型', '', '|模型|val E|最近邻 E|train E|val 一般 E|E≤0.055|', '|---|---:|---:|---:|---:|---:|']
    for e in per_model:
        lines.append(f"|{e['model']}|{f(e['val_E'])}|{f(e['nn_E'])}|{f(e['train_E'])}|{f(e['val_general_E'])}|{pct(e['val_E055'])}|")
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')


def run_all(smoke):
    flag = ['--smoke'] if smoke else []
    for phase, python in (('prepare', c.AI), ('run', c.AI), ('evaluate', c.ERG), ('report', c.ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'scaling.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', required=True, choices=('all', 'prepare', 'run', 'evaluate', 'report'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.phase == 'all':
        run_all(args.smoke)
    else:
        cfg = settings(args.smoke)
        dict(prepare=prepare, run=run, evaluate=evaluate, report=report)[args.phase](cfg)
