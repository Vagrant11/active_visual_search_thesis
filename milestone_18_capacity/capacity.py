"""M18：容量检验——480 个 train φ 时 val E 停滞，是网络容量/训练量不足，还是该方法在此设定下的上限？

数据：M17 的 results/data.npz（M14 240 + M16 240 个 train φ，只读，核对 sha256）。不跑 ETO、不读 test。
2×2：宽度 {256, 1024}（3 个隐藏层）× 更新次数 {8000, 32000}，每格 r = 0, 1, 2（初始化 SEED+1000r、取 batch DIFFUSION_RNG+1000r，
同 M17），共 12 个模型。其余配方与 M15/M17 相同（lr 1e-3、batch 64 等，不为宽网络另调）。
复现门槛：256 宽 × 8000 次的 3 个模型须与 M17 的 n480_r{r}_u8000 逐位相同（权重与 val 样本），先运行，不一致即停止。
评测同 M17：40 个 val φ × 16 条（共用采样噪声）；自身 train φ 40 个 × 16 条（每个 r 与 M17 相同，四格配对）；最近邻对照。

判读规则（运行前固定；基线 = 256 宽 × 8000 次，目标格 = 1024 宽 × 32000 次；均为 3 个 seed 的统计）：
  val 下降：目标格 val E 均值 < 基线均值，且目标格最大值 < 基线最小值（范围不重叠）
  train 不降：目标格自身 train E 均值 ≥ 基线自身 train E 的最小值
  A 容量/训练不足：目标格 train E 均值 ≤ 0.0515 且 val 下降
  C 拟合变好但 val 不降（瓶颈回到泛化）：train E 均值 ≤ 0.0515 且 val 未下降
  B 该方法在此设定下的上限：train 不降
  D 部分改善：其余情况（train E 下降但 > 0.0515），如实报告
另两格（只加宽、只加训练）单独报告，用于区分宽度与训练量的作用。

阶段：prepare (ai) → run (ai) → evaluate (erg) → report (erg)；all 依次运行。
--smoke：1024 与 256 宽各一个 r=0 模型，200 次更新，每组 1 个 val φ × 2 条，train 诊断 2 φ × 2 条，输出 smoke/。
"""
from runtime import HERE, ROOT, THREADS, M15, M17
import argparse
import importlib.util
import subprocess
import time
import traceback
import numpy as np
import common as c
from common import K, N, GAMMA, INEQ_TOL, SEED, SAMPLES, write_json, read_json, write_csv, load_npz, sha256, inventory, check, \
    integrate, split_output


def _load_m17():
    # M17 的 scaling.py 按路径只读导入，复用 first_row / selected_val / nearest_lambda / phi_mean 与常量。
    spec = importlib.util.spec_from_file_location('m17_scaling', M17 / 'scaling.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m17 = _load_m17()
DATA = M17 / 'results/data.npz'
WIDTHS = (256, 1024)
UPDATES = (8000, 32000)
REPLICATES = (0, 1, 2)
SIZE = 480
TRAIN_THRESHOLD = 0.0515
BASELINE = (256, 8000)
TARGET = (1024, 32000)
INPUTS = dict(data=DATA, m17_models=M17 / 'results/models.json', m15_worst=M15 / 'distance_analysis/results.json',
              **{f'm17_n480_r{r}_weights': M17 / f'results/n480_r{r}_u8000/u_diffusion.pt' for r in REPLICATES},
              **{f'm17_n480_r{r}_samples': M17 / f'results/n480_r{r}_u8000/samples.npz' for r in REPLICATES})


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'smoke', samples=2, diag_phi=2, smoke=True)
    return dict(out=HERE / 'results', samples=SAMPLES, diag_phi=m17.DIAG_PHI, smoke=False)


def name(width, updates, replicate):
    return f'w{width}_u{updates}_r{replicate}'


# ---------------------------------------------------------------- prepare (ai)
def prepare(cfg):
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    write_json(out / 'inputs.json', {k: dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)) for k, p in INPUTS.items()})
    data = load_npz(DATA)
    m17_models = {m['name']: m for m in read_json(INPUTS['m17_models'])}
    models = []
    for width in WIDTHS:
        for updates in UPDATES:
            for r in REPLICATES:
                ref = m17_models[f'n480_r{r}_u8000']
                models.append(dict(name=name(width, updates, r), width=width, updates=updates, replicate=r, phi=ref['phi'],
                                   diag_phi=ref['diag_phi'], init_seed=ref['init_seed'], diffusion_rng=ref['diffusion_rng'],
                                   val_noise_seed=ref['val_noise_seed'], reproduces=f'n480_r{r}_u8000' if (width, updates) == BASELINE else ''))
    assert all(len(m['phi']) == SIZE for m in models)
    if cfg['smoke']:
        models = [dict(m, updates=200, name=name(m['width'], 200, 0), reproduces='', diag_phi=m['diag_phi'][:cfg['diag_phi']])
                  for m in models if m['replicate'] == 0 and m['updates'] == 8000]
    models.sort(key=lambda m: (not m['reproduces'], m['width'], m['updates'], m['replicate']))
    write_json(out / 'models.json', models)
    write_json(out / 'protocol.json', dict(
        question='Is the val-E plateau at 480 priors due to capacity/training length or a limit of the method in this setting?',
        design='width {256, 1024} (3 hidden layers) x updates {8000, 32000} x r = 0, 1, 2; 480 train priors (M17 data.npz)',
        recipe='M15/M17 unchanged otherwise (lr 1e-3, batch 64, 100-step DDPM, predict x0, clip); no tuning for the wide network',
        seeds='as M17: init SEED+1000r, batch DIFFUSION_RNG+1000r; sample seeds as M15; own-train phi per r as M17 (paired across cells)',
        reproduction='256 x 8000 models must equal M17 n480_r{r}_u8000 bitwise (weights and val samples)',
        decision=dict(baseline=list(BASELINE), target=list(TARGET), train_threshold=TRAIN_THRESHOLD,
                      val_down='target val E mean < baseline mean AND target max < baseline min',
                      train_not_down='target own-train E mean >= baseline own-train E min',
                      A='train mean <= 0.0515 and val down -> capacity / training insufficient',
                      C='train mean <= 0.0515 and val not down -> fits better but val does not improve (generalisation again)',
                      B='train not down -> limit of the method in this setting',
                      D='otherwise (train down but > 0.0515) -> partial improvement, reported as is'),
        statistics='E: per-phi mean over 16 samples, then mean over phi; per cell 3 seeds, mean and [min, max]',
        smoke=cfg['smoke'], test_used=False, eto_solved=False))
    print(f'prepare: {len(models)} models.', flush=True)


# ---------------------------------------------------------------- run (ai)
def run(cfg):
    import torch
    import students_u as su
    from projection import Projector
    out = cfg['out']
    data = load_npz(DATA)
    models = read_json(out / 'models.json')
    su.configure()
    projector = Projector()
    targets = np.column_stack((data['u'].reshape(len(data['tf']), 2 * K), data['tf']))
    val_rows = np.flatnonzero(data['split'] == 'val')
    val_phi = m17.selected_val(data, cfg)
    for m in models:
        directory = out / m['name']
        directory.mkdir(exist_ok=False)
        started = time.perf_counter()
        su.SEED, su.DIFFUSION_RNG, su.VAL_NOISE_SEED, su.WIDTH = m['init_seed'], m['diffusion_rng'], m['val_noise_seed'], m['width']
        rows = np.flatnonzero((data['split'] == 'train') & np.isin(data['phi_id'], m['phi']))
        cs = c.condition_scaling(data['phi_k'][rows])
        ys = c.u_scaling(data['tf'][rows])
        np.savez_compressed(directory / 'scaling.npz', **cs, **ys)
        cond = torch.tensor((data['phi_k'] - cs['c_mean']) / cs['c_std'], dtype=torch.float32)
        scaled = (targets - ys['y_mean']) / ys['y_std']
        model = su.build_diffusion()
        parameters = sum(p.numel() for p in model.parameters())
        curves, seconds = su.fit_diffusion(model, su.schedule(), torch.tensor(scaled[rows], dtype=torch.float32), cond[rows],
                                           torch.tensor(scaled[val_rows], dtype=torch.float32), cond[val_rows], m['updates'])
        torch.save(model.state_dict(), directory / 'u_diffusion.pt')
        write_csv(directory / 'training_curve.csv', curves)
        model.eval()
        sampler = su.sampler(model, su.schedule(), ys)
        jobs = [('val', p, m17.first_row(data, p, 'val')) for p in val_phi] + \
               [('train', p, m17.first_row(data, p, 'train')) for p in m['diag_phi']]
        records, values = [], []
        sampling_started = time.perf_counter()
        with torch.inference_mode():
            for kind, phi, source in jobs:
                index = int(data['phi_index'][source])
                for sid in range(cfg['samples']):
                    seed = SEED + 10000 + index * SAMPLES + sid
                    value, info = sampler(cond[source:source + 1], seed)
                    records.append(dict(kind=kind, phi_id=phi, phi_index=index, sample_id=sid, sample_seed=seed, source_row=source, **info))
                    values.append(value)
        sampling_seconds = time.perf_counter() - sampling_started
        u_raw, u_proj = [], []
        for record, value in zip(records, values):
            u, tf = split_output(value)
            try:
                result = projector.project(u, tf)
            except Exception:
                result = dict(ok=False, factor=np.nan, tf=np.nan, u=None, final_status='exception', bisection=False)
            u_raw.append(u)
            u_proj.append(result['u'] if result['u'] is not None else np.full((K, 2), np.nan))
            record.update(tf_raw=tf, projection_ok=result['ok'], tf_factor=result['factor'], tf_proj=result['tf'],
                          projection_status=result['final_status'], projection_bisection=result['bisection'])
        np.savez_compressed(directory / 'samples.npz', values=np.asarray(values), u_raw=np.asarray(u_raw), u_proj=np.asarray(u_proj),
                            **{k: np.asarray([r[k] for r in records]) for k in records[0]})
        info = dict(name=m['name'], width=m['width'], updates=m['updates'], parameters=parameters, rows=len(rows),
                    seconds_training=seconds, seconds_sampling=sampling_seconds, seconds_total=time.perf_counter() - started,
                    projections_failed=sum(not r['projection_ok'] for r in records),
                    tf_increased=sum(bool(r['projection_bisection']) for r in records), threads=THREADS)
        if m['reproduces']:
            reference = torch.load(INPUTS[f"m17_n480_r{m['replicate']}_weights"])
            mine = model.state_dict()
            info['weights_bitwise_equal_m17'] = set(reference) == set(mine) and all(torch.equal(reference[k], mine[k]) for k in mine)
            stored = load_npz(INPUTS[f"m17_n480_r{m['replicate']}_samples"])
            info['samples_bitwise_equal_m17'] = bool(np.array_equal(stored['values'], np.asarray(values))
                                                     and list(stored['phi_id']) == [r['phi_id'] for r in records])
            write_json(directory / 'training.json', info)
            assert info['weights_bitwise_equal_m17'] and info['samples_bitwise_equal_m17'], f"{m['name']}: M17 reproduction failed; stop"
        write_json(directory / 'training.json', info)
        print(f"run: {m['name']} params={parameters} train {seconds:.1f}s sample {sampling_seconds:.1f}s total {info['seconds_total']:.1f}s"
              + (' | M17 reproduced' if m['reproduces'] else ''), flush=True)


# ---------------------------------------------------------------- evaluate (erg)
def evaluate(cfg):
    from milestone_3 import planner
    from pipeline import m13_functions
    out = cfg['out']
    with (out / 'evaluation_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    m13 = m13_functions()
    data = load_npz(DATA)
    models = read_json(out / 'models.json')
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    np.testing.assert_array_equal(np.asarray(metric.lamk), data['lamk'])
    teacher_tf = {p: float(data['tf'][data['phi_id'] == p].mean()) for p in np.unique(data['phi_id'])}

    def assess(u, tf, phi, source, **fields):
        row = dict(fields, phi_id=phi)
        row.update(check(u, tf))
        row.update(E=np.nan, mode='', evaluation_error='')
        try:
            if row['finite'] and tf > 0:
                xy, _ = integrate(u, tf)
                row['E'] = float(metric(planner.get_ck(planner.jnp.array(xy), basis, tf, tf / N), planner.jnp.array(data['phi_k'][source])))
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
            fields = dict(model=m['name'], width=m['width'], updates=m['updates'], replicate=m['replicate'], kind=kind,
                          group=str(data['eval_group'][source]) if kind == 'val' else 'train', sample_id=int(s['sample_id'][i]))
            raw = assess(s['u_raw'][i], s['tf_raw'][i], phi, source, method='u_raw', **fields)
            tf = s['tf_proj'][i] if s['projection_ok'][i] else s['tf_raw'][i]
            proj = assess(s['u_proj'][i], tf, phi, source, method='u_proj', projection_ok=bool(s['projection_ok'][i]), **fields)
            proj.update(E_before=raw['E'], dE=proj['E'] - raw['E'])
            rows += [raw, proj]
        train = np.flatnonzero((data['split'] == 'train') & np.isin(data['phi_id'], m['phi']))
        for phi in sorted({str(p) for p, k in zip(s['phi_id'], s['kind']) if k == 'val'}):
            source = m17.first_row(data, phi, 'val')
            nn = m17.nearest_lambda(data['lamk'], data['phi_k'], data['tf'], train, data['phi_k'][source])
            rows.append(assess(data['u'][nn], data['tf'][nn], phi, source, method='nn', model=m['name'], width=m['width'],
                               updates=m['updates'], replicate=m['replicate'], kind='val', group=str(data['eval_group'][source]), sample_id=0))
        if m['reproduces']:
            # 与 M17 同名模型的评测结果逐行相同（u_proj 的 E）。
            old = {(r['phi_id'], r['kind'], r['sample_id']): r['E'] for r in read_json(M17 / 'results' / m['reproduces'] / 'results.json')
                   if r['method'] == 'u_proj'}
            assert all(abs(r['E'] - old[(r['phi_id'], r['kind'], r['sample_id'])]) <= 1e-12 for r in rows if r['method'] == 'u_proj')
        write_json(directory / 'results.json', rows)
        print(f"evaluate: {m['name']} {len(rows)} rows, {sum(bool(r['evaluation_error']) for r in rows)} errors", flush=True)


# ---------------------------------------------------------------- report (erg)
def report(cfg):
    out = cfg['out']
    models = read_json(out / 'models.json')
    worst = [w['phi_id'] for w in read_json(INPUTS['m15_worst'])['worst']]
    per_model = []
    for m in models:
        rows = read_json(out / m['name'] / 'results.json')
        info = read_json(out / m['name'] / 'training.json')
        sel = lambda method, kind, groups=None: [r for r in rows if r['method'] == method and r['kind'] == kind
                                                 and (groups is None or r['group'] in groups)]
        e = dict(model=m['name'], width=m['width'], updates=m['updates'], replicate=m['replicate'], parameters=info['parameters'],
                 seconds_training=info['seconds_training'])
        for label, method, kind, groups in (('val', 'u_proj', 'val', None), ('val_general', 'u_proj', 'val', ('general_1', 'general_2')),
                                            ('val_symmetric', 'u_proj', 'val', ('symmetric',)), ('val_raw', 'u_raw', 'val', None),
                                            ('train', 'u_proj', 'train', None), ('nn', 'nn', 'val', None)):
            r = sel(method, kind, groups)
            e[f'{label}_E'] = m17.phi_mean(r, 'E')
            e[f'{label}_E050'] = m17.phi_mean(r, 'E_le_050_tol')
            e[f'{label}_E055'] = m17.phi_mean(r, 'E_le_055')
        e['val_feasible'] = m17.phi_mean(sel('u_proj', 'val'), 'dyn_feasible')
        e['val_minus_train'] = e['val_general_E'] - e['train_E']
        e['diffusion_minus_nn'] = e['val_E'] - e['nn_E']
        for p in worst:
            e[f'worst_{p}'] = m17.phi_mean([r for r in sel('u_proj', 'val') if r['phi_id'] == p], 'E')
        e['evaluation_errors'] = sum(bool(r['evaluation_error']) for r in rows)
        per_model.append(e)
    write_csv(out / 'per_model.csv', per_model)
    keys = [k for k in per_model[0] if k not in ('model', 'width', 'updates', 'replicate')]
    cells = []
    for width in WIDTHS:
        for updates in sorted({m['updates'] for m in models}):
            group = [e for e in per_model if e['width'] == width and e['updates'] == updates]
            if group:
                cells.append(dict(width=width, updates=updates, seeds=len(group),
                                  **{f'{k}_mean': float(np.mean([e[k] for e in group])) for k in keys},
                                  **{f'{k}_min': float(np.min([e[k] for e in group])) for k in keys},
                                  **{f'{k}_max': float(np.max([e[k] for e in group])) for k in keys}))
    write_csv(out / 'per_cell.csv', cells)
    decision = decide(cells) if not cfg['smoke'] else dict(label='smoke', note='not applicable')
    write_json(out / 'summary.json', dict(per_model=per_model, cells=cells, decision=decision, worst=worst))
    figure(out, per_model)
    before = read_json(out / 'protected_before.json')
    after = inventory()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    inputs_ok = all(sha256(ROOT / v['path']) == v['sha256'] for v in read_json(out / 'inputs.json').values())
    write_json(out / 'integrity.json', dict(unchanged=not changed and inputs_ok, protected_files=len(before), changed_paths=changed,
                                            inputs_unchanged=inputs_ok, evaluation_errors=sum(e['evaluation_errors'] for e in per_model)))
    tables(out, cells, per_model, decision, worst)
    print(f"report: {len(per_model)} models; decision {decision['label']}; integrity unchanged={not changed and inputs_ok}.", flush=True)


def decide(cells):
    cell = {(c_['width'], c_['updates']): c_ for c_ in cells}
    base, target = cell[BASELINE], cell[TARGET]
    val_down = bool(target['val_E_mean'] < base['val_E_mean'] and target['val_E_max'] < base['val_E_min'])
    train_not_down = bool(target['train_E_mean'] >= base['train_E_min'])
    fits = bool(target['train_E_mean'] <= TRAIN_THRESHOLD)
    if fits and val_down:
        label, text = 'A', '容量/训练不足'
    elif fits:
        label, text = 'C', '拟合变好但 val 不降（瓶颈回到泛化）'
    elif train_not_down:
        label, text = 'B', '该方法在此设定下的上限'
    else:
        label, text = 'D', '部分改善'
    return dict(label=label, text=text, val_down=val_down, train_not_down=train_not_down, train_at_or_below_threshold=fits,
                baseline=dict(val_mean=base['val_E_mean'], val_min=base['val_E_min'], train_mean=base['train_E_mean'], train_min=base['train_E_min']),
                target=dict(val_mean=target['val_E_mean'], val_max=target['val_E_max'], train_mean=target['train_E_mean']))


def figure(out, per_model):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    (out / 'figures').mkdir(exist_ok=True)
    cells = sorted({(e['width'], e['updates']) for e in per_model})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key, title in ((axes[0], 'val_E', 'val (40 φ × 16)'), (axes[1], 'train_E', 'own training φ (40 × 16)')):
        for j, cell in enumerate(cells):
            values = [e[key] for e in per_model if (e['width'], e['updates']) == cell]
            ax.scatter([j] * len(values), values, color='#2a78d6', s=18)
            ax.plot([j - 0.2, j + 0.2], [np.mean(values)] * 2, color='#1a1a19', lw=1.5)
        ax.axhline(GAMMA, color='#8a8a85', lw=0.6, ls=':')
        if key == 'val_E':
            nn = np.mean([e['nn_E'] for e in per_model])
            ax.axhline(nn, color='#eb6834', lw=1, ls='--', label=f'nearest neighbour {nn:.4f}')
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.axhline(TRAIN_THRESHOLD, color='#6250d6', lw=1, ls='--', label=f'threshold {TRAIN_THRESHOLD}')
            ax.legend(frameon=False, fontsize=8)
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels([f'width {w}\n{u} updates' for w, u in cells], fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel('mean E (per-φ mean, then over φ)')
    fig.tight_layout()
    fig.savefig(out / 'figures/capacity.png', dpi=160)
    plt.close(fig)


def tables(out, cells, per_model, decision, worst):
    f = lambda x, d=4: '—' if x is None or not np.isfinite(x) else f'{x:.{d}f}'
    pct = lambda x: '—' if x is None or not np.isfinite(x) else f'{100 * x:.1f}%'
    rng = lambda s, k, d=4: f"{f(s[f'{k}_mean'], d)} [{f(s[f'{k}_min'], d)}, {f(s[f'{k}_max'], d)}]"
    lines = ['# M18 容量检验（自动生成）', '', '每格 3 个 seed 的均值 [最小, 最大]；E 先在每个 φ 内平均再对 φ 平均。', '',
             '|宽度|更新|参数量|训练秒|u+投影 val E|自身 train φ E|val 一般 − train|diffusion − 最近邻|E≤0.055|val 对称 E|',
             '|---:|---:|---:|---:|---|---|---|---|---:|---|']
    for s in cells:
        lines.append(f"|{s['width']}|{s['updates']}|{s['parameters_mean']:,.0f}|{s['seconds_training_mean']:.0f}|{rng(s, 'val_E')}|"
                     f"{rng(s, 'train_E')}|{rng(s, 'val_minus_train')}|{rng(s, 'diffusion_minus_nn')}|{pct(s['val_E055_mean'])}|"
                     f"{rng(s, 'val_symmetric_E')}|")
    lines += ['', f"最近邻 val E：{f(per_model[0]['nn_E'])}（数据相同，各模型一致）。", '']
    if decision.get('label') != 'smoke':
        d = decision
        lines += ['## 判读（规则运行前固定）', '',
                  f"基线 256×8000：val {f(d['baseline']['val_mean'])}（最小 {f(d['baseline']['val_min'])}），train {f(d['baseline']['train_mean'])}（最小 {f(d['baseline']['train_min'])}）。",
                  f"目标 1024×32000：val {f(d['target']['val_mean'])}（最大 {f(d['target']['val_max'])}），train {f(d['target']['train_mean'])}。",
                  f"train ≤ {TRAIN_THRESHOLD}：{d['train_at_or_below_threshold']}；val 下降：{d['val_down']}；train 不降：{d['train_not_down']}。",
                  f"**判读 {d['label']}：{d['text']}。**", '']
    lines += ['## M15 最差 5 个 val φ（u+投影 E，seed 均值）', '', '|宽度|更新|' + '|'.join(worst) + '|', '|---:|---:|' + '---:|' * len(worst)]
    for s in cells:
        lines.append(f"|{s['width']}|{s['updates']}|" + '|'.join(f(s[f'worst_{p}_mean']) for p in worst) + '|')
    lines += ['', '## 每个模型', '', '|模型|val E|train E|E≤0.055|训练秒|', '|---|---:|---:|---:|---:|']
    for e in per_model:
        lines.append(f"|{e['model']}|{f(e['val_E'])}|{f(e['train_E'])}|{pct(e['val_E055'])}|{e['seconds_training']:.0f}|")
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')


def run_all(smoke):
    flag = ['--smoke'] if smoke else []
    for phase, python in (('prepare', c.AI), ('run', c.AI), ('evaluate', c.ERG), ('report', c.ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'capacity.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)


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
