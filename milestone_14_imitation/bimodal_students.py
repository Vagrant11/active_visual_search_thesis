"""第 5 步：双峰数据上的三种学生（最近邻 Λ / MSE 回归 / 条件 diffusion）。
配方与第 1 步相同（common.py、students.py），只换数据：bimodal/ 的 train（240 个一般 φ × 4 条解，全部有效解）训练，
val（30 个一般 φ + 10 个对称 φ）评测；test 行不抽取。

阶段（各自排他标记，不自动重跑）：
  prepare  (erg) 抽取 train/val 行，按 val 老师模态数分组，计算 planner 的 Λ，冻结协议
  train    (ai)  训练 diffusion 与回归各一次（8000 更新，取最后权重），生成 val 输出
  evaluate (erg) E、原始输出约束、tf 比、放大倍数、r=σ 模态；2 种模态 φ 的老师解逐节点平均（诊断）
  report   (erg) 分组汇总、逐 φ 模态表、诊断表、图、REPORT.md（可重建，不重新计算结果）
  all      依次在对应环境中运行以上四个阶段
--smoke 仅做运行检查：200 更新、每组 1 个 val φ、每 φ 2 条，输出到 bimodal_students_smoke/，不作为结果。
"""
import os
os.environ.setdefault('M14_THREADS', '4')   # 机器空闲后放到 4 线程；第 1 步为 2
from runtime import HERE, ROOT, THREADS
import argparse
import subprocess
import time
import traceback
import numpy as np
from common import (AI, ERG, N, SEED, CONSTANT, GAMMA, INEQ_TOL, UPDATES, SAMPLES, STEPS, WIDTH, REG_WIDTH, LAYERS, TIME_DIM,
                    BATCH, LR, DIFFUSION_RNG, REGRESSION_RNG, write_json, read_json, write_csv, load_npz, sha256, inventory,
                    nearest_lambda, linear_scaling, condition_scaling, constraint_metrics)
from m6_pipeline import METRICS, aggregate

DATA = HERE / 'bimodal'
METHODS = ('diffusion', 'regression', 'nn_lambda', 'ETO')
GROUPS = ('general_1', 'general_2', 'symmetric')
GROUP_NAMES = dict(general_1='一般·1 种模态', general_2='一般·2 种模态', symmetric='对称')
MODES = ('1→2', '2→1', '只到 1', '只到 2', '都没到')
INCOMPLETE = ('只到 1', '只到 2', '都没到')
# 第 1 步的指标；单峰的"未到达"换成双峰的"没有访问两个峰"（只到 1 / 只到 2 / 都没到）。
BIMODAL_METRICS = [m for m in METRICS if m[0] != 'missed'] + [('incomplete', True)]


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'bimodal_students_smoke', updates=200, samples=2, smoke=True)
    return dict(out=HERE / 'bimodal_students', updates=UPDATES, samples=SAMPLES, smoke=False)


def selected_phi(data, cfg):
    # 正式：全部 val φ（按编号）；smoke：每组第一个 val φ。
    val = data['split'] == 'val'
    phis = sorted(set(data['phi_id'][val]))
    if cfg['smoke']:
        group = {p: data['eval_group'][val][data['phi_id'][val] == p][0] for p in phis}
        phis = [next(p for p in phis if group[p] == g) for g in GROUPS]
    return phis


def blank(**fields):
    base = dict(method='', phi_id='', phi_index=-1, sample_id=0, sample_seed=-1, source_row=-1, nearest_row=-1,
                nearest_phi_id='', nearest_init_id=-1, nn_distance=np.nan, nn_candidate_rows=0, nn_candidate_phi=0,
                tf_at_lower=False, tf_at_upper=False, position_coords_at_bound=0, generation_seconds=np.nan)
    base.update(fields)
    return base


# ---------------------------------------------------------------- prepare (erg)
def prepare(cfg):
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    complete = read_json(DATA / 'COMPLETE.json')
    assert complete['verification_passed'] and complete['attempts'] == 1280
    manifest = read_json(DATA / 'manifest.json')
    index = {m['phi_id']: i for i, m in enumerate(manifest)}
    keys = ('positions', 'velocities', 'controls', 'tf', 'E', 'mode', 'tau_1', 'tau_2', 'phi_k', 'phi_grid', 'centers',
            'phi_id', 'group', 'init_id')
    with np.load(DATA / 'dataset.npz', allow_pickle=False) as d:
        split = d['split']
        # 只保留 train/val 行；test 行不写出、不进入任何后续计算。
        keep = np.isin(split, ['train', 'val'])
        assert d['valid'][keep].all()
        data = {k: d[k][keep].copy() for k in keys}
        data.update(split=split[keep].copy(), dataset_row=np.flatnonzero(keep), grid_points=d['grid_points'].copy(),
                    basis_k=d['basis_k'].copy())
    data['phi_index'] = np.array([index[p] for p in data['phi_id']])
    train = np.flatnonzero(data['split'] == 'train')
    val = np.flatnonzero(data['split'] == 'val')
    targets = np.column_stack((data['positions'].reshape(len(data['tf']), 100), data['tf']))
    constant = np.flatnonzero(np.ptp(targets[train], axis=0) == 0)
    assert constant.tolist() == CONSTANT.tolist()
    for p in np.unique(data['phi_id']):
        rows = data['phi_id'] == p
        # 同一 φ 的四条解共享 φ_k、密度、峰中心、组和 split。
        for k in ('phi_k', 'phi_grid', 'centers', 'group', 'split'):
            assert (data[k][rows] == data[k][rows][0]).all(), (p, k)
    # val φ 按老师的模态数分组：一般 φ 1 种 / 一般 φ 2 种 / 对称 φ。train 行不分组。
    data['eval_group'] = np.full(len(data['tf']), '', dtype='<U9')
    for p in np.unique(data['phi_id'][val]):
        rows = data['phi_id'] == p
        n = len(set(data['mode'][rows]))
        data['eval_group'][rows] = 'symmetric' if data['group'][rows][0] == 'symmetric' else f'general_{n}'
    from milestone_3 import planner
    basis = planner.BasisFunc([8, 8])
    np.testing.assert_array_equal(np.asarray(basis.k_list), data['basis_k'])
    lamk = np.asarray(planner.ErgodicMetric(basis).lamk)
    np.savez_compressed(out / 'train_val.npz', **data, lamk=lamk)
    groups = {g: len(set(data['phi_id'][val][data['eval_group'][val] == g])) for g in GROUPS}
    protocol = dict(
        data=str((DATA / 'dataset.npz').relative_to(ROOT)), data_sha256=sha256(DATA / 'dataset.npz'),
        split='bimodal config: general 240/30/30 phi, symmetric S_00-S_09 val; test rows not extracted',
        train_rows=len(train), train_phi=len(np.unique(data['phi_id'][train])),
        train_groups=sorted(set(data['group'][train])), val_rows=len(val), val_phi=len(np.unique(data['phi_id'][val])),
        val_groups=groups, condition='phi_k, BasisFunc([8,8]) 64 coefficients; train-only per-dimension z-score, std floor 1e-3',
        target='50x2 positions + tf (101); constant dims [0,1,2,3,98,99] excluded from diffusion noise/loss and regression outputs',
        target_scaling='global linear [-1,1] for BOTH models: positions physical [0,1], tf bimodal train [min,max] (sampler clip)',
        diffusion=dict(recipe='M7 debug stage 4 (students.py, same as step 1)', width=WIDTH, hidden_layers=LAYERS,
                       time_embedding=TIME_DIM, steps=STEPS, samples_per_phi=cfg['samples'],
                       sample_seed='20261009+10000+phi_index*16+sample_id, phi_index = position in bimodal/manifest.json',
                       training_rng=DIFFUSION_RNG),
        regression=dict(recipe='M9 regression_fixed_constants with linear [-1,1] targets (students.py, same as step 1)',
                        width=REG_WIDTH, hidden_layers=LAYERS, outputs=95, training_rng=REGRESSION_RNG),
        training=dict(updates=cfg['updates'], batch=BATCH, sampling='with replacement over all 960 train solutions',
                      optimizer='Adam', lr=LR, weights='final update for both; val loss recorded only as curve', threads=THREADS),
        nearest='Lambda-weighted sum_k lamk (phi_k - phi_k\')^2 over train rows; tie -> shortest tf (then lowest row)',
        evaluation=dict(E='milestone_3/planner.py get_ck + ErgodicMetric, dt=tf/50', E_main='<= 0.05+1e-6 (tolerance)',
                        constraints='same as step 1 (common.constraint_metrics)', tf_ratio='student tf / mean tf of the phi\'s 4 ETO solutions',
                        modes='M13 classify copied verbatim, r = sigma = 0.13, two peaks numbered as in bimodal/manifest.json',
                        groups='val phi by number of distinct teacher modes: general 1 / general 2 / symmetric',
                        diagnosis='phi with 2 teacher modes: node-wise mean of all 4 teacher solutions, tf mean; E and mode'),
        smoke=cfg['smoke'], test_used=False)
    write_json(out / 'protocol.json', protocol)
    print(f"prepare: {len(train)} train rows, {len(val)} val rows, val groups {groups}; test rows not extracted.", flush=True)


# ---------------------------------------------------------------- train + generate (ai)
def train_generate(cfg):
    import torch
    import students
    out = cfg['out']
    with (out / 'training_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    students.configure()
    data = load_npz(out / 'train_val.npz')
    train = np.flatnonzero(data['split'] == 'train')
    val = np.flatnonzero(data['split'] == 'val')
    targets = np.column_stack((data['positions'].reshape(len(data['tf']), 100), data['tf']))
    active = np.setdiff1d(np.arange(101), CONSTANT)
    cs = condition_scaling(data['phi_k'][train])
    ys = linear_scaling(data['tf'][train])
    known = targets[train[0], CONSTANT]
    np.savez_compressed(out / 'scaling.npz', **cs, **ys, constant=CONSTANT, active=active, known_physical=known)
    sched = students.schedule()
    np.savez_compressed(out / 'schedule.npz', **{k: sched[k].numpy() for k in students.SCHEDULE_KEYS})
    diffusion, regression = students.build_models(active)
    parameters = {name: sum(p.numel() for p in model.parameters()) for name, model in (('diffusion', diffusion), ('regression', regression))}

    cond = torch.tensor((data['phi_k'] - cs['c_mean']) / cs['c_std'], dtype=torch.float32)
    scaled = (targets - ys['y_mean']) / ys['y_std']
    clean = torch.tensor(scaled[train], dtype=torch.float32)
    condition = torch.tensor((data['phi_k'][train] - cs['c_mean']) / cs['c_std'], dtype=torch.float32)
    val_clean = torch.tensor(scaled[val], dtype=torch.float32)
    seconds = {}
    curves, seconds['diffusion'] = students.fit_diffusion(diffusion, sched, clean, condition, val_clean, cond[val], active, cfg['updates'])
    torch.save(diffusion.state_dict(), out / 'diffusion.pt')
    reg_target = torch.tensor(scaled[:, active], dtype=torch.float32)
    reg_curves, seconds['regression'] = students.fit_regression(regression, cond, reg_target, train, val, cfg['updates'])
    torch.save(regression.state_dict(), out / 'regression.pt')
    write_csv(out / 'training_curve.csv', curves + reg_curves)
    write_json(out / 'training.json', dict(parameters=parameters, seconds=seconds, updates=cfg['updates'], train_rows=len(train),
                                           train_phi=len(np.unique(data['phi_id'][train])),
                                           tf_clip_range=[float(data['tf'][train].min()), float(data['tf'][train].max())],
                                           weights='final update, no checkpoint selection', torch_version=torch.__version__,
                                           threads=THREADS))
    diffusion.eval()
    regression.eval()
    sample = students.sampler(diffusion, sched, ys, known)
    lamk = data['lamk']
    phis = selected_phi(data, cfg)
    records, values = [], []

    def add(value, **fields):
        records.append(blank(**fields))
        values.append(value)

    with torch.inference_mode():
        for phi in phis:
            rows = val[data['phi_id'][val] == phi]
            source = int(rows[0])
            index = int(data['phi_index'][source])
            c = cond[source:source + 1]
            for sid in range(cfg['samples']):
                seed = SEED + 10000 + index * SAMPLES + sid
                started = time.perf_counter()
                value, info = sample(c, seed)
                add(value, method='diffusion', phi_id=phi, phi_index=index, sample_id=sid, sample_seed=seed, source_row=source,
                    generation_seconds=time.perf_counter() - started, **info)
            started = time.perf_counter()
            value = students.regress(regression, c, ys, known, active)
            add(value, method='regression', phi_id=phi, phi_index=index, source_row=source,
                generation_seconds=time.perf_counter() - started)
            started = time.perf_counter()
            row, distance, candidates = nearest_lambda(lamk, data['phi_k'], data['tf'], train, data['phi_k'][source])
            add(targets[row].copy(), method='nn_lambda', phi_id=phi, phi_index=index, source_row=source, nearest_row=row,
                nearest_phi_id=str(data['phi_id'][row]), nearest_init_id=int(data['init_id'][row]), nn_distance=distance,
                nn_candidate_rows=len(candidates), nn_candidate_phi=len(np.unique(data['phi_id'][candidates])),
                generation_seconds=time.perf_counter() - started)
            for row in rows:
                add(targets[row].copy(), method='ETO', phi_id=phi, phi_index=index, sample_id=int(data['init_id'][row]),
                    source_row=int(row))
    archive = {k: np.asarray([r[k] for r in records]) for k in records[0]}
    np.savez_compressed(out / 'val_outputs.npz', values=np.asarray(values), **archive)
    write_csv(out / 'generation.csv', records)
    print(f'train: parameters {parameters}; seconds {seconds}; {len(records)} val outputs for {len(phis)} phi.', flush=True)


# ---------------------------------------------------------------- evaluate (erg)
def evaluate(cfg):
    out = cfg['out']
    with (out / 'evaluation_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    from milestone_3 import planner
    from m13_functions import mode_at_sigma
    data = load_npz(out / 'train_val.npz')
    outputs = load_npz(out / 'val_outputs.npz')
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    np.testing.assert_array_equal(np.asarray(metric.lamk), data['lamk'])
    val = np.flatnonzero(data['split'] == 'val')
    teacher = {p: val[data['phi_id'][val] == p] for p in np.unique(outputs['phi_id'])}
    records = [{k: outputs[k][i].item() for k in outputs if k != 'values'} for i in range(len(outputs['values']))]
    values = list(outputs['values'])
    # 诊断：有 2 种模态的 φ，老师全部解逐节点取平均（起终点各解相同，平均后不变），tf 取平均。
    for p, rows in teacher.items():
        if data['eval_group'][rows[0]] in ('general_2', 'symmetric'):
            mean = np.r_[data['positions'][rows].mean(axis=0).ravel(), data['tf'][rows].mean()]
            records.append(blank(method='teacher_mean', phi_id=p, phi_index=int(data['phi_index'][rows[0]]), sample_id=len(rows),
                                 source_row=int(rows[0])))
            values.append(mean)
    rows_out = []
    for record, value in zip(records, values):
        xy = value[:100].reshape(N, 2)
        tf = float(value[100])
        source = int(record['source_row'])
        phi = record['phi_id']
        row = dict(record, group=str(data['eval_group'][source]))
        row.update(constraint_metrics(xy, tf))
        row.update(E=np.nan, mode='', tau_1=np.nan, tau_2=np.nan, evaluation_error='')
        try:
            if row['finite'] and tf > 0:
                ck = planner.get_ck(planner.jnp.array(xy), basis, tf, tf / N)
                row['E'] = float(metric(ck, planner.jnp.array(data['phi_k'][source])))
            m = mode_at_sigma(xy, tf, data['centers'][source])
            row.update(mode=m['mode'], tau_1=np.nan if m['tau_1'] is None else m['tau_1'],
                       tau_2=np.nan if m['tau_2'] is None else m['tau_2'])
            if row['method'] == 'ETO':
                # 已存 ETO 的 E 与模态复现。
                assert abs(row['E'] - data['E'][source]) <= 1e-12
                assert row['mode'] == data['mode'][source]
        except Exception:
            row['evaluation_error'] = traceback.format_exc()
        E = row['E']
        ok = np.isfinite(E)
        teacher_tf = float(data['tf'][teacher[phi]].mean())
        positions = data['positions'][teacher[phi]]
        row.update(E_le_050_tol=bool(ok and E <= GAMMA + INEQ_TOL), E_le_050_strict=bool(ok and E <= GAMMA),
                   E_le_055=bool(ok and E <= .055), E_le_060=bool(ok and E <= .06), incomplete=row['mode'] in INCOMPLETE,
                   teacher_mean_tf=teacher_tf, tf_ratio=tf / teacher_tf, scaled_tf_ratio=row['scale_factor'] * tf / teacher_tf,
                   # 逐节点距离的均值：到老师平均轨迹、到最近的一条老师解。
                   distance_to_teacher_mean=float(np.linalg.norm(xy - positions.mean(axis=0), axis=1).mean()),
                   distance_to_nearest_teacher=float(np.linalg.norm(xy[None] - positions, axis=2).mean(axis=1).min()))
        rows_out.append(row)
    write_csv(out / 'val_results.csv', rows_out)
    write_json(out / 'val_results.json', rows_out)
    np.save(out / 'val_values.npy', np.asarray(values))
    errors = sum(bool(r['evaluation_error']) for r in rows_out)
    print(f'evaluate: {len(rows_out)} rows, {errors} evaluation errors; no planner solves.', flush=True)


# ---------------------------------------------------------------- report (erg)
def mode_counts(rows):
    return {m: sum(r['mode'] == m for r in rows) for m in MODES}


def report(cfg):
    out = cfg['out']
    rows = read_json(out / 'val_results.json')
    data = load_npz(out / 'train_val.npz')
    training = read_json(out / 'training.json')
    groups = [g for g in GROUPS if any(r['group'] == g for r in rows)]
    summary = []
    for g in groups:
        rg = [r for r in rows if r['group'] == g]
        for m in METHODS + ('teacher_mean',):
            if any(r['method'] == m for r in rg):
                summary.append(dict(group=g, **aggregate(rg, m, phi_key='phi_id', metrics=BIMODAL_METRICS)))
    write_csv(out / 'summary.csv', summary)
    clip = {g: dict(samples=sum(r['method'] == 'diffusion' and r['group'] == g for r in rows),
                    tf_at_lower=sum(r['method'] == 'diffusion' and r['group'] == g and r['tf_at_lower'] for r in rows),
                    tf_at_upper=sum(r['method'] == 'diffusion' and r['group'] == g and r['tf_at_upper'] for r in rows),
                    samples_with_position_at_bound=sum(r['method'] == 'diffusion' and r['group'] == g and r['position_coords_at_bound'] > 0
                                                       for r in rows)) for g in groups}
    modes = {g: {m: mode_counts([r for r in rows if r['group'] == g and r['method'] == m]) for m in METHODS + ('teacher_mean',)}
             for g in groups}
    per_phi, diagnosis = [], []
    for p in sorted({r['phi_id'] for r in rows}):
        get = lambda m: [r for r in rows if r['phi_id'] == p and r['method'] == m]
        eto, diff, reg, nn = get('ETO'), get('diffusion'), get('regression')[0], get('nn_lambda')[0]
        teacher = [m for m in MODES if any(r['mode'] == m for r in eto)]
        dc = mode_counts(diff)
        per_phi.append(dict(phi_id=p, group=eto[0]['group'], teacher_modes='|'.join(teacher), teacher_mode_count=len(teacher),
                            **{f'teacher_{m}': c for m, c in mode_counts(eto).items()},
                            teacher_tf_mean=eto[0]['teacher_mean_tf'],
                            **{f'diffusion_{m}': c for m, c in dc.items()},
                            diffusion_covered=sum(dc[m] > 0 for m in teacher),
                            regression_mode=reg['mode'], nn_lambda_mode=nn['mode'], nn_lambda_phi=nn['nearest_phi_id'],
                            nn_lambda_init_id=nn['nearest_init_id'], nn_lambda_candidate_phi=nn['nn_candidate_phi'],
                            diffusion_E_mean=float(np.mean([r['E'] for r in diff])), diffusion_E_min=float(np.min([r['E'] for r in diff])),
                            regression_E=reg['E'], nn_lambda_E=nn['E']))
        mean = get('teacher_mean')
        if mean:
            t = mean[0]
            diagnosis.append(dict(phi_id=p, group=t['group'], teacher_modes='，'.join(f'{m}×{c}' for m, c in mode_counts(eto).items() if c),
                                  teacher_E_max=max(r['E'] for r in eto),
                                  mean_E=t['E'], mean_mode=t['mode'], mean_tf=t['tf'], mean_scale_factor=t['scale_factor'],
                                  regression_E=reg['E'], regression_mode=reg['mode'], regression_tf=reg['tf'],
                                  regression_scale_factor=reg['scale_factor'],
                                  regression_to_teacher_mean=reg['distance_to_teacher_mean'],
                                  regression_to_nearest_teacher=reg['distance_to_nearest_teacher'],
                                  teacher_mean_to_nearest_teacher=t['distance_to_nearest_teacher']))
    write_csv(out / 'per_phi.csv', per_phi)
    if diagnosis:
        write_csv(out / 'diagnosis.csv', diagnosis)
    coverage = {g: {f'{k}/{n}': sum(r['group'] == g and r['teacher_mode_count'] == n and r['diffusion_covered'] == k for r in per_phi)
                    for n in (1, 2) for k in range(n + 1)} for g in groups}
    eto = [r for r in rows if r['method'] == 'ETO']
    result = dict(smoke=cfg['smoke'], parameters=training['parameters'], training_seconds=training['seconds'],
                  tf_clip_range=training['tf_clip_range'], threads=training['threads'],
                  val_phi={g: sum(r['group'] == g for r in per_phi) for g in groups}, tf_clip=clip, modes=modes, coverage=coverage,
                  evaluation_errors=sum(bool(r['evaluation_error']) for r in rows),
                  eto_E_max=max(r['E'] for r in eto), eto_any_fail=sum(r['any_fail'] for r in eto), summary=summary)
    write_json(out / 'summary.json', result)
    picks = figure(out, rows, data)
    write_report(out, result, summary, per_phi, diagnosis, picks, cfg)
    print('report: ' + '; '.join(f"{s['group']} {s['method']} E {s['E_mean']:.6f}" for s in summary), flush=True)


# 模态分类色（固定顺序，已用 dataviz 校验器检查）+ 线型作为第二编码；图中文字用英文。
MODE_STYLE = {'1→2': ('#2a78d6', '-'), '2→1': ('#eb6834', (0, (5, 2))), '只到 1': ('#1baf7a', ':'),
              '只到 2': ('#eda100', '-.'), '都没到': ('#e87ba4', (0, (1, 1)))}
MODE_ENGLISH = {'1→2': '1→2', '2→1': '2→1', '只到 1': 'only 1', '只到 2': 'only 2', '都没到': 'neither'}
INK = '#1a1a19'


def draw_scene(ax, phi, centers):
    # φ 热力图、r=σ 圆与峰编号、起终点、单位正方形。
    from matplotlib.patches import Circle
    from m13_functions import SIGMA, START, END
    ax.imshow(phi, origin='lower', extent=(0, 1, 0, 1), cmap='Greys', vmin=0, vmax=phi.max() * 2.2, interpolation='bilinear')
    for k, c in enumerate(centers):
        ax.add_patch(Circle(c, SIGMA, fill=False, ls='--', lw=0.8, ec='#3d3d3a'))
        ax.text(c[0], c[1], str(k + 1), ha='center', va='center', fontsize=10, color='#3d3d3a', fontweight='bold')
    ax.plot(*START, 'o', ms=7, mfc=INK, mec='white', mew=1.2, zorder=5)
    ax.plot(*END, 's', ms=7, mfc=INK, mec='white', mew=1.2, zorder=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')


def figure(out, rows, data):
    # 3 个对称 val φ + 2 个有 2 种模态的一般 val φ，各取编号最前的（不看学生结果）。
    group = {r['phi_id']: r['group'] for r in rows}
    picks = sorted(p for p in group if group[p] == 'symmetric')[:3] + sorted(p for p in group if group[p] == 'general_2')[:2]
    if picks:
        draw_rows(out, rows, data, picks, 'val_examples', 160)
    return picks


def draw_rows(out, rows, data, picks, name, dpi):
    # 每个 φ 一行四列：老师全部解 / 回归 / 最近邻 / diffusion，按模态上色。存 figures/<name>.png/.pdf。
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    values = np.load(out / 'val_values.npy')
    group = {r['phi_id']: r['group'] for r in rows}
    samples = sum(r['phi_id'] == picks[0] and r['method'] == 'diffusion' for r in rows)
    titles = ('Teacher (all ETO solutions)', 'MSE regression', 'Nearest neighbour (Λ)', f'Diffusion ({samples} samples)')
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    height = max(3.05 * len(picks) + 0.6, 4.2)    # 单行时留出列标题的空间；多行不受影响
    fig, axes = plt.subplots(len(picks), 4, figsize=(12, height), squeeze=False)
    for i, p in enumerate(picks):
        source = next(r['source_row'] for r in rows if r['phi_id'] == p)
        panels = (('ETO',), ('regression',), ('nn_lambda',), ('diffusion',))
        for j, (method,) in enumerate(panels):
            ax = axes[i, j]
            draw_scene(ax, data['phi_grid'][source], data['centers'][source])
            selected = [(r, values[n]) for n, r in enumerate(rows) if r['phi_id'] == p and r['method'] == method]
            for r, v in selected:
                color, ls = MODE_STYLE.get(r['mode'], ('#3d3d3a', '-'))
                ax.plot(v[:100:2], v[1:100:2], color=color, ls=ls, lw=1.6 if len(selected) == 1 else 1.1, alpha=0.9 if len(selected) <= 4 else 0.75)
            counts = mode_counts([r for r, _ in selected])
            label = ', '.join(f'{MODE_ENGLISH[m]} ×{c}' for m, c in counts.items() if c)
            if len(selected) == 1:
                label = f"{MODE_ENGLISH.get(selected[0][0]['mode'], '?')}, E={selected[0][0]['E']:.4f}"
            ax.text(0.02, 0.02, label, transform=ax.transAxes, fontsize=8, color=INK, va='bottom',
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85))
            if i == 0:
                ax.set_title(titles[j], fontsize=10)
        axes[i, 0].set_ylabel(f"{p} ({'symmetric' if group[p] == 'symmetric' else 'general, 2 modes'})", fontsize=9)
    handles = [Line2D([], [], color=c, ls=ls, lw=1.6, label=MODE_ENGLISH[m]) for m, (c, ls) in MODE_STYLE.items()]
    handles += [Line2D([], [], ls='', marker='o', mfc=INK, mec='white', ms=7, label='start'),
                Line2D([], [], ls='', marker='s', mfc=INK, mec='white', ms=7, label='end'),
                Line2D([], [], ls='--', color='#3d3d3a', lw=0.8, label='r = σ = 0.13')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=9)
    # 图例约占 0.5 英寸；5 行时与原来的 0.035 相同。
    fig.tight_layout(rect=(0, max(0.035, 0.5 / height), 1, 1))
    (out / 'figures').mkdir(exist_ok=True)
    fig.savefig(out / f'figures/{name}.png', dpi=dpi)
    fig.savefig(out / f'figures/{name}.pdf')
    plt.close(fig)


def write_report(out, result, summary, per_phi, diagnosis, picks, cfg):
    f = lambda x, d=6: '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'
    pct = lambda x: f'{100 * x:.2f}%'
    names = dict(diffusion='diffusion', regression='MSE 回归', nn_lambda='最近邻 Λ', ETO='ETO 老师', teacher_mean='老师逐节点平均')
    groups = list(result['val_phi'])
    L = ['# M14 第 5 步：双峰 val 上的三种学生' + ('（SMOKE，仅运行检查）' if cfg['smoke'] else ''), '',
         f"只用 bimodal train（960 条解，{cfg['updates']} 次更新）训练，只在 val 评测；test 行未抽取。"
         f"每个 φ：diffusion {cfg['samples']} 条（随机 DDPM）、回归 1 条、最近邻 1 条、ETO 4 条（参照）。"
         '均值/最好值：先在每个 φ 内对样本取均值或最好值（每个指标单独取），再对该组 φ 平均。单输出方法两者相同。', '',
         'val φ 分组：' + '，'.join(f"{GROUP_NAMES[g]} {n} 个" for g, n in result['val_phi'].items()) + '。', '',
         '## 训练', '',
         f"参数量：diffusion {result['parameters']['diffusion']:,}，回归 {result['parameters']['regression']:,}。"
         f"训练时间（s）：diffusion {result['training_seconds']['diffusion']:.2f}，回归 {result['training_seconds']['regression']:.2f}。"
         f"线程 {result['threads']}。tf 裁剪范围（train）：[{result['tf_clip_range'][0]:.4f}, {result['tf_clip_range'][1]:.4f}]。", '']
    L += ['## E 与 tf（E 主口径为 ≤0.05+1e-6）', '',
          '|组|方法|统计|E|E≤0.05 容差|E≤0.05 严格|E≤0.055|E≤0.06|tf/老师均值|',
          '|---|---|---|---:|---:|---:|---:|---:|---:|']
    kinds = lambda m: ('mean', 'best') if m in ('diffusion', 'ETO') else ('mean',)
    for s in summary:
        for kind in kinds(s['method']):
            L.append(f"|{GROUP_NAMES[s['group']]}|{names[s['method']]}|{'均值' if kind == 'mean' else '最好'}|{f(s['E_' + kind])}|"
                     f"{pct(s['E_le_050_tol_' + kind])}|{pct(s['E_le_050_strict_' + kind])}|{pct(s['E_le_055_' + kind])}|"
                     f"{pct(s['E_le_060_' + kind])}|{f(s['tf_ratio_' + kind], 4)}|")
    L += ['', '## 约束违反率（原始输出，无平滑/缩放；容差 1e-6，端点 1e-5）', '',
          '|组|方法|统计|\\|u\\|>1|‖v‖>1|越界[0,1]²|越界（严格）|端点|初速度|任一|tf 放大倍数|放大后 tf/老师|',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        for kind in kinds(s['method']):
            g = lambda k: s[k + '_' + kind]
            L.append(f"|{GROUP_NAMES[s['group']]}|{names[s['method']]}|{'均值' if kind == 'mean' else '最好'}|{pct(g('control_fail'))}|"
                     f"{pct(g('speed_fail'))}|{pct(g('bounds_fail'))}|{pct(g('bounds_fail_strict'))}|{pct(g('endpoint_fail'))}|"
                     f"{pct(g('initial_velocity_fail'))}|{pct(g('any_fail'))}|{f(g('scale_factor'), 3)}|{f(g('scaled_tf_ratio'), 3)}|")
    L += ['', 'tf 放大倍数 = max(1, max‖v‖, √max|u|)。纯时间缩放不改变 E。', '',
          '|组|diffusion 样本|tf 在下界|tf 在上界|有位置坐标正好在 0 或 1|', '|---|---:|---:|---:|---:|']
    for g in groups:
        c = result['tf_clip'][g]
        L.append(f"|{GROUP_NAMES[g]}|{c['samples']}|{c['tf_at_lower']}|{c['tf_at_upper']}|{c['samples_with_position_at_bound']}|")
    L += ['', f"评测异常 {result['evaluation_errors']} 条；ETO val 解 E 最大 {result['eto_E_max']:.12f}，约束检查不通过 {result['eto_any_fail']} 条。", '',
          '## 模态（r=σ=0.13）', '', '各方法输出的模态条数：', '',
          '|组|方法|条数|' + '|'.join(MODES) + '|', '|---|---|---:|' + '---:|' * len(MODES)]
    for g in groups:
        for m, counts in result['modes'][g].items():
            if sum(counts.values()):
                L.append(f"|{GROUP_NAMES[g]}|{names[m]}|{sum(counts.values())}|" + '|'.join(str(counts[k]) for k in MODES) + '|')
    L += ['', 'diffusion 覆盖老师模态数（k/n：老师 n 种，diffusion 样本覆盖其中 k 种）的 φ 数：', '',
          '|组|' + '|'.join(['0/1', '1/1', '0/2', '1/2', '2/2']) + '|', '|---|' + '---:|' * 5]
    for g in groups:
        L.append(f"|{GROUP_NAMES[g]}|" + '|'.join(str(result['coverage'][g][k]) for k in ('0/1', '1/1', '0/2', '1/2', '2/2')) + '|')
    L += ['', '逐 φ：', '',
          '|φ|组|老师模态（条数）|diffusion ' + '/'.join(MODES) + '|覆盖|回归|最近邻 Λ|NN 选中 φ/init|',
          '|---|---|---|---|---:|---|---|---|']
    for r in per_phi:
        teacher = '，'.join(f"{m}×{r['teacher_' + m]}" for m in MODES if r['teacher_' + m])
        L.append(f"|{r['phi_id']}|{GROUP_NAMES[r['group']]}|{teacher}|" + '/'.join(str(r['diffusion_' + m]) for m in MODES) +
                 f"|{r['diffusion_covered']}/{r['teacher_mode_count']}|{r['regression_mode']}|{r['nn_lambda_mode']}|"
                 f"{r['nn_lambda_phi']}/{r['nn_lambda_init_id']}|")
    if diagnosis:
        L += ['', '## 诊断：老师全部解逐节点平均 vs 回归（有 2 种模态的 φ，不训练）', '',
              '平均轨迹：4 条老师解逐节点取平均（起终点不变），tf 取 4 条的平均。距离 = 逐节点欧氏距离的平均。', '',
              '|φ|组|老师模态|老师 E 最大|平均轨迹 E|平均轨迹模态|平均 tf|平均放大倍数|回归 E|回归模态|回归 tf|回归放大倍数|'
              '回归–平均轨迹距离|回归–最近老师解距离|平均轨迹–最近老师解距离|',
              '|---|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
        for d in diagnosis:
            L.append(f"|{d['phi_id']}|{GROUP_NAMES[d['group']]}|{d['teacher_modes']}|{f(d['teacher_E_max'])}|{f(d['mean_E'])}|{d['mean_mode']}|"
                     f"{f(d['mean_tf'], 4)}|{f(d['mean_scale_factor'], 3)}|{f(d['regression_E'])}|{d['regression_mode']}|"
                     f"{f(d['regression_tf'], 4)}|{f(d['regression_scale_factor'], 3)}|{f(d['regression_to_teacher_mean'], 4)}|"
                     f"{f(d['regression_to_nearest_teacher'], 4)}|{f(d['teacher_mean_to_nearest_teacher'], 4)}|")
    if picks:
        L += ['', '## 图', '', f"`figures/val_examples.png`（及 .pdf）：{', '.join(picks)}。选取规则：编号最前的 3 个对称 val φ "
              '和编号最前的 2 个有 2 种模态的一般 val φ（不看学生结果）。每行四列：老师全部解 / 回归 / 最近邻 / diffusion 16 条；'
              '颜色与线型表示模态，背景为 φ 密度，虚线圆半径 σ。']
    L += ['', '明细：val_results.csv（逐条）、per_phi.csv、diagnosis.csv、summary.csv/json、generation.csv、training_curve.csv。']
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n')


# ---------------------------------------------------------------- orchestration
def run_all(smoke):
    started = time.perf_counter()
    flag = ['--smoke'] if smoke else []
    for phase, python in (('prepare', ERG), ('train', AI), ('evaluate', ERG), ('report', ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'bimodal_students.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)
    out = settings(smoke)['out']
    before = read_json(out / 'protected_before.json')
    after = inventory()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    write_json(out / 'integrity.json', dict(unchanged=not changed, changed_paths=changed, files=len(before),
                                            wall_seconds=time.perf_counter() - started, test_used=False))
    assert not changed, changed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', required=True, choices=('all', 'prepare', 'train', 'evaluate', 'report'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = settings(args.smoke)
    if args.phase == 'all':
        run_all(args.smoke)
    else:
        dict(prepare=prepare, train=train_generate, evaluate=evaluate, report=report)[args.phase](cfg)
