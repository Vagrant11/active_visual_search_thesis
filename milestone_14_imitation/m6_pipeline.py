"""第 1–2 步：M6 单峰数据上的三种学生（最近邻 / MSE 回归 / 条件 diffusion），只用 train/val。

阶段（各自排他标记，不自动重跑）：
  prepare  (erg) 只抽取 M6 的 train/val 行，计算 planner 的 Λ，冻结协议
  train    (ai)  训练 diffusion 与回归各一次（8000 更新，取最后权重），生成 val 输出
  evaluate (erg) planner 的 E、原始输出约束、tf 比、时间缩放倍数、r=σ 模态
  report   (erg) 汇总表和 REPORT.md（可重建，不重新计算结果）
  all      依次在对应环境中运行以上四个阶段
--smoke 仅做运行检查：200 更新、3 个 val φ、每 φ 2 条，输出到 m6_smoke/，不作为结果。
"""
from runtime import HERE, ROOT, THREADS
import argparse
import subprocess
import sys
import time
import traceback
import numpy as np
from common import (AI, ERG, M6_DATA, M7, M7_STAGE4, N, SEED, CONSTANT, GAMMA, INEQ_TOL, M7_STAGE4_E_MEAN,
                    write_json, read_json, write_csv, load_npz, sha256, inventory,
                    linear_scaling, condition_scaling, reconstruct, constraint_metrics)

# 结构与优化设置沿用 M7 pilot.py / debug stage 4；回归沿用 M9 regression_fixed_constants（宽 283、95 维输出）。
STEPS = 100
WIDTH = 256
REG_WIDTH = 283
LAYERS = 3
TIME_DIM = 32
BATCH = 64
LR = 1e-3
UPDATES = 8000
SAMPLES = 16
DIFFUSION_RNG = 20261110       # M7 debug SEED 20261010 + 100（stage 4 训练随机流）
REGRESSION_RNG = SEED + 2      # M9 regression_rng_seed
VAL_NOISE_SEED = SEED + 17     # 仅用于 val 损失曲线（诊断，不选 checkpoint）
METHODS = ('diffusion', 'regression', 'nn_lambda', 'nn_raw', 'ETO')


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'm6_smoke', updates=200, samples=2, val_phi=3, smoke=True)
    return dict(out=HERE / 'm6', updates=UPDATES, samples=SAMPLES, val_phi=None, smoke=False)


# ---------------------------------------------------------------- prepare (erg)
def prepare(cfg):
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    keys = ('positions', 'velocities', 'controls', 'tf', 'phi_k', 'phi_seed', 'init_id', 'center', 'ergodicity')
    with np.load(M6_DATA, allow_pickle=False) as d:
        split = d['split']
        # 只保留 train/val 行；test 行不写出、不进入任何后续计算。
        keep = np.isin(split, ['train', 'val'])
        assert d['valid'][keep].all()
        data = {k: d[k][keep].copy() for k in keys}
        data.update(split=split[keep].copy(), m6_row=np.flatnonzero(keep),
                    basis_k=d['basis_k'].copy(), basis_hk=d['basis_hk'].copy())
    train = np.flatnonzero(data['split'] == 'train')
    targets = np.column_stack((data['positions'].reshape(len(data['tf']), 100), data['tf']))
    constant = np.flatnonzero(np.ptp(targets[train], axis=0) == 0)
    assert constant.tolist() == CONSTANT.tolist()
    for seed in np.unique(data['phi_seed']):
        rows = data['phi_seed'] == seed
        # 同一 φ 的三条解共享 φ_k、中心和 split。
        assert (data['phi_k'][rows] == data['phi_k'][rows][0]).all()
        assert (data['center'][rows] == data['center'][rows][0]).all()
        assert len(set(data['split'][rows])) == 1
    from milestone_3 import planner
    basis = planner.BasisFunc([8, 8])
    np.testing.assert_array_equal(np.asarray(basis.k_list), data['basis_k'])
    lamk = np.asarray(planner.ErgodicMetric(basis).lamk)
    np.savez_compressed(out / 'train_val.npz', **data, lamk=lamk)
    protocol = dict(
        data=str(M6_DATA.relative_to(ROOT)), data_sha256=sha256(M6_DATA), split='M6 original (seed 20261007): 160/20/20 phi; test rows not extracted',
        train_rows=len(train), train_phi=len(np.unique(data['phi_seed'][train])),
        val_rows=int((data['split'] == 'val').sum()), val_phi=len(np.unique(data['phi_seed'][data['split'] == 'val'])),
        condition='phi_k, BasisFunc([8,8]) 64 coefficients; train-only per-dimension z-score, std floor 1e-3',
        target='50x2 positions + tf (101); constant dims [0,1,2,3,98,99] excluded from diffusion noise/loss and regression outputs',
        target_scaling='global linear [-1,1] for BOTH models: positions physical [0,1], tf train [min,max]',
        diffusion=dict(recipe='M7 debug stage 4', width=WIDTH, hidden_layers=LAYERS, time_embedding=TIME_DIM, steps=STEPS,
                       schedule='cosine s=0.008, beta max 0.999', prediction='clean x0',
                       sampler='stochastic DDPM ancestral, posterior variance, x0 clipped to [-1,1] each step, constants written back',
                       samples_per_phi=cfg['samples'], sample_seed='20261009+10000+phi_seed*16+sample_id', training_rng=DIFFUSION_RNG),
        regression=dict(recipe='M9 regression_fixed_constants with linear [-1,1] targets', width=REG_WIDTH, hidden_layers=LAYERS,
                        outputs=95, training_rng=REGRESSION_RNG, init='seed 20261009 after constructing diffusion (M9 stream)'),
        training=dict(updates=cfg['updates'], batch=BATCH, sampling='with replacement', optimizer='Adam', lr=LR,
                      weights='final update for both; val loss recorded only as curve', threads=THREADS),
        nearest=dict(main='Lambda-weighted sum_k lamk (phi_k - phi_k\')^2 over train rows; tie -> shortest tf (then lowest row)',
                     raw='unweighted sum (phi_k - phi_k\')^2, first train row on ties (M7 rule)'),
        lamk='planner ErgodicMetric(BasisFunc([8,8])).lamk = (1+|k_int|^2)^(-3/2); basis.k_list already includes pi',
        evaluation=dict(E='milestone_3/planner.py:87 get_ck + ErgodicMetric, dt=tf/50', E_main='<= 0.05+1e-6 (tolerance)',
                        E_also=['<=0.05 strict', '<=0.055', '<=0.06'],
                        constraints='raw outputs; v0..v48 = diff(p)/dt, v49=0; u0..u48 = diff(v)/dt; |u|<=1+1e-6 per component; '
                                    '||v||^2<=1+1e-6; [0,1]^2 with 1e-6 (strict also); endpoint component error <=1e-5',
                        scale_factor='max(1, max||v||, sqrt(max|u|)); raw value also kept', tf_ratio='student tf / mean tf of the phi\'s ETO solutions',
                        modes='M13 classify copied verbatim, r = sigma = 0.13, single peak: 到达/未到达'),
        check=f'diffusion val E mean vs M7 stage 4 {M7_STAGE4_E_MEAN}; >10% deviation -> stop and investigate',
        smoke=cfg['smoke'], test_used=False)
    write_json(out / 'protocol.json', protocol)
    print(f"prepare: {len(train)} train rows, {protocol['val_rows']} val rows; test rows not extracted.", flush=True)


# ---------------------------------------------------------------- train + generate (ai)
def train_generate(cfg):
    import torch
    from torch import nn
    out = cfg['out']
    with (out / 'training_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    data = load_npz(out / 'train_val.npz')
    train = np.flatnonzero(data['split'] == 'train')
    val = np.flatnonzero(data['split'] == 'val')
    targets = np.column_stack((data['positions'].reshape(len(data['tf']), 100), data['tf']))
    active = np.setdiff1d(np.arange(101), CONSTANT)
    cs = condition_scaling(data['phi_k'][train])
    ys = linear_scaling(data['tf'][train])
    known = targets[train[0], CONSTANT]
    np.savez_compressed(out / 'scaling.npz', **cs, **ys, constant=CONSTANT, active=active, known_physical=known)
    checks = {}
    # 与 M7 冻结的归一化/尺度逐元素核对（只读）。
    m7_norm = load_npz(M7 / 'formal/normalization.npz')
    m7_scale = load_npz(M7_STAGE4 / 'scaling.npz')
    checks['condition_scaling_equals_M7'] = bool(np.array_equal(cs['c_mean'], m7_norm['c_mean']) and np.array_equal(cs['c_std'], m7_norm['c_std']))
    checks['target_scaling_equals_M7_stage4'] = bool(np.array_equal(ys['y_mean'], m7_scale['y_mean']) and np.array_equal(ys['y_std'], m7_scale['y_std']))

    # 100 步余弦日程，与 M7 pilot.py:121–129 相同。
    grid = torch.linspace(0, 1, STEPS + 1, dtype=torch.float64)
    cosine = torch.cos((grid + .008) / 1.008 * np.pi / 2).square()
    cumulative = cosine / cosine[0]
    beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=.999).float()
    alpha = 1 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    previous_bar = torch.cat((torch.ones(1), alpha_bar[:-1]))
    posterior_variance = beta * (1 - previous_bar) / (1 - alpha_bar)
    np.savez_compressed(out / 'schedule.npz', beta=beta.numpy(), alpha_bar=alpha_bar.numpy(), posterior_variance=posterior_variance.numpy())
    m7_schedule = load_npz(M7 / 'formal/schedule.npz')
    checks['schedule_equals_M7'] = bool(all(np.array_equal(m7_schedule[k], v.numpy()) for k, v in
                                            (('beta', beta), ('alpha_bar', alpha_bar), ('posterior_variance', posterior_variance))))

    def time_embedding(t):
        # M7 pilot.py:133：32 维固定正余弦编码。
        frequency = torch.exp(-np.log(10000.) * torch.arange(TIME_DIM // 2) / (TIME_DIM // 2 - 1))
        angle = t.float()[:, None] * frequency[None, :]
        return torch.cat((angle.sin(), angle.cos()), dim=1)

    def mlp(input_dim, width, output_dim=101):
        # M7 pilot.py:139：三个 SiLU 隐藏层，输出层不截断。
        modules = []
        dimensions = [input_dim] + [width] * LAYERS + [output_dim]
        for index in range(len(dimensions) - 1):
            modules.append(nn.Linear(dimensions[index], dimensions[index + 1]))
            if index < len(dimensions) - 2:
                modules.append(nn.SiLU())
        return nn.Sequential(*modules)

    # 初始化随机流与 M7 stage 4 / M9 相同：先构造 diffusion，再构造回归；回归输出头只保留 95 个活动维。
    torch.manual_seed(SEED)
    diffusion = mlp(101 + TIME_DIM + 64, WIDTH)
    regression = mlp(64, REG_WIDTH)
    head = regression[-1]
    new_head = nn.Linear(head.in_features, len(active))
    with torch.no_grad():
        new_head.weight.copy_(head.weight[active])
        new_head.bias.copy_(head.bias[active])
    regression[-1] = new_head
    parameters = {name: sum(p.numel() for p in model.parameters()) for name, model in (('diffusion', diffusion), ('regression', regression))}

    cond = torch.tensor((data['phi_k'] - cs['c_mean']) / cs['c_std'], dtype=torch.float32)
    scaled = (targets - ys['y_mean']) / ys['y_std']
    clean = torch.tensor(scaled[train], dtype=torch.float32)
    condition = torch.tensor((data['phi_k'][train] - cs['c_mean']) / cs['c_std'], dtype=torch.float32)
    fixed_value = clean[0, CONSTANT]
    vg = torch.Generator().manual_seed(VAL_NOISE_SEED)
    val_t = torch.randint(STEPS, (5, len(val)), generator=vg)
    val_noise = torch.randn((5, len(val), 101), generator=vg)
    val_clean = torch.tensor(scaled[val], dtype=torch.float32)
    curves = []

    # Diffusion：M7 debug stage 4（ablate.py:55 fit），常量不加噪、不进损失，直接预测干净样本。
    generator = torch.Generator().manual_seed(DIFFUSION_RNG)
    optimizer = torch.optim.Adam(diffusion.parameters(), lr=LR)
    started = time.perf_counter()
    block = []
    for update in range(1, cfg['updates'] + 1):
        idx = torch.randint(len(train), (BATCH,), generator=generator)
        t = torch.randint(STEPS, (len(idx),), generator=generator)
        noise = torch.randn((len(idx), 101), generator=generator)
        ab = alpha_bar[t, None]
        noisy = ab.sqrt() * clean[idx] + (1 - ab).sqrt() * noise
        noisy[:, CONSTANT] = fixed_value
        predicted = diffusion(torch.cat((noisy, time_embedding(t), condition[idx]), dim=1))
        loss = (predicted[:, active] - clean[idx][:, active]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        block.append(float(loss.detach()))
        if update % 100 == 0:
            with torch.inference_mode():
                errors = []
                for tv, nv in zip(val_t, val_noise):
                    ab = alpha_bar[tv, None]
                    noisy = ab.sqrt() * val_clean + (1 - ab).sqrt() * nv
                    noisy[:, CONSTANT] = fixed_value
                    p = diffusion(torch.cat((noisy, time_embedding(tv), cond[val]), dim=1))
                    errors.append(float((p[:, active] - val_clean[:, active]).square().mean()))
            curves.append(dict(model='diffusion', update=update, train_loss=float(np.mean(block)), val_loss=float(np.mean(errors))))
            block = []
    seconds = {'diffusion': time.perf_counter() - started}
    torch.save(diffusion.state_dict(), out / 'diffusion.pt')

    # 回归：M9 regression_fixed_constants 的循环；目标改为线性 [-1,1]，取第 8000 次更新的最后权重。
    reg_target = torch.tensor(scaled[:, active], dtype=torch.float32)
    train_ids = torch.tensor(train)
    rng = torch.Generator().manual_seed(REGRESSION_RNG)
    optimizer = torch.optim.Adam(regression.parameters(), lr=LR)
    started = time.perf_counter()
    block = []
    for update in range(1, cfg['updates'] + 1):
        ids = train_ids[torch.randint(len(train), (BATCH,), generator=rng)]
        loss = (regression(cond[ids]) - reg_target[ids]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        block.append(float(loss.detach()))
        if update % 80 == 0:
            with torch.inference_mode():
                val_loss = float((regression(cond[val]) - reg_target[val]).square().mean())
            curves.append(dict(model='regression', update=update, train_loss=float(np.mean(block)), val_loss=val_loss))
            block = []
    seconds['regression'] = time.perf_counter() - started
    torch.save(regression.state_dict(), out / 'regression.pt')
    write_csv(out / 'training_curve.csv', curves)

    # 与 M7 stage 4 已保存权重逐元素比较（仅正式运行；只读）。
    if not cfg['smoke']:
        reference = torch.load(M7_STAGE4 / 'model.pt', weights_only=True)
        mine = diffusion.state_dict()
        diff = {k: float((mine[k] - reference[k]).abs().max()) for k in reference}
        checks['diffusion_weights_max_abs_diff_vs_M7_stage4'] = max(diff.values())
        checks['diffusion_weights_bitwise_equal_M7_stage4'] = bool(all(torch.equal(mine[k], reference[k]) for k in reference))
    write_json(out / 'training.json', dict(parameters=parameters, seconds=seconds, updates=cfg['updates'], train_rows=len(train),
                                           weights='final update, no checkpoint selection', checks=checks,
                                           torch_version=torch.__version__, threads=THREADS))
    diffusion.eval()
    regression.eval()

    # 采样：M7 debug ablate.py:133 sampler（stage 4：预测 x0、裁剪到 [-1,1]、常量写回）。
    prev = torch.cat((torch.ones(1), alpha_bar[:-1]))
    coef0 = beta * prev.sqrt() / (1 - alpha_bar)
    coefx = alpha.sqrt() * (1 - prev) / (1 - alpha_bar)
    lower = torch.tensor((ys['lower_physical'] - ys['y_mean']) / ys['y_std'], dtype=torch.float32)
    upper = torch.tensor((ys['upper_physical'] - ys['y_mean']) / ys['y_std'], dtype=torch.float32)
    fixed = torch.tensor((known - ys['y_mean'][CONSTANT]) / ys['y_std'][CONSTANT], dtype=torch.float32)

    def sample(c, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn((1, 101), generator=g)
        x[:, CONSTANT] = fixed
        for step in reversed(range(STEPS)):
            prediction = diffusion(torch.cat((x, time_embedding(torch.tensor([step])), c), dim=1))
            estimate = torch.maximum(torch.minimum(prediction, upper), lower)
            estimate[:, CONSTANT] = fixed
            mean = coef0[step] * estimate + coefx[step] * x if step else estimate
            x = mean + posterior_variance[step].sqrt() * torch.randn(x.shape, generator=g) if step else mean
            x[:, CONSTANT] = fixed
        value = x[0].numpy().astype(np.float64) * ys['y_std'] + ys['y_mean']
        value[CONSTANT] = known
        z = x[0].numpy()
        # tf 是否正好落在裁剪边界（最后一步 x=裁剪后的 x0，等于 ±1 即被裁剪）。
        return value, dict(tf_at_lower=bool(z[100] == lower[100].item()), tf_at_upper=bool(z[100] == upper[100].item()),
                           position_coords_at_bound=int(np.sum((z[:100] == lower[:100].numpy()) | (z[:100] == upper[:100].numpy()))))

    lamk = data['lamk']
    phis = np.unique(data['phi_seed'][val])
    if cfg['val_phi']:
        phis = phis[:cfg['val_phi']]
    records, values = [], []

    def add(value, **fields):
        base = dict(method='', phi_seed=-1, sample_id=0, sample_seed=-1, source_row=-1, nearest_row=-1, nearest_phi_seed=-1,
                    nearest_init_id=-1, nn_distance=np.nan, nn_candidate_rows=0, nn_candidate_phi=0, tf_at_lower=False, tf_at_upper=False,
                    position_coords_at_bound=0, generation_seconds=np.nan)
        base.update(fields)
        records.append(base)
        values.append(value)

    with torch.inference_mode():
        for phi in phis:
            source = int(val[np.flatnonzero(data['phi_seed'][val] == phi)[0]])
            c = cond[source:source + 1]
            for sid in range(cfg['samples']):
                seed = SEED + 10000 + int(phi) * SAMPLES + sid
                started = time.perf_counter()
                value, info = sample(c, seed)
                add(value, method='diffusion', phi_seed=int(phi), sample_id=sid, sample_seed=seed, source_row=source,
                    generation_seconds=time.perf_counter() - started, **info)
            started = time.perf_counter()
            output = regression(c)[0].numpy().astype(np.float64)
            value = np.empty(101)
            value[active] = output * ys['y_std'][active] + ys['y_mean'][active]
            value[CONSTANT] = known
            add(value, method='regression', phi_seed=int(phi), source_row=source, generation_seconds=time.perf_counter() - started)
            # 最近邻（主）：Λ 加权 Fourier 距离；同一 φ 的多条解距离相同，取 tf 最短（再按行号）。
            started = time.perf_counter()
            d = np.sum(lamk * (data['phi_k'][train] - data['phi_k'][source])**2, axis=1)
            candidates = train[d == d.min()]
            row = int(candidates[np.lexsort((candidates, data['tf'][candidates]))[0]])
            add(targets[row].copy(), method='nn_lambda', phi_seed=int(phi), source_row=source, nearest_row=row,
                nearest_phi_seed=int(data['phi_seed'][row]), nearest_init_id=int(data['init_id'][row]), nn_distance=float(d.min()), nn_candidate_rows=len(candidates),
                nn_candidate_phi=len(np.unique(data['phi_seed'][candidates])), generation_seconds=time.perf_counter() - started)
            # 最近邻（对照 M7）：无权欧氏距离，并列取最早 train 行。
            started = time.perf_counter()
            d = np.sum((data['phi_k'][train] - data['phi_k'][source])**2, axis=1)
            row = int(train[np.argmin(d)])
            add(targets[row].copy(), method='nn_raw', phi_seed=int(phi), source_row=source, nearest_row=row,
                nearest_phi_seed=int(data['phi_seed'][row]), nearest_init_id=int(data['init_id'][row]), nn_distance=float(d.min()),
                nn_candidate_rows=int(np.sum(d == d.min())), nn_candidate_phi=len(np.unique(data['phi_seed'][train[d == d.min()]])),
                generation_seconds=time.perf_counter() - started)
            for row in val[data['phi_seed'][val] == phi]:
                add(targets[row].copy(), method='ETO', phi_seed=int(phi), sample_id=int(data['init_id'][row]), source_row=int(row))
    archive = {k: np.asarray([r[k] for r in records]) for k in records[0]}
    np.savez_compressed(out / 'val_outputs.npz', values=np.asarray(values), **archive)
    write_csv(out / 'generation.csv', records)
    print(f'train: parameters {parameters}; {len(records)} val outputs for {len(phis)} phi.', flush=True)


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
    teacher_tf = {int(p): float(data['tf'][(data['phi_seed'] == p) & (data['split'] == 'val')].mean())
                  for p in np.unique(outputs['phi_seed'])}
    rows = []
    for i, value in enumerate(outputs['values']):
        xy = value[:100].reshape(N, 2)
        tf = float(value[100])
        source = int(outputs['source_row'][i])
        phi = int(outputs['phi_seed'][i])
        row = {k: outputs[k][i].item() for k in outputs if k != 'values'}
        row.update(constraint_metrics(xy, tf))
        row.update(E=np.nan, mode='', tau_1=np.nan, evaluation_error='')
        try:
            if row['finite'] and tf > 0:
                ck = planner.get_ck(planner.jnp.array(xy), basis, tf, tf / N)
                row['E'] = float(metric(ck, planner.jnp.array(data['phi_k'][source])))
            if row['method'] == 'ETO':
                # 已存 ETO 的 E 复现；位置差分重建与保存的速度/控制一致（u_49 不可识别，不比较）。
                assert abs(row['E'] - data['ergodicity'][source]) <= 1e-12
                v, u = reconstruct(xy, tf)
                row['eto_velocity_reconstruction_error'] = float(np.abs(v - data['velocities'][source]).max())
                row['eto_control_reconstruction_error'] = float(np.abs(u - data['controls'][source][:-1]).max())
            m = mode_at_sigma(xy, tf, [data['center'][source]])
            row.update(mode=m['mode'], tau_1=np.nan if m['tau_1'] is None else m['tau_1'])
        except Exception:
            row['evaluation_error'] = traceback.format_exc()
        E = row['E']
        ok = np.isfinite(E)
        row.update(E_le_050_tol=bool(ok and E <= GAMMA + INEQ_TOL), E_le_050_strict=bool(ok and E <= GAMMA),
                   E_le_055=bool(ok and E <= .055), E_le_060=bool(ok and E <= .06),
                   teacher_mean_tf=teacher_tf[phi], tf_ratio=tf / teacher_tf[phi],
                   scaled_tf_ratio=row['scale_factor'] * tf / teacher_tf[phi])
        rows.append(row)
    write_csv(out / 'val_results.csv', rows)
    write_json(out / 'val_results.json', rows)
    errors = sum(bool(r['evaluation_error']) for r in rows)
    print(f'evaluate: {len(rows)} rows, {errors} evaluation errors; no planner solves.', flush=True)


# ---------------------------------------------------------------- report (erg)
# (指标, 越小越好?)。"最好值"对每个指标单独取，不是同一条样本。
METRICS = [('E', True), ('E_le_050_tol', False), ('E_le_050_strict', False), ('E_le_055', False), ('E_le_060', False),
           ('tf_ratio', True), ('control_fail', True), ('speed_fail', True), ('bounds_fail', True), ('bounds_fail_strict', True),
           ('endpoint_fail', True), ('initial_velocity_fail', True), ('any_fail', True),
           ('scale_factor', True), ('scale_factor_raw', True), ('scaled_tf_ratio', True), ('missed', True)]


def aggregate(rows, method):
    phis = sorted({r['phi_seed'] for r in rows if r['method'] == method})
    result = dict(method=method, phi=len(phis), outputs=sum(r['method'] == method for r in rows))
    for key, lower in METRICS:
        means, bests = [], []
        for p in phis:
            v = np.array([np.nan if r[key] is None else float(r[key])
                          for r in rows if r['method'] == method and r['phi_seed'] == p], dtype=float)
            means.append(np.nanmean(v))
            bests.append(np.nanmin(v) if lower else np.nanmax(v))
        result[key + '_mean'] = float(np.mean(means))
        result[key + '_best'] = float(np.mean(bests))
    return result


def report(cfg):
    out = cfg['out']
    rows = read_json(out / 'val_results.json')
    for r in rows:
        r['missed'] = r['mode'] == '未到达'
    training = read_json(out / 'training.json')
    outputs = load_npz(out / 'val_outputs.npz')
    summary = [aggregate(rows, m) for m in METHODS]
    write_csv(out / 'summary.csv', summary)
    by = {s['method']: s for s in summary}
    diffusion = [r for r in rows if r['method'] == 'diffusion']
    E = np.array([r['E'] for r in diffusion], dtype=float)
    deviation = abs(E.mean() - M7_STAGE4_E_MEAN) / M7_STAGE4_E_MEAN
    dmask = outputs['method'] == 'diffusion'
    clip = dict(samples=int(dmask.sum()), tf_at_lower=int(outputs['tf_at_lower'][dmask].sum()),
                tf_at_upper=int(outputs['tf_at_upper'][dmask].sum()),
                samples_with_position_at_bound=int((outputs['position_coords_at_bound'][dmask] > 0).sum()))
    # 逐 φ：模态（第 2 步）与最近邻选择。
    per_phi = []
    for p in sorted({r['phi_seed'] for r in rows}):
        get = lambda m: [r for r in rows if r['phi_seed'] == p and r['method'] == m]
        teacher = sorted({r['mode'] for r in get('ETO')})
        samples = [r['mode'] for r in get('diffusion')]
        nl, nr = get('nn_lambda')[0], get('nn_raw')[0]
        per_phi.append(dict(phi_seed=p, teacher_modes='|'.join(teacher), teacher_mode_count=len(teacher),
                            teacher_tf_mean=get('ETO')[0]['teacher_mean_tf'],
                            diffusion_reached=samples.count('到达'), diffusion_missed=samples.count('未到达'),
                            diffusion_classes_covered=len(set(samples) & set(teacher)),
                            regression_mode=get('regression')[0]['mode'], nn_lambda_mode=nl['mode'], nn_raw_mode=nr['mode'],
                            nn_lambda_phi=nl['nearest_phi_seed'], nn_raw_phi=nr['nearest_phi_seed'],
                            nn_same_phi=nl['nearest_phi_seed'] == nr['nearest_phi_seed'],
                            nn_lambda_candidate_phi=nl['nn_candidate_phi'], nn_lambda_candidate_rows=nl['nn_candidate_rows'],
                            nn_lambda_init_id=nl['nearest_init_id'], nn_raw_init_id=nr['nearest_init_id'],
                            diffusion_E_mean=float(np.mean([r['E'] for r in get('diffusion')])),
                            diffusion_E_min=float(np.min([r['E'] for r in get('diffusion')])),
                            regression_E=get('regression')[0]['E'], nn_lambda_E=nl['E'], nn_raw_E=nr['E']))
    write_csv(out / 'per_phi.csv', per_phi)
    eto = [r for r in rows if r['method'] == 'ETO']
    result = dict(
        smoke=cfg['smoke'], parameters=training['parameters'], training_seconds=training['seconds'], training_checks=training['checks'],
        diffusion_E=dict(mean=float(E.mean()), median=float(np.median(E)), min=float(E.min()), max=float(E.max()), n=len(E)),
        m7_check=dict(reference=M7_STAGE4_E_MEAN, relative_deviation=float(deviation), within_10_percent=bool(deviation <= .1)),
        tf_clip=clip, evaluation_errors=sum(bool(r['evaluation_error']) for r in rows),
        eto_reconstruction=dict(velocity_max_error=max(r['eto_velocity_reconstruction_error'] for r in eto),
                                control_max_error=max(r['eto_control_reconstruction_error'] for r in eto)),
        nn=dict(same_nearest_phi=sum(r['nn_same_phi'] for r in per_phi), phi=len(per_phi),
                lambda_cross_phi_ties=sum(r['nn_lambda_candidate_phi'] > 1 for r in per_phi)),
        modes=dict(teacher_single_class_phi=sum(r['teacher_mode_count'] == 1 for r in per_phi),
                   diffusion_covers_all_teacher_classes=sum(r['diffusion_classes_covered'] == r['teacher_mode_count'] for r in per_phi)),
        summary=summary)
    write_json(out / 'summary.json', result)
    write_report(out, result, by, per_phi, cfg)
    print(f"report: diffusion E mean {E.mean():.6f}, deviation vs M7 {deviation:.2%}", flush=True)


def write_report(out, result, by, per_phi, cfg):
    f = lambda x, d=6: '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'
    pct = lambda x: f'{100 * x:.2f}%'
    names = dict(diffusion='diffusion', regression='MSE 回归', nn_lambda='最近邻 Λ（主）', nn_raw='最近邻 无权（M7 规则）', ETO='ETO 老师')
    L = ['# M14 第 1–2 步：M6 val 上的三种学生' + ('（SMOKE，仅运行检查）' if cfg['smoke'] else ''), '',
         f"只用 M6 train/val；test 行未抽取。每个 φ：diffusion {cfg['samples']} 条（随机 DDPM）、回归 1 条、最近邻各 1 条、ETO 3 条（参照）。"
         f"均值/最好值：先在每个 φ 内对样本取均值或最好值（每个指标单独取），再对 {len(per_phi)} 个 φ 平均。单输出方法两者相同。", '']
    tc = result['training_checks']
    L += ['## 训练', '',
          f"参数量：diffusion {result['parameters']['diffusion']:,}，回归 {result['parameters']['regression']:,}。"
          f"训练时间（s）：diffusion {result['training_seconds']['diffusion']:.2f}，回归 {result['training_seconds']['regression']:.2f}。",
          '', '核对：' + '；'.join(f'{k}={v}' for k, v in tc.items()), '']
    L += ['## 主表（E 主口径为 ≤0.05+1e-6）', '',
          '|方法|统计|E|E≤0.05 容差|E≤0.05 严格|E≤0.055|E≤0.06|tf/老师均值|',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        s = by[m]
        for kind in (('mean', 'best') if m in ('diffusion', 'ETO') else ('mean',)):
            L.append(f"|{names[m]}|{'均值' if kind == 'mean' else '最好'}|{f(s['E_' + kind])}|{pct(s['E_le_050_tol_' + kind])}|"
                     f"{pct(s['E_le_050_strict_' + kind])}|{pct(s['E_le_055_' + kind])}|{pct(s['E_le_060_' + kind])}|{f(s['tf_ratio_' + kind], 4)}|")
    L += ['', '## 约束违反率（原始输出，无平滑/缩放；容差 1e-6，端点 1e-5）', '',
          '|方法|统计|\\|u\\|>1|‖v‖>1|越界[0,1]²|越界（严格）|端点|初速度|任一|tf 放大倍数|放大后 tf/老师|',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        s = by[m]
        for kind in (('mean', 'best') if m in ('diffusion', 'ETO') else ('mean',)):
            g = lambda k: s[k + '_' + kind]
            L.append(f"|{names[m]}|{'均值' if kind == 'mean' else '最好'}|{pct(g('control_fail'))}|{pct(g('speed_fail'))}|{pct(g('bounds_fail'))}|"
                     f"{pct(g('bounds_fail_strict'))}|{pct(g('endpoint_fail'))}|{pct(g('initial_velocity_fail'))}|{pct(g('any_fail'))}|"
                     f"{f(g('scale_factor'), 3)}|{f(g('scaled_tf_ratio'), 3)}|")
    L += ['', 'tf 放大倍数 = max(1, max‖v‖, √max|u|)；未截到 1 的原始值均值：' +
          '，'.join(f"{names[m]} {f(by[m]['scale_factor_raw_mean'], 3)}" for m in METHODS) + '。纯时间缩放不改变 E（ck 中 dt/tf=1/N）。', '']
    d, c = result['diffusion_E'], result['m7_check']
    L += ['## 与 M7 修复版核对', '',
          f"diffusion E（{d['n']} 条）：均值 {f(d['mean'])}，中位数 {f(d['median'])}，最小 {f(d['min'])}，最大 {f(d['max'])}。"
          f"M7 stage 4 基准 {f(c['reference'])}，相对偏差 {pct(c['relative_deviation'])}，{'≤' if c['within_10_percent'] else '>'}10%。", '',
          f"tf 落在裁剪边界：{result['tf_clip']['tf_at_lower']} 条在下界、{result['tf_clip']['tf_at_upper']} 条在上界（共 {result['tf_clip']['samples']} 条）；"
          f"有位置坐标正好在 0 或 1 的样本 {result['tf_clip']['samples_with_position_at_bound']} 条。", '',
          f"最近邻：Λ 加权与无权选中同一 train φ 的 val φ 有 {result['nn']['same_nearest_phi']}/{result['nn']['phi']} 个；"
          f"Λ 加权出现跨 φ 并列的 val φ {result['nn']['lambda_cross_phi_ties']} 个。", '',
          f"ETO 重建核对：位置差分速度与保存速度最大差 {result['eto_reconstruction']['velocity_max_error']:.3e}，"
          f"控制 u0–u48 最大差 {result['eto_reconstruction']['control_max_error']:.3e}。评测异常 {result['evaluation_errors']} 条。", '']
    L += ['## 第 2 步：r=σ=0.13 的模态（单峰：到达/未到达）', '',
          '|方法|未到达比例（均值）|未到达（最好）|', '|---|---:|---:|']
    for m in METHODS:
        L.append(f"|{names[m]}|{pct(by[m]['missed_mean'])}|{pct(by[m]['missed_best'])}|")
    L += ['', f"老师只有一类模态的 φ：{result['modes']['teacher_single_class_phi']}/{len(per_phi)}；"
          f"diffusion 16 条覆盖老师全部类别的 φ：{result['modes']['diffusion_covers_all_teacher_classes']}/{len(per_phi)}。", '',
          '|φ|老师模态|diffusion 到达/未到达|覆盖老师类数|回归|NN Λ|NN 无权|NN Λ 选中 φ/init|NN 无权选中 φ/init|',
          '|---:|---|---:|---:|---|---|---|---:|---:|']
    for r in per_phi:
        L.append(f"|{r['phi_seed']}|{r['teacher_modes']}|{r['diffusion_reached']}/{r['diffusion_missed']}|"
                 f"{r['diffusion_classes_covered']}/{r['teacher_mode_count']}|{r['regression_mode']}|{r['nn_lambda_mode']}|"
                 f"{r['nn_raw_mode']}|{r['nn_lambda_phi']}/{r['nn_lambda_init_id']}|{r['nn_raw_phi']}/{r['nn_raw_init_id']}|")
    L += ['', '明细：val_results.csv（逐条）、per_phi.csv、summary.csv/json、generation.csv、training_curve.csv。']
    (out / 'REPORT.md').write_text('\n'.join(L) + '\n')


# ---------------------------------------------------------------- orchestration
def run_all(smoke):
    started = time.perf_counter()
    flag = ['--smoke'] if smoke else []
    for phase, python in (('prepare', ERG), ('train', AI), ('evaluate', ERG), ('report', ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'm6_pipeline.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)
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
