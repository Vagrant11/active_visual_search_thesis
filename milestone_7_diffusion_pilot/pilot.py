"""最小条件生成实验：训练、标准 DDPM 采样、旧 harness 评测都在本文件。"""
# 禁止产生旧目录中的字节码；所有新缓存也限制在 M7。
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE / '.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(HERE / '.cache')
os.environ['MPLBACKEND'] = 'Agg'

# 通用工具不依赖深度学习框架，因此同一文件也能在 erg 环境评测。
import argparse
import csv
import hashlib
import itertools
import json
import platform
import subprocess
import time
import traceback
import numpy as np

# 在看正式验证结果前固定设计；验证集只用于选择训练过程中的 checkpoint。
SEED = 20261009
STEPS = 100
WIDTH = 256
LAYERS = 3
TIME_DIM = 32
EPOCHS = 1000
BATCH = 64
LR = 1e-3
SAMPLES = 8
ERG_PYTHON = '/opt/miniconda3/envs/erg/bin/python'
FULL = ROOT / 'milestone_6_dataset_pilot/full'
SMOKE = ROOT / 'milestone_6_dataset_pilot/smoke'


def save_json(path, value):
    # JSON 不使用非标准 NaN；缺失数值明确写成 null。
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def save_csv(path, rows):
    # 每条样本保留一行，失败样本不删除。
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    # 保存输入文件指纹，便于确认训练使用的数据版本。
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(path):
    # 不允许 pickle，避免隐式对象反序列化。
    with np.load(path, allow_pickle=False) as source:
        return {k: source[k].copy() for k in source.files}


def masks_for_phase(data, phase):
    # 正式实验只使用原始 split；无效 ETO 轨迹不进入任何训练目标。
    valid = data['valid']
    if phase == 'formal':
        return {name: valid & (data['split'] == name) for name in ('train', 'val', 'test')}
    # smoke 没有 val：从正式训练 φ 借用两组用于运行检查，正式 test φ 完全不评测。
    available = np.unique(data['phi_seed'][valid & (data['split'] == 'train')])
    assert len(available) >= 3
    return dict(train=valid & np.isin(data['phi_seed'], available[:-2]),
                val=valid & (data['phi_seed'] == available[-2]),
                test=valid & (data['phi_seed'] == available[-1]))


def normalization(data, train_mask):
    # 将 50×2 位置展开，再拼接一个 tf，恰好 101 维。
    targets = np.column_stack((data['positions'].reshape(len(train_mask), -1), data['tf']))
    # 均值和尺度只能来自 valid train，绝不读取 val/test 统计量。
    c_mean = data['phi_k'][train_mask].mean(axis=0)
    c_std = np.maximum(data['phi_k'][train_mask].std(axis=0), 1e-3)
    y_mean = targets[train_mask].mean(axis=0)
    y_std = np.maximum(targets[train_mask].std(axis=0), 1e-3)
    # 1e-3 下限保护零频项和近乎常量的端点；tf 同样使用仿射归一化。
    return targets, dict(c_mean=c_mean, c_std=c_std, y_mean=y_mean, y_std=y_std)


def train_models(data, masks, output, phase):
    # 仅训练分支导入 PyTorch；评测分支继续使用原来的 JAX 环境。
    import torch
    from torch import nn
    # 固定随机数与线程数；不通过重启训练寻找更好的随机种子。
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    targets, norm = normalization(data, masks['train'])
    np.savez_compressed(output / 'normalization.npz', **norm)
    c = torch.tensor((data['phi_k'] - norm['c_mean']) / norm['c_std'], dtype=torch.float32)
    y = torch.tensor((targets - norm['y_mean']) / norm['y_std'], dtype=torch.float32)
    train_ids = torch.tensor(np.flatnonzero(masks['train']))
    val_ids = torch.tensor(np.flatnonzero(masks['val']))
    assert len(train_ids) and len(val_ids)

    # 100 步余弦噪声日程使最后一步接近纯高斯噪声；采样仍是标准 DDPM。
    grid = torch.linspace(0, 1, STEPS + 1, dtype=torch.float64)
    cosine = torch.cos((grid + .008) / 1.008 * np.pi / 2).square()
    cumulative = cosine / cosine[0]
    beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=.999).float()
    alpha = 1 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    previous_bar = torch.cat((torch.ones(1), alpha_bar[:-1]))
    posterior_variance = beta * (1 - previous_bar) / (1 - alpha_bar)
    np.savez_compressed(output / 'schedule.npz', beta=beta.numpy(), alpha_bar=alpha_bar.numpy(),
                        posterior_variance=posterior_variance.numpy())

    def time_embedding(t):
        # 用固定正余弦编码扩散步数，没有需要训练的位置编码参数。
        frequency = torch.exp(-np.log(10000.) * torch.arange(TIME_DIM // 2) / (TIME_DIM // 2 - 1))
        angle = t.float()[:, None] * frequency[None, :]
        return torch.cat((angle.sin(), angle.cos()), dim=1)

    def mlp(input_dim, width):
        # 三个隐藏层都使用 SiLU；最终层不截断输出。
        modules = []
        dimensions = [input_dim] + [width] * LAYERS + [101]
        for index in range(len(dimensions) - 1):
            modules.append(nn.Linear(dimensions[index], dimensions[index + 1]))
            if index < len(dimensions) - 2:
                modules.append(nn.SiLU())
        return nn.Sequential(*modules)

    def parameter_count(input_dim, width):
        # 回归网络输入较少，因此微调宽度来匹配有效参数量，避免填充无效输入。
        dims = [input_dim] + [width] * LAYERS + [101]
        return sum((a + 1) * b for a, b in zip(dims[:-1], dims[1:]))

    denoiser_dim = 101 + TIME_DIM + c.shape[1]
    budget = parameter_count(denoiser_dim, WIDTH)
    reg_width = min(range(128, 513), key=lambda w: abs(parameter_count(c.shape[1], w) - budget))
    models = dict(diffusion=mlp(denoiser_dim, WIDTH), regression=mlp(c.shape[1], reg_width))
    counts = {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}
    epochs = 3 if phase == 'smoke' else EPOCHS
    validation_every = 1 if phase == 'smoke' else 10
    config = dict(seed=SEED, phase=phase, steps=STEPS, schedule='cosine s=0.008, beta max=0.999',
                  prediction='epsilon', sampler='ancestral DDPM, posterior variance, no clipping/guidance/projection',
                  epochs=epochs, batch_size=BATCH, learning_rate=LR, optimizer='Adam',
                  diffusion_width=WIDTH, regression_width=reg_width, hidden_layers=LAYERS,
                  time_embedding_dim=TIME_DIM, parameters=counts, torch_version=torch.__version__,
                  device='cpu', threads=2, platform=platform.platform(), python=sys.version,
                  train_rows=len(train_ids), val_rows=len(val_ids),
                  selection='minimum fixed-noise validation MSE, checked every '+str(validation_every)+' epochs',
                  normalization='train-only per-coordinate affine standardization; std floor 0.001',
                  samples_per_phi=SAMPLES, nearest_neighbor='Euclidean distance of RAW Fourier coefficients; earliest training row breaks ties')
    save_json(output / 'training_config.json', config)
    curves = []
    training_seconds = {}
    selected_epochs = {}
    # 固定验证噪声与步数，减少 checkpoint 比较中的随机抖动。
    vg = torch.Generator().manual_seed(SEED + 17)
    val_t = torch.randint(STEPS, (5, len(val_ids)), generator=vg)
    val_noise = torch.randn((5, len(val_ids), 101), generator=vg)
    for name, model in models.items():
        # 两个模型各训练一次；各自的 shuffle/噪声流固定。
        generator = torch.Generator().manual_seed(SEED + (1 if name == 'diffusion' else 2))
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        best = float('inf')
        started = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            order = train_ids[torch.randperm(len(train_ids), generator=generator)]
            total_loss = 0.
            for ids in order.split(BATCH):
                clean = y[ids]
                condition = c[ids]
                if name == 'diffusion':
                    # 前向加噪：x_t=sqrt(alpha_bar)*x_0+sqrt(1-alpha_bar)*epsilon。
                    t = torch.randint(STEPS, (len(ids),), generator=generator)
                    noise = torch.randn(clean.shape, generator=generator)
                    ab = alpha_bar[t, None]
                    noisy = ab.sqrt() * clean + (1 - ab).sqrt() * noise
                    prediction = model(torch.cat((noisy, time_embedding(t), condition), dim=1))
                    loss = (prediction - noise).square().mean()
                else:
                    # 回归直接预测相同的归一化 101 维向量，训练目标包含全部有效初猜解。
                    loss = (model(condition) - clean).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(ids)
            val_loss = None
            if epoch % validation_every == 0 or epoch == epochs:
                model.eval()
                with torch.inference_mode():
                    if name == 'diffusion':
                        errors = []
                        for t, noise in zip(val_t, val_noise):
                            ab = alpha_bar[t, None]
                            noisy = ab.sqrt() * y[val_ids] + (1 - ab).sqrt() * noise
                            predicted = model(torch.cat((noisy, time_embedding(t), c[val_ids]), dim=1))
                            errors.append(float((predicted - noise).square().mean()))
                        val_loss = float(np.mean(errors))
                    else:
                        val_loss = float((model(c[val_ids]) - y[val_ids]).square().mean())
                if val_loss < best:
                    best = val_loss
                    selected_epochs[name] = epoch
                    torch.save(model.state_dict(), output / (name + '.pt'))
            curves.append(dict(model=name, epoch=epoch, train_loss=total_loss / len(train_ids), val_loss=val_loss))
            if epoch % 100 == 0 or epoch == epochs:
                print(f'{phase}: {name} epoch {epoch}/{epochs}', flush=True)
        training_seconds[name] = time.perf_counter() - started
        # 选择规则只看 val loss，不看任何 test 指标或样本图。
        model.load_state_dict(torch.load(output / (name + '.pt'), weights_only=True))
        model.eval()
    save_csv(output / 'training_curve.csv', curves)
    save_json(output / 'training_runtime.json', dict(seconds=training_seconds, selected_epochs=selected_epochs))

    def sample_diffusion(condition, generator):
        # 从 N(0,I) 开始，完整执行 100 个祖先采样步骤。
        x = torch.randn((1, 101), generator=generator)
        for step in reversed(range(STEPS)):
            t = torch.tensor([step])
            predicted_noise = models['diffusion'](torch.cat((x, time_embedding(t), condition), dim=1))
            mean = (x - beta[step] / (1 - alpha_bar[step]).sqrt() * predicted_noise) / alpha[step].sqrt()
            if step:
                x = mean + posterior_variance[step].sqrt() * torch.randn(x.shape, generator=generator)
            else:
                x = mean
        return x[0].numpy() * norm['y_std'] + norm['y_mean']

    def generate(split):
        # 一个 φ 生成全部 8 条，不接受、不拒绝、不重采样任何输出。
        selected_phi = np.unique(data['phi_seed'][masks[split]])
        if phase == 'formal':
            # 即使某 φ 没有有效 ETO 解，也仍然为它生成并评测。
            selected_phi = np.unique(data['phi_seed'][data['split'] == split])
        records = []
        values = []
        train_indices = np.flatnonzero(masks['train'])
        with torch.inference_mode():
            for phi_seed in selected_phi:
                source = int(np.flatnonzero(data['phi_seed'] == phi_seed)[0])
                condition = c[source:source + 1]
                for method in ('diffusion', 'regression', 'nearest_neighbor'):
                    count = SAMPLES if method == 'diffusion' else 1
                    for sample_id in range(count):
                        # 每个 φ/样本使用独立固定种子，调用顺序改变也不影响样本。
                        sample_seed = SEED + 10000 + int(phi_seed) * SAMPLES + sample_id + (100000 if split == 'test' else 0)
                        generator = torch.Generator().manual_seed(sample_seed)
                        nearest_row = -1
                        start = time.perf_counter()
                        if method == 'diffusion':
                            value = sample_diffusion(condition, generator)
                        elif method == 'regression':
                            value = models[method](condition)[0].numpy() * norm['y_std'] + norm['y_mean']
                        else:
                            # 最近邻只查询训练条件；并列时固定取索引最小的轨迹。
                            distance = np.sum((data['phi_k'][train_indices] - data['phi_k'][source]) ** 2, axis=1)
                            nearest_row = int(train_indices[np.argmin(distance)])
                            value = targets[nearest_row].copy()
                        elapsed = time.perf_counter() - start
                        records.append(dict(phi_seed=int(phi_seed), source_row=source, method=method, sample_id=sample_id,
                                            sample_seed=sample_seed, generation_seconds=elapsed, nearest_train_row=nearest_row))
                        values.append(value)
                # 同一 φ 的三次 ETO 返回值也保留，后面标明原始 valid 状态。
                for source_row in np.flatnonzero(data['phi_seed'] == phi_seed):
                    records.append(dict(phi_seed=int(phi_seed), source_row=int(source_row), method='ETO',
                                        sample_id=int(data['init_id'][source_row]), sample_seed=-1,
                                        generation_seconds=float(data['planning_seconds_including_compile'][source_row]), nearest_train_row=-1))
                    values.append(targets[source_row])
        archive = {k: np.asarray([r[k] for r in records]) for k in records[0]}
        archive['values'] = np.asarray(values)
        np.savez_compressed(output / (split + '_generated.npz'), **archive)
        return records

    # val 先生成并评测；正式 test 的生成/评测放在冻结模型以后。
    generate('val')
    return generate, curves


def geometry_metrics(xy, tf, initial_state, terminal_state):
    # 复用 planner 的离散时间约定；不要把 50 个节点误当成 49 个等时段。
    finite = bool(np.isfinite(xy).all() and np.isfinite(tf))
    duration_ok = bool(finite and tf >= .1)
    start_error = float(np.linalg.norm(xy[0] - initial_state[:2])) if finite else np.nan
    end_error = float(np.linalg.norm(xy[-1] - terminal_state[:2])) if finite else np.nan
    # 等式约束容差是逐分量 1e-5，同时另外保留欧氏距离便于直观理解。
    endpoint_max = float(np.max(np.abs(np.r_[xy[0] - initial_state[:2], xy[-1] - terminal_state[:2]]))) if finite else np.nan
    outside = bool(not finite or ((xy < 0) | (xy > 1)).any())
    outside_tol = bool(not finite or ((xy < -1e-6) | (xy > 1 + 1e-6)).any())
    speed = acceleration = initial_velocity_error = np.nan
    speed_fail = acceleration_fail = initial_velocity_fail = True
    if finite and tf > 0:
        dt = tf / len(xy)
        # 前 49 个速度由前向差分唯一确定；最后速度使用已知的零速度边界。
        velocity = np.vstack((np.diff(xy, axis=0) / dt, terminal_state[2:]))
        # 得到 u0…u48；u49 不参与任何状态递推，无法从位置恢复。
        control = np.diff(velocity, axis=0) / dt
        speed_squared = np.sum(velocity ** 2, axis=1)
        speed = float(np.sqrt(speed_squared.max()))
        acceleration = float(np.abs(control).max())
        initial_velocity_error = float(np.abs(velocity[0] - initial_state[2:]).max())
        speed_fail = bool(speed_squared.max() > 1 + 1e-6)
        acceleration_fail = bool(acceleration > 1 + 1e-6)
        initial_velocity_fail = bool(initial_velocity_error > 1e-5)
    # 初始速度不为零、tf 不可用也属于动力学失败，不能遗漏到成功分母之外。
    dynamics_fail = not duration_ok or speed_fail or acceleration_fail or initial_velocity_fail
    return dict(finite=finite, tf=tf, duration_ok=duration_ok, out_of_bounds=outside,
                out_of_bounds_tolerance=outside_tol, start_error=start_error, end_error=end_error,
                endpoint_max_component_error=endpoint_max, endpoint_fail=bool(not finite or endpoint_max > 1e-5),
                max_speed=speed, max_abs_acceleration_component=acceleration,
                initial_velocity_max_error=initial_velocity_error, speed_fail=speed_fail,
                acceleration_fail=acceleration_fail, initial_velocity_fail=initial_velocity_fail,
                dynamics_fail=bool(dynamics_fail))


def evaluate(data_path, output, split):
    # 排他创建标记：同一输出目录的同一 split 不允许被自动重复评测。
    with (output / (split + '_evaluation_started.json')).open('x') as handle:
        json.dump(dict(split=split, unix_time=time.time()), handle)
    # 评测在 erg 环境调用；只导入度量和可见性 harness，不调用 planner.plan。
    from dataclasses import replace
    from milestone_3 import planner
    from milestone_3.experiment import Environment
    from milestone_4.analyze_pilot import first_seen_grid, weighted_detection_stats
    from milestone_4.scene_manifest import INITIAL_STATE, TERMINAL_STATE
    data = load_data(data_path)
    samples = load_data(output / (split + '_generated.npz'))
    environment = Environment(obstacles=())
    # basis 维数从保存的实际 Fourier 频率读出，再核对频率和归一化因子。
    counts = [len(np.unique(data['basis_k'][:, d])) for d in range(2)]
    basis = planner.BasisFunc(counts)
    np.testing.assert_array_equal(np.asarray(basis.k_list), data['basis_k'])
    np.testing.assert_array_equal(np.asarray(basis.hk_list), data['basis_hk'])
    metric = planner.ErgodicMetric(basis)
    x0 = np.asarray(INITIAL_STATE)
    xf = np.asarray(TERMINAL_STATE)
    rows = []
    for i, value in enumerate(samples['values']):
        source = int(samples['source_row'][i])
        method = str(samples['method'][i])
        xy = value[:100].reshape(50, 2)
        tf = float(value[100])
        row = {k: samples[k][i].item() for k in samples if k != 'values'}
        row.update(split=split, row=i, eto_original_valid=bool(data['valid'][source]) if method == 'ETO' else None)
        row.update(geometry_metrics(xy, tf, x0, xf))
        row.update(ergodic_metric=np.nan, detection_probability=np.nan, conditional_mean_t_find=np.nan,
                   detection_evaluated=False, evaluation_error='')
        if row['finite'] and tf > 0:
            try:
                # 与 planner.py:87 完全相同，权重是当前待评测 φ 的 Fourier 系数。
                ck = planner.get_ck(planner.jnp.array(xy), basis, tf, tf / 50)
                row['ergodic_metric'] = float(metric(ck, planner.jnp.array(data['phi_k'][source])))
                # 可见性只依赖位置；补零的速度列不会被原 camera_trajectory 使用。
                policy = dict(states=np.column_stack((xy, np.zeros_like(xy))), tf=tf)
                first = first_seen_grid(policy, replace(environment, budget=tf), data['grid_points'], data['free_mask'])
                stats = weighted_detection_stats(first, data['phi_grid'][source].ravel())
                row.update(detection_probability=stats['detection_probability'],
                           conditional_mean_t_find=stats['weighted_mean_t_find'], detection_evaluated=True)
                if method == 'ETO' and data['valid'][source]:
                    # 对保存的 ETO 做数值回归检查；不再求解，也不是一次新的模型评测。
                    assert np.isclose(row['ergodic_metric'], data['ergodicity'][source], rtol=0, atol=1e-12)
                    assert row['detection_probability'] == data['detection_probability_tf'][source]
                    assert row['conditional_mean_t_find'] == data['weighted_mean_t_find_tf'][source]
            except Exception:
                # 评测异常保留行和完整原因，不重采样或重试来隐藏问题。
                row['evaluation_error'] = traceback.format_exc()
        ergodic = row['ergodic_metric']
        row['ergodic_pass_strict'] = bool(np.isfinite(ergodic) and ergodic <= .05)
        row['ergodic_pass_tolerance'] = bool(np.isfinite(ergodic) and ergodic <= .05 + 1e-6)
        other_checks = not (row['out_of_bounds_tolerance'] or row['endpoint_fail'] or row['dynamics_fail'])
        row['qualified_strict'] = bool(other_checks and row['ergodic_pass_strict'] and not row['evaluation_error'])
        row['qualified_tolerance'] = bool(other_checks and row['ergodic_pass_tolerance'] and not row['evaluation_error'])
        rows.append(row)
    save_csv(output / (split + '_results.csv'), rows)
    save_json(output / (split + '_results.json'), rows)
    print(f'{split}: evaluated {len(rows)} rows, no planner calls.', flush=True)


def describe(values):
    # 统计明确区分缺失值，NaN 不冒充零；分母另存为 n。
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    return dict(n=len(a), mean=float(a.mean()) if len(a) else None,
                median=float(np.median(a)) if len(a) else None,
                min=float(a.min()) if len(a) else None, max=float(a.max()) if len(a) else None,
                std=float(a.std()) if len(a) else None)


def plot_outputs(data, output, curves, phase):
    # 图只读取已生成样本；选 φ 的随机种子预先固定，不按效果挑选。
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, name in zip(axes, ('diffusion', 'regression')):
        selected = [r for r in curves if r['model'] == name]
        ax.plot([r['epoch'] for r in selected], [r['train_loss'] for r in selected], label='train')
        checked = [r for r in selected if r['val_loss'] is not None]
        ax.plot([r['epoch'] for r in checked], [r['val_loss'] for r in checked], label='val')
        ax.set(title=name, xlabel='epoch', ylabel='MSE', yscale='log')
        ax.legend()
    fig.savefig(output / 'training_curves.png', dpi=160)
    plt.close(fig)
    samples = load_data(output / 'test_generated.npz')
    ids = np.unique(samples['phi_seed'])
    chosen = np.random.default_rng(SEED + 99).choice(ids, size=min(6, len(ids)), replace=False)
    save_json(output / 'plot_selection.json', dict(seed=SEED + 99, phi_seeds=chosen,
                                                 rule='uniform random before inspecting outcomes; show ALL 8 diffusion samples'))
    colors = dict(ETO='#111111', diffusion='#0072B2', regression='#D55E00', nearest_neighbor='#009E73')
    fig, axes = plt.subplots(int(np.ceil(len(chosen) / 3)), 3, figsize=(15, 5 * int(np.ceil(len(chosen) / 3))),
                             squeeze=False, constrained_layout=True)
    for ax, seed in zip(axes.flat, chosen):
        source = int(np.flatnonzero(data['phi_seed'] == seed)[0])
        ax.imshow(data['phi_grid'][source], origin='lower', extent=(0,1,0,1), cmap='Greys', alpha=.4)
        for method in colors:
            for index in np.flatnonzero((samples['phi_seed'] == seed) & (samples['method'] == method)):
                xy = samples['values'][index,:100].reshape(50,2)
                ax.plot(xy[:,0], xy[:,1], c=colors[method], alpha=.4 if method=='diffusion' else .85,
                        lw=1 if method=='diffusion' else 1.8, ls='--' if method=='ETO' else '-')
        # 不限制显示范围，越界轨迹也必须在图里如实展示。
        ax.plot([0,1,1,0,0],[0,0,1,1,0], color='gray', lw=1)
        ax.set(title=f'phi seed {seed}', xlabel='x', ylabel='y', aspect='equal')
    for ax in list(axes.flat)[len(chosen):]:
        ax.set_visible(False)
    fig.legend(handles=[Line2D([],[],color=c,label=m) for m,c in colors.items()],
               loc='lower center', bbox_to_anchor=(.5,-.06), ncol=4)
    fig.suptitle('Mechanical smoke check only' if phase=='smoke' else 'Fixed random test phi: every generated sample retained')
    fig.savefig(output / 'test_trajectories.png', dpi=160, bbox_inches='tight')
    fig.savefig(output / 'test_trajectories.pdf', bbox_inches='tight')
    plt.close(fig)


def make_report(data, output, phase):
    # smoke 只写流程是否跑通，不给性能结论或指标汇总。
    if phase == 'smoke':
        (output / 'REPORT.md').write_text('# 仅代码运行检查\n\n训练、采样、评测、画图流程已执行。'
            '正式 test φ 未使用；模拟 val/test 来自原 train φ。此处所有样本和数值仅供调试，'
            '不能用于模型优劣结论，checkpoint 与归一化参数不会带入正式实验。\n')
        return
    summaries = {}
    pair_rows = []
    comparison_rows = []
    metric_names = ('ergodic_metric','tf','detection_probability','conditional_mean_t_find','start_error','end_error',
                    'max_speed','max_abs_acceleration_component','generation_seconds')
    for split in ('val','test'):
        rows = json.loads((output / (split + '_results.json')).read_text())
        samples = load_data(output / (split + '_generated.npz'))
        summaries[split] = {}
        for method in ('diffusion','regression','nearest_neighbor','ETO'):
            # ETO 汇总只统计原始 valid 解，失效 ETO 仍保留在逐条 CSV 中。
            subset = [r for r in rows if r['method']==method and (method!='ETO' or r['eto_original_valid'])]
            rates = ('ergodic_pass_strict','ergodic_pass_tolerance','out_of_bounds','out_of_bounds_tolerance',
                     'endpoint_fail','dynamics_fail','qualified_strict','qualified_tolerance')
            entry = dict(n=len(subset), metrics={k:describe([r[k] for r in subset]) for k in metric_names},
                         rates={k:float(np.mean([r[k] for r in subset])) if subset else None for k in rates})
            # 类型可重叠，一条轨迹可能同时覆盖不足、越界和动力学超限。
            entry['failures'] = dict(coverage_strict=sum(not r['ergodic_pass_strict'] for r in subset),
                coverage_tolerance=sum(not r['ergodic_pass_tolerance'] for r in subset),
                out_of_bounds=sum(r['out_of_bounds_tolerance'] for r in subset),
                dynamics=sum(r['dynamics_fail'] for r in subset), endpoints=sum(r['endpoint_fail'] for r in subset),
                speed=sum(r['speed_fail'] for r in subset), acceleration=sum(r['acceleration_fail'] for r in subset),
                initial_velocity=sum(r['initial_velocity_fail'] for r in subset), invalid_tf=sum(not r['duration_ok'] for r in subset),
                evaluation_errors=sum(bool(r['evaluation_error']) for r in subset))
            summaries[split][method] = entry
        for seed in np.unique(samples['phi_seed']):
            for method in ('diffusion','ETO'):
                indices = [i for i,r in enumerate(rows) if r['phi_seed']==seed and r['method']==method
                           and (method!='ETO' or r['eto_original_valid'])]
                for i,j in itertools.combinations(indices,2):
                    a = samples['values'][i]
                    b = samples['values'][j]
                    pair_rows.append(dict(split=split,phi_seed=int(seed),method=method,sample_a=rows[i]['sample_id'],
                        sample_b=rows[j]['sample_id'], mean_node_distance=float(np.linalg.norm((a[:100]-b[:100]).reshape(50,2),axis=1).mean()),
                        abs_tf_difference=float(abs(a[100]-b[100]))))
            # 每个方法与同 φ 的有效 ETO 均值逐项对照，不挑 ETO 中最好的那条。
            eto = [r for r in rows if r['phi_seed']==seed and r['method']=='ETO' and r['eto_original_valid']]
            for method in ('diffusion','regression','nearest_neighbor'):
                selected = [r for r in rows if r['phi_seed']==seed and r['method']==method]
                comparison = dict(split=split,phi_seed=int(seed),method=method,eto_valid_count=len(eto),sample_count=len(selected))
                for key in metric_names:
                    predicted = describe([r[key] for r in selected])['mean']
                    reference = describe([r[key] for r in eto])['mean']
                    comparison[key+'_mean'] = predicted
                    comparison[key+'_eto_mean'] = reference
                    comparison[key+'_delta'] = predicted-reference if predicted is not None and reference is not None else None
                comparison_rows.append(comparison)
    save_csv(output / 'diversity_pairs.csv', pair_rows)
    save_csv(output / 'per_phi_vs_eto.csv', comparison_rows)
    save_json(output / 'summary.json', summaries)
    lines = ['# 条件轨迹生成可行性试点','',
        '固定随机种子；每个模型只训练一次。只用 valid train，val 选择 checkpoint，test 最终评测一次。'
        '每个 φ 的 8 条 diffusion 样本全部保留，无重采样、无轨迹修正或最好样本筛选。','']
    for split in ('val','test'):
        lines += [f'## {split} 汇总','',
            '| 方法 | n | E 均值 | E≤0.05 | E≤0.050001 | 越界(容差) | 动力学失败 | 端点失败 | 合格(严格E) | 合格(容差E) | Pdet均值 | 条件Tfind均值(s) | 生成/求解均值(s) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for method, info in summaries[split].items():
            r = info['rates']
            m = info['metrics']
            def number(v):
                return 'NA' if v is None else f'{v:.5g}'
            values = [m['ergodic_metric']['mean'],r['ergodic_pass_strict'],r['ergodic_pass_tolerance'],
                r['out_of_bounds_tolerance'],r['dynamics_fail'],r['endpoint_fail'],r['qualified_strict'],
                r['qualified_tolerance'],m['detection_probability']['mean'],m['conditional_mean_t_find']['mean'],m['generation_seconds']['mean']]
            lines.append(f"| {method} | {info['n']} | "+' | '.join(number(v) for v in values)+' |')
        lines += ['', '| 方法 | tf均值(s) | 起点误差均值 | 终点误差均值 | 最大速度均值 | 最大加速度分量均值 |',
                  '|---|---:|---:|---:|---:|---:|']
        for method, info in summaries[split].items():
            keys = ('tf','start_error','end_error','max_speed','max_abs_acceleration_component')
            lines.append('| '+method+' | '+' | '.join(number(info['metrics'][k]['mean']) for k in keys)+' |')
        lines += ['',f"Diffusion 失败分类（可重叠）：`{json.dumps(summaries[split]['diffusion']['failures'],ensure_ascii=False)}`。",'']
        for method in ('diffusion','ETO'):
            selected = [p['mean_node_distance'] for p in pair_rows if p['split']==split and p['method']==method]
            lines.append(f"- {method} 同 φ 两两位置距离：{describe(selected)}。")
    train_count = int(np.sum(data['valid'] & (data['split']=='train')))
    training_runtime = json.loads((output/'training_runtime.json').read_text())
    lines += ['', '## 训练成本与选择', '',
              f"训练耗时（秒）：{training_runtime['seconds']}；按预定验证损失选择的 epoch：{training_runtime['selected_epochs']}。",'']
    lines += ['', '## 口径和边界', '',
        '- 动力学：dt=tf/50；v0…v48 为前向差分，v49 采用已知零速度边界；由此重建 u0…u48，u49 不可辨识。'
        '检查速度平方≤1+1e-6、每个加速度分量绝对值≤1+1e-6、起始速度逐分量误差≤1e-5、tf≥0.1。'
        '位置在[0,1]²，容差1e-6；端点位置逐分量容差1e-5，同时保存欧氏误差。',
        '- E 严格阈值按用户要求为0.05；原 planner 允许1e-6不等式残差，故并列提供容差口径。'
        'ETO 可能仅因浮点残差不满足严格阈值，不能把这种情况解释为明显覆盖不足。',
        '- ETO 度量和检测指标逐项核对保存值。检测复用 first_seen_grid/weighted_detection_stats，权重为当前φ、cutoff为各自tf。'
        '位置或动力学不合格但有限且tf>0的生成轨迹仍计算几何可见性；高Pdet不代表可执行。非有限或非正tf标记失败、检测缺失。',
        '- 多样性是对应节点（相同归一化时间k/N）的平均欧氏距离，不按弧长对齐。diffusion每φ28对，ETO最多3对；'
        'diffusion包含全部样本，ETO汇总使用有效解。具体差异及各指标对照见diversity_pairs.csv和per_phi_vs_eto.csv。',
        '- 最近邻使用原始64维Fourier系数的欧氏距离，只查train；并列时固定取最早训练行，无最好轨迹选择。'
        '两种MLP有效参数量近似相同，具体数目见training_config.json。',
        '- 推理逐条计时，包括反归一化，排除文件写入、评测和模型加载；未删除首条较慢样本。'
        'ETO时间来自M6 index对应字段planning_seconds_including_compile，包含求解和编译；另有optimization_seconds可查。'
        '这是在线生成与离线求解成本对比，并不包含神经模型训练和数据生成成本。',
        '', '## 数据量与结论限制', '',
        f'- 有效训练轨迹仅{train_count}条，且来自至多160个独立φ。三种初猜解共享同一条件，不能当作480个独立环境。',
        '- val和test各仅20个φ，比例、均值及失败类型的排序不稳定；没有多训练种子重复实验，不能推断普遍优劣或显著性。',
        '- 场景仅为无障碍、单高斯加背景、固定γ和起终点；不能推广到障碍物、多峰φ或新的动力学。',
        '- 每φ只有三条ETO标签，不能代表全部可行解分布。回归可能平均不同路线，diffusion的差异也可能只是不可行噪声；'
        '必须结合覆盖、边界、端点和动力学失败统计解释，不能仅看轨迹图。',
        '- 这是固定小MLP和训练预算的可行性探测；失败不能证明条件diffusion方法本身不可行，成功也不是安全或可行性保证。',
        '', '训练曲线、固定随机选择的test φ图、逐条结果均随本报告保存。没有使用test进行调参或选图。','']
    (output / 'REPORT.md').write_text('\n'.join(lines))


def run(phase):
    # 正式流程必须等待全量数据的完成标记；此处不负责重新启动任何求解。
    data_path = (FULL if phase == 'formal' else SMOKE) / 'dataset.npz'
    if phase == 'formal':
        assert (FULL / 'COMPLETE.json').exists(), 'Full dataset is not complete yet.'
    output = HERE / ('formal' if phase == 'formal' else 'smoke_check')
    output.mkdir(exist_ok=False)
    started = time.perf_counter()
    data = load_data(data_path)
    assert data['positions'].shape[1:] == (50, 2)
    assert data['phi_k'].shape[1] == 64
    if phase == 'formal':
        # 只核对分组完整性，不用 test 数值决定模型设置。
        assert len(data['phi_seed']) == 600
        assert len(np.unique(data['phi_seed'])) == 200
        for name, count in [('train',160),('val',20),('test',20)]:
            assert len(np.unique(data['phi_seed'][data['split']==name])) == count
        for seed in range(200):
            selected = data['phi_seed'] == seed
            assert selected.sum() == 3 and len(set(data['split'][selected])) == 1
    masks = masks_for_phase(data, phase)
    save_json(output / 'inputs.json', dict(path=str(data_path), sha256=sha(data_path),
        source_sha256=sha(Path(__file__)), phase=phase,
        active_phi_by_split={k:np.unique(data['phi_seed'][v]) for k,v in masks.items()},
        formal_test_excluded_from_smoke=bool(phase=='smoke'),
        no_retries=True, no_sample_selection=True))
    # 先训练并只用 val 选择 checkpoint；test 不参与训练循环。
    generate, curves = train_models(data, masks, output, phase)
    subprocess.run([ERG_PYTHON,'-B',str(Path(__file__).resolve()),'--evaluate','val',
                    '--data',str(data_path),'--output',str(output)],check=True)
    # 冻结模型指纹后才第一次生成/评测 test。
    frozen = {p.name:sha(p) for p in [output/'diffusion.pt',output/'regression.pt',output/'normalization.npz',output/'training_config.json']}
    save_json(output / 'frozen_before_test.json', frozen)
    generate('test')
    subprocess.run([ERG_PYTHON,'-B',str(Path(__file__).resolve()),'--evaluate','test',
                    '--data',str(data_path),'--output',str(output)],check=True)
    assert all(sha(output/name)==value for name,value in frozen.items())
    # smoke 的成功标准只是文件完整、评测无程序异常、正式 test 没被用到。
    error_count = 0
    for split in ('val','test'):
        rows = json.loads((output / (split + '_results.json')).read_text())
        error_count += sum(bool(r['evaluation_error']) for r in rows)
        for seed in {r['phi_seed'] for r in rows}:
            assert sum(r['method']=='diffusion' and r['phi_seed']==seed for r in rows)==SAMPLES
    if phase == 'smoke':
        used = np.concatenate([data['phi_seed'][masks[k]] for k in masks])
        heldout = data['phi_seed'][data['split']=='test']
        assert not np.intersect1d(used,heldout).size
        assert error_count == 0, 'Smoke found evaluator exceptions; inspect saved rows.'
    plot_outputs(data, output, curves, phase)
    make_report(data, output, phase)
    save_json(output / 'COMPLETE.json', dict(phase=phase, wall_seconds=time.perf_counter()-started,
        evaluator_exceptions=error_count, fixed_models_before_test=True, test_evaluation_passes=1,
        smoke_only_no_performance_conclusion=phase=='smoke'))
    print(f'{phase}: pipeline complete.', flush=True)


if __name__ == '__main__':
    # 同一文件用 ai 环境训练、用 erg 环境评测；两个环境之间只交换 npz/json。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['smoke','formal'],default='smoke')
    parser.add_argument('--evaluate',choices=['val','test'])
    parser.add_argument('--data',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.data,args.output,args.evaluate)
    else:
        run(args.phase)
