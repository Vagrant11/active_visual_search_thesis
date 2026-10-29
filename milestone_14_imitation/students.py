"""diffusion 与回归的 torch 部分（ai 环境）。m6_pipeline.py 与 bimodal_students.py 共用，配方即第 1 步的配方。
代码从 m6_pipeline.py 第 1 步版本原样移出；移出后重训 M6 与提交 7af6c7cd 中的权重和 val 输出逐位相同。"""
from runtime import THREADS
import time
import numpy as np
import torch
from torch import nn
from common import (SEED, CONSTANT, STEPS, WIDTH, REG_WIDTH, LAYERS, TIME_DIM, BATCH, LR,
                    DIFFUSION_RNG, REGRESSION_RNG, VAL_NOISE_SEED)

SCHEDULE_KEYS = ('beta', 'alpha_bar', 'posterior_variance')


def configure():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(THREADS)
    torch.use_deterministic_algorithms(True)


def schedule():
    # 100 步余弦日程，与 M7 pilot.py:121–129 相同。
    grid = torch.linspace(0, 1, STEPS + 1, dtype=torch.float64)
    cosine = torch.cos((grid + .008) / 1.008 * np.pi / 2).square()
    cumulative = cosine / cosine[0]
    beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=.999).float()
    alpha = 1 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    previous_bar = torch.cat((torch.ones(1), alpha_bar[:-1]))
    posterior_variance = beta * (1 - previous_bar) / (1 - alpha_bar)
    return dict(beta=beta, alpha=alpha, alpha_bar=alpha_bar, posterior_variance=posterior_variance)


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


def build_models(active):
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
    return diffusion, regression


def fit_diffusion(model, sched, clean, condition, val_clean, val_condition, active, updates):
    # M7 debug stage 4（ablate.py:55 fit），常量不加噪、不进损失，直接预测干净样本。返回 (曲线, 秒)。
    alpha_bar = sched['alpha_bar']
    fixed_value = clean[0, CONSTANT]
    vg = torch.Generator().manual_seed(VAL_NOISE_SEED)
    val_t = torch.randint(STEPS, (5, len(val_clean)), generator=vg)
    val_noise = torch.randn((5, len(val_clean), 101), generator=vg)
    curves = []
    generator = torch.Generator().manual_seed(DIFFUSION_RNG)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    started = time.perf_counter()
    block = []
    for update in range(1, updates + 1):
        idx = torch.randint(len(clean), (BATCH,), generator=generator)
        t = torch.randint(STEPS, (len(idx),), generator=generator)
        noise = torch.randn((len(idx), 101), generator=generator)
        ab = alpha_bar[t, None]
        noisy = ab.sqrt() * clean[idx] + (1 - ab).sqrt() * noise
        noisy[:, CONSTANT] = fixed_value
        predicted = model(torch.cat((noisy, time_embedding(t), condition[idx]), dim=1))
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
                    p = model(torch.cat((noisy, time_embedding(tv), val_condition), dim=1))
                    errors.append(float((p[:, active] - val_clean[:, active]).square().mean()))
            curves.append(dict(model='diffusion', update=update, train_loss=float(np.mean(block)), val_loss=float(np.mean(errors))))
            block = []
    return curves, time.perf_counter() - started


def fit_regression(model, cond, target, train, val, updates):
    # M9 regression_fixed_constants 的循环；目标为线性 [-1,1] 的 95 个活动维，取最后一次更新的权重。返回 (曲线, 秒)。
    train_ids = torch.tensor(train)
    rng = torch.Generator().manual_seed(REGRESSION_RNG)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    curves = []
    started = time.perf_counter()
    block = []
    for update in range(1, updates + 1):
        ids = train_ids[torch.randint(len(train), (BATCH,), generator=rng)]
        loss = (model(cond[ids]) - target[ids]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        block.append(float(loss.detach()))
        if update % 80 == 0:
            with torch.inference_mode():
                val_loss = float((model(cond[val]) - target[val]).square().mean())
            curves.append(dict(model='regression', update=update, train_loss=float(np.mean(block)), val_loss=val_loss))
            block = []
    return curves, time.perf_counter() - started


def sampler(model, sched, ys, known):
    # M7 debug ablate.py:133 sampler（stage 4：预测 x0、裁剪到 [-1,1]、常量写回），随机 DDPM。
    beta, alpha, alpha_bar, posterior_variance = (sched[k] for k in ('beta', 'alpha', 'alpha_bar', 'posterior_variance'))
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
            prediction = model(torch.cat((x, time_embedding(torch.tensor([step])), c), dim=1))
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
    return sample


def regress(model, c, ys, known, active):
    output = model(c)[0].numpy().astype(np.float64)
    value = np.empty(101)
    value[active] = output * ys['y_std'][active] + ys['y_mean'][active]
    value[CONSTANT] = known
    return value
