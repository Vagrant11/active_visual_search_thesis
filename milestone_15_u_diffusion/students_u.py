"""u 输出 diffusion 的 torch 部分（ai 环境）。

VERBATIM 中的函数从 milestone_14_imitation/students.py 逐字复制（test_m15.py 检查源码与 M14 一致）。
其余函数是 M14 对应函数的改写，只改输出表示：101 维（位置+tf，6 个常量维不加噪、不进损失、采样时写回）
→ D=99 维（u_0…u_48 + tf，没有常量维）。网络结构、日程、优化器、随机流、裁剪规则、采样器都不变。
"""
from runtime import THREADS
import time
import numpy as np
import torch
from torch import nn
from common import SEED, D, STEPS, WIDTH, LAYERS, TIME_DIM, BATCH, LR, DIFFUSION_RNG, VAL_NOISE_SEED

SCHEDULE_KEYS = ('beta', 'alpha_bar', 'posterior_variance')
VERBATIM = ('configure', 'schedule', 'time_embedding', 'mlp')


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


# ---------------------------------------------------------------- adapted from M14 (output representation only)
def build_diffusion():
    # M14 build_models：torch.manual_seed(SEED) 后第一个构造的就是 diffusion；只把 101 换成 D。
    torch.manual_seed(SEED)
    return mlp(D + TIME_DIM + 64, WIDTH, D)


def fit_diffusion(model, sched, clean, condition, val_clean, val_condition, updates):
    # M14 students.fit_diffusion，去掉常量维（全部 D 维加噪、进损失）；预测干净样本，其余逐行相同。返回 (曲线, 秒)。
    alpha_bar = sched['alpha_bar']
    vg = torch.Generator().manual_seed(VAL_NOISE_SEED)
    val_t = torch.randint(STEPS, (5, len(val_clean)), generator=vg)
    val_noise = torch.randn((5, len(val_clean), D), generator=vg)
    curves = []
    generator = torch.Generator().manual_seed(DIFFUSION_RNG)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    started = time.perf_counter()
    block = []
    for update in range(1, updates + 1):
        idx = torch.randint(len(clean), (BATCH,), generator=generator)
        t = torch.randint(STEPS, (len(idx),), generator=generator)
        noise = torch.randn((len(idx), D), generator=generator)
        ab = alpha_bar[t, None]
        noisy = ab.sqrt() * clean[idx] + (1 - ab).sqrt() * noise
        predicted = model(torch.cat((noisy, time_embedding(t), condition[idx]), dim=1))
        loss = (predicted - clean[idx]).square().mean()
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
                    p = model(torch.cat((noisy, time_embedding(tv), val_condition), dim=1))
                    errors.append(float((p - val_clean).square().mean()))
            curves.append(dict(model='u_diffusion', update=update, train_loss=float(np.mean(block)), val_loss=float(np.mean(errors))))
            block = []
    return curves, time.perf_counter() - started


def sampler(model, sched, ys):
    # M14 students.sampler（预测 x0、每步把 x0 估计裁剪到物理范围、随机 DDPM 100 步），去掉常量写回。
    # 对 u 而言物理范围就是 [-1,1]，所以原始样本自动满足 |u|≤1；tf 落在 train 范围内。
    beta, alpha, alpha_bar, posterior_variance = (sched[k] for k in ('beta', 'alpha', 'alpha_bar', 'posterior_variance'))
    prev = torch.cat((torch.ones(1), alpha_bar[:-1]))
    coef0 = beta * prev.sqrt() / (1 - alpha_bar)
    coefx = alpha.sqrt() * (1 - prev) / (1 - alpha_bar)
    lower = torch.tensor((ys['lower_physical'] - ys['y_mean']) / ys['y_std'], dtype=torch.float32)
    upper = torch.tensor((ys['upper_physical'] - ys['y_mean']) / ys['y_std'], dtype=torch.float32)

    def sample(c, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn((1, D), generator=g)
        for step in reversed(range(STEPS)):
            prediction = model(torch.cat((x, time_embedding(torch.tensor([step])), c), dim=1))
            estimate = torch.maximum(torch.minimum(prediction, upper), lower)
            mean = coef0[step] * estimate + coefx[step] * x if step else estimate
            x = mean + posterior_variance[step].sqrt() * torch.randn(x.shape, generator=g) if step else mean
        z = x[0].numpy()
        value = z.astype(np.float64) * ys['y_std'] + ys['y_mean']
        at_bound = (z == lower.numpy()) | (z == upper.numpy())
        return value, dict(tf_at_lower=bool(z[-1] == lower[-1].item()), tf_at_upper=bool(z[-1] == upper[-1].item()),
                           u_coords_at_bound=int(at_bound[:-1].sum()))
    return sample
