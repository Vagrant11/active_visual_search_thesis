"""M19：用 ergodic metric 的梯度改进 u-diffusion（以及最近邻）。不重训、不跑 ETO、不读 test。

模型：M17 的 n480_r0_u8000（宽度 256、8000 次；权重与缩放参数只读）；480 φ 上的最近邻（M17 规则）。
E 的可微实现见 ergodic_torch.py；使用前与 planner 的 get_ck + ErgodicMetric 对齐到 ≤ 1e-10（align 阶段）。
  (a) 采样内 guidance：M15 采样器每个反向步在 x0 估计裁剪后做 u ← u − η_a ∇_u E(u, tf)（tf 取当前估计、固定），
      再裁剪回物理范围，然后照常做 DDPM 后验更新；100 步全部做，η_a 不变。η_a = 0 时与 M15 采样器逐位相同。
  (b) 事后投影梯度下降：从投影后的 u 出发 K 步 u ← Proj(u − η_b ∇_u E)（Proj = M15 全约束投影，tf 固定），
      返回起点与 K 步迭代中 E 最低的一步。
格子：D0 / Da / Db（diffusion，每个 φ 16 条）与 N0 / Nb（最近邻，每个 φ 1 条）；最后一律做 M15 的全约束投影。
调参：沿 M14 一般 φ 随机流取 G_540–G_579（40 个，只算 φ_k，phi_index 560–599）；
  g = 调参集上 D0 投影后样本 max|∇_u E| 的中位数，η0 = 0.1 / g；
  η_a ∈ η0·30^linspace(−1,1,7)，η_b ∈ η0·30^linspace(−1,1,5)，K ∈ {5, 20, 50}（每个 η_b 一条 50 步轨迹读出）；
  取调参集上 E 均值（每 φ 平均后对 φ 平均）最低者，diffusion 与最近邻的 (b) 分开选；并列取较小 K、再取较小 η。
val 只评一次；判读规则见 protocol.json。

阶段：phik (erg) → align (ai) → tune (ai) → val (ai) → evaluate (erg) → report (erg)；all 依次运行。
--smoke：调参 2 φ × 2 条、η 各 2 个、K ∈ {5}；val 每组 1 个 φ × 2 条、自身 train 2 φ × 2 条；输出 smoke/。
"""
from runtime import HERE, ROOT, THREADS, M15, M16, M17
import argparse
import importlib.util
import subprocess
import time
import traceback
import numpy as np
import common as c
from common import (K, N, D, GAMMA, INEQ_TOL, SEED, SAMPLES, STEPS, GROUPS, write_json, read_json, write_csv, load_npz, sha256,
                    inventory, check, integrate, split_output)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m17 = _load('m17_scaling', M17 / 'scaling.py')
MODEL = M17 / 'results/n480_r0_u8000'
DATA = M17 / 'results/data.npz'
FIRST_TUNE, N_TUNE = 540, 40
ETA_SPAN = 30.0
BOOT, BOOT_SEED = 10000, 20261219
CELLS = ('D0', 'Da', 'Db', 'N0', 'Nb')
CELL_NAMES = dict(D0='diffusion', Da='diffusion + (a) guidance', Db='diffusion + (b) PGD', N0='最近邻', Nb='最近邻 + (b) PGD')
INPUTS = dict(weights=MODEL / 'u_diffusion.pt', scaling=MODEL / 'scaling.npz', samples=MODEL / 'samples.npz',
              results=MODEL / 'results.json', data=DATA, models=M17 / 'results/models.json',
              m14_manifest=ROOT / 'milestone_14_imitation/bimodal/manifest.json', m16_manifest=M16 / 'data/manifest.json',
              m16_generate=M16 / 'generate.py')


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'smoke', tune_phi=2, tune_samples=2, eta_a_points=2, eta_b_points=2, k_grid=(5,),
                    samples=2, diag_phi=2, smoke=True)
    return dict(out=HERE / 'results', tune_phi=N_TUNE, tune_samples=SAMPLES, eta_a_points=7, eta_b_points=5, k_grid=(5, 20, 50),
                samples=SAMPLES, diag_phi=m17.DIAG_PHI, smoke=False)


# ---------------------------------------------------------------- phik (erg)
def phik(cfg):
    from milestone_3 import planner
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    write_json(out / 'inputs.json', {k: dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)) for k, p in INPUTS.items()})
    write_json(out / 'protocol.json', protocol(cfg))
    g16 = _load('m16_generate', INPUTS['m16_generate'])
    general = [s for s in g16.design(FIRST_TUNE + N_TUNE) if s['group'] == 'general']
    key = lambda s: (s['phi_id'], s['centers'], s['accepted_draw'])
    m14 = [key(s) for s in read_json(INPUTS['m14_manifest']) if s['group'] == 'general']
    m16 = [key(s) for s in read_json(INPUTS['m16_manifest'])]
    assert [key(s) for s in general[:300]] == m14 and [key(s) for s in general[300:540]] == m16, 'design prefix differs'
    tune = general[FIRST_TUNE:FIRST_TUNE + cfg['tune_phi']]
    basis = planner.BasisFunc([8, 8])
    points = g16.m13.grid()
    inputs = [g16.scene_inputs(s, planner, basis, points) for s in tune]
    np.savez_compressed(out / 'tune.npz', phi_id=np.array([s['phi_id'] for s in tune]),
                        phi_index=np.array([320 + int(s['phi_id'][2:]) - 300 for s in tune]),
                        phi_k=np.array([x['phi_k'] for x in inputs]), phi_grid=np.array([x['phi_grid'] for x in inputs]),
                        centers=np.array([x['centers'] for x in inputs]))
    metric = planner.ErgodicMetric(basis)
    np.savez_compressed(out / 'basis.npz', k_list=np.asarray(basis.k_list), hk_list=np.asarray(basis.hk_list), lamk=np.asarray(metric.lamk))
    # 对齐参照：老师解（480 φ train + val）按积分位置用 planner 算的 E。
    data = load_npz(DATA)
    reference = []
    for row in range(len(data['tf'])):
        xy, _ = integrate(data['u'][row], data['tf'][row])
        reference.append(float(metric(planner.get_ck(planner.jnp.array(xy), basis, float(data['tf'][row]), float(data['tf'][row]) / N),
                                      planner.jnp.array(data['phi_k'][row]))))
    np.save(out / 'teacher_planner_E.npy', np.array(reference))
    print(f'phik: {len(tune)} tuning phi ({tune[0]["phi_id"]}–{tune[-1]["phi_id"]}); teacher reference E for {len(reference)} rows.', flush=True)


def protocol(cfg):
    return dict(
        question='Does using the gradient of E (in sampling or after it) improve u-diffusion, and does it beat nearest neighbour?',
        model='M17 n480_r0_u8000 (width 256, 8000 updates), weights read-only; nearest neighbour over 480 train phi (M17 rule)',
        e_torch='u -> Euler -> 50 node positions -> c_k -> E in torch float64; must match planner E to <= 1e-10 before use',
        guidance_a='every reverse step: clip x0 estimate, u <- u - eta_a * grad_u E(u, tf) with tf from the estimate, clip again, DDPM update',
        pgd_b='from the projected u: u <- Proj(u - eta_b * grad_u E) for K steps at fixed tf; return the lowest-E iterate including the start',
        cells=dict(D0='diffusion', Da='diffusion + (a)', Db='diffusion + (b)', N0='nearest neighbour', Nb='nearest neighbour + (b)'),
        final='every cell ends with the M15 full-constraint projection',
        tuning=dict(phi=f'G_{FIRST_TUNE}-G_{FIRST_TUNE + N_TUNE - 1} (continuation of the M14 general stream; phi_k only, no ETO)',
                    phi_index='320 + (id - 300)', scale='g = median max|grad_u E| of projected D0 tuning samples; eta0 = 0.1 / g',
                    eta_a=f'eta0 * {ETA_SPAN}^linspace(-1, 1, {cfg["eta_a_points"]})',
                    eta_b=f'eta0 * {ETA_SPAN}^linspace(-1, 1, {cfg["eta_b_points"]})', K=list(cfg['k_grid']),
                    selection='lowest tuning mean E (per-phi mean, then over phi); Db and Nb chosen separately; ties -> smaller K, then smaller eta'),
        val='40 val phi x 16 (diffusion) / x 1 (nearest neighbour), evaluated once with the chosen parameters; own training phi: M17 r0 list, 40 x 16',
        statistics=f'paired bootstrap over val phi of per-phi mean E differences, {BOOT} resamples, seed {BOOT_SEED}, 95% percentile interval',
        decisions=dict(
            catches_nn='Da or Db: val E mean < N0 and the interval of (cell - N0) is entirely below 0 -> diffusion with the E gradient catches nearest neighbour',
            optimiser_only='Nb <= Db: the interval of (Db - Nb) contains 0, or Nb has the lower mean -> the gain comes from the optimiser; diffusion as a start gives no advantage',
            helps_diffusion='Da or Db: val E mean < D0 and the interval of (cell - D0) is entirely below 0 -> the E gradient helps diffusion',
            hurts_modes='symmetric phi with both visit orders: Da or Db has at least 2 fewer than D0 -> guidance hurts multimodality'),
        reproduction='D0 must reproduce M17 n480_r0 samples bitwise and their planner E per sample',
        smoke=cfg['smoke'], test_used=False, eto_solved=False, retrained=False)


# ---------------------------------------------------------------- align (ai)
def align(cfg):
    from ergodic_torch import TorchErgodic
    out = cfg['out']
    erg = TorchErgodic(load_npz(out / 'basis.npz'))
    data = load_npz(DATA)
    s = load_npz(INPUTS['samples'])
    stored = {(r['phi_id'], r['kind'], r['sample_id']): r['E'] for r in read_json(INPUTS['results']) if r['method'] == 'u_proj'}
    sample_diff = []
    for i in range(len(s['phi_id'])):
        if not s['projection_ok'][i]:
            continue
        e = erg.value(s['u_proj'][i], s['tf_proj'][i], data['phi_k'][int(s['source_row'][i])])
        sample_diff.append(abs(e - stored[(str(s['phi_id'][i]), str(s['kind'][i]), int(s['sample_id'][i]))]))
    reference = np.load(out / 'teacher_planner_E.npy')
    teacher_diff = [abs(erg.value(data['u'][r], data['tf'][r], data['phi_k'][r]) - reference[r]) for r in range(len(reference))]
    # 梯度：中心差分抽查（8 条样本 × 6 个分量）。
    rng = np.random.default_rng(0)
    grad_errors = []
    for i in rng.choice(len(s['phi_id']), 8, replace=False):
        u, tf, phik_ = s['u_proj'][i], float(s['tf_proj'][i]), data['phi_k'][int(s['source_row'][i])]
        _, g = erg.value_and_grad(u, tf, phik_)
        for j in rng.choice(2 * K, 6, replace=False):
            h = 1e-6
            up, um = u.copy().ravel(), u.copy().ravel()
            up[j] += h
            um[j] -= h
            fd = (erg.value(up, tf, phik_) - erg.value(um, tf, phik_)) / (2 * h)
            grad_errors.append(abs(fd - g.ravel()[j]) / max(abs(fd), 1e-8))
    result = dict(samples=len(sample_diff), sample_max_abs_diff=float(max(sample_diff)), teachers=len(teacher_diff),
                  teacher_max_abs_diff=float(max(teacher_diff)), gradient_checks=len(grad_errors),
                  gradient_max_relative_error=float(max(grad_errors)), tolerance=1e-10)
    result['passed'] = bool(result['sample_max_abs_diff'] <= 1e-10 and result['teacher_max_abs_diff'] <= 1e-10
                            and result['gradient_max_relative_error'] <= 1e-5)
    write_json(out / 'alignment.json', result)
    print(f"align: samples {result['sample_max_abs_diff']:.1e}, teachers {result['teacher_max_abs_diff']:.1e}, "
          f"gradient rel {result['gradient_max_relative_error']:.1e}; passed={result['passed']}", flush=True)
    assert result['passed'], 'torch E does not match planner E'


# ---------------------------------------------------------------- sampling / PGD helpers (ai)
def load_model():
    import torch
    import students_u as su
    su.configure()
    model = su.build_diffusion()
    model.load_state_dict(torch.load(INPUTS['weights']))
    model.eval()
    scaling = load_npz(INPUTS['scaling'])
    return model, scaling


def guided_sampler(model, scaling, eta, erg):
    # M15 students_u.sampler 加 (a) 的 guidance 步；eta = 0 时运算与原采样器逐位相同。
    import torch
    import students_u as su
    sched = su.schedule()
    beta, alpha, alpha_bar, posterior_variance = (sched[k] for k in ('beta', 'alpha', 'alpha_bar', 'posterior_variance'))
    prev = torch.cat((torch.ones(1), alpha_bar[:-1]))
    coef0 = beta * prev.sqrt() / (1 - alpha_bar)
    coefx = alpha.sqrt() * (1 - prev) / (1 - alpha_bar)
    lower = torch.tensor((scaling['lower_physical'] - scaling['y_mean']) / scaling['y_std'], dtype=torch.float32)
    upper = torch.tensor((scaling['upper_physical'] - scaling['y_mean']) / scaling['y_std'], dtype=torch.float32)

    def guide(estimate, phi_k):
        physical = estimate[0].numpy().astype(np.float64) * scaling['y_std'] + scaling['y_mean']
        u, tf = physical[:2 * K].reshape(K, 2), float(physical[2 * K])
        _, g = erg.value_and_grad(u, tf, phi_k)
        physical[:2 * K] = (u - eta * g).ravel()
        z = torch.tensor(((physical - scaling['y_mean']) / scaling['y_std'])[None], dtype=torch.float32)
        return torch.maximum(torch.minimum(z, upper), lower)

    def sample(cond, seed, phi_k):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn((1, D), generator=g)
        for step in reversed(range(STEPS)):
            prediction = model(torch.cat((x, su.time_embedding(torch.tensor([step])), cond), dim=1))
            estimate = torch.maximum(torch.minimum(prediction, upper), lower)
            if eta > 0:
                estimate = guide(estimate, phi_k)
            mean = coef0[step] * estimate + coefx[step] * x if step else estimate
            x = mean + posterior_variance[step].sqrt() * torch.randn(x.shape, generator=g) if step else mean
        z = x[0].numpy()
        return z.astype(np.float64) * scaling['y_std'] + scaling['y_mean']
    return sample


def pgd(erg, projector, u0, tf, phi_k, eta, k_grid):
    # 投影梯度下降，tf 固定；返回每个 K 的"起点与前 K 步中 E 最低"的 (E, u, 步数)，以及轨迹。
    e0 = erg.value(u0, tf, phi_k)
    best = (e0, np.asarray(u0, dtype=float), 0)
    trace, by_k, u, failed = [e0], {}, np.asarray(u0, dtype=float), False
    for step in range(1, max(k_grid) + 1):
        _, g = erg.value_and_grad(u, tf, phi_k)
        ok, status, u_new, _ = projector.solve(u - eta * g, tf)
        if not ok:
            failed = True
            break
        u = u_new
        e = erg.value(u, tf, phi_k)
        trace.append(e)
        if e < best[0]:
            best = (e, u, step)
        if step in k_grid:
            by_k[step] = best
    for k in k_grid:
        by_k.setdefault(k, best)      # 投影失败而提前停止：之后的 K 取当时的最好值
    return by_k, trace, failed


def phi_mean_values(phis, values):
    keys = sorted(set(phis))
    return float(np.mean([np.mean([v for p, v in zip(phis, values) if p == key]) for key in keys]))


# ---------------------------------------------------------------- tune (ai)
def tune(cfg):
    import torch
    from ergodic_torch import TorchErgodic
    from projection import Projector
    out = cfg['out']
    with (out / 'tuning_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    assert read_json(out / 'alignment.json')['passed']
    erg = TorchErgodic(load_npz(out / 'basis.npz'))
    projector = Projector()
    model, scaling = load_model()
    t = load_npz(out / 'tune.npz')
    data = load_npz(DATA)
    cond = torch.tensor((t['phi_k'] - scaling['c_mean']) / scaling['c_std'], dtype=torch.float32)
    jobs = [(i, sid, SEED + 10000 + int(t['phi_index'][i]) * SAMPLES + sid) for i in range(len(t['phi_id'])) for sid in range(cfg['tune_samples'])]

    def run_guided(eta):
        sample = guided_sampler(model, scaling, eta, erg)
        es, us, tfs = [], [], []
        with torch.inference_mode():
            for i, sid, seed in jobs:
                u, tf = split_output(sample(cond[i:i + 1], seed, t['phi_k'][i]))
                result = projector.project(u, tf)
                u_p = result['u'] if result['ok'] else u
                us.append(u_p)
                tfs.append(result['tf'] if result['ok'] else tf)
                es.append(erg.value(u_p, tfs[-1], t['phi_k'][i]) if result['ok'] else np.nan)
        return es, us, tfs

    phis = [str(t['phi_id'][i]) for i, _, _ in jobs]
    e0, u0, tf0 = run_guided(0.0)
    grads = [np.abs(erg.value_and_grad(u, tf, t['phi_k'][i])[1]).max() for (i, _, _), u, tf in zip(jobs, u0, tf0)]
    g = float(np.median(grads))
    eta0 = 0.1 / g
    eta_a = eta0 * ETA_SPAN ** np.linspace(-1, 1, cfg['eta_a_points'])
    eta_b = eta0 * ETA_SPAN ** np.linspace(-1, 1, cfg['eta_b_points'])
    grid_a = [dict(eta=0.0, E=phi_mean_values(phis, e0), failed=int(np.isnan(e0).sum()))]
    for eta in eta_a:
        es, _, _ = run_guided(float(eta))
        grid_a.append(dict(eta=float(eta), E=phi_mean_values(phis, es), failed=int(np.isnan(es).sum())))
        print(f"tune (a): eta {eta:.3g} -> E {grid_a[-1]['E']:.5f}", flush=True)
    # 最近邻起点（480 φ 的训练行，M17 规则）。
    train = np.flatnonzero(data['split'] == 'train')
    nn_rows = [m17.nearest_lambda(data['lamk'], data['phi_k'], data['tf'], train, t['phi_k'][i]) for i in range(len(t['phi_id']))]
    nn_start = []
    for i, row in enumerate(nn_rows):
        result = projector.project(data['u'][row], data['tf'][row])
        nn_start.append((result['u'], result['tf']))
    grid_b = []
    for eta in eta_b:
        d_runs = [pgd(erg, projector, u, tf, t['phi_k'][i], float(eta), cfg['k_grid']) for (i, _, _), u, tf in zip(jobs, u0, tf0)]
        n_runs = [pgd(erg, projector, u, tf, t['phi_k'][i], float(eta), cfg['k_grid']) for i, (u, tf) in enumerate(nn_start)]
        for k in cfg['k_grid']:
            grid_b.append(dict(start='diffusion', eta=float(eta), K=k, E=phi_mean_values(phis, [r[0][k][0] for r in d_runs]),
                               failed=sum(r[2] for r in d_runs)))
            grid_b.append(dict(start='nearest', eta=float(eta), K=k,
                               E=float(np.mean([r[0][k][0] for r in n_runs])), failed=sum(r[2] for r in n_runs)))
        print(f"tune (b): eta {eta:.3g} -> diffusion " + ', '.join(f"K{k} {e['E']:.5f}" for e in grid_b[-2 * len(cfg['k_grid'])::2] for k in [e['K']])
              + ' | nearest ' + ', '.join(f"K{e['K']} {e['E']:.5f}" for e in grid_b[-2 * len(cfg['k_grid']) + 1::2]), flush=True)
    best_a = min(grid_a[1:], key=lambda r: (r['E'], r['eta']))
    pick = lambda start: min([r for r in grid_b if r['start'] == start], key=lambda r: (r['E'], r['K'], r['eta']))
    chosen = dict(gradient_scale=g, eta0=eta0, eta_a=best_a['eta'], eta_b_diffusion=pick('diffusion')['eta'], K_diffusion=pick('diffusion')['K'],
                  eta_b_nearest=pick('nearest')['eta'], K_nearest=pick('nearest')['K'],
                  tuning_E=dict(D0=grid_a[0]['E'], Da=best_a['E'], Db=pick('diffusion')['E'],
                                N0=float(np.mean([erg.value(u, tf, t['phi_k'][i]) for i, (u, tf) in enumerate(nn_start)])), Nb=pick('nearest')['E']))
    write_json(out / 'tuning.json', dict(grid_a=grid_a, grid_b=grid_b, chosen=chosen, phi=list(map(str, t['phi_id'])),
                                         samples_per_phi=cfg['tune_samples']))
    print(f'tune: chosen {chosen}', flush=True)


# ---------------------------------------------------------------- val (ai)
def val(cfg):
    import torch
    from ergodic_torch import TorchErgodic
    from projection import Projector
    out = cfg['out']
    with (out / 'val_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    chosen = read_json(out / 'tuning.json')['chosen']
    erg = TorchErgodic(load_npz(out / 'basis.npz'))
    projector = Projector()
    model, scaling = load_model()
    data = load_npz(DATA)
    cond = torch.tensor((data['phi_k'] - scaling['c_mean']) / scaling['c_std'], dtype=torch.float32)
    m17_model = next(m for m in read_json(INPUTS['models']) if m['name'] == 'n480_r0_u8000')
    jobs = [('val', p, m17.first_row(data, p, 'val')) for p in m17.selected_val(data, cfg)] + \
           [('train', p, m17.first_row(data, p, 'train')) for p in m17_model['diag_phi'][:cfg['diag_phi']]]
    records, finals = [], []

    def add(cell, kind, phi, source, sid, seed, u, tf, **fields):
        records.append(dict(cell=cell, kind=kind, phi_id=phi, source_row=source, sample_id=sid, sample_seed=seed, tf=float(tf), **fields))
        finals.append(np.asarray(u, dtype=float))

    raw_values = {}
    for cell, eta in (('D0', 0.0), ('Da', chosen['eta_a'])):
        sample = guided_sampler(model, scaling, eta, erg)
        for kind, phi, source in jobs:
            index = int(data['phi_index'][source])
            for sid in range(cfg['samples']):
                seed = SEED + 10000 + index * SAMPLES + sid
                started = time.perf_counter()
                with torch.inference_mode():
                    value = sample(cond[source:source + 1], seed, data['phi_k'][source])
                sampling = time.perf_counter() - started
                raw_values[(cell, kind, phi, sid)] = value
                u, tf = split_output(value)
                started = time.perf_counter()
                result = projector.project(u, tf)
                projection = time.perf_counter() - started
                add(cell, kind, phi, source, sid, seed, result['u'] if result['ok'] else np.full((K, 2), np.nan),
                    result['tf'] if result['ok'] else tf, projection_ok=result['ok'], tf_factor=result['factor'],
                    seconds_sampling=sampling, seconds_projection=projection, seconds_pgd=0.0, pgd_steps=0, pgd_best_step=0)
    if not cfg['smoke']:
        # 复现门槛：D0 的原始样本须与 M17 n480_r0 逐位相同。
        stored = load_npz(INPUTS['samples'])
        same = all(np.array_equal(raw_values[('D0', str(k), str(p), int(s))], v)
                   for k, p, s, v in zip(stored['kind'], stored['phi_id'], stored['sample_id'], stored['values']))
        write_json(out / 'reproduction.json', dict(d0_samples_bitwise_equal_m17=bool(same), samples=len(stored['values'])))
        assert same, 'D0 does not reproduce M17 n480_r0 samples'
    d0 = [(r, u) for r, u in zip(list(records), list(finals)) if r['cell'] == 'D0']
    for r, u in d0:
        if not r['projection_ok']:
            add('Db', r['kind'], r['phi_id'], r['source_row'], r['sample_id'], r['sample_seed'], u, r['tf'], projection_ok=False,
                tf_factor=r['tf_factor'], seconds_sampling=r['seconds_sampling'], seconds_projection=r['seconds_projection'],
                seconds_pgd=0.0, pgd_steps=0, pgd_best_step=0, pgd_failed=True)
            continue
        started = time.perf_counter()
        by_k, trace, failed = pgd(erg, projector, u, r['tf'], data['phi_k'][r['source_row']], chosen['eta_b_diffusion'], (chosen['K_diffusion'],))
        e, best_u, step = by_k[chosen['K_diffusion']]
        add('Db', r['kind'], r['phi_id'], r['source_row'], r['sample_id'], r['sample_seed'], best_u, r['tf'], projection_ok=True,
            tf_factor=r['tf_factor'], seconds_sampling=r['seconds_sampling'], seconds_projection=r['seconds_projection'],
            seconds_pgd=time.perf_counter() - started, pgd_steps=len(trace) - 1, pgd_best_step=step, pgd_failed=failed)
    train = np.flatnonzero(data['split'] == 'train')
    for kind, phi, source in jobs:
        if kind != 'val':
            continue
        started = time.perf_counter()
        row = m17.nearest_lambda(data['lamk'], data['phi_k'], data['tf'], train, data['phi_k'][source])
        lookup = time.perf_counter() - started
        started = time.perf_counter()
        result = projector.project(data['u'][row], data['tf'][row])
        projection = time.perf_counter() - started
        add('N0', kind, phi, source, 0, -1, result['u'], result['tf'], projection_ok=result['ok'], tf_factor=result['factor'],
            seconds_sampling=lookup, seconds_projection=projection, seconds_pgd=0.0, pgd_steps=0, pgd_best_step=0, nn_row=int(row))
        started = time.perf_counter()
        by_k, trace, failed = pgd(erg, projector, result['u'], result['tf'], data['phi_k'][source], chosen['eta_b_nearest'], (chosen['K_nearest'],))
        e, best_u, step = by_k[chosen['K_nearest']]
        add('Nb', kind, phi, source, 0, -1, best_u, result['tf'], projection_ok=True, tf_factor=result['factor'], seconds_sampling=lookup,
            seconds_projection=projection, seconds_pgd=time.perf_counter() - started, pgd_steps=len(trace) - 1, pgd_best_step=step,
            pgd_failed=failed, nn_row=int(row))
    fields = list(dict.fromkeys(k for r in records for k in r))
    np.savez_compressed(out / 'val_samples.npz', u=np.asarray(finals),
                        **{k: np.asarray([r.get(k, -1 if k in ('nn_row',) else False if k == 'pgd_failed' else np.nan) for r in records]) for k in fields})
    write_csv(out / 'val_samples.csv', records)
    print(f"val: {len(records)} trajectories; cells " + ', '.join(f"{cell} {sum(r['cell'] == cell for r in records)}" for cell in CELLS), flush=True)


# ---------------------------------------------------------------- evaluate (erg)
def evaluate(cfg):
    from milestone_3 import planner
    from pipeline import m13_functions
    out = cfg['out']
    with (out / 'evaluation_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    m13 = m13_functions()
    data = load_npz(DATA)
    s = load_npz(out / 'val_samples.npz')
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    teacher_tf = {p: float(data['tf'][data['phi_id'] == p].mean()) for p in np.unique(data['phi_id'])}
    m17_E = {(r['phi_id'], r['kind'], r['sample_id']): r['E'] for r in read_json(INPUTS['results']) if r['method'] == 'u_proj'}
    rows = []
    for i in range(len(s['cell'])):
        phi, source, tf = str(s['phi_id'][i]), int(s['source_row'][i]), float(s['tf'][i])
        row = dict(cell=str(s['cell'][i]), kind=str(s['kind'][i]), phi_id=phi, sample_id=int(s['sample_id'][i]),
                   group=str(data['eval_group'][source]) if str(s['kind'][i]) == 'val' else 'train',
                   seconds_sampling=float(s['seconds_sampling'][i]), seconds_projection=float(s['seconds_projection'][i]),
                   seconds_pgd=float(s['seconds_pgd'][i]), pgd_best_step=int(s['pgd_best_step'][i]))
        row.update(check(s['u'][i], tf))
        row.update(E=np.nan, mode='', evaluation_error='')
        try:
            xy, _ = integrate(s['u'][i], tf)
            row['E'] = float(metric(planner.get_ck(planner.jnp.array(xy), basis, tf, tf / N), planner.jnp.array(data['phi_k'][source])))
            row['mode'] = m13.mode_at_sigma(xy, tf, data['centers'][source])['mode']
        except Exception:
            row['evaluation_error'] = traceback.format_exc()
        E = row['E']
        ok = bool(np.isfinite(E))
        row.update(E_le_050_tol=bool(ok and E <= GAMMA + INEQ_TOL), E_le_055=bool(ok and E <= .055), tf_ratio=tf / teacher_tf[phi],
                   eto_valid=bool(row['dyn_feasible'] and ok and E <= GAMMA + INEQ_TOL))
        if row['cell'] == 'D0' and not cfg['smoke']:
            assert abs(row['E'] - m17_E[(phi, row['kind'], row['sample_id'])]) <= 1e-12, (phi, row['sample_id'])
        rows.append(row)
    write_json(out / 'val_results.json', rows)
    write_csv(out / 'val_results.csv', rows)
    print(f"evaluate: {len(rows)} rows, {sum(bool(r['evaluation_error']) for r in rows)} errors", flush=True)


# ---------------------------------------------------------------- report (erg)
def per_phi(rows, key='E'):
    phis = sorted({r['phi_id'] for r in rows})
    return phis, np.array([np.mean([r[key] for r in rows if r['phi_id'] == p]) for p in phis])


def paired(rows, a, b, rng):
    pa, va = per_phi([r for r in rows if r['cell'] == a and r['kind'] == 'val'])
    pb, vb = per_phi([r for r in rows if r['cell'] == b and r['kind'] == 'val'])
    assert pa == pb
    d = va - vb
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(BOOT)])
    return dict(a=a, b=b, mean=float(d.mean()), ci=np.percentile(boots, [2.5, 97.5]).tolist(), phi=len(d))


def report(cfg):
    out = cfg['out']
    rows = read_json(out / 'val_results.json')
    tuning = read_json(out / 'tuning.json')
    summary = []
    for cell in CELLS:
        for label, kind, groups in (('val', 'val', None), ('val_general', 'val', ('general_1', 'general_2')),
                                    ('val_symmetric', 'val', ('symmetric',)), ('own_train', 'train', None)):
            sel = [r for r in rows if r['cell'] == cell and r['kind'] == kind and (groups is None or r['group'] in groups)]
            if not sel:
                continue
            entry = dict(cell=cell, set=label, n=len(sel), phi=len({r['phi_id'] for r in sel}),
                         E=m17.phi_mean(sel, 'E'), E050=m17.phi_mean(sel, 'E_le_050_tol'), E055=m17.phi_mean(sel, 'E_le_055'),
                         feasible=m17.phi_mean(sel, 'dyn_feasible'), tf_ratio=m17.phi_mean(sel, 'tf_ratio'),
                         seconds=float(np.mean([r['seconds_sampling'] + r['seconds_projection'] + r['seconds_pgd'] for r in sel])),
                         seconds_pgd=float(np.mean([r['seconds_pgd'] for r in sel])))
            summary.append(entry)
    modes = []
    for cell in CELLS:
        sel = [r for r in rows if r['cell'] == cell and r['kind'] == 'val' and r['group'] == 'symmetric']
        per = {}
        for r in sel:
            per.setdefault(r['phi_id'], []).append(r['mode'])
        modes.append(dict(cell=cell, both_orders=sum(('1→2' in m and '2→1' in m) for m in per.values()), phi=len(per),
                          **{m: sum(x == m for r in sel for x in [r['mode']]) for m in ('1→2', '2→1', '只到 1', '只到 2', '都没到')}))
    d0 = {(r['phi_id'], r['kind'], r['sample_id']): r['mode'] for r in rows if r['cell'] == 'D0'}
    changed = {cell: float(np.mean([r['mode'] != d0[(r['phi_id'], r['kind'], r['sample_id'])] for r in rows
                                    if r['cell'] == cell and r['kind'] == 'val'])) for cell in ('Da', 'Db')}
    rng = np.random.default_rng(BOOT_SEED)
    pairs = [paired(rows, a, b, rng) for a, b in (('Da', 'D0'), ('Db', 'D0'), ('Da', 'N0'), ('Db', 'N0'), ('Db', 'Nb'), ('Nb', 'N0'))]
    decisions = decide(summary, pairs, modes) if not cfg['smoke'] else dict(note='smoke')
    write_json(out / 'summary.json', dict(summary=summary, modes=modes, mode_changed_vs_D0=changed, paired=pairs, decisions=decisions,
                                          chosen=tuning['chosen']))
    figures(out, rows, tuning)
    before = read_json(out / 'protected_before.json')
    after = inventory()
    changed_paths = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    inputs_ok = all(sha256(ROOT / v['path']) == v['sha256'] for v in read_json(out / 'inputs.json').values())
    write_json(out / 'integrity.json', dict(unchanged=not changed_paths and inputs_ok, protected_files=len(before), changed_paths=changed_paths,
                                            inputs_unchanged=inputs_ok, evaluation_errors=sum(bool(r['evaluation_error']) for r in rows)))
    tables(out, summary, modes, changed, pairs, decisions, tuning)
    print(f"report: decisions {decisions}; integrity unchanged={not changed_paths and inputs_ok}.", flush=True)


def decide(summary, pairs, modes):
    val = {e['cell']: e['E'] for e in summary if e['set'] == 'val'}
    pair = {(p['a'], p['b']): p for p in pairs}
    both = {m['cell']: m['both_orders'] for m in modes}
    below = lambda a, b: bool(val[a] < val[b] and pair[(a, b)]['ci'][1] < 0)
    db_nb = pair[('Db', 'Nb')]
    return dict(
        catches_nn={cell: below(cell, 'N0') for cell in ('Da', 'Db')},
        optimiser_only=bool(db_nb['ci'][0] <= 0 <= db_nb['ci'][1] or val['Nb'] < val['Db']),
        helps_diffusion={cell: below(cell, 'D0') for cell in ('Da', 'Db')},
        hurts_modes={cell: bool(both[cell] <= both['D0'] - 2) for cell in ('Da', 'Db')})


def figures(out, rows, tuning):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    (out / 'figures').mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    colors = dict(D0='#2a78d6', Da='#6250d6', Db='#1baf7a', N0='#eb6834', Nb='#eda100')
    for j, cell in enumerate(CELLS):
        phis, values = per_phi([r for r in rows if r['cell'] == cell and r['kind'] == 'val'])
        if len(values):
            axes[0].scatter(np.full(len(values), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(values)), values, s=10,
                            color=colors[cell], alpha=0.7)
            axes[0].plot([j - 0.25, j + 0.25], [values.mean()] * 2, color='#1a1a19', lw=1.5)
    axes[0].axhline(GAMMA, color='#8a8a85', lw=0.6, ls=':')
    axes[0].set_xticks(range(len(CELLS)))
    axes[0].set_xticklabels(CELLS)
    axes[0].set_ylabel('per-φ mean E (val)')
    axes[0].set_title('val, evaluated once', fontsize=10)
    a = [r for r in tuning['grid_a'] if r['eta'] > 0]
    axes[1].semilogx([r['eta'] for r in a], [r['E'] for r in a], 'o-', color=colors['Da'], label='(a) guidance')
    axes[1].axhline(tuning['grid_a'][0]['E'], color=colors['D0'], ls='--', lw=1, label='D0 (no guidance)')
    axes[1].set_xlabel('η_a')
    axes[1].set_ylabel('tuning mean E')
    axes[1].set_title('tuning set G_540–G_579: (a)', fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    for start, color in (('diffusion', colors['Db']), ('nearest', colors['Nb'])):
        for k in sorted({r['K'] for r in tuning['grid_b']}):
            sel = [r for r in tuning['grid_b'] if r['start'] == start and r['K'] == k]
            axes[2].semilogx([r['eta'] for r in sel], [r['E'] for r in sel], 'o-', color=color, alpha=0.4 + 0.2 * (k > 5) + 0.2 * (k > 20),
                             label=f'{start}, K={k}')
    axes[2].set_xlabel('η_b')
    axes[2].set_title('tuning set: (b) projected gradient descent', fontsize=10)
    axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'figures/guidance.png', dpi=160)
    plt.close(fig)


def tables(out, summary, modes, changed, pairs, decisions, tuning):
    f = lambda x, d=4: '—' if x is None or not np.isfinite(x) else f'{x:.{d}f}'
    pct = lambda x: '—' if x is None or not np.isfinite(x) else f'{100 * x:.1f}%'
    ch = tuning['chosen']
    lines = ['# M19 ergodic guidance（自动生成）', '',
             f"调参（G_540–G_579）：梯度尺度 g = {ch['gradient_scale']:.4g}，η0 = {ch['eta0']:.4g}；选定 η_a = {ch['eta_a']:.4g}；"
             f"diffusion (b) η_b = {ch['eta_b_diffusion']:.4g}, K = {ch['K_diffusion']}；最近邻 (b) η_b = {ch['eta_b_nearest']:.4g}, K = {ch['K_nearest']}。",
             '调参集 E 均值：' + '，'.join(f'{k} {v:.4f}' for k, v in ch['tuning_E'].items()) + '。', '',
             '|格|集合|φ|n|E 均值|E≤0.05|E≤0.055|动力学可行|tf/老师|单条耗时（s）|其中 PGD（s）|', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for e in summary:
        lines.append(f"|{e['cell']} {CELL_NAMES[e['cell']]}|{e['set']}|{e['phi']}|{e['n']}|{f(e['E'])}|{pct(e['E050'])}|{pct(e['E055'])}|"
                     f"{pct(e['feasible'])}|{f(e['tf_ratio'], 3)}|{e['seconds']:.3f}|{e['seconds_pgd']:.3f}|")
    lines += ['', '## 配对差（val，按 φ 配对 bootstrap）', '', '|对比|差的均值|95% 区间|', '|---|---:|---|']
    for p in pairs:
        lines.append(f"|{p['a']} − {p['b']}|{p['mean']:+.4f}|[{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}]|")
    lines += ['', '## 对称 φ 的访问顺序', '', '|格|两种顺序都出现的 φ|1→2|2→1|只到 1|只到 2|都没到|', '|---|---:|---:|---:|---:|---:|---:|']
    for m in modes:
        lines.append(f"|{m['cell']}|{m['both_orders']}/{m['phi']}|{m['1→2']}|{m['2→1']}|{m['只到 1']}|{m['只到 2']}|{m['都没到']}|")
    lines += ['', '与 D0 同 seed 配对、访问顺序改变的比例（val）：' + '，'.join(f'{k} {pct(v)}' for k, v in changed.items()) + '。', '']
    if 'note' not in decisions:
        lines += ['## 判读（规则运行前固定）', '',
                  f"- 追上最近邻：Da {decisions['catches_nn']['Da']}，Db {decisions['catches_nn']['Db']}",
                  f"- 改善主要来自优化本身（Nb ≤ Db）：{decisions['optimiser_only']}",
                  f"- E 梯度对 diffusion 有效：Da {decisions['helps_diffusion']['Da']}，Db {decisions['helps_diffusion']['Db']}",
                  f"- 损害多模态：Da {decisions['hurts_modes']['Da']}，Db {decisions['hurts_modes']['Db']}", '']
    lines += ['## 调参网格', '', '|方法|η|K|调参 E|', '|---|---:|---:|---:|']
    for r in tuning['grid_a']:
        lines.append(f"|(a){' 无' if r['eta'] == 0 else ''}|{r['eta']:.4g}|—|{f(r['E'])}|")
    for r in tuning['grid_b']:
        lines.append(f"|(b) {r['start']}|{r['eta']:.4g}|{r['K']}|{f(r['E'])}|")
    (out / 'tables.md').write_text('\n'.join(lines) + '\n')


def run_all(smoke):
    flag = ['--smoke'] if smoke else []
    for phase, python in (('phik', c.ERG), ('align', c.AI), ('tune', c.AI), ('val', c.AI), ('evaluate', c.ERG), ('report', c.ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'guidance.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', required=True, choices=('all', 'phik', 'align', 'tune', 'val', 'evaluate', 'report'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.phase == 'all':
        run_all(args.smoke)
    else:
        cfg = settings(args.smoke)
        dict(phik=phik, align=align, tune=tune, val=val, evaluate=evaluate, report=report)[args.phase](cfg)
