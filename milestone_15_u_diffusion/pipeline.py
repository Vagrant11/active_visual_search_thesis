"""M15：u 输出 diffusion + 投影，让生成轨迹满足 ETO 的全部动力学约束。只用 M14 双峰 val；test 不读取。

2×2 设计：{M14 位置输出（差分得 u，M14 已有样本，不重训）, M15 u 输出} × {不投影, 投影}；最近邻 Λ 与 ETO 老师作参照。

阶段（各自排他标记，不自动重跑）：
  prepare  (ai)  读 M14 train/val，老师解 → (u_0…u_48, tf) 并验证往返误差；约束集合的最小可行 tf；冻结协议
  train    (ai)  按 M14 配方训练 u-diffusion 一次（8000 更新，取最后权重），每个 val φ 采 16 条
  project  (ai)  对 M15 与 M14 的 diffusion 样本做同一投影（Clarabel），必要时二分增大 tf
  evaluate (erg) 积分轨迹，E（planner get_ck + ErgodicMetric）、可行性、模态（M13 classify，r=σ）
  report   (erg) 汇总表、模态表、图、完整性检查（可重建，不重新计算结果）
  all      依次在对应环境中运行以上五个阶段
--smoke 仅做运行检查：200 更新、每组 1 个 val φ、每 φ 2 条，输出到 smoke/，不作为结果。
"""
from runtime import HERE, ROOT, THREADS
import argparse
import importlib.util
import subprocess
import time
import traceback
import numpy as np
import common as c
from common import (K, N, D, GAMMA, INEQ_TOL, SEED, SAMPLES, GROUPS, write_json, read_json, write_csv, load_npz, sha256,
                    inventory, check, integrate, positions_to_u, split_output)

METHODS = ('eto', 'nn', 'm14_pos', 'm14_pos_proj', 'u_raw', 'u_proj')
METHOD_NAMES = dict(eto='ETO 老师', nn='最近邻 Λ（M14）', m14_pos='M14 位置 diffusion', m14_pos_proj='M14 位置 diffusion + 投影',
                    u_raw='u-diffusion（不投影）', u_proj='u-diffusion + 投影')
PROJECTED = dict(m14_pos_proj='m14_pos', u_proj='u_raw')
GROUP_NAMES = dict(all='全部 val', general_1='一般·1 种模态', general_2='一般·2 种模态', symmetric='对称')
MODES = ('1→2', '2→1', '只到 1', '只到 2', '都没到')
FIGURE_PHI = 'S_02'      # 与 M14 补充图相同；另加每组编号最小的 val φ（不看结果）


def settings(smoke):
    if smoke:
        return dict(out=HERE / 'smoke', updates=200, samples=2, smoke=True)
    return dict(out=HERE / 'results', updates=c.UPDATES, samples=SAMPLES, smoke=False)


def selected_phi(data, cfg):
    val = data['split'] == 'val'
    phis = sorted(set(data['phi_id'][val]))
    if cfg['smoke']:
        group = {p: data['eval_group'][val][data['phi_id'][val] == p][0] for p in phis}
        phis = [next(p for p in phis if group[p] == g) for g in GROUPS]
    return phis


def m13_functions():
    # M14 的 m13_functions.py（M13 函数的逐字副本）按文件路径只读导入；不经 sys.path，避免与本目录模块重名。
    spec = importlib.util.spec_from_file_location('m14_m13_functions', c.M14_INPUTS['m13_functions'])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- prepare (ai)
def prepare(cfg):
    from projection import Projector, minimum_tf
    out = cfg['out']
    out.mkdir(exist_ok=False)
    write_json(out / 'protected_before.json', inventory())
    recipe = c.m14_recipe()
    assert all(getattr(c, k) == recipe[k] for k in c.RECIPE_NAMES), 'diffusion recipe differs from M14'
    src = load_npz(c.M14_INPUTS['train_val'])
    # M14 抽取时已排除 test 行；这里再确认。
    assert set(np.unique(src['split'])) == {'train', 'val'}
    u = src['controls'][:, :K].copy()              # ETO 自己的决策变量 u_0…u_48
    roundtrip, u_diff, feasible = [], [], []
    for row in range(len(u)):
        p, v = integrate(u[row], src['tf'][row])
        roundtrip.append(max(np.abs(p - src['positions'][row]).max(), np.abs(v - src['velocities'][row]).max()))
        u_diff.append(np.abs(positions_to_u(src['positions'][row], src['tf'][row]) - u[row]).max())
        feasible.append(check(u[row], src['tf'][row])['dyn_feasible'])
    roundtrip, u_diff = np.array(roundtrip), np.array(u_diff)
    assert roundtrip.max() < c.ROUNDTRIP_TOL, roundtrip.max()
    assert all(feasible), 'a teacher solution fails the dynamic feasibility check'
    keys = ('tf', 'E', 'mode', 'phi_k', 'phi_grid', 'centers', 'phi_id', 'group', 'init_id', 'split', 'dataset_row',
            'phi_index', 'eval_group', 'lamk', 'positions', 'velocities')
    np.savez_compressed(out / 'train_val_u.npz', u=u, **{k: src[k] for k in keys})
    train = np.flatnonzero(src['split'] == 'train')
    projector = Projector()
    train_tf_min = float(src['tf'][train].min())
    tmin, tmin_low, tmin_solves = minimum_tf(projector, 0.5, train_tf_min)
    conversion = dict(rows=len(u), roundtrip_max=float(roundtrip.max()), roundtrip_median=float(np.median(roundtrip)),
                      differenced_vs_saved_u_max=float(u_diff.max()), teacher_dyn_feasible=int(sum(feasible)),
                      teacher_max_abs_u=float(np.abs(u).max()),
                      minimum_feasible_tf=dict(tf=tmin, infeasible_below=tmin_low, solves=tmin_solves,
                                               train_tf_min=train_tf_min, bisection_can_trigger=bool(tmin > train_tf_min)))
    write_json(out / 'conversion.json', conversion)
    provenance = {k: dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)) for k, p in c.M14_INPUTS.items()}
    write_json(out / 'm14_inputs.json', provenance)
    val = np.flatnonzero(src['split'] == 'val')
    groups = {g: len(set(src['phi_id'][val][src['eval_group'][val] == g])) for g in GROUPS}
    protocol = dict(
        data='milestone_14_imitation/bimodal_students/train_val.npz (M14 extracted train/val only; test rows never extracted)',
        train_rows=len(train), train_phi=len(np.unique(src['phi_id'][train])), val_rows=len(val),
        val_phi=len(np.unique(src['phi_id'][val])), val_groups=groups,
        target=f'ETO saved controls u_0..u_48 (2x49, row-major) + tf = {D} dims; u_49 does not enter the dynamics',
        conversion=f'forward Euler of the planner, dt=tf/{N}; round trip < {c.ROUNDTRIP_TOL} asserted (conversion.json)',
        condition='phi_k 64 coefficients, train-only per-dimension z-score, std floor 1e-3 (as M14)',
        target_scaling='global linear [-1,1]: u physical [-1,1] (identity), tf bimodal train [min,max]; sampler clips x0 estimate',
        diffusion=dict(recipe='M14 students.py with output 101 -> 99 and no constant dims',
                       **{k.lower(): getattr(c, k) for k in c.RECIPE_NAMES}, samples_per_phi=cfg['samples'],
                       sample_seed='20261009+10000+phi_index*16+sample_id (same rule as M14)', weights='final update'),
        updates=cfg['updates'], threads=THREADS,
        projection=dict(problem='min ||u-uhat||^2 s.t. |u|<=1, v_49=0, p_49=(0.9,0.9), 0<=p<=1, ||v_k||<=1 at fixed tf',
                        solver='cvxpy 1.7.5 + Clarabel 0.11.1', settings=c.CLARABEL_SETTINGS,
                        accepted_status=list(c.ACCEPTED_STATUS), acceptance='status accepted AND independent Euler check passes',
                        tf_increase='only if infeasible at sampled tf: double c up to %g, then bisect to relative %g; smallest feasible c'
                                    % (c.BISECTION['max_factor'], c.BISECTION['rel_tol']),
                        inputs='M15 u samples; M14 diffusion position samples converted with M14 reconstruct convention'),
        feasibility=dict(dynamic=f'|u|<=1+{INEQ_TOL}, ||v||^2<=1+{INEQ_TOL}, p in [0,1] +/-{INEQ_TOL}, tf>=0.1, '
                                 f'terminal position and velocity error < {c.TERMINAL_TOL}; start/dynamics exact by integration',
                         eto_valid=f'dynamic AND E <= {GAMMA}+{INEQ_TOL}',
                         u_raw='terminal error distribution only (no feasibility rate)'),
        evaluation=dict(E='milestone_3/planner.py get_ck + ErgodicMetric on 50 integrated nodes, dt=tf/50, stored phi_k',
                        tf_ratio='tf / mean tf of the phi\'s 4 ETO solutions', modes='M13 classify (M14 copy), r = sigma = 0.13',
                        delta='projected minus the same sample unprojected: ||du||_F, max|du|, dE', averaging='equal samples per phi'),
        figures=f'{FIGURE_PHI} plus the lowest-id val phi of each group, fixed before results', smoke=cfg['smoke'], test_used=False)
    write_json(out / 'protocol.json', protocol)
    print(f'prepare: {len(train)} train / {len(val)} val rows; round trip max {roundtrip.max():.2e}; '
          f'minimum feasible tf {tmin:.6f} (train tf min {train_tf_min:.4f}).', flush=True)


# ---------------------------------------------------------------- train + generate (ai)
def train_generate(cfg):
    import torch
    import students_u as su
    out = cfg['out']
    with (out / 'training_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    su.configure()
    data = load_npz(out / 'train_val_u.npz')
    train = np.flatnonzero(data['split'] == 'train')
    val = np.flatnonzero(data['split'] == 'val')
    targets = np.column_stack((data['u'].reshape(len(data['tf']), 2 * K), data['tf']))
    cs = c.condition_scaling(data['phi_k'][train])
    ys = c.u_scaling(data['tf'][train])
    np.savez_compressed(out / 'scaling.npz', **cs, **ys)
    sched = su.schedule()
    model = su.build_diffusion()
    cond = torch.tensor((data['phi_k'] - cs['c_mean']) / cs['c_std'], dtype=torch.float32)
    scaled = (targets - ys['y_mean']) / ys['y_std']
    clean = torch.tensor(scaled[train], dtype=torch.float32)
    curves, seconds = su.fit_diffusion(model, sched, clean, cond[train], torch.tensor(scaled[val], dtype=torch.float32),
                                       cond[val], cfg['updates'])
    torch.save(model.state_dict(), out / 'u_diffusion.pt')
    write_csv(out / 'training_curve.csv', curves)
    write_json(out / 'training.json', dict(parameters=sum(p.numel() for p in model.parameters()), seconds=seconds,
                                           updates=cfg['updates'], train_rows=len(train),
                                           tf_clip_range=[float(data['tf'][train].min()), float(data['tf'][train].max())],
                                           weights='final update, no checkpoint selection', torch_version=torch.__version__,
                                           threads=THREADS))
    model.eval()
    sample = su.sampler(model, sched, ys)
    records, values = [], []
    with torch.inference_mode():
        for phi in selected_phi(data, cfg):
            source = int(val[data['phi_id'][val] == phi][0])
            index = int(data['phi_index'][source])
            for sid in range(cfg['samples']):
                seed = SEED + 10000 + index * SAMPLES + sid
                started = time.perf_counter()
                value, info = sample(cond[source:source + 1], seed)
                records.append(dict(phi_id=phi, phi_index=index, sample_id=sid, sample_seed=seed, source_row=source,
                                    generation_seconds=time.perf_counter() - started, **info))
                values.append(value)
    np.savez_compressed(out / 'u_samples.npz', values=np.asarray(values),
                        **{k: np.asarray([r[k] for r in records]) for k in records[0]})
    write_csv(out / 'generation.csv', records)
    print(f'train: {seconds:.1f} s; {len(records)} u samples.', flush=True)


# ---------------------------------------------------------------- project (ai)
def m14_diffusion_samples(cfg, data):
    outputs = load_npz(c.M14_INPUTS['val_outputs'])
    phis = set(selected_phi(data, cfg))
    keep = [i for i in range(len(outputs['values'])) if outputs['method'][i] == 'diffusion'
            and outputs['phi_id'][i] in phis and outputs['sample_id'][i] < cfg['samples']]
    return outputs, keep


def project(cfg):
    from projection import Projector
    out = cfg['out']
    with (out / 'projection_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    data = load_npz(out / 'train_val_u.npz')
    samples = load_npz(out / 'u_samples.npz')
    outputs, keep = m14_diffusion_samples(cfg, data)
    jobs = []
    for i in range(len(samples['values'])):
        u, tf = split_output(samples['values'][i])
        jobs.append(dict(source='u', phi_id=str(samples['phi_id'][i]), sample_id=int(samples['sample_id'][i]), u=u, tf=tf))
    for i in keep:
        xy, tf = outputs['values'][i][:100].reshape(N, 2), float(outputs['values'][i][100])
        jobs.append(dict(source='m14_pos', phi_id=str(outputs['phi_id'][i]), sample_id=int(outputs['sample_id'][i]),
                         u=positions_to_u(xy, tf), tf=tf))
    projector = Projector()
    records, u_proj = [], []
    for job in jobs:
        try:
            result = projector.project(job['u'], job['tf'])
            error = ''
        except Exception:
            result, error = dict(ok=False, factor=np.nan, tf=np.nan, u=None, initial_status='exception',
                                 final_status='exception', solves=0, seconds=np.nan, bisection=False), traceback.format_exc()
        u_proj.append(result['u'] if result['u'] is not None else np.full((K, 2), np.nan))
        records.append(dict(source=job['source'], phi_id=job['phi_id'], sample_id=job['sample_id'], tf_raw=job['tf'],
                            ok=result['ok'], factor=result['factor'], tf_proj=result['tf'], initial_status=result['initial_status'],
                            final_status=result['final_status'], bisection=result['bisection'], solves=result['solves'],
                            seconds=result['seconds'], error=error))
    np.savez_compressed(out / 'projection.npz', u_raw=np.asarray([j['u'] for j in jobs]), u_proj=np.asarray(u_proj),
                        **{k: np.asarray([r[k] for r in records]) for k in records[0]})
    write_csv(out / 'projection.csv', records)
    failed = sum(not r['ok'] for r in records)
    bisect = sum(r['bisection'] for r in records)
    print(f'project: {len(records)} projections, {failed} failed, {bisect} needed tf increase.', flush=True)


# ---------------------------------------------------------------- evaluate (erg)
def evaluate(cfg):
    from milestone_3 import planner
    out = cfg['out']
    with (out / 'evaluation_started.json').open('x') as handle:
        handle.write(f'{{"unix_time": {time.time()}}}\n')
    m13 = m13_functions()
    data = load_npz(out / 'train_val_u.npz')
    samples = load_npz(out / 'u_samples.npz')
    proj = load_npz(out / 'projection.npz')
    outputs, keep = m14_diffusion_samples(cfg, data)
    m14_rows = {(r['method'], r['phi_id'], r['sample_id']): r for r in read_json(c.M14_INPUTS['val_results'])}
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)
    np.testing.assert_array_equal(np.asarray(metric.lamk), data['lamk'])
    val = np.flatnonzero(data['split'] == 'val')
    phis = selected_phi(data, cfg)
    teacher = {p: val[data['phi_id'][val] == p] for p in phis}
    trajectories = []          # (record, u, tf)

    def add(method, phi, u, tf, **fields):
        trajectories.append((dict(method=method, phi_id=phi, **fields), np.asarray(u, dtype=float), float(tf)))

    for phi in phis:
        for row in teacher[phi]:
            add('eto', phi, data['u'][row], data['tf'][row], sample_id=int(data['init_id'][row]), source_row=int(row))
    for i in range(len(outputs['values'])):
        phi, method = str(outputs['phi_id'][i]), str(outputs['method'][i])
        if phi in phis and method == 'nn_lambda':
            xy, tf = outputs['values'][i][:100].reshape(N, 2), outputs['values'][i][100]
            add('nn', phi, positions_to_u(xy, tf), tf, sample_id=0, m14_positions=xy)
    for i in keep:
        xy, tf = outputs['values'][i][:100].reshape(N, 2), outputs['values'][i][100]
        sid = int(outputs['sample_id'][i])
        add('m14_pos', str(outputs['phi_id'][i]), positions_to_u(xy, tf), tf, sample_id=sid,
            sample_seed=int(outputs['sample_seed'][i]), m14_positions=xy)
    for i in range(len(samples['values'])):
        u, tf = split_output(samples['values'][i])
        add('u_raw', str(samples['phi_id'][i]), u, tf, sample_id=int(samples['sample_id'][i]),
            sample_seed=int(samples['sample_seed'][i]), u_coords_at_bound=int(samples['u_coords_at_bound'][i]),
            tf_at_lower=bool(samples['tf_at_lower'][i]), tf_at_upper=bool(samples['tf_at_upper'][i]))
    for i in range(len(proj['ok'])):
        method = 'u_proj' if proj['source'][i] == 'u' else 'm14_pos_proj'
        fields = dict(sample_id=int(proj['sample_id'][i]), projection_ok=bool(proj['ok'][i]), tf_factor=float(proj['factor'][i]),
                      tf_raw=float(proj['tf_raw'][i]), projection_status=str(proj['final_status'][i]),
                      projection_initial_status=str(proj['initial_status'][i]), projection_solves=int(proj['solves'][i]),
                      projection_seconds=float(proj['seconds'][i]), projection_bisection=bool(proj['bisection'][i]),
                      du_fro=float(np.linalg.norm(proj['u_proj'][i] - proj['u_raw'][i])),
                      du_max=float(np.abs(proj['u_proj'][i] - proj['u_raw'][i]).max()))
        add(method, str(proj['phi_id'][i]), proj['u_proj'][i], proj['tf_proj'][i] if proj['ok'][i] else proj['tf_raw'][i], **fields)

    rows = []
    for record, u, tf in trajectories:
        phi = record['phi_id']
        source = int(teacher[phi][0])
        row = {k: v for k, v in record.items() if k != 'm14_positions'}
        row.update(group=str(data['eval_group'][source]))
        row.update(check(u, tf))
        row.update(E=np.nan, mode='', tau_1=np.nan, tau_2=np.nan, evaluation_error='')
        try:
            if row['finite'] and tf > 0:
                xy, _ = integrate(u, tf)
                if 'm14_positions' in record:
                    # 差分得 u 再积分，须复现 M14 的位置。
                    assert np.abs(xy - record['m14_positions']).max() < 1e-9
                ck = planner.get_ck(planner.jnp.array(xy), basis, tf, tf / N)
                row['E'] = float(metric(ck, planner.jnp.array(data['phi_k'][source])))
                m = m13.mode_at_sigma(xy, tf, data['centers'][source])
                row.update(mode=m['mode'], tau_1=np.nan if m['tau_1'] is None else m['tau_1'],
                           tau_2=np.nan if m['tau_2'] is None else m['tau_2'])
            reference = dict(eto=('ETO', row.get('sample_id')), nn=('nn_lambda', 0), m14_pos=('diffusion', row.get('sample_id')))
            if row['method'] in reference:
                old = m14_rows[(reference[row['method']][0], phi, reference[row['method']][1])]
                # M14 已有的 E 与模态须复现（老师用积分轨迹，与已存位置差 ≤ 6.3e-11）。
                assert abs(row['E'] - old['E']) <= (1e-9 if row['method'] == 'eto' else 1e-10), (row['method'], row['E'], old['E'])
                assert row['mode'] == old['mode']
        except Exception:
            row['evaluation_error'] = traceback.format_exc()
        E = row['E']
        ok = bool(np.isfinite(E))
        teacher_tf = float(data['tf'][teacher[phi]].mean())
        row.update(E_le_050_tol=bool(ok and E <= GAMMA + INEQ_TOL), E_le_055=bool(ok and E <= .055), E_le_060=bool(ok and E <= .06),
                   eto_valid=bool(row['dyn_feasible'] and ok and E <= GAMMA + INEQ_TOL), incomplete=row['mode'] in MODES[2:],
                   teacher_mean_tf=teacher_tf, tf_ratio=tf / teacher_tf)
        rows.append(row)
    # 投影前后的 E 变化：与同一样本的不投影行配对。
    by_key = {(r['method'], r['phi_id'], r['sample_id']): r for r in rows}
    for r in rows:
        if r['method'] in PROJECTED:
            before = by_key[(PROJECTED[r['method']], r['phi_id'], r['sample_id'])]
            r.update(E_before=before['E'], dE=r['E'] - before['E'], mode_before=before['mode'],
                     mode_changed=bool(r['mode'] != before['mode']))
    write_csv(out / 'val_results.csv', rows)
    write_json(out / 'val_results.json', rows)
    errors = sum(bool(r['evaluation_error']) for r in rows)
    print(f'evaluate: {len(rows)} rows, {errors} evaluation errors; no planner solves.', flush=True)


# ---------------------------------------------------------------- report (erg)
def mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
    return float(np.mean(values)) if values else np.nan


def quantile(rows, key, q):
    values = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
    return float(np.quantile(values, q)) if values else np.nan


def maximum(rows, key):
    # 失败行在 JSON 中为 null；只在有限值上取最大。
    return quantile(rows, key, 1.0)


def finite(rows, key):
    return np.array([r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])], dtype=float)


def summarize(rows):
    summary = []
    for group in ('all',) + GROUPS:
        for method in METHODS:
            sel = [r for r in rows if r['method'] == method and (group == 'all' or r['group'] == group)]
            if not sel:
                continue
            s = dict(group=group, method=method, n=len(sel), phi=len({r['phi_id'] for r in sel}),
                     dyn_feasible=mean(sel, 'dyn_feasible') if method != 'u_raw' else np.nan,
                     eto_valid=mean(sel, 'eto_valid') if method != 'u_raw' else np.nan,
                     E=mean(sel, 'E'), E_median=quantile(sel, 'E', .5), E_le_050_tol=mean(sel, 'E_le_050_tol'),
                     E_le_055=mean(sel, 'E_le_055'), E_le_060=mean(sel, 'E_le_060'), tf_ratio=mean(sel, 'tf_ratio'),
                     incomplete=mean(sel, 'incomplete'), max_abs_u=mean(sel, 'max_abs_u'), max_speed=mean(sel, 'max_speed'),
                     control_fail=mean(sel, 'control_fail'), speed_fail=mean(sel, 'speed_fail'), bounds_fail=mean(sel, 'bounds_fail'),
                     terminal_fail=mean(sel, 'terminal_fail'), terminal_error_median=quantile(sel, 'terminal_error', .5),
                     terminal_error_p90=quantile(sel, 'terminal_error', .9),
                     terminal_error_max=maximum(sel, 'terminal_error'))
            if method in PROJECTED:
                s.update(projection_ok=mean(sel, 'projection_ok'), tf_factor=mean(sel, 'tf_factor'),
                         tf_factor_max=maximum(sel, 'tf_factor'),
                         tf_increased=mean([dict(x=float(r['tf_factor'] is not None and r['tf_factor'] > 1)) for r in sel], 'x'),
                         du_fro=mean(sel, 'du_fro'), du_fro_median=quantile(sel, 'du_fro', .5),
                         du_fro_max=maximum(sel, 'du_fro'), du_max=mean(sel, 'du_max'),
                         dE=mean(sel, 'dE'), dE_median=quantile(sel, 'dE', .5), dE_p10=quantile(sel, 'dE', .1),
                         dE_p90=quantile(sel, 'dE', .9), mode_changed=mean(sel, 'mode_changed'),
                         projection_seconds=mean(sel, 'projection_seconds'),
                         status_inaccurate=mean([dict(x=float(r['projection_status'] == 'optimal_inaccurate')) for r in sel], 'x'))
            if method == 'u_raw':
                s.update(u_coords_at_bound=mean(sel, 'u_coords_at_bound'), tf_at_bound=mean(
                    [dict(x=float(r['tf_at_lower'] or r['tf_at_upper'])) for r in sel], 'x'))
            summary.append(s)
    return summary


def mode_table(rows):
    table = []
    for group in GROUPS:
        for method in METHODS:
            sel = [r for r in rows if r['method'] == method and r['group'] == group]
            if sel:
                table.append(dict(group=group, method=method, n=len(sel), **{m: sum(r['mode'] == m for r in sel) for m in MODES}))
    return table


def draw_scene(ax, m13, phi, centers):
    # 与 M14 bimodal_students.draw_scene 相同的画法：φ 热力图、r=σ 圆与峰编号、起终点。
    from matplotlib.patches import Circle
    ax.imshow(phi, origin='lower', extent=(0, 1, 0, 1), cmap='Greys', vmin=0, vmax=phi.max() * 2.2, interpolation='bilinear')
    for k, center in enumerate(centers):
        ax.add_patch(Circle(center, m13.SIGMA, fill=False, ls='--', lw=0.8, ec='#3d3d3a'))
        ax.text(center[0], center[1], str(k + 1), ha='center', va='center', fontsize=10, color='#3d3d3a', fontweight='bold')
    ax.plot(*m13.START, 'o', ms=7, mfc=INK, mec='white', mew=1.2, zorder=5)
    ax.plot(*m13.END, 's', ms=7, mfc=INK, mec='white', mew=1.2, zorder=5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')


MODE_STYLE = {'1→2': ('#2a78d6', '-'), '2→1': ('#eb6834', (0, (5, 2))), '只到 1': ('#1baf7a', ':'),
              '只到 2': ('#eda100', '-.'), '都没到': ('#e87ba4', (0, (1, 1)))}
MODE_ENGLISH = {'1→2': '1→2', '2→1': '2→1', '只到 1': 'only 1', '只到 2': 'only 2', '都没到': 'neither'}
INK = '#1a1a19'


def figures(out, rows, data, cfg):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    m13 = m13_functions()
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    (out / 'figures').mkdir(exist_ok=True)
    phis = sorted({r['phi_id'] for r in rows})
    group = {r['phi_id']: r['group'] for r in rows}
    picks = ([FIGURE_PHI] if FIGURE_PHI in phis else []) + [min(p for p in phis if group[p] == g) for g in GROUPS
                                                          if any(group[p] == g for p in phis)]
    picks = list(dict.fromkeys(picks))
    traj = {}
    for r in rows:
        traj.setdefault((r['method'], r['phi_id']), []).append(r)
    columns = ('eto', 'm14_pos', 'm14_pos_proj', 'u_raw', 'u_proj')
    titles = ('ETO teacher', 'M14 position diffusion', 'M14 + projection', 'u-diffusion (raw)', 'u-diffusion + projection')
    fig, axes = plt.subplots(len(picks), len(columns), figsize=(15, 3.1 * len(picks) + 0.6), squeeze=False)
    store = trajectories_for(out, data, cfg)
    for i, p in enumerate(picks):
        source = int(np.flatnonzero((data['phi_id'] == p) & (data['split'] == 'val'))[0])
        for j, method in enumerate(columns):
            ax = axes[i, j]
            draw_scene(ax, m13, data['phi_grid'][source], data['centers'][source])
            sel = traj.get((method, p), [])
            for r in sel:
                xy = store[(method, p, r['sample_id'])]
                color, ls = MODE_STYLE.get(r['mode'], ('#3d3d3a', '-'))
                ax.plot(xy[:, 0], xy[:, 1], color=color, ls=ls, lw=1.1 if len(sel) > 4 else 1.6, alpha=0.75 if len(sel) > 4 else 0.9)
            feasible = sum(r['dyn_feasible'] for r in sel)
            label = f"E={mean(sel, 'E'):.4f}" + ('' if method == 'u_raw' else f", feasible {feasible}/{len(sel)}")
            ax.text(0.02, 0.02, label, transform=ax.transAxes, fontsize=8, color=INK, va='bottom',
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85))
            if i == 0:
                ax.set_title(titles[j], fontsize=10)
        axes[i, 0].set_ylabel(f'{p} ({group[p]})', fontsize=9)
    handles = [Line2D([], [], color=col, ls=ls, lw=1.6, label=MODE_ENGLISH[m]) for m, (col, ls) in MODE_STYLE.items()]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.5 / (3.1 * len(picks) + 0.6), 1, 1))
    fig.savefig(out / 'figures/examples.png', dpi=160)
    fig.savefig(out / 'figures/examples.pdf')
    plt.close(fig)

    # 控制量：FIGURE_PHI（或第一个 φ）的 sample 0，M14 与 u-diffusion 各自投影前后，加老师 tf 最短的解。
    p = picks[0]
    eto = min(traj[('eto', p)], key=lambda r: (r['tf'], r['sample_id']))
    series = [('ETO teacher', 'eto', eto['sample_id'], INK, '-'), ('M14 position (differenced)', 'm14_pos', 0, '#8a8a85', '-'),
              ('M14 + projection', 'm14_pos_proj', 0, '#6250d6', '-'), ('u-diffusion raw', 'u_raw', 0, '#eb6834', '-'),
              ('u-diffusion + projection', 'u_proj', 0, '#2a78d6', '-')]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    controls = controls_for(out, data, cfg)
    for name, method, sid, color, ls in series:
        u, tf = controls[(method, p, sid)]
        times = np.arange(K) * tf / N
        for axis in (0, 1):
            axes[axis].step(times, u[:, axis], where='post', color=color, ls=ls, lw=1.2, label=name)
    for axis, label in enumerate(('u_x', 'u_y')):
        axes[axis].axhline(1, color='#8a8a85', lw=0.6, ls=':')
        axes[axis].axhline(-1, color='#8a8a85', lw=0.6, ls=':')
        axes[axis].set_ylabel(label)
    axes[1].set_xlabel('time (s)')
    axes[0].legend(fontsize=8, ncol=3, frameon=False)
    axes[0].set_title(f'{p}: controls (sample 0; teacher = shortest-tf ETO solution)', fontsize=10)
    fig.tight_layout()
    fig.savefig(out / 'figures/controls.png', dpi=160)
    plt.close(fig)

    # 不投影 u 的终端误差分布；两种投影的 ΔE 分布。
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    raw = finite([r for r in rows if r['method'] == 'u_raw'], 'terminal_error')
    axes[0].hist(np.log10(raw), bins=30, color='#eb6834')
    axes[0].set_xlabel('log10 terminal error (max of |p_49 − p_f|, |v_49|)')
    axes[0].set_title('u-diffusion without projection', fontsize=10)
    for method, color in (('m14_pos_proj', '#6250d6'), ('u_proj', '#2a78d6')):
        dE = finite([r for r in rows if r['method'] == method], 'dE')
        axes[1].hist(dE, bins=30, color=color, alpha=0.6, label=METHOD_LABEL[method])
    axes[1].axvline(0, color=INK, lw=0.6)
    axes[1].set_xlabel('E after projection − E before')
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'figures/distributions.png', dpi=160)
    plt.close(fig)
    return picks


METHOD_LABEL = dict(m14_pos_proj='M14 position + projection', u_proj='u-diffusion + projection')


def controls_for(out, data, cfg):
    # 重建每条轨迹的 (u, tf)，与 evaluate 中相同的来源（只读已存结果）。
    samples = load_npz(out / 'u_samples.npz')
    proj = load_npz(out / 'projection.npz')
    outputs, keep = m14_diffusion_samples(cfg, data)
    store = {}
    val = np.flatnonzero(data['split'] == 'val')
    for row in val:
        store[('eto', str(data['phi_id'][row]), int(data['init_id'][row]))] = (data['u'][row], float(data['tf'][row]))
    for i in keep:
        xy, tf = outputs['values'][i][:100].reshape(N, 2), float(outputs['values'][i][100])
        store[('m14_pos', str(outputs['phi_id'][i]), int(outputs['sample_id'][i]))] = (positions_to_u(xy, tf), tf)
    for i in range(len(samples['values'])):
        store[('u_raw', str(samples['phi_id'][i]), int(samples['sample_id'][i]))] = split_output(samples['values'][i])
    for i in range(len(proj['ok'])):
        method = 'u_proj' if proj['source'][i] == 'u' else 'm14_pos_proj'
        tf = proj['tf_proj'][i] if proj['ok'][i] else proj['tf_raw'][i]
        store[(method, str(proj['phi_id'][i]), int(proj['sample_id'][i]))] = (proj['u_proj'][i], float(tf))
    return store


def trajectories_for(out, data, cfg):
    return {k: integrate(u, tf)[0] for k, (u, tf) in controls_for(out, data, cfg).items()}


def report(cfg):
    out = cfg['out']
    rows = read_json(out / 'val_results.json')
    data = load_npz(out / 'train_val_u.npz')
    summary = summarize(rows)
    modes = mode_table(rows)
    write_csv(out / 'summary.csv', summary)
    write_json(out / 'summary.json', summary)
    write_csv(out / 'modes.csv', modes)
    picks = figures(out, rows, data, cfg)
    before = read_json(out / 'protected_before.json')
    after = inventory()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    inputs = read_json(out / 'm14_inputs.json')
    inputs_unchanged = all(sha256(ROOT / v['path']) == v['sha256'] for v in inputs.values())
    write_json(out / 'integrity.json', dict(unchanged=not changed and inputs_unchanged, protected_files=len(before),
                                            changed_paths=changed, m14_inputs_unchanged=inputs_unchanged,
                                            evaluation_errors=sum(bool(r['evaluation_error']) for r in rows)))
    write_tables(out, summary, modes, picks)
    append_symmetric_table(out, rows)
    print(f'report: {len(rows)} rows; figures {picks}; integrity unchanged={not changed and inputs_unchanged}.', flush=True)


def write_tables(out, summary, modes, picks):
    f = lambda x, d=4: '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'
    pct = lambda x: '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{100 * x:.1f}%'
    sci = lambda x: '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.1e}'
    lines = ['# M15 自动生成表格', '', '由 `pipeline.py --phase report` 从已存结果生成。', '']
    for group in ('all',) + GROUPS:
        sel = [s for s in summary if s['group'] == group]
        if not sel:
            continue
        lines += [f'## {GROUP_NAMES[group]}（{sel[0]["phi"]} 个 φ）', '',
                  '|方法|n|动力学可行|ETO 有效（含 E）|E 均值|E≤0.05|E≤0.055|tf/老师|max\\|u\\| 均值|超速|越界|终点误差中位数|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for s in sel:
            lines.append(f"|{METHOD_NAMES[s['method']]}|{s['n']}|{pct(s['dyn_feasible'])}|{pct(s['eto_valid'])}|{f(s['E'])}|"
                         f"{pct(s['E_le_050_tol'])}|{pct(s['E_le_055'])}|{f(s['tf_ratio'], 3)}|{f(s['max_abs_u'], 3)}|"
                         f"{pct(s['speed_fail'])}|{pct(s['bounds_fail'])}|{sci(s['terminal_error_median'])}|")
        lines.append('')
        proj = [s for s in sel if s['method'] in PROJECTED]
        if proj:
            lines += ['|投影|成功|tf 增大比例|tf 倍数均值/最大|‖Δu‖_F 均值/中位数/最大|max\\|Δu\\| 均值|ΔE 均值|ΔE 中位数 [p10, p90]|模态改变|inaccurate 状态|',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for s in proj:
                lines.append(f"|{METHOD_NAMES[s['method']]}|{pct(s['projection_ok'])}|{pct(s['tf_increased'])}|"
                             f"{f(s['tf_factor'], 4)} / {f(s['tf_factor_max'], 4)}|{f(s['du_fro'], 3)} / {f(s['du_fro_median'], 3)} / {f(s['du_fro_max'], 3)}|"
                             f"{f(s['du_max'], 3)}|{f(s['dE'], 5)}|{f(s['dE_median'], 5)} [{f(s['dE_p10'], 5)}, {f(s['dE_p90'], 5)}]|"
                             f"{pct(s['mode_changed'])}|{pct(s['status_inaccurate'])}|")
            lines.append('')
        raw = [s for s in sel if s['method'] == 'u_raw']
        if raw:
            s = raw[0]
            lines += [f"u-diffusion 不投影的终端误差：中位数 {sci(s['terminal_error_median'])}，p90 {sci(s['terminal_error_p90'])}，"
                      f"最大 {sci(s['terminal_error_max'])}；每条样本平均 {f(s['u_coords_at_bound'], 1)}/98 个 u 分量恰在 ±1；"
                      f"tf 落在裁剪边界 {pct(s['tf_at_bound'])}。", '']
    lines += ['## 访问顺序（r = σ）', '', '|组|方法|n|1→2|2→1|只到 1|只到 2|都没到|', '|---|---|---:|---:|---:|---:|---:|---:|']
    for m in modes:
        lines.append(f"|{GROUP_NAMES[m['group']]}|{METHOD_NAMES[m['method']]}|{m['n']}|" + '|'.join(str(m[k]) for k in MODES) + '|')
    lines += ['', f'图（φ 事先固定）：{", ".join(picks)}。', '']
    (out / 'tables.md').write_text('\n'.join(lines))


def symmetric_per_phi(rows):
    # 对称 φ 逐个：每种方法的 1→2 / 2→1 / 未访问两峰 条数，以及 16 条中是否两种顺序都出现。
    table = []
    for phi in sorted({r['phi_id'] for r in rows if r['group'] == 'symmetric'}):
        entry = dict(phi_id=phi)
        for method in ('eto', 'm14_pos', 'm14_pos_proj', 'u_raw', 'u_proj'):
            sel = [r for r in rows if r['phi_id'] == phi and r['method'] == method]
            a, b = sum(r['mode'] == '1→2' for r in sel), sum(r['mode'] == '2→1' for r in sel)
            entry[method] = f'{a}/{b}/{len(sel) - a - b}'
            entry[f'{method}_both'] = bool(a and b)
        table.append(entry)
    return table


def append_symmetric_table(out, rows):
    table = symmetric_per_phi(rows)
    if not table:
        return
    write_csv(out / 'symmetric_per_phi.csv', table)
    methods = ('eto', 'm14_pos', 'm14_pos_proj', 'u_raw', 'u_proj')
    lines = ['## 对称 φ 逐个（1→2 / 2→1 / 未访问两峰）', '',
             '|φ|' + '|'.join(METHOD_NAMES[m] for m in methods) + '|', '|---|' + '---:|' * len(methods)]
    for t in table:
        lines.append(f"|{t['phi_id']}|" + '|'.join(t[m] for m in methods) + '|')
    lines.append('|两种顺序都出现的 φ 数|' + '|'.join(str(sum(t[f'{m}_both'] for t in table)) for m in methods) + '|')
    with (out / 'tables.md').open('a') as handle:
        handle.write('\n'.join(lines) + '\n')


def run_all(smoke):
    flag = ['--smoke'] if smoke else []
    for phase, python in (('prepare', c.AI), ('train', c.AI), ('project', c.AI), ('evaluate', c.ERG), ('report', c.ERG)):
        print('PHASE ' + phase, flush=True)
        subprocess.run([python, '-B', str(HERE / 'pipeline.py'), '--phase', phase] + flag, cwd=str(ROOT), check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--phase', required=True, choices=('all', 'prepare', 'train', 'project', 'evaluate', 'report'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.phase == 'all':
        run_all(args.smoke)
    else:
        cfg = settings(args.smoke)
        dict(prepare=prepare, train=train_generate, project=project, evaluate=evaluate, report=report)[args.phase](cfg)
