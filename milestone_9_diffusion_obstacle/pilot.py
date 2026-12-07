"""M9：M8障碍环境上的条件轨迹模型；只用train/val，训练和评测都在本文件。"""
import os
import sys
from pathlib import Path

# 所有新增文件和缓存只进入M9；旧模块不生成字节码。
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M7 = ROOT/'milestone_7_diffusion_pilot'
M8 = ROOT/'milestone_8_dataset_obstacle'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE/'.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(HERE/'.cache')
os.environ['MPLBACKEND'] = 'Agg'
import argparse
import ast
import copy
import csv
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import subprocess
import time
import traceback
from collections import Counter
import numpy as np

AI = '/opt/miniconda3/envs/ai/bin/python'
ERG = '/opt/miniconda3/envs/erg/bin/python'
METHODS = ('diffusion', 'regression', 'nearest_neighbor', 'ETO')


def extract(path, name, scope, parent=None):
    # 原样提取旧函数，避免旧模块初始化时往旧目录写缓存。
    tree = ast.parse(path.read_text())
    body = tree.body if parent is None else next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == parent).body
    node = copy.deepcopy(next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), scope)
    return scope[name]


# JSON原子落盘和CSV字段处理直接沿用M7 refine。
write_json = extract(M7/'refine/experiment.py', 'write_json', dict(np=np, Path=Path, json=json))
write_csv = extract(M7/'refine/experiment.py', 'write_csv', dict(csv=csv, Path=Path))


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def inventory():
    # 仅stat旧文件以核查完整性，不读取test内容。
    names = ('milestone_2', 'milestone_3', 'milestone_4', 'milestone_5_init_sensitivity',
             'milestone_6_dataset_pilot', 'milestone_7_diffusion_pilot', 'milestone_8_dataset_obstacle', 'external')
    return {str(p.relative_to(ROOT)): [p.stat().st_size, p.stat().st_mtime_ns]
            for name in names for p in sorted((ROOT/name).rglob('*')) if p.is_file()}


def prepare():
    assert not (HERE/'PROTOCOL.json').exists(), 'Already prepared; no automatic overwrite'
    write_json(HERE/'protected_before.json', inventory())
    assert json.loads((M8/'full/COMPLETE.json').read_text())['attempts'] == 1000
    config = json.loads((M8/'config.json').read_text())
    selected, records, paths = [], [], []
    # 按已冻结的split枚举目录：不打开任何test的row.json、轨迹或φ文件。
    for seed, split in enumerate(config['split_by_phi']):
        if split not in ('train', 'val'):
            continue
        for init in range(config['n_initializations']):
            directory = M8/'attempts'/f'phi_{seed:03d}'/f'init_{init}'
            r = json.loads((directory/'row.json').read_text())
            assert r['split'] == split
            if split == 'train' and not r['valid']:
                continue
            with np.load(directory/'arrays.npz', allow_pickle=False) as a:
                selected.append({k: a[k].copy() for k in a.files})
            records.append(r)
            paths.append(str(directory.relative_to(ROOT)))
    data = {k: np.stack([a[k] for a in selected]) for k in (
        'positions', 'velocities', 'controls', 'phi_k', 'phi_grid', 'center', 'first_seen_grid')}
    for k in ('grid_points', 'free_mask', 'basis_k', 'basis_hk', 'initial_state', 'terminal_state'):
        assert all(np.array_equal(a[k], selected[0][k]) for a in selected)
        data[k] = selected[0][k]
    for k in ('phi_seed', 'init_id', 'split', 'valid', 'tf', 'ergodicity', 'gamma',
              'detection_probability_tf', 'weighted_mean_t_find_tf', 'planning_seconds_including_compile'):
        data[k] = np.asarray([r[k] for r in records])
    data['artifact_directory'] = np.asarray(paths)
    data['targets'] = np.column_stack((data['positions'].reshape(len(records), -1), data['tf']))
    train = data['split'] == 'train'
    val = data['split'] == 'val'
    assert train.sum() == 796 and val.sum() == 100 and data['valid'][train].all()
    assert len(np.unique(data['phi_seed'][train])) == 160 and len(np.unique(data['phi_seed'][val])) == 20
    np.savez_compressed(HERE/'train_val.npz', **data)
    write_csv(HERE/'data_manifest.csv', [dict(local_row=i, phi_seed=r['phi_seed'], init_id=r['init_id'],
        split=r['split'], valid=r['valid'], artifact_directory=paths[i]) for i, r in enumerate(records)])
    original = json.loads((M7/'formal/training_config.json').read_text())
    stage = ast.parse((M7/'debug/ablate.py').read_text())
    # 旧配置使用dict(...)而非字典字面量，只执行这一个赋值节点。
    spec_node = next(n for n in stage.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'STAGES' for t in n.targets))
    spec_scope = dict(dict=dict)
    exec(compile(ast.Module(body=[spec_node], type_ignores=[]), str(M7/'debug/ablate.py'), 'exec'), spec_scope)
    specs = spec_scope['STAGES']
    constant = np.flatnonzero(np.ptp(data['targets'][train], axis=0) == 0)
    assert constant.tolist() == [0, 1, 2, 3, 98, 99]
    sources = [M7/'pilot.py', M7/'debug/ablate.py', M7/'debug/diagnose.py', M7/'formal/training_config.json',
        M7/'formal/schedule.npz', M8/'config.json', ROOT/'milestone_3/planner.py',
        ROOT/'milestone_4/analyze_pilot.py', ROOT/'milestone_5_init_sensitivity/common.py']
    protocol = dict(train_rows=int(train.sum()), train_phi=160, val_rows=int(val.sum()), val_phi=20,
        test_used=False, no_test_artifact_opened=True, original_M7_config=original,
        diffusion_spec=specs['4'], constant_dimensions=constant,
        diffusion_rng_seed=20261010+100, regression_rng_seed=original['seed']+2,
        diffusion_selection='8000 updates, final non-EMA weights; no sample selection or retries',
        regression_selection='M7 train-only zscore, val MSE checkpoint selection; 8000 updates, validation every 80 updates',
        regression_update_budget='same 8000 updates as original M7 (1000 epochs x 8 batches); batch64 with replacement',
        nearest='raw Fourier Euclidean distance; first valid train row breaks ties; all 796 are candidates',
        sampling_seed_formula='20261009 + 10000 + phi_seed*8 + sample_id',
        environment=config['environment'], collision_disks=config['collision_disks'],
        collision_check='M5 geometry_audit, complete line segments; rectangle and safety disk separately, contact included',
        route_check='M5 route_side as reused by M8; all diagonal crossings, not a strict homotopy classification',
        thresholds=[.05, .055, .06], dynamics='M7 geometry_metrics: dt=tf/50; v49=0; u49 unidentifiable',
        plotting='all 20 val phi plus first 6 by phi_seed; chosen before evaluation, no attractive-case selection',
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    write_json(HERE/'PROTOCOL.json', protocol)
    print('Prepared 796 train trajectories + 100 val ETO trajectories; no test artifacts opened.', flush=True)


def train_and_generate():
    # 训练只在PyTorch CPU环境执行；固定种子、线程、训练次数，不自动重跑。
    import torch
    from torch import nn
    with (HERE/'training_started.json').open('x') as f:
        json.dump(dict(unix_time=time.time()), f)
    data = load(HERE/'train_val.npz')
    protocol = json.loads((HERE/'PROTOCOL.json').read_text())
    config = protocol['original_M7_config']
    spec = protocol['diffusion_spec']
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed'])
    train = np.flatnonzero(data['split'] == 'train')
    val = np.flatnonzero(data['split'] == 'val')
    target = data['targets']
    constant = np.asarray(protocol['constant_dimensions'], dtype=int)
    active = np.setdiff1d(np.arange(target.shape[1]), constant)
    # 条件尺度只在796条train上拟合；零频系数的标准差沿用1e-3下限。
    c_mean = data['phi_k'][train].mean(axis=0)
    c_std = np.maximum(data['phi_k'][train].std(axis=0), 1e-3)
    # Diffusion位置[0,1]和train的tf范围都映射为[-1,1]。
    low = np.r_[np.zeros(100), data['tf'][train].min()]
    high = np.r_[np.ones(100), data['tf'][train].max()]
    norm = dict(c_mean=c_mean, c_std=c_std, y_mean=(low+high)/2, y_std=(high-low)/2)
    # 回归基线沿用M7原本的逐维zscore；不额外裁剪或投影回归输出。
    reg_norm = dict(c_mean=c_mean, c_std=c_std, y_mean=target[train].mean(axis=0),
        y_std=np.maximum(target[train].std(axis=0), 1e-3))
    np.savez_compressed(HERE/'diffusion_scaling.npz', **norm, lower_physical=low, upper_physical=high,
        constant_dimensions=constant, known_physical=target[train[0], constant])
    np.savez_compressed(HERE/'regression_scaling.npz', **reg_norm)
    # 日程、MLP和时间编码都复用M7；不换架构或噪声日程。
    schedule = load(M7/'formal/schedule.npz')
    np.savez_compressed(HERE/'schedule.npz', **schedule)
    scope = dict(np=np, torch=torch, nn=nn, TIME_DIM=config['time_embedding_dim'], LAYERS=config['hidden_layers'])
    for name in ('mlp', 'time_embedding'):
        extract(M7/'pilot.py', name, scope, parent='train_models')
    scope.update(beta=torch.tensor(schedule['beta']), alpha=1-torch.tensor(schedule['beta']),
        alpha_bar=torch.tensor(schedule['alpha_bar']), posterior_variance=torch.tensor(schedule['posterior_variance']))
    models = dict(diffusion=scope['mlp'](101+config['time_embedding_dim']+64, config['diffusion_width']),
                  regression=scope['mlp'](64, config['regression_width']))
    c = torch.tensor((data['phi_k']-c_mean)/c_std, dtype=torch.float32)
    clean = torch.tensor((target-norm['y_mean'])/norm['y_std'], dtype=torch.float32)
    reg_clean = torch.tensor((target-reg_norm['y_mean'])/reg_norm['y_std'], dtype=torch.float32)
    train_ids, val_ids = torch.tensor(train), torch.tensor(val)
    # 验证噪声独立固定，不消耗训练随机数，也不用于diffusion权重选择。
    vg = torch.Generator().manual_seed(config['seed']+17)
    val_t = torch.randint(config['steps'], (5, len(val)), generator=vg)
    val_noise = torch.randn((5, len(val), 101), generator=vg)
    curves, runtimes = [], {}
    for name, model in models.items():
        rng_seed = protocol['diffusion_rng_seed'] if name == 'diffusion' else protocol['regression_rng_seed']
        rng = torch.Generator().manual_seed(rng_seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
        losses, best, selected_update = [], float('inf'), spec['updates']
        started = time.perf_counter()
        for update in range(1, spec['updates']+1):
            # 全部有效train解等权、有放回抽样；同一φ的多种绕行解全部保留。
            ids = train_ids[torch.randint(len(train), (config['batch_size'],), generator=rng)]
            model.train()
            if name == 'diffusion':
                t = torch.randint(config['steps'], (len(ids),), generator=rng)
                noise = torch.randn((len(ids), 101), generator=rng)
                ab = scope['alpha_bar'][t, None]
                noisy = ab.sqrt()*clean[ids]+(1-ab).sqrt()*noise
                # 常量维不加噪、不计损失；其余维度直接预测干净轨迹。
                noisy[:, constant] = clean[train[0], constant]
                prediction = model(torch.cat((noisy, scope['time_embedding'](t), c[ids]), dim=1))
                loss = (prediction[:, active]-clean[ids][:, active]).square().mean()
            else:
                loss = (model(c[ids])-reg_clean[ids]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            every = 100 if name == 'diffusion' else 80
            if update % every == 0:
                model.eval()
                with torch.inference_mode():
                    if name == 'diffusion':
                        errors = []
                        for t, noise in zip(val_t, val_noise):
                            ab = scope['alpha_bar'][t, None]
                            noisy = ab.sqrt()*clean[val_ids]+(1-ab).sqrt()*noise
                            noisy[:, constant] = clean[train[0], constant]
                            prediction = model(torch.cat((noisy, scope['time_embedding'](t), c[val_ids]), dim=1))
                            errors.append(float((prediction[:, active]-clean[val_ids][:, active]).square().mean()))
                        val_loss = float(np.mean(errors))
                    else:
                        val_loss = float((model(c[val_ids])-reg_clean[val_ids]).square().mean())
                        if val_loss < best:
                            best, selected_update = val_loss, update
                            torch.save(model.state_dict(), HERE/'regression.pt')
                curves.append(dict(model=name, update=update, train_loss=float(np.mean(losses)), val_loss=val_loss))
                losses = []
            if update % 1000 == 0:
                print(f'{name}: {update}/{spec["updates"]}', flush=True)
        # Diffusion使用第8000次更新，不挑checkpoint；回归使用预先声明的val规则。
        torch.save(model.state_dict(), HERE/(name+'_last.pt'))
        if name == 'diffusion':
            torch.save(model.state_dict(), HERE/'diffusion.pt')
        model.load_state_dict(torch.load(HERE/(name+'.pt'), weights_only=True))
        model.eval()
        runtimes[name] = dict(seconds=time.perf_counter()-started, updates=spec['updates'],
            selected_update=selected_update, parameters=sum(p.numel() for p in model.parameters()))
    write_csv(HERE/'training_curve.csv', curves)
    write_json(HERE/'training_runtime.json', dict(methods=runtimes, torch_version=torch.__version__,
        train_rows=len(train), device='cpu', threads=config['threads'], ema=False))
    # 原样复用第4项修复的DDPM后验和裁剪；每步写回常量，最终也精确写回原单位。
    sample = extract(M7/'debug/ablate.py', 'sampler', dict(np=np))(
        torch, scope, models['diffusion'], spec, norm, low, high, constant, target[train[0], constant])
    records, values = [], []
    with torch.inference_mode():
        for phi in np.unique(data['phi_seed'][val]):
            reference = int(val[np.flatnonzero(data['phi_seed'][val] == phi)[0]])
            condition = c[reference:reference+1]
            for method in METHODS[:-1]:
                for sid in range(config['samples_per_phi'] if method == 'diffusion' else 1):
                    seed = config['seed']+10000+int(phi)*config['samples_per_phi']+sid
                    nearest = -1
                    started = time.perf_counter()
                    if method == 'diffusion':
                        y = sample(condition, seed)
                    elif method == 'regression':
                        y = models['regression'](condition)[0].numpy().astype(float)*reg_norm['y_std']+reg_norm['y_mean']
                    else:
                        distance = np.sum((data['phi_k'][train]-data['phi_k'][reference])**2, axis=1)
                        nearest = int(train[np.argmin(distance)])
                        y = target[nearest].copy()
                    elapsed = time.perf_counter()-started
                    records.append(dict(phi_seed=int(phi), source=reference, method=method, sample_id=sid,
                        sample_seed=seed, generation_seconds=elapsed, nearest_train_row=nearest))
                    values.append(y)
            # 同一φ的五条ETO都进入参照，不按tf或检测效果择优。
            for source in val[data['phi_seed'][val] == phi]:
                records.append(dict(phi_seed=int(phi), source=int(source), method='ETO', sample_id=int(data['init_id'][source]),
                    sample_seed=-1, generation_seconds=float(data['planning_seconds_including_compile'][source]), nearest_train_row=-1))
                values.append(target[source])
    np.savez_compressed(HERE/'val_samples.npz', values=np.asarray(values),
        **{k: np.asarray([r[k] for r in records]) for k in records[0]})
    write_csv(HERE/'generation.csv', records)
    write_json(HERE/'training_complete.json', dict(generated_rows=len(records), test_used=False))
    print('Generated all 160 diffusion + 20 regression + 20 nearest + 100 ETO references.', flush=True)


def evaluate():
    # 这里只调用评测函数；禁止任何新的planner求解。
    from milestone_3 import planner
    from milestone_3.experiment import Environment
    from milestone_4.scene_manifest import LAYOUTS
    from milestone_4.analyze_pilot import first_seen_grid, weighted_detection_stats
    from milestone_5_init_sensitivity.common import geometry_audit, route_side, bounds_from_grid
    with (HERE/'evaluation_started.json').open('x') as f:
        json.dump(dict(split='val', unix_time=time.time()), f)
    data, samples = load(HERE/'train_val.npz'), load(HERE/'val_samples.npz')
    protocol = json.loads((HERE/'PROTOCOL.json').read_text())
    env = Environment(obstacles=LAYOUTS['B'])
    assert json.loads(json.dumps(asdict(env))) == protocol['environment']
    np.testing.assert_array_equal(env.collision_disks, protocol['collision_disks'])
    geometry = extract(M7/'pilot.py', 'geometry_metrics', dict(np=np))
    basis = planner.BasisFunc([len(np.unique(data['basis_k'][:, d])) for d in (0, 1)])
    np.testing.assert_array_equal(basis.k_list, data['basis_k'])
    np.testing.assert_array_equal(basis.hk_list, data['basis_hk'])
    metric = planner.ErgodicMetric(basis)
    rows, firsts, routes = [], [], []
    for i, y in enumerate(samples['values']):
        source = int(samples['source'][i])
        assert data['split'][source] == 'val'
        r = {k: samples[k][i].item() for k in samples if k != 'values'}
        xy, tf = y[:100].reshape(50, 2), float(y[100])
        r.update(geometry(xy, tf, data['initial_state'], data['terminal_state']))
        audit = geometry_audit(xy, env, bounds_from_grid(data['grid_points']))
        route = route_side(xy, env)
        sequence = []
        for crossing in route['crossings']:
            if not sequence or sequence[-1] != crossing['side']:
                sequence.append(crossing['side'])
        r.update(rectangle_collision=audit['intersects_rectangle'], safety_circle_collision=audit['intersects_collision_disk'],
            min_safety_circle_clearance=audit['min_collision_disk_clearance'], route_side=route['side'],
            route_sequence='>'.join(sequence), route_crossing_count=len(route['crossings']),
            eto_valid=bool(data['valid'][source]) if r['method'] == 'ETO' else None,
            ergodic_metric=None, detection_probability=None, conditional_mean_t_find=None,
            detection_evaluated=False, evaluation_error='')
        first = np.full(len(data['grid_points']), np.inf)
        if r['finite'] and tf > 0:
            try:
                ck = planner.get_ck(planner.jnp.array(xy), basis, tf, tf/len(xy))
                r['ergodic_metric'] = float(metric(ck, planner.jnp.array(data['phi_k'][source])))
                policy = dict(states=np.column_stack((xy, np.zeros_like(xy))), tf=tf)
                first = first_seen_grid(policy, replace(env, budget=tf), data['grid_points'], data['free_mask'])
                detected = weighted_detection_stats(first, data['phi_grid'][source].ravel())
                r.update(detection_probability=detected['detection_probability'],
                    conditional_mean_t_find=detected['weighted_mean_t_find'], detection_evaluated=True)
                if r['method'] == 'ETO' and r['eto_valid']:
                    for key, saved in (('ergodic_metric', 'ergodicity'), ('detection_probability', 'detection_probability_tf'),
                                       ('conditional_mean_t_find', 'weighted_mean_t_find_tf')):
                        np.testing.assert_allclose(r[key], data[saved][source], rtol=0, atol=1e-12)
            except Exception:
                # 不重采样、不丢行；评测异常保留完整原因。
                r['evaluation_error'] = traceback.format_exc()
        for threshold, label in ((.05, '050'), (.055, '055'), (.06, '060'), (.050001, '050_tolerance')):
            r['E_le_'+label] = bool(r['ergodic_metric'] is not None and np.isfinite(r['ergodic_metric']) and r['ergodic_metric'] <= threshold)
        other = r['finite'] and not (r['out_of_bounds_tolerance'] or r['endpoint_fail'] or r['dynamics_fail']
            or r['rectangle_collision'] or r['safety_circle_collision'] or r['evaluation_error'])
        r['qualified_strict'] = bool(other and r['E_le_050'])
        r['qualified_tolerance'] = bool(other and r['E_le_050_tolerance'])
        rows.append(r)
        firsts.append(first)
        routes.append(dict(row=i, phi_seed=r['phi_seed'], method=r['method'], sample_id=r['sample_id'], **route))
        if (i+1) % 30 == 0:
            print(f'Evaluated {i+1}/{len(samples["values"])} val trajectories.', flush=True)
    write_csv(HERE/'val_results.csv', rows)
    write_json(HERE/'val_results.json', rows)
    write_json(HERE/'route_crossings.json', routes)
    np.savez_compressed(HERE/'val_first_seen.npz', first_seen=np.asarray(firsts))
    write_json(HERE/'evaluation_complete.json', dict(rows=len(rows), errors=sum(bool(r['evaluation_error']) for r in rows), test_used=False))


def stats(values):
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    return dict(n=len(a), mean=float(a.mean()) if len(a) else None, std=float(a.std()) if len(a) else None,
        median=float(np.median(a)) if len(a) else None, min=float(a.min()) if len(a) else None, max=float(a.max()) if len(a) else None)


def summarize_rows(rows):
    result = dict(n=len(rows), phi_count=len({r['phi_seed'] for r in rows}), evaluation_errors=sum(bool(r['evaluation_error']) for r in rows))
    flags = ('E_le_050', 'E_le_055', 'E_le_060', 'E_le_050_tolerance', 'out_of_bounds', 'out_of_bounds_tolerance',
        'speed_fail', 'acceleration_fail', 'endpoint_fail', 'initial_velocity_fail', 'dynamics_fail',
        'rectangle_collision', 'safety_circle_collision', 'safety_circle_fail_planner_tolerance', 'qualified_strict', 'qualified_tolerance')
    for key in flags:
        result[key+'_count'] = sum(bool(r[key]) for r in rows)
        result[key+'_unknown_count'] = sum(r[key] is None for r in rows)
        result[key+'_rate'] = result[key+'_count']/len(rows)
    for key in ('ergodic_metric', 'tf', 'detection_probability', 'conditional_mean_t_find', 'generation_seconds',
                'start_error', 'end_error', 'endpoint_max_component_error', 'max_speed', 'max_abs_acceleration_component',
                'min_safety_circle_clearance', 'safety_circle_violation_squared'):
        result.update({key+'_'+k: v for k, v in stats([r[key] for r in rows]).items()})
    return result


def report():
    rows = json.loads((HERE/'val_results.json').read_text())
    data, samples = load(HERE/'train_val.npz'), load(HERE/'val_samples.npz')
    # 追加数值容差诊断，不重做评测：保留原始碰撞布尔值，同时按planner的平方距离容差解释切线解。
    protocol = json.loads((HERE/'PROTOCOL.json').read_text())
    assert len(protocol['collision_disks']) == 1
    radius = protocol['collision_disks'][0][2]
    for r in rows:
        clearance = r['min_safety_circle_clearance']
        violation = max(0., radius**2-(radius+clearance)**2) if clearance is not None else None
        r['safety_circle_violation_squared'] = violation
        r['safety_circle_fail_planner_tolerance'] = bool(violation is None or violation > 1e-6)
        r['qualified_tolerance'] = bool(r['finite'] and r['E_le_050_tolerance'] and not (
            r['out_of_bounds_tolerance'] or r['endpoint_fail'] or r['dynamics_fail'] or r['rectangle_collision']
            or r['safety_circle_fail_planner_tolerance'] or r['evaluation_error']))
    write_json(HERE/'val_results.json', rows)
    write_csv(HERE/'val_results.csv', rows)
    summaries = [dict(method=m, **summarize_rows([r for r in rows if r['method'] == m])) for m in METHODS]
    write_json(HERE/'summary.json', summaries)
    write_csv(HERE/'summary.csv', summaries)
    pairs, per_phi, routes = [], [], []
    for phi in np.unique(samples['phi_seed']):
        eto = [r for r in rows if r['phi_seed'] == phi and r['method'] == 'ETO' and r['eto_valid']]
        route_record = dict(phi_seed=int(phi))
        for method in METHODS:
            ids = np.flatnonzero((samples['phi_seed'] == phi) & (samples['method'] == method))
            selected = [rows[i] for i in ids]
            summary = dict(phi_seed=int(phi), method=method, **summarize_rows(selected))
            for key in ('ergodic_metric', 'tf', 'detection_probability', 'conditional_mean_t_find'):
                reference = stats([r[key] for r in eto])['mean']
                value = summary[key+'_mean']
                summary['delta_vs_ETO_mean_'+key] = value-reference if value is not None and reference is not None else None
            per_phi.append(summary)
            # 同时报告原始类别和碰撞自由类别，不能把穿障碍的分类当成成功覆盖。
            safe = [r for r in selected if r['finite'] and r['rectangle_collision'] is False and r['safety_circle_collision'] is False]
            allowed_clearance = [r for r in selected if r['finite'] and r['rectangle_collision'] is False
                and not r['safety_circle_fail_planner_tolerance']]
            qualified = [r for r in selected if r['qualified_tolerance']]
            for suffix, chosen in (('raw', selected), ('collision_free', safe), ('planner_clearance', allowed_clearance), ('qualified', qualified)):
                cats = sorted({r['route_side'] for r in chosen if r['route_side'] not in ('nonfinite', 'missing', 'no_crossing')})
                seqs = sorted({r['route_sequence'] for r in chosen if r['route_sequence']})
                route_record[f'{method}_{suffix}_categories'] = ','.join(cats)
                route_record[f'{method}_{suffix}_category_count'] = len(cats)
                route_record[f'{method}_{suffix}_sequence_count'] = len(seqs)
                route_record[f'{method}_{suffix}_trajectory_count'] = len(chosen)
            for i, j in itertools.combinations(ids, 2):
                a, b = samples['values'][i], samples['values'][j]
                pairs.append(dict(phi_seed=int(phi), method=method, sample_a=int(samples['sample_id'][i]), sample_b=int(samples['sample_id'][j]),
                    mean_node_distance=float(np.linalg.norm((a[:100]-b[:100]).reshape(50, 2), axis=1).mean()), abs_tf_difference=float(abs(a[100]-b[100]))))
        eto_categories = set(route_record['ETO_collision_free_categories'].split(',')) - {''}
        diff_categories = set(route_record['diffusion_collision_free_categories'].split(',')) - {''}
        route_record['diffusion_covers_all_ETO_safe_categories'] = bool(eto_categories and eto_categories <= diff_categories)
        route_record['ETO_safe_categories_recovered'] = len(eto_categories & diff_categories)
        eto_allowed = set(route_record['ETO_planner_clearance_categories'].split(',')) - {''}
        diff_allowed = set(route_record['diffusion_planner_clearance_categories'].split(',')) - {''}
        route_record['diffusion_covers_all_ETO_planner_categories'] = bool(eto_allowed and eto_allowed <= diff_allowed)
        route_record['ETO_planner_categories_recovered'] = len(eto_allowed & diff_allowed)
        routes.append(route_record)
    write_csv(HERE/'per_phi_vs_ETO.csv', per_phi)
    write_csv(HERE/'diversity_pairs.csv', pairs)
    write_csv(HERE/'route_coverage.csv', routes)
    diversity = {m: {k: stats([r[k] for r in pairs if r['method'] == m]) for k in ('mean_node_distance', 'abs_tf_difference')} for m in ('diffusion', 'ETO')}
    write_json(HERE/'diversity_summary.json', diversity)
    # 辅助解释平均化：用该val φ的五条ETO位置均值作描述性参照，不训练也不额外生成。
    from milestone_3.experiment import Environment
    from milestone_4.scene_manifest import LAYOUTS
    from milestone_5_init_sensitivity.common import geometry_audit, bounds_from_grid
    means = []
    for phi in np.unique(samples['phi_seed']):
        ids = np.flatnonzero((samples['phi_seed'] == phi) & (samples['method'] == 'ETO'))
        xy = samples['values'][ids, :100].mean(axis=0).reshape(50, 2)
        audit = geometry_audit(xy, Environment(obstacles=LAYOUTS['B']), bounds_from_grid(data['grid_points']))
        reg = int(np.flatnonzero((samples['phi_seed'] == phi) & (samples['method'] == 'regression')).item())
        means.append(dict(phi_seed=int(phi), ETO_mean_rectangle_collision=audit['intersects_rectangle'],
            ETO_mean_safety_circle_collision=audit['intersects_collision_disk'],
            regression_to_ETO_mean_node_distance=float(np.linalg.norm(samples['values'][reg, :100].reshape(50, 2)-xy, axis=1).mean())))
    write_csv(HERE/'averaging_diagnostic.csv', means)
    table = {r['method']: r for r in summaries}
    reg, diff = table['regression'], table['diffusion']
    def f(v):
        return 'NA' if v is None else f'{v:.5f}'
    lines = ['# M9：带障碍物的条件轨迹模型（仅val）', '',
        'M8全部796条有效train解用于训练，来自160个φ；无筛选、无新规划。20个val φ上，diffusion每φ8条、回归和最近邻各1条；100条已存ETO解全部作参照。test轨迹和φ文件未打开，未训练或评测test。', '',
        '## 训练设置', '',
        'Diffusion复用M7第4项修复：3层256宽SiLU MLP，100步余弦DDPM，预测干净样本；位置[0,1]→[-1,1]，tf用train范围线性映射。'
        '常量维0,1,2,3,98,99不加噪、不参与损失，每步精确写回；预测干净样本裁剪到[-1,1]。Adam lr=0.001、batch64、有放回等权抽样、8000更新、最终非EMA权重。', '',
        '回归沿用M7逐维train zscore（std下限0.001）和283宽3层MLP；8000更新与原M7总更新数相同，改按更新数固定预算，batch64有放回抽样；每80更新检查val MSE，保存最小者。'
        '回归输出不裁剪、不写回端点。两网络参数量分别208229与207823。最近邻用原始Fourier系数的欧氏距离，只查796条有效train，并列取最早行。'
        '所有归一化参数只由train拟合；diffusion采样种子20261009+10000+phi_seed×8+sample_id。没有重采样或按结果挑选样本。', '',
        '## 全部val轨迹指标', '',
        '|方法|n|E均值|E≤.05|E≤.055|E≤.06|矩形碰撞|安全圆碰撞（严格）|安全圆违反（planner容差）|速度超限|加速度超限|Pdet均值|条件Tfind(s)|生成/求解(s)|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f'|{r["method"]}|{r["n"]}|{f(r["ergodic_metric_mean"])}|{r["E_le_050_rate"]:.2%}|{r["E_le_055_rate"]:.2%}|{r["E_le_060_rate"]:.2%}|'
            f'{r["rectangle_collision_rate"]:.2%}|{r["safety_circle_collision_rate"]:.2%}|{r["safety_circle_fail_planner_tolerance_rate"]:.2%}|{r["speed_fail_rate"]:.2%}|{r["acceleration_fail_rate"]:.2%}|'
            f'{f(r["detection_probability_mean"])}|{f(r["conditional_mean_t_find_mean"])}|{f(r["generation_seconds_mean"])}|')
    lines.extend(['', '指标不按生成轨迹可行性过滤；所有样本计入分母。检测沿用现有遮挡和扫描harness，以当前φ为权重、各自tf截止。碰撞轨迹的Pdet只是几何重放指标，不能代表可执行搜索效果。', '',
        'E严格阈值和允许1e-6不等式容差两套值均保留；ETO通常只在约1e-10量级超出.05，因此严格阈值可能误读为失败。', '',
        '安全圆也同时给出两种口径：原geometry_audit将切线接触和任何负clearance都计为碰撞；planner允许平方距离违反≤1e-6。'
        '容差列检查max(0,r²-d_min²)>1e-6，不能把它当作距离容差1e-6。'
        f'ETO最小clearance={table["ETO"]["min_safety_circle_clearance_min"]:.3e}，最大平方距离违反={table["ETO"]["safety_circle_violation_squared_max"]:.3e}；'
        f'最近邻最小clearance={table["nearest_neighbor"]["min_safety_circle_clearance_min"]:.3e}。'
        '旧ETO/最近邻在严格列的大量命中属于边界数值误差，不是穿越实际矩形；原始严格列没有删除。全部可检查约束通过采用planner容差口径。'
        '同理，严格越界命中需与out_of_bounds_tolerance_rate对照，不能仅凭机器精度级超界认定有效ETO失败。', '',
        '|方法|越界率（严格）|起点误差均值/最大|终点误差均值/最大|端点失败|初速度失败|E≤.050001|全部可检查约束通过|',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for r in summaries:
        lines.append(f'|{r["method"]}|{r["out_of_bounds_rate"]:.2%}|{r["start_error_mean"]:.3g}/{r["start_error_max"]:.3g}|'
            f'{r["end_error_mean"]:.3g}/{r["end_error_max"]:.3g}|{r["endpoint_fail_rate"]:.2%}|{r["initial_velocity_fail_rate"]:.2%}|'
            f'{r["E_le_050_tolerance_rate"]:.2%}|{r["qualified_tolerance_rate"]:.2%}|')
    lines.extend(['', '动力学原样复用M7：dt=tf/50，v0…48由位置差分恢复，末端v49=0，u0…48由速度差分恢复；u49无法识别。'
        '速度||v||²≤1+1e-6，控制各分量|u|≤1+1e-6，端点及初速度逐分量容差1e-5；tf≥0.1。'
        '碰撞调用M5 geometry_audit，检查所有连接线段而非仅节点：分别统计实际矩形和保守安全圆，接触也计碰撞；不以数值容差隐藏小侵入。', '',
        '## 回归平均化与diffusion是否避免碰撞', '',
        f'回归有{reg["rectangle_collision_count"]}/20条穿过实际矩形、{reg["safety_circle_collision_count"]}/20条进入安全圆。'
        f'Diffusion有{diff["rectangle_collision_count"]}/160条穿过矩形、{diff["safety_circle_collision_count"]}/160条进入安全圆。', '',
        ('回归确实出现了穿过障碍物的轨迹，这与多种绕行解在平方误差回归下被平均化的现象一致。' if reg['rectangle_collision_count'] else
         '本次回归没有穿过实际矩形的样本；不能据此宣称其他条件下不会出现平均化碰撞。') +
        ('Diffusion仍有矩形碰撞，因而没有完全避免这种失败。' if diff['rectangle_collision_count'] else
         ('Diffusion这160条没有矩形碰撞，但仍有安全圆碰撞，不能视为完全避障。' if diff['safety_circle_collision_count'] else
          'Diffusion这160条没有矩形或安全圆碰撞；这只说明本次val观察，不能保证避障。')), '',
        f'补充参照：20个φ的五条ETO位置均值中，{sum(m["ETO_mean_rectangle_collision"] for m in means)}条穿过矩形，'
        f'{sum(m["ETO_mean_safety_circle_collision"] for m in means)}条进入安全圆。均值仅为事后诊断参照；不把它当作训练目标或新方法，也不能据此证明单条回归失败的因果机制。', '',
        '## 绕行覆盖与采样差异', '',
        '侧别原样复用M8所用的M5 route_side：右下、左上或两侧mixed；它是几何描述，不是严格同伦分类。'
        '同时保存原始类别、严格无碰撞、planner净空容差通过，以及全部可检查约束通过的类别。'
        '下表使用planner净空容差（实际矩形仍不允许碰撞），以免边界浮点误差把ETO侧别集合清空；空参照集合不计覆盖成功。', '',
        f'Diffusion净空合格样本覆盖同φ ETO全部净空合格侧别的φ数为{sum(r["diffusion_covers_all_ETO_planner_categories"] for r in routes)}/20。', '',
        '|φ|Diffusion原始/净空合格类别数|ETO原始/净空合格类别数|Diffusion净空合格条数|覆盖全部ETO侧别|',
        '|---|---:|---:|---:|---|'])
    for r in routes:
        lines.append(f'|{r["phi_seed"]}|{r["diffusion_raw_category_count"]}/{r["diffusion_planner_clearance_category_count"]}|'
            f'{r["ETO_raw_category_count"]}/{r["ETO_planner_clearance_category_count"]}|{r["diffusion_planner_clearance_trajectory_count"]}/8|'
            f'{r["diffusion_covers_all_ETO_planner_categories"]}|')
    lines.extend(['', '|方法|两两配对数|节点平均距离均值|tf绝对差均值(s)|', '|---|---:|---:|---:|'])
    for m, v in diversity.items():
        lines.append(f'|{m}|{v["mean_node_distance"]["n"]}|{f(v["mean_node_distance"]["mean"])}|{f(v["abs_tf_difference"]["mean"])}|')
    lines.extend(['', '节点距离沿k/50对齐后取欧氏距离均值；没有匹配最近轨迹或去除差样本。diffusion每φ28对，ETO每φ10对。', '',
        '## 失败、耗时和限制', '',
        'Diffusion失败类型（可重叠）：' + '；'.join(f'{label} {diff[key+"_count"]}/160' for key, label in (
            ('out_of_bounds_tolerance', '越界'), ('dynamics_fail', '动力学超限'), ('endpoint_fail', '端点偏差'),
            ('rectangle_collision', '实际障碍碰撞'), ('safety_circle_collision', '安全圆碰撞'))) +
        f'；覆盖E>.050001或不可计算 {160-diff["E_le_050_tolerance_count"]}/160。', '',
        '生成耗时为单条CPU推理与逆归一化（diffusion完整100步），包含首条、不重复计时择优；不含加载模型和文件IO。'
        'ETO用M8保存的含编译求解耗时，两者计时范围不同。训练耗时和回归选中更新见training_runtime.json。', '',
        '训练虽有796条轨迹，但条件只有160个φ；val只有20个φ、每个8个随机样本。碰撞概率、绕行模式覆盖、泛化和耗时均受小数据与单次种子限制。'
        '不能把较高检测概率或较低E等同于避障、动力学可执行；test未使用，未训练碰撞损失、未做后处理修复。', '',
        '复用出处：M7 pilot.py:129/135（时间编码/MLP）、:298（动力学）；debug/ablate.py:133（修复后采样器）；'
        'M3 planner.py:87（实际E函数）；M4 analyze_pilot.py:177/43（检测）；M5 common.py:109/132（线段碰撞/侧别）。来源哈希在PROTOCOL.json。', '',
        '文件：val_results.csv逐条指标；per_phi_vs_ETO.csv逐φ对照；route_coverage.csv类别覆盖；val_samples.npz所有生成轨迹；'
        'all_val_trajectories.png展示全部20个φ，selected_val_trajectories.png展示按seed排序的前6个φ；training_curves.png为训练曲线。'])
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    plots(data, samples)


def plots(data, samples):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    protocol = json.loads((HERE/'PROTOCOL.json').read_text())
    seeds = np.unique(samples['phi_seed'])
    colors = dict(ETO='black', diffusion='tab:blue', regression='tab:orange', nearest_neighbor='tab:green')
    for name, selected, columns in (('all_val_trajectories', seeds, 5), ('selected_val_trajectories', seeds[:6], 3)):
        fig, axes = plt.subplots(int(np.ceil(len(selected)/columns)), columns,
            figsize=(3.7*columns, 3.7*int(np.ceil(len(selected)/columns))), layout='constrained', squeeze=False)
        for ax, phi in zip(axes.flat, selected):
            source = int(np.flatnonzero((data['phi_seed'] == phi) & (data['split'] == 'val'))[0])
            ax.imshow(data['phi_grid'][source], origin='lower', extent=(0,1,0,1), cmap='Greys', alpha=.4)
            for o in protocol['environment']['obstacles']:
                ax.add_patch(Rectangle((o['xmin'],o['ymin']),o['xmax']-o['xmin'],o['ymax']-o['ymin'],fc='0.5',alpha=.7,zorder=2))
            for cx, cy, radius in protocol['collision_disks']:
                ax.add_patch(Circle((cx,cy),radius,fill=False,ec='red',ls=':',lw=1))
            for method in ('ETO','diffusion','nearest_neighbor','regression'):
                ids = np.flatnonzero((samples['phi_seed']==phi)&(samples['method']==method))
                for j, i in enumerate(ids):
                    xy = samples['values'][i,:100].reshape(50,2)
                    ax.plot(xy[:,0],xy[:,1],color=colors[method],alpha=.55 if method in ('ETO','diffusion') else 1,
                        lw=1 if method in ('ETO','diffusion') else 2,label=method if j==0 else None)
            ax.scatter(*data['initial_state'][:2],c='lime',s=18,zorder=5)
            ax.scatter(*data['terminal_state'][:2],c='red',marker='*',s=35,zorder=5)
            ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',title=f'val phi {phi}')
        axes.flat[0].legend(fontsize=7)
        fig.suptitle('All outputs retained: ETO x5, diffusion x8, regression, nearest\nRectangle obstacle; dotted safety circle; true phi background')
        fig.savefig(HERE/(name+'.png'),dpi=160)
        fig.savefig(HERE/(name+'.pdf'))
        plt.close(fig)
    with (HERE/'training_curve.csv').open() as f:
        curves = list(csv.DictReader(f))
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax, method in zip(axes,('diffusion','regression')):
        r = [r for r in curves if r['model']==method]
        for key in ('train_loss','val_loss'):
            ax.plot([int(x['update']) for x in r],[float(x[key]) for x in r],label=key)
        ax.set(title=method,xlabel='Updates',ylabel='MSE',yscale='log')
        ax.legend()
    fig.savefig(HERE/'training_curves.png',dpi=160)
    plt.close(fig)


def verify():
    # 核查数据隔离、样本数量和端点/尺度；不再训练、采样或评测。
    data, samples = load(HERE/'train_val.npz'), load(HERE/'val_samples.npz')
    rows = json.loads((HERE/'val_results.json').read_text())
    assert len(rows)==300 and samples['values'].shape==(300,101)
    assert set(data['split'])=={'train','val'}
    assert set(samples['phi_seed'])==set(data['phi_seed'][data['split']=='val'])
    for method, n in zip(METHODS,(160,20,20,100)):
        assert sum(r['method']==method for r in rows)==n
    protocol = json.loads((HERE/'PROTOCOL.json').read_text())
    constant = protocol['constant_dimensions']
    norm = load(HERE/'diffusion_scaling.npz')
    generated = samples['values'][samples['method']=='diffusion']
    assert np.isfinite(samples['values']).all()
    assert np.all(generated>=norm['lower_physical']-1e-12) and np.all(generated<=norm['upper_physical']+1e-12)
    np.testing.assert_array_equal(generated[:,constant],np.broadcast_to(norm['known_physical'],(160,len(constant))))
    assert all(not r['evaluation_error'] for r in rows), 'Evaluation errors retained; inspect before interpreting'
    for r in rows:
        if r['method']=='nearest_neighbor':
            assert data['split'][r['nearest_train_row']]=='train' and data['valid'][r['nearest_train_row']]
        if r['method']=='ETO':
            saved = json.loads((ROOT/str(data['artifact_directory'][r['source']])/'row.json').read_text())
            assert r['route_side'] == saved['final_route_side']
            assert r['qualified_tolerance'], 'Valid ETO must pass the tolerance-based reconstructed checks'
        # 独立复算线段到圆心的最短距离，核查追加的平方距离容差诊断。
        i = next(i for i in range(len(rows)) if rows[i] is r)
        xy = samples['values'][i,:100].reshape(50,2)
        cx, cy, radius = protocol['collision_disks'][0]
        a, delta = xy[:-1], np.diff(xy,axis=0)
        squared = (delta*delta).sum(axis=1)
        fraction = np.divide(((np.array([cx,cy])-a)*delta).sum(axis=1),squared,
            out=np.zeros(len(delta)),where=squared>0).clip(0,1)
        minimum_squared = ((a+fraction[:,None]*delta-np.array([cx,cy]))**2).sum(axis=1).min()
        violation = max(0.,radius**2-minimum_squared)
        assert abs(violation-r['safety_circle_violation_squared'])<1e-14
        assert r['safety_circle_fail_planner_tolerance'] == (violation>1e-6)
    before = json.loads((HERE/'protected_before.json').read_text())
    after = inventory()
    changed = sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
    write_json(HERE/'verification.json',dict(rows=300,train_rows=796,val_phi=20,test_used=False,
        no_test_artifacts_opened=True,all_samples_retained=True,constant_dimensions_exact=True,
        ETO_metrics_reproduced=True,ETO_routes_match_M8=True,ETO_all_pass_planner_tolerance=True,
        safety_circle_tolerance_independently_checked=True,old_files_unchanged=not changed,changed_paths=changed))
    assert not changed, changed
    for path, expected in protocol['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
    print('Verified all 300 val rows; no test usage, source files unchanged, ETO metrics reproduced.',flush=True)


def run():
    started = time.perf_counter()
    assert not (HERE/'COMPLETE.json').exists(), 'Completed experiment is immutable'
    if not (HERE/'run_started.json').exists():
        with (HERE/'run_started.json').open('x') as f:
            json.dump(dict(pid=os.getpid(),unix_time=time.time()),f)
    for phase, python in (('prepare',ERG),('train',AI),('evaluate',ERG),('report',ERG),('verify',ERG)):
        marker = dict(prepare='PROTOCOL.json',train='training_complete.json',evaluate='evaluation_complete.json',
            report='REPORT.md',verify='verification.json')[phase]
        if (HERE/marker).exists():
            print('SKIP completed phase '+phase,flush=True)
            continue
        print('PHASE '+phase,flush=True)
        subprocess.run([python,'-B',str(Path(__file__).resolve()),'--phase',phase],check=True,cwd=ROOT)
    write_json(HERE/'COMPLETE.json',dict(wall_seconds=time.perf_counter()-started,train_rows=796,
        val_phi=20,generated=200,ETO_references=100,test_used=False,old_files_unchanged=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['run','prepare','train','evaluate','report','verify'],required=True)
    phase=parser.parse_args().phase
    dict(run=run,prepare=prepare,train=train_and_generate,evaluate=evaluate,report=report,verify=verify)[phase]()
