"""M10 混合高斯输入；复用 M8/M6 数据字段和 M5 初猜。"""
from runtime import HERE, ROOT
import ast
import copy
import csv
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
from milestone_3.experiment import Environment
from milestone_4.scene_manifest import (GRID_SIZE, BACKGROUND, LAYOUTS, scene_grid,
    gaussian_density, state_feasible)
from milestone_5_init_sensitivity.common import (SCENE, FORMAL, make_guess, replace_positions,
    geometry_audit, bounds_from_grid, node_distance, distribution_summary, route_side)

M6 = ROOT / 'milestone_6_dataset_pilot'
M8 = ROOT / 'milestone_8_dataset_obstacle'
TOTAL_PHI = 600
N_INITIALIZATIONS = 3
SIGMA_BOUNDS = (.06, .18)
SMOKE_PHI = 5
SMOKE_THRESHOLD = .8
constants = {n.targets[0].id: ast.literal_eval(n.value)
    for n in ast.parse((M6/'common.py').read_text()).body
    if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
    and n.targets[0].id in ('SPLIT_SEED', 'PLOT_SEED', 'NODES', 'GAMMA')}
globals().update(constants)
CENTER_BOUNDS = tuple(json.loads((M6/'config.json').read_text())['center_bounds'])


def reuse(path, name, scope):
    tree = ast.parse(Path(path).read_text())
    node = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), scope)
    return scope[name]


# 原函数在新目录命名空间执行，不导入旧 runtime。
for name in ('write_json', 'basis_counts', 'run_directory', 'input_path', 'empty_arrays', 'csv_write'):
    reuse(M6/'common.py', name, globals())
reuse(M8/'common.py', 'environment', globals())
reuse(M6/'common.py', 'guess', globals())


@lru_cache(None)
def mixture(seed):
    assert 0 <= seed < TOTAL_PHI
    rng = np.random.default_rng(seed)
    count = int(rng.integers(1, 4))
    env = environment()
    centers, proposals = [], []
    for _ in range(count):
        tries = 0
        while True:
            center = rng.uniform(*CENTER_BOUNDS, size=2)
            tries += 1
            if state_feasible(center, env): break
        centers.append(center)
        proposals.append(tries)
    sigmas = rng.uniform(*SIGMA_BOUNDS, size=count)
    weights = rng.dirichlet(np.ones(count))
    # 固定长度加 NaN padding，NPZ 不需要 pickle；count 决定有效组件数。
    padded_centers = np.full((3, 2), np.nan)
    padded_sigmas = np.full(3, np.nan)
    padded_weights = np.full(3, np.nan)
    padded_proposals = np.zeros(3, dtype=int)
    padded_centers[:count] = centers
    padded_sigmas[:count] = sigmas
    padded_weights[:count] = weights
    padded_proposals[:count] = proposals
    return dict(gaussian_count=np.array(count), component_centers=padded_centers,
        component_sigmas=padded_sigmas, component_weights=padded_weights,
        component_center_proposals=padded_proposals)


def prior(seed):
    env = environment()
    points, free = scene_grid(env)
    params = mixture(seed)
    n = int(params['gaussian_count'])
    centers = params['component_centers'][:n]
    sigmas = params['component_sigmas'][:n]
    weights = params['component_weights'][:n]
    # 沿用 M8 的单位峰值高斯核及背景定义，权重是核幅度权重，非截断后质量。
    density = np.zeros(len(points))
    for center, sigma, weight in zip(centers, sigmas, weights):
        density += weight*np.exp(-np.sum((points-center)**2, axis=1)/(2*sigma**2))
    density = (density+BACKGROUND)*free
    phi = density/density.sum()
    # 为兼容 M6 的 center 字段保存组件中心的权重平均，不能当成唯一高斯中心。
    centroid = np.sum(weights[:, None]*centers, axis=0)
    return env, points, free, centroid, phi


def splits():
    order = np.random.default_rng(SPLIT_SEED).permutation(TOTAL_PHI)
    result = np.empty(TOTAL_PHI, dtype='<U5')
    result[order[:480]] = 'train'
    result[order[480:540]] = 'val'
    result[order[540:]] = 'test'
    return result


_new_row = reuse(M6/'common.py', 'new_row', globals())


def new_row(seed, init_id):
    row = _new_row(seed, init_id)
    m = mixture(seed)
    n = int(m['gaussian_count'])
    row.update(gaussian_count=n, final_route_side='missing',
        component_centers_json=json.dumps(m['component_centers'][:n].tolist()),
        component_sigmas_json=json.dumps(m['component_sigmas'][:n].tolist()),
        component_weights_json=json.dumps(m['component_weights'][:n].tolist()),
        component_center_proposals_json=json.dumps(m['component_center_proposals'][:n].tolist()),
        center_definition='amplitude-weighted component-center average; see component_centers')
    return row


def atomic_npz(path, values):
    temp = Path(str(path)+'.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **values)
    temp.replace(path)


def prepare_inputs(seeds):
    # Fourier 仍用 planner 的原函数；添加多组件元数据，其余字段保持 M8 兼容。
    from milestone_3 import planner
    basis = planner.BasisFunc(basis_counts())
    (HERE/'inputs').mkdir(exist_ok=True)
    for seed in seeds:
        env, points, free, center, phi = prior(seed)
        phik = np.asarray(planner.get_phik((planner.jnp.array(phi), planner.jnp.array(points)), basis))
        values = dict(phi_grid=phi.reshape(GRID_SIZE, GRID_SIZE), phi_k=phik, center=center,
            grid_points=points, free_mask=free, basis_k=np.asarray(basis.k_list),
            basis_hk=np.asarray(basis.hk_list), **mixture(seed))
        path = input_path(seed)
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                assert set(old.files) == set(values)
                assert all(np.array_equal(old[k], v, equal_nan=True) for k, v in values.items()), 'Frozen input changed'
        else: atomic_npz(path, values)


def inventory():
    return {str(p.relative_to(ROOT)): [p.stat().st_size, p.stat().st_mtime_ns]
        for directory in list(ROOT.glob('milestone_*'))+[ROOT/'external']
        if directory.is_dir() and directory != HERE
        for p in sorted(directory.rglob('*')) if p.is_file()}


def configuration():
    env = environment()
    paths = [M6/'common.py', M6/'run_dataset.py', M6/'summarize.py', M8/'common.py',
        M8/'summarize.py', M8/'full_analysis.py', ROOT/'milestone_5_init_sensitivity/common.py',
        ROOT/'milestone_3/planner.py', ROOT/'milestone_4/scene_manifest.py', ROOT/'milestone_4/analyze_pilot.py',
        HERE/'common.py', HERE/'runner.py', HERE/'summarize.py']
    return dict(total_phi=TOTAL_PHI, total_attempts=TOTAL_PHI*N_INITIALIZATIONS,
        phi_seeds=list(range(TOTAL_PHI)), gaussian_count='discrete uniform {1,2,3}',
        center_bounds=CENTER_BOUNDS, center_sampling='independent uniform rejection outside planner collision disk',
        sigma_bounds=SIGMA_BOUNDS, sigma_sampling='independent uniform; isotropic',
        weights='Dirichlet(ones(K)); sum=1; unit-peak kernel amplitude weights, not truncated component masses',
        rng='numpy default_rng(phi_seed); count then centers/rejections then sigmas then Dirichlet weights',
        formula='phi=normalize((sum_j w_j exp(-||x-c_j||^2/(2 sigma_j^2)) + .03) * free_mask)',
        center_compatibility_field='sum_j w_j c_j; component metadata is authoritative',
        support='same M8 scene_grid: zero inside/on collision circle, including rectangle and clearance margin',
        layout='B', environment=asdict(env), collision_disks=env.collision_disks.tolist(),
        grid_size=GRID_SIZE, background=BACKGROUND, gamma=GAMMA, nodes=NODES, basis_counts=basis_counts(),
        split_seed=SPLIT_SEED, split_sizes=[480,60,60], split_by_phi=splits().tolist(), plot_seed=PLOT_SEED,
        n_initializations=N_INITIALIZATIONS, initializations=['default', 'M5 lower_right seed=2*phi', 'M5 upper_left seed=2*phi+1'],
        cutoff='own tf; original harness, exact endpoint', parallel=False, retry=False,
        interrupted_attempt='terminal failure; completed attempt never rerun',
        smoke_phi=SMOKE_PHI, smoke_attempts=SMOKE_PHI*N_INITIALIZATIONS, smoke_valid_threshold=SMOKE_THRESHOLD,
        automatic_continuation='valid >= 12/15 => complete remaining 1785, else stop and log reason',
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
