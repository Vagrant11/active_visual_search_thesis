"""Dataset bookkeeping; all planning, initialization and visibility use old code."""
from runtime import HERE, ROOT
import ast
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from milestone_3.experiment import Environment
from milestone_4.scene_manifest import GRID_SIZE, SIGMA, BACKGROUND, scene_grid, gaussian_density
from milestone_5_init_sensitivity.common import (
    make_guess, replace_positions, geometry_audit, bounds_from_grid,
    node_distance, distribution_summary)

TOTAL_PHI = 200
SPLIT_SEED = 20261007
PLOT_SEED = 20261008
NODES = 50
GAMMA = 0.05
PROTECTED = ('milestone_3', 'milestone_4', 'milestone_5_init_sensitivity', 'external')


def write_json(path, value):
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, np.ndarray):
            return clean(v.tolist())
        if isinstance(v, np.generic):
            return clean(v.item())
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def inventory():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in PROTECTED for p in sorted((ROOT / directory).rglob('*')) if p.is_file()}


def splits():
    order = np.random.default_rng(SPLIT_SEED).permutation(TOTAL_PHI)
    result = np.empty(TOTAL_PHI, dtype='<U5')
    result[order[:160]] = 'train'
    result[order[160:180]] = 'val'
    result[order[180:]] = 'test'
    return result


def prior(seed):
    environment = Environment(obstacles=())
    points, free = scene_grid(environment)
    center = np.random.default_rng(seed).uniform(0.15, 0.85, size=2)
    phi = gaussian_density(points, free, center, SIGMA, BACKGROUND)
    return environment, points, free, center, phi


def guess(seed, init_id):
    init_seed = None if init_id == 0 else 2 * seed + init_id - 1
    waypoints, xy, group = make_guess(NODES, init_seed)
    return init_seed, waypoints, xy, group


def basis_counts():
    """Read the actual planner's literal basis dimensions, avoiding another setting."""
    tree = ast.parse((ROOT / 'milestone_3/planner.py').read_text())
    plan = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'plan')
    assignment = next(n for n in plan.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'basis' for t in n.targets))
    return ast.literal_eval(assignment.value.args[0])


def configuration():
    return dict(total_phi=TOTAL_PHI, phi_seeds=list(range(TOTAL_PHI)), center_bounds=[0.15, 0.85],
                grid_size=GRID_SIZE, sigma=SIGMA, background=BACKGROUND, gamma=GAMMA, nodes=NODES,
                environment=asdict(Environment(obstacles=())), basis_counts=basis_counts(),
                split_seed=SPLIT_SEED, split_by_phi=splits().tolist(), plot_seed=PLOT_SEED,
                initializations=['original', 'M5 seed 2*phi_seed', 'M5 seed 2*phi_seed+1'],
                cutoff='own tf, exact tf endpoint included', parallel=False, attempts_per_run=1)


def run_directory(seed, init_id):
    return HERE / 'attempts' / f'phi_{seed:03d}' / f'init_{init_id}'


def new_row(seed, init_id):
    init_seed, _, _, group = guess(seed, init_id)
    center = prior(seed)[3]
    return dict(run_id=f'phi_{seed:03d}__init_{init_id}', phi_seed=seed, init_id=init_id,
                init_seed=init_seed, initial_group=group, center_x=float(center[0]), center_y=float(center[1]),
                split=str(splits()[seed]), split_seed=SPLIT_SEED, gamma=GAMMA, nodes=NODES,
                attempt_count=1, status='exception', solver_success=False, valid=False,
                has_trajectory=False, detection_evaluated=False, tf=None, ergodicity=None,
                optimization_seconds=None, planning_seconds_including_compile=None,
                planner_call_seconds=None, worker_seconds=None, attempt_wall_seconds=None,
                detection_probability_tf=None, weighted_mean_t_find_tf=None, solver_message='', error='')


def input_path(seed):
    return HERE / 'inputs' / f'phi_{seed:03d}.npz'


def prepare_inputs(seeds):
    from milestone_3 import planner
    basis = planner.BasisFunc(basis_counts())
    (HERE / 'inputs').mkdir(exist_ok=True)
    for seed in seeds:
        environment, points, free, center, phi = prior(seed)
        phik = np.asarray(planner.get_phik((planner.jnp.array(phi), planner.jnp.array(points)), basis))
        values = dict(phi_grid=phi.reshape(GRID_SIZE, GRID_SIZE), phi_k=phik, center=center,
                      grid_points=points, free_mask=free, basis_k=np.asarray(basis.k_list),
                      basis_hk=np.asarray(basis.hk_list))
        path = input_path(seed)
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                assert all(np.array_equal(old[k], v) for k, v in values.items()), 'Frozen inputs changed'
        else:
            np.savez_compressed(path, **values)


def empty_arrays(seed, init_id):
    with np.load(input_path(seed), allow_pickle=False) as data:
        values = {k: data[k].copy() for k in data.files}
    _, waypoints, xy, _ = guess(seed, init_id)
    values.update(initial_positions=xy, initial_waypoints=waypoints,
                  positions=np.full((NODES, 2), np.nan), velocities=np.full((NODES, 2), np.nan),
                  controls=np.full((NODES, 2), np.nan), node_times=np.full(NODES, np.nan),
                  first_seen_grid=np.full((GRID_SIZE, GRID_SIZE), np.nan))
    return values


def csv_write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

