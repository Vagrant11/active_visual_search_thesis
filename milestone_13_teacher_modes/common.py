"""Frozen experiment inputs and trajectory analysis; no optimizer implementation."""
from runtime import HERE, ROOT
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

N = 50
SIGMA = 0.13
BACKGROUND = 0.03
GAMMA = 0.05
TF_INIT = 10.0
GRID_SIZE = 40
K = 8
SEEDS = dict(A=2026102901, B=2026102902, C=2026102903, initial=2026102904)
RADII = (0.5, 1.0, 1.5)
FINE_DT = 0.001
DISTANCE_SAMPLES = 2001
SYMMETRY_ATOL = 1e-12
SYMMETRY_RTOL = 1e-10
START = np.array([0.1, 0.1])
END = np.array([0.9, 0.9])


def write_json(path, data):
    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, np.ndarray):
            return clean(value.tolist())
        if isinstance(value, np.generic):
            return clean(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inventory():
    # Include every upstream file, including tracked caches. Other reused source
    # files are protected too; large, unrelated trained-model outputs are not read.
    paths = list((ROOT / 'external').rglob('*'))
    for name in ('milestone_2', 'milestone_3', 'milestone_4',
                 'milestone_5_init_sensitivity', 'milestone_6_dataset_pilot'):
        paths.extend((ROOT / name).rglob('*.py'))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file()}


def design():
    scenes = []
    for group, count in (('A', 10), ('B', 10), ('C', 20)):
        rng = np.random.default_rng(SEEDS[group])
        for i in range(count):
            draws = 0
            while True:
                draws += 1
                if group == 'A':
                    centers = rng.uniform(.2, .8, (1, 2))
                elif group == 'B':
                    a, b = rng.uniform(.2, .8, 2)
                    # Peak 1 is consistently above y=x; peak 2 below it.
                    centers = np.array([[min(a, b), max(a, b)], [max(a, b), min(a, b)]])
                else:
                    centers = rng.uniform(.2, .8, (2, 2))
                if group == 'A' or np.linalg.norm(centers[0] - centers[1]) >= 4 * SIGMA:
                    break
            scenes.append(dict(group=group, phi_id=f'{group}_{i:02d}', group_seed=SEEDS[group],
                               accepted_draw=draws, centers=centers.tolist(),
                               weights=[1 / len(centers)] * len(centers)))
    return scenes


def initial_guesses():
    rng = np.random.default_rng(SEEDS['initial'])
    curves, controls = [], []
    t = np.linspace(0, 1, N)[:, None]
    for i in range(K):
        interior = []
        while len(interior) < 2:
            point = rng.uniform(0, 1, 2)
            if (point[1] > point[0]) == (i < 4):
                interior.append(point)
        cp = np.vstack((START, interior, END))
        xy = (1-t)**3 * cp[0] + 3*(1-t)**2*t * cp[1] + 3*(1-t)*t**2 * cp[2] + t**3 * cp[3]
        controls.append(cp)
        curves.append(xy)
    return np.array(controls), np.array(curves)


def grid():
    axis = (np.arange(GRID_SIZE) + .5) / GRID_SIZE
    xx, yy = np.meshgrid(axis, axis)
    return np.column_stack((xx.ravel(), yy.ravel()))


def density(scene):
    points = grid()
    centers = np.array(scene['centers'])
    components = np.exp(-np.sum((points[:, None] - centers[None])**2, axis=2) / (2 * SIGMA**2))
    weights = np.sum(components * np.array(scene['weights']), axis=1) + BACKGROUND
    return weights / weights.sum()


def configuration():
    return dict(seeds=SEEDS, group_sizes=dict(A=10, B=10, C=20), N=N, K=K, sigma=SIGMA,
                min_peak_distance=4*SIGMA, background=BACKGROUND, grid_size=GRID_SIZE,
                density='normalize(sum_j weight_j * exp(-distance_j^2/(2*sigma^2)) + 0.03)',
                gamma=GAMMA, tf_init=TF_INIT, u_max_per_component=1, speed_max=1,
                start=[.1, .1, 0, 0], end=[.9, .9, 0, 0], basis=[8, 8],
                solver='unchanged milestone_3.planner.plan / scipy-SLSQP', maxiter=600, ftol=1e-9,
                initialization='8 shared cubic Bezier curves; initial velocities and controls all zero',
                initial_curve_sampling='linspace(0,1,N), endpoints included as in M6 position guesses',
                initial_halves=['upper_left']*4+['lower_right']*4,
                node_time='k*tf/N; terminal hold from (N-1)*tf/N to tf',
                fine_dt=FINE_DT, entry='piecewise-linear segment-circle first intersection on fine grid',
                radius_multipliers=RADII, distance_samples=DISTANCE_SAMPLES,
                distance='sqrt(integral_0^1 ||p_i(s*tf_i)-p_j(s*tf_j)||^2 ds), trapezoidal',
                symmetry_atol=SYMMETRY_ATOL, symmetry_rtol=SYMMETRY_RTOL,
                smoke_phi_ids=['A_00', 'B_00'], smoke_attempts_reused=True,
                attempts_per_pair=1, parallel=False, obstacles=[], training=False)


def prepare():
    input_dir = HERE / 'inputs'
    input_dir.mkdir(exist_ok=True)
    config = configuration()
    scenes = design()
    cp, xy = initial_guesses()
    for name, value in (('config.json', config), ('manifest.json', scenes)):
        path = HERE / name
        if path.exists():
            # JSON round trip makes tuple/list representations identical.
            assert read_json(path) == json.loads(json.dumps(value)), f'Frozen {name} differs'
        else:
            write_json(path, value)
    from milestone_3 import planner
    basis = planner.BasisFunc([8, 8])
    values = dict(control_points=cp, initial_positions=xy,
                  initial_velocities=np.zeros((K, N, 2)), initial_controls=np.zeros((K, N, 2)),
                  initial_tf=np.array(TF_INIT))
    save_frozen(input_dir / 'initial_guesses.npz', values)
    for scene in scenes:
        phi = density(scene)
        phik = np.asarray(planner.get_phik((planner.jnp.array(phi), planner.jnp.array(grid())), basis))
        save_frozen(input_dir / (scene['phi_id'] + '.npz'),
                    dict(phi_grid=phi.reshape(GRID_SIZE, GRID_SIZE), phi_k=phik,
                         centers=np.array(scene['centers']), weights=np.array(scene['weights']),
                         grid_points=grid(), basis_k=np.asarray(basis.k_list), basis_hk=np.asarray(basis.hk_list)))
    return scenes


def save_frozen(path, arrays):
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            assert set(previous.files) == set(arrays)
            assert all(np.array_equal(previous[k], v) for k, v in arrays.items()), f'Frozen {path} differs'
    else:
        np.savez_compressed(path, **arrays)


def resample(xy, tf, times):
    node_times = np.arange(len(xy)) * tf / len(xy)
    return np.column_stack([np.interp(times, node_times, xy[:, axis]) for axis in (0, 1)])


def first_entry(times, xy, center, radius):
    """First intersection with a closed disk, including crossings between samples."""
    offset = xy - center
    if np.dot(offset[0], offset[0]) <= radius**2:
        return 0.0
    delta = np.diff(xy, axis=0)
    a = np.sum(delta**2, axis=1)
    b = 2*np.sum(offset[:-1]*delta, axis=1)
    c = np.sum(offset[:-1]**2, axis=1) - radius**2
    disc = b*b - 4*a*c
    eligible = (a > 0) & (disc >= 0)
    indices = np.flatnonzero(eligible)
    roots = (-b[indices] - np.sqrt(disc[indices])) / (2*a[indices])
    hits = (roots >= -1e-12) & (roots <= 1+1e-12)
    if not hits.any():
        return None
    index = indices[hits][0]
    fraction = np.clip(roots[hits][0], 0, 1)
    return float(times[index] + fraction*(times[index+1]-times[index]))


def mode_from_times(taus):
    if len(taus) == 1:
        return '到达' if taus[0] is not None else '未到达'
    a, b = taus
    if a is None and b is None:
        return '都没到'
    if b is None:
        return '只到 1'
    if a is None:
        return '只到 2'
    if a == b:
        raise ValueError('Simultaneous first entries into disjoint peak disks')
    return '1→2' if a < b else '2→1'


def classify(xy, tf, centers):
    # Include original knots so the fine interpolant is exactly the M6 path.
    times = np.unique(np.r_[np.arange(0, tf, FINE_DT), np.arange(len(xy))*tf/len(xy), tf])
    fine = resample(xy, tf, times)
    result = {}
    for multiplier in RADII:
        taus = [first_entry(times, fine, center, SIGMA*multiplier) for center in np.array(centers)]
        result[f'{multiplier:g}'] = dict(mode=mode_from_times(taus), tau_1=taus[0],
                                       tau_2=taus[1] if len(taus) == 2 else None)
    return result


def trajectory_distance(xy_a, tf_a, xy_b, tf_b):
    s = np.linspace(0, 1, DISTANCE_SAMPLES)
    difference = resample(xy_a, tf_a, s*tf_a) - resample(xy_b, tf_b, s*tf_b)
    return float(np.sqrt(np.trapezoid(np.sum(difference**2, axis=1), s)))


def attempt_dir(phi_id, init_id):
    return HERE / 'attempts' / phi_id / f'init_{init_id}'


def empty_row(scene, init_id):
    return dict(group=scene['group'], phi_id=scene['phi_id'], init_id=init_id,
                success=False, failure_reason='', tf=None, E=None, mode=None, tau_1=None, tau_2=None,
                iterations=None, solve_seconds=None, phi_norm2_Lambda=None,
                solver_success=False, feasible=False, solver_message='', status='pending',
                optimization_seconds=None, attempt_wall_seconds=None, attempt_count=1)
