"""从 milestone_13_teacher_modes/common.py 逐字复制的函数（M13 正在运行，不 import）。

复制时源文件及每个函数源码的 SHA-256 记录在 m13_provenance.json，由 copy_provenance.py 生成，
test_modes.py 检查本文件中的函数源码与记录一致。常量与 M13 相同，只有 RADII 改为 (1.0,)：
M14 只用 r = σ = 0.13。mode_at_sigma 是 M14 新增的包装函数，不属于复制部分。
"""
import numpy as np

N = 50
SIGMA = 0.13
BACKGROUND = 0.03
GRID_SIZE = 40
K = 8
SEEDS = dict(initial=2026102904)
RADII = (1.0,)
FINE_DT = 0.001
START = np.array([0.1, 0.1])
END = np.array([0.9, 0.9])

COPIED = ('initial_guesses', 'grid', 'density', 'resample', 'first_entry', 'mode_from_times', 'classify')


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


def mode_at_sigma(xy, tf, centers):
    # M14 新增：r = σ 下的模态及各峰首次进入时刻（单峰时只有 tau_1，模态为 到达/未到达）。
    return classify(np.asarray(xy, dtype=float), float(tf), centers)['1']
