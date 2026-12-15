"""M22 的 φ 族（复杂度 = 峰数 K）与推广到 K 个峰的访问顺序分类。

φ：K ∈ {1, 2, 3, 4}，每个 K 一条独立的前缀稳定随机流（seed 2026121601–04）。第 i 个 φ 依次抽取：
  K 个中心 U[0.15, 0.85]²，K 个 σ U[0.07, 0.18]（各向同性），d ~ Dirichlet(1_K)，权重 w = 0.1 + (1 − 0.1K)·d。
  不做拒绝抽样，每个 φ 消耗的随机数个数固定，所以前缀稳定；峰可以重叠（没有最小峰距）。
密度（沿用 M14/M10 的峰高权重）：Σ_j w_j·exp(−‖x − c_j‖²/(2σ_j²)) + 0.03，在 40×40 网格上归一化。
划分按序号：0–479 train，480–519 val，520–559 test；以后扩充的序号 ≥ 560 全部为 train。

访问顺序（推广 M13，主结果半径 r = σ_j，另报 0.5σ_j 与 1.5σ_j）：用 M13 的细时间网格与首次进入时刻，
按首次进入时刻排序；同一时刻（差 ≤ 1e-12）进入多个重叠峰记为并列（"1=2"）；从未进入的峰记为"未访问"并单独计数。
"""
from runtime import HERE, ROOT
import importlib.util
import numpy as np


def _load_m13():
    # M14 的 m13_functions.py（M13 函数的逐字副本）按路径只读导入：grid、resample、first_entry 与常量。
    spec = importlib.util.spec_from_file_location('m14_m13_functions', ROOT / 'milestone_14_imitation/m13_functions.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m13 = _load_m13()
KS = (1, 2, 3, 4)
SEEDS = {1: 2026121601, 2: 2026121602, 3: 2026121603, 4: 2026121604}
CENTER_RANGE = (0.15, 0.85)
SIGMA_RANGE = (0.07, 0.18)
W_MIN = 0.1
BACKGROUND = m13.BACKGROUND
N_TRAIN, N_VAL, N_TEST = 480, 40, 40
N_TOTAL = N_TRAIN + N_VAL + N_TEST
RADII = (0.5, 1.0, 1.5)
TIE_TOL = 1e-12


def split_of(index):
    if index < N_TRAIN:
        return 'train'
    if index < N_TRAIN + N_VAL:
        return 'val'
    if index < N_TOTAL:
        return 'test'
    return 'train'


def design(K, n=N_TOTAL):
    rng = np.random.default_rng(SEEDS[K])
    scenes = []
    for i in range(n):
        centers = rng.uniform(*CENTER_RANGE, (K, 2))
        sigmas = rng.uniform(*SIGMA_RANGE, K)
        d = rng.dirichlet(np.ones(K))
        weights = W_MIN + (1 - W_MIN * K) * d
        scenes.append(dict(phi_id=f'K{K}_{i:03d}', K=K, index=i, group=f'K{K}', split=split_of(i), centers=centers.tolist(),
                           sigmas=sigmas.tolist(), weights=weights.tolist()))
    return scenes


def density(scene):
    # 与 M13 density 相同的写法，只把固定 σ 换成每个峰自己的 σ_j。
    points = m13.grid()
    centers = np.array(scene['centers'])
    sigmas = np.array(scene['sigmas'])
    components = np.exp(-np.sum((points[:, None] - centers[None])**2, axis=2) / (2 * sigmas**2))
    weights = np.sum(components * np.array(scene['weights']), axis=1) + BACKGROUND
    return weights / weights.sum()


def scene_inputs(scene, planner, basis, points):
    phi = density(scene)
    phik = np.asarray(planner.get_phik((planner.jnp.array(phi), planner.jnp.array(points)), basis))
    return dict(phi_grid=phi.reshape(m13.GRID_SIZE, m13.GRID_SIZE), phi_k=phik, centers=np.array(scene['centers']),
                sigmas=np.array(scene['sigmas']), weights=np.array(scene['weights']), grid_points=points,
                basis_k=np.asarray(basis.k_list), basis_hk=np.asarray(basis.hk_list))


def resolvable_peaks(scene):
    """可分辨峰数（事先固定，之后所有分析共用）：中心距 < σ_a + σ_b 的两个峰视为重叠，按重叠关系求连通分量，分量个数即可分辨峰数。"""
    centers, sigmas = np.array(scene['centers']), np.array(scene['sigmas'])
    parent = list(range(len(centers)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(centers)):
        for b in range(a + 1, len(centers)):
            if np.linalg.norm(centers[a] - centers[b]) < sigmas[a] + sigmas[b]:
                parent[find(a)] = find(b)
    return len({find(a) for a in range(len(centers))})


def visit_order(xy, tf, centers, sigmas, multiplier):
    xy, tf = np.asarray(xy, dtype=float), float(tf)
    times = np.unique(np.r_[np.arange(0, tf, m13.FINE_DT), np.arange(len(xy)) * tf / len(xy), tf])
    fine = m13.resample(xy, tf, times)
    taus = [m13.first_entry(times, fine, np.asarray(c, dtype=float), multiplier * float(s)) for c, s in zip(centers, sigmas)]
    groups = []
    for tau, peak in sorted((t, j + 1) for j, t in enumerate(taus) if t is not None):
        if groups and abs(tau - groups[-1][0]) <= TIE_TOL:
            groups[-1][1].append(peak)
        else:
            groups.append((tau, [peak]))
    unvisited = [j + 1 for j, t in enumerate(taus) if t is None]
    label = '→'.join('='.join(map(str, g[1])) for g in groups) or '无'
    if unvisited:
        label += ' | 未访问 ' + ','.join(map(str, unvisited))
    return dict(label=label, taus=taus, unvisited=len(unvisited), ties=sum(len(g[1]) > 1 for g in groups))


def trajectory_l2(a, tf_a, b, tf_b):
    # M13 的轨迹距离：各自归一化时间 s ∈ [0,1] 上 2001 点，末节点保持到 tf，梯形积分 sqrt(∫‖·‖² ds)。只做描述。
    s = np.linspace(0, 1, 2001)
    d2 = np.sum((m13.resample(a, tf_a, s * tf_a) - m13.resample(b, tf_b, s * tf_b))**2, axis=1)
    return float(np.sqrt(np.trapezoid(d2, s)))
