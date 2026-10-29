"""M14 共用：路径、IO、目标缩放、由位置差分重建速度/控制、原始输出约束检查。"""
from runtime import HERE, ROOT, THREADS
import csv
import hashlib
import json
import numpy as np

AI = '/opt/miniconda3/envs/ai/bin/python'      # torch
ERG = '/opt/miniconda3/envs/erg/bin/python'    # jax / planner
M6_DATA = ROOT / 'milestone_6_dataset_pilot/full/dataset.npz'
M7 = ROOT / 'milestone_7_diffusion_pilot'
M7_STAGE4 = M7 / 'debug/ablations/4_exclude_constants/train_480'

N = 50
SEED = 20261009
START = np.array([0.1, 0.1])
END = np.array([0.9, 0.9])
CONSTANT = np.array([0, 1, 2, 3, 98, 99])      # 节点 0、1、49 的 xy；节点 1 由零初速度+前向 Euler 固定
EQ_TOL = 1e-5                                  # milestone_3/planner.py:91 等式容差
INEQ_TOL = 1e-6                                # 不等式容差
GAMMA = 0.05
# M7 修复版（debug stage 4）在 val 上的 E 均值，第 1 步核对基准。
M7_STAGE4_E_MEAN = 0.05254314601991861

# 学生配方（第 1 步确定，各数据集共用）：结构与优化设置沿用 M7 pilot.py / debug stage 4；
# 回归沿用 M9 regression_fixed_constants（宽 283、95 维输出）。
STEPS = 100
WIDTH = 256
REG_WIDTH = 283
LAYERS = 3
TIME_DIM = 32
BATCH = 64
LR = 1e-3
UPDATES = 8000
SAMPLES = 16
DIFFUSION_RNG = 20261110       # M7 debug SEED 20261010 + 100（stage 4 训练随机流）
REGRESSION_RNG = SEED + 2      # M9 regression_rng_seed
VAL_NOISE_SEED = SEED + 17     # 仅用于 val 损失曲线（诊断，不选 checkpoint）


def write_json(path, value):
    # JSON 不使用 NaN；缺失数值写成 null。
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_npz(path):
    with np.load(path, allow_pickle=False) as source:
        return {k: source[k].copy() for k in source.files}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    # 其他 milestone 与 external 的文件大小/修改时间；M13（Codex 运行中）和 M14 自身除外。
    skip = {'milestone_13_teacher_modes', 'milestone_14_imitation'}
    dirs = [d for d in sorted(ROOT.glob('milestone_*')) if d.is_dir() and d.name not in skip] + [ROOT / 'external']
    return {str(p.relative_to(ROOT)): [p.stat().st_size, p.stat().st_mtime_ns]
            for d in dirs for p in sorted(d.rglob('*')) if p.is_file()}


def linear_scaling(tf_train):
    # 全局线性映射到 [-1,1]：位置按物理 [0,1]，tf 按 train 范围；diffusion 和回归共用。
    low = np.r_[np.zeros(100), tf_train.min()]
    high = np.r_[np.ones(100), tf_train.max()]
    return dict(y_mean=(low + high) / 2, y_std=(high - low) / 2, lower_physical=low, upper_physical=high)


def condition_scaling(phi_k_train):
    # 条件 φ_k 按维 z-score，只用 train；std 下限 1e-3（零频项恒为 1）。
    return dict(c_mean=phi_k_train.mean(axis=0), c_std=np.maximum(phi_k_train.std(axis=0), 1e-3))


def nearest_lambda(lamk, phi_k, tf, train, query):
    # Λ 加权 Fourier 距离；同一 φ 的多条解距离相同，取 tf 最短（再按行号）。返回 (行, 距离, 并列候选行)。
    d = np.sum(lamk * (phi_k[train] - query)**2, axis=1)
    candidates = train[d == d.min()]
    row = int(candidates[np.lexsort((candidates, tf[candidates]))[0]])
    return row, float(d.min()), candidates


def reconstruct(xy, tf):
    # 前向 Euler：p_{k+1}=p_k+dt·v_k，v_{k+1}=v_k+dt·u_k，dt=tf/N。
    # v_0…v_48 由位置差分唯一确定，v_49 为终端零速度；u_0…u_48 由速度差分得到，u_49 不可识别。
    dt = tf / len(xy)
    v = np.vstack((np.diff(xy, axis=0) / dt, np.zeros(2)))
    u = np.diff(v, axis=0) / dt
    return v, u


def constraint_metrics(xy, tf):
    # 原始输出直接检查，不做平滑、投影或缩放。
    finite = bool(np.isfinite(xy).all() and np.isfinite(tf))
    row = dict(finite=finite, tf=float(tf), tf_fail=bool(not finite or tf < 0.1))
    start = float(np.abs(xy[0] - START).max()) if finite else np.nan
    end = float(np.abs(xy[-1] - END).max()) if finite else np.nan
    row.update(start_error=start, end_error=end, endpoint_fail=bool(not finite or max(start, end) > EQ_TOL),
               bounds_fail=bool(not finite or ((xy < -INEQ_TOL) | (xy > 1 + INEQ_TOL)).any()),
               bounds_fail_strict=bool(not finite or ((xy < 0) | (xy > 1)).any()))
    if finite and tf > 0:
        v, u = reconstruct(xy, tf)
        speed2 = np.sum(v**2, axis=1)
        max_speed = float(np.sqrt(speed2.max()))
        max_u = float(np.abs(u).max())
        v0 = float(np.abs(v[0]).max())
        # 纯时间缩放 tf→c·tf：v→v/c，u→u/c²；同时满足 ‖v‖≤1、|u|≤1 的最小 c。
        raw = max(max_speed, np.sqrt(max_u))
        row.update(max_speed=max_speed, max_abs_u=max_u, initial_velocity_error=v0,
                   speed_fail=bool(speed2.max() > 1 + INEQ_TOL), control_fail=bool(max_u > 1 + INEQ_TOL),
                   initial_velocity_fail=bool(v0 > EQ_TOL), scale_factor_raw=float(raw),
                   scale_factor=float(max(1.0, raw)))
    else:
        row.update(max_speed=np.nan, max_abs_u=np.nan, initial_velocity_error=np.nan, speed_fail=True,
                   control_fail=True, initial_velocity_fail=True, scale_factor_raw=np.nan, scale_factor=np.nan)
    row['any_fail'] = bool(row['tf_fail'] or row['endpoint_fail'] or row['bounds_fail'] or row['speed_fail']
                           or row['control_fail'] or row['initial_velocity_fail'])
    return row
