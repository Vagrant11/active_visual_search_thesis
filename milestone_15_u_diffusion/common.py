"""M15 共用（只依赖 numpy，ai 与 erg 环境都可导入）：路径、IO、ETO 的离散动力学、可行性检查、M14 配方核对。

ETO 的离散化（milestone_3/planner.py + 上游 build_solver.py eq_constr / DoubleIntegrator）：
  状态 x=(px,py,vx,vy)，N=50 个节点，dt=tf/N，前向 Euler：
      p_{k+1} = p_k + dt·v_k,  v_{k+1} = v_k + dt·u_k,   k = 0…48
  x_0=(0.1,0.1,0,0)、x_49=(0.9,0.9,0,0)。u_49 不进入动力学（planner 只要求 |u_49|≤1），本里程碑固定为 0。
  固定 tf 时终端状态对 u 是仿射的：
      v_49 = dt·Σ_{i=0}^{48} u_i,   p_49 = p_0 + dt²·Σ_{i=0}^{47} (48−i)·u_i
  planner 的其余约束：|u_k|≤1（逐分量）、‖v_k‖²≤1、0≤p_k≤1、tf≥0.1；不等式容差 1e-6。
"""
from runtime import HERE, ROOT, THREADS
import ast
import csv
import hashlib
import json
import os
import numpy as np

AI = os.environ.get('M15_AI_PYTHON', '/opt/miniconda3/envs/ai/bin/python')     # torch + cvxpy
ERG = os.environ.get('M15_ERG_PYTHON', '/opt/miniconda3/envs/erg/bin/python')  # jax / planner

M14 = ROOT / 'milestone_14_imitation'
M14_RUN = M14 / 'bimodal_students'
M14_INPUTS = dict(train_val=M14_RUN / 'train_val.npz', val_outputs=M14_RUN / 'val_outputs.npz',
                  val_results=M14_RUN / 'val_results.json', students=M14 / 'students.py', common=M14 / 'common.py',
                  m13_functions=M14 / 'm13_functions.py')

# ---------------------------------------------------------------- dynamics / tolerances
N = 50
K = N - 1                       # 进入动力学的控制 u_0…u_48
D = 2 * K + 1                   # 学生输出：98 个控制分量 + tf
X0 = np.array([0.1, 0.1])
XF = np.array([0.9, 0.9])
GAMMA = 0.05
INEQ_TOL = 1e-6                 # planner 不等式容差（milestone_3/planner.py:92）
TERMINAL_TOL = 1e-6             # 终端位置/速度误差须 < 1e-6（任务要求，严于 planner 的等式容差 1e-5）
ROUNDTRIP_TOL = 1e-6            # 老师 u 积分回去与原轨迹的误差上限
TF_MIN = 0.1                    # planner: tf ≥ 0.1

# ---------------------------------------------------------------- diffusion recipe (values of milestone_14_imitation/common.py)
SEED = 20261009
STEPS = 100
WIDTH = 256
LAYERS = 3
TIME_DIM = 32
BATCH = 64
LR = 1e-3
UPDATES = 8000
SAMPLES = 16
DIFFUSION_RNG = 20261110
VAL_NOISE_SEED = SEED + 17
RECIPE_NAMES = ('SEED', 'STEPS', 'WIDTH', 'LAYERS', 'TIME_DIM', 'BATCH', 'LR', 'UPDATES', 'SAMPLES', 'DIFFUSION_RNG',
                'VAL_NOISE_SEED')

# ---------------------------------------------------------------- projection settings（运行前固定）
CLARABEL_SETTINGS = dict(tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10, max_iter=200)
ACCEPTED_STATUS = ('optimal', 'optimal_inaccurate')   # 另须通过独立积分检查（check）
BISECTION = dict(max_factor=8.0, rel_tol=1e-6)         # tf 只增大：先倍增找可行上界，再二分到相对 1e-6

GROUPS = ('general_1', 'general_2', 'symmetric')


# ---------------------------------------------------------------- IO
def write_json(path, value):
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
    # 本目录以外全部 milestone 与 external 的文件大小/修改时间。
    dirs = [d for d in sorted(ROOT.glob('milestone_*')) if d.is_dir() and d != HERE] + [ROOT / 'external']
    return {str(p.relative_to(ROOT)): [p.stat().st_size, p.stat().st_mtime_ns]
            for d in dirs for p in sorted(d.rglob('*')) if p.is_file()}


def m14_recipe():
    # 不 import M14（其 runtime 会改缓存路径）：解析 M14 common.py 的模块级赋值。
    tree = ast.parse(M14_INPUTS['common'].read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in RECIPE_NAMES:
                values[name] = eval(compile(ast.Expression(node.value), 'm14_common', 'eval'), {}, dict(values))
    return values


def m14_function_sources(path, names):
    text = path.read_text()
    found = {n.name: ast.get_source_segment(text, n) for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    return {name: found[name] for name in names}


# ---------------------------------------------------------------- dynamics
def _matrices():
    # v_k = dt·(L u)_k，p_k = p_0 + dt²·(M u)_k；L、M 为 50×49。
    k = np.arange(N)[:, None]
    i = np.arange(K)[None, :]
    return (i < k).astype(float), np.maximum(k - 1 - i, 0).astype(float)


L_MAT, M_MAT = _matrices()
W_TERMINAL = M_MAT[-1].copy()      # (48−i)，i=48 处为 0


def integrate(u, tf):
    """planner 的等式约束逐步展开（与 eq_constr 的运算顺序一致）：返回 50×2 位置与 50×2 速度。"""
    u = np.asarray(u, dtype=float).reshape(K, 2)
    dt = float(tf) / N
    p = np.empty((N, 2))
    v = np.empty((N, 2))
    p[0] = X0
    v[0] = 0.0
    for k in range(K):
        p[k + 1] = p[k] + dt * v[k]
        v[k + 1] = v[k] + dt * u[k]
    return p, v


def terminal_affine(u, tf):
    """终端状态的闭式（仿射）表达，用于测试与投影约束一致性。"""
    u = np.asarray(u, dtype=float).reshape(K, 2)
    dt = float(tf) / N
    return X0 + dt**2 * (W_TERMINAL @ u), dt * u.sum(axis=0)


def positions_to_u(xy, tf):
    """M14 common.reconstruct 的约定：v_k=(p_{k+1}−p_k)/dt（k≤48），v_49=0，u_k=(v_{k+1}−v_k)/dt（k≤48）。"""
    dt = float(tf) / N
    v = np.vstack((np.diff(xy, axis=0) / dt, np.zeros(2)))
    return np.diff(v, axis=0) / dt


def check(u, tf):
    """ETO 有效性中与动力学有关的全部条件（不含 ergodic 上界）。起点与逐步动力学由积分自动满足。"""
    u = np.asarray(u, dtype=float).reshape(K, 2)
    tf = float(tf)
    finite = bool(np.isfinite(u).all() and np.isfinite(tf))
    row = dict(tf=tf, finite=finite, tf_fail=bool(not finite or tf < TF_MIN))
    if not finite or tf <= 0:
        row.update(max_abs_u=np.nan, max_speed=np.nan, bounds_violation=np.nan, terminal_position_error=np.nan,
                   terminal_velocity_error=np.nan, terminal_error=np.nan, control_fail=True, speed_fail=True,
                   bounds_fail=True, terminal_fail=True, dyn_feasible=False)
        return row
    p, v = integrate(u, tf)
    speed2 = float(np.sum(v**2, axis=1).max())
    tp = float(np.abs(p[-1] - XF).max())
    tv = float(np.abs(v[-1]).max())
    bounds = float(max(0.0, -p.min(), p.max() - 1.0))
    max_u = float(np.abs(u).max())
    row.update(max_abs_u=max_u, max_speed=float(np.sqrt(speed2)), bounds_violation=bounds, terminal_position_error=tp,
               terminal_velocity_error=tv, terminal_error=max(tp, tv),
               control_fail=bool(max_u - 1.0 > INEQ_TOL), speed_fail=bool(speed2 - 1.0 > INEQ_TOL),
               bounds_fail=bool(bounds > INEQ_TOL), terminal_fail=bool(not max(tp, tv) < TERMINAL_TOL))
    row['dyn_feasible'] = not any(row[k] for k in ('tf_fail', 'control_fail', 'speed_fail', 'bounds_fail', 'terminal_fail'))
    return row


# ---------------------------------------------------------------- scaling (M14 conventions, u output)
def u_scaling(tf_train):
    # 全局线性映射到 [-1,1]：u 的物理范围就是 [-1,1]（恒等），tf 按 train 范围。采样器把 x0 估计裁剪到这一范围。
    low = np.r_[-np.ones(2 * K), tf_train.min()]
    high = np.r_[np.ones(2 * K), tf_train.max()]
    return dict(y_mean=(low + high) / 2, y_std=(high - low) / 2, lower_physical=low, upper_physical=high)


def condition_scaling(phi_k_train):
    # 与 M14 相同：φ_k 按维 z-score，只用 train；std 下限 1e-3。
    return dict(c_mean=phi_k_train.mean(axis=0), c_std=np.maximum(phi_k_train.std(axis=0), 1e-3))


def split_output(value):
    value = np.asarray(value, dtype=float)
    return value[:2 * K].reshape(K, 2), float(value[2 * K])
