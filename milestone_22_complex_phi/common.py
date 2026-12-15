"""M22 共用（复制自 M16 common.py）。VERBATIM 中的函数与常量从 milestone_14_imitation/common.py 逐字复制（test_m22.py 检查）；
其余为 M22 自己的路径与完整性清单（本目录以外的全部 milestone 与 external）。"""
from runtime import HERE, ROOT, THREADS
import csv
import hashlib
import json
import os
import numpy as np

ERG = os.environ.get('M22_ERG_PYTHON', '/opt/miniconda3/envs/erg/bin/python')
M14 = ROOT / 'milestone_14_imitation'
VERBATIM = ('write_json', 'read_json', 'write_csv', 'load_npz', 'sha256', 'reconstruct', 'constraint_metrics')
VERBATIM_CONSTANTS = ('N', 'START', 'END', 'EQ_TOL', 'INEQ_TOL', 'GAMMA')

N = 50
START = np.array([0.1, 0.1])
END = np.array([0.9, 0.9])
EQ_TOL = 1e-5                                  # milestone_3/planner.py:91 等式容差
INEQ_TOL = 1e-6                                # 不等式容差
GAMMA = 0.05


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


def inventory():
    # 本目录以外全部 milestone 与 external 的文件大小/修改时间。
    dirs = [d for d in sorted(ROOT.glob('milestone_*')) if d.is_dir() and d != HERE] + [ROOT / 'external']
    return {str(p.relative_to(ROOT)): [p.stat().st_size, p.stat().st_mtime_ns]
            for d in dirs for p in sorted(d.rglob('*')) if p.is_file()}
