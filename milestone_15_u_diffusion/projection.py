"""固定 tf 下把 û 投影到 planner 的全部动力学约束（ai 环境，cvxpy + Clarabel）：

    min ‖u − û‖²   s.t.  |u_k| ≤ 1（逐分量），v_49 = 0，p_49 = (0.9,0.9)，0 ≤ p_k ≤ 1，‖v_k‖ ≤ 1   （k = 0…49）

v = dt·L u、p = p_0 + dt²·M u 对 u 线性，‖v_k‖≤1 是二阶锥，问题是凸 SOCP。dt 只以 1/dt、1/dt² 两个参数出现（DPP），
同一个问题对象复用于所有样本。若在采样的 tf 下不可行，按 c≥1 增大 tf（先倍增找可行上界，再二分），取可行的最小 c。

tf 可行性对 c 单调：若 (u, tf) 可行，则 (u/c², c·tf) 给出逐节点相同的位置、v/c 的速度和 u/c² 的控制，仍可行。
"""
from runtime import THREADS
import time
import numpy as np
import cvxpy as cp
from common import N, K, X0, XF, L_MAT, M_MAT, W_TERMINAL, CLARABEL_SETTINGS, ACCEPTED_STATUS, BISECTION, check


class Projector:
    def __init__(self):
        self.U = cp.Variable((K, 2))
        self.uhat = cp.Parameter((K, 2))
        self.inv_dt = cp.Parameter(nonneg=True)
        self.inv_dt2 = cp.Parameter(nonneg=True)
        velocity_over_dt = L_MAT @ self.U                    # v / dt
        position_over_dt2 = M_MAT @ self.U                   # (p − p_0) / dt²
        lower = -np.tile(X0, (N, 1))
        upper = 1 - np.tile(X0, (N, 1))
        constraints = [self.U <= 1, self.U >= -1,
                       cp.sum(self.U, axis=0) == 0,                              # v_49 = 0（dt>0）
                       W_TERMINAL @ self.U == (XF - X0) * self.inv_dt2,          # p_49 = XF
                       position_over_dt2 >= lower * self.inv_dt2,                # p ≥ 0
                       position_over_dt2 <= upper * self.inv_dt2,                # p ≤ 1
                       cp.norm(velocity_over_dt, 2, axis=1) <= self.inv_dt]      # ‖v_k‖ ≤ 1
        self.problem = cp.Problem(cp.Minimize(cp.sum_squares(self.U - self.uhat)), constraints)
        assert self.problem.is_dcp(dpp=True)

    def solve(self, uhat, tf):
        """单次求解；ok 要求求解状态可接受且独立积分检查通过。"""
        dt = float(tf) / N
        self.uhat.value = np.asarray(uhat, dtype=float).reshape(K, 2)
        self.inv_dt.value = 1.0 / dt
        self.inv_dt2.value = 1.0 / dt**2
        started = time.perf_counter()
        try:
            self.problem.solve(solver=cp.CLARABEL, **CLARABEL_SETTINGS)
            status = str(self.problem.status)
        except cp.error.SolverError:
            status = 'solver_error'
        seconds = time.perf_counter() - started
        u = None if self.U.value is None else np.array(self.U.value, dtype=float)
        ok = bool(status in ACCEPTED_STATUS and u is not None and check(u, tf)['dyn_feasible'])
        return ok, status, u, seconds

    def project(self, uhat, tf):
        """投影；不可行时以最小倍数 c 增大 tf。返回 dict（ok、factor、tf、u、状态、求解次数、秒）。"""
        tf = float(tf)
        ok, status, u, seconds = self.solve(uhat, tf)
        record = dict(initial_status=status, solves=1, seconds=seconds, bisection=False)
        if ok:
            return dict(record, ok=True, factor=1.0, tf=tf, u=u, final_status=status)
        record['bisection'] = True
        low, high, best = 1.0, None, None
        factor = 1.0
        while factor < BISECTION['max_factor']:
            factor = min(2 * factor, BISECTION['max_factor'])
            ok, status, u, s = self.solve(uhat, factor * tf)
            record['solves'] += 1
            record['seconds'] += s
            if ok:
                high, best = factor, (status, u)
                break
            low = factor
        if high is None:
            return dict(record, ok=False, factor=np.nan, tf=np.nan, u=None, final_status=status)
        while high - low > BISECTION['rel_tol'] * high:
            middle = (low + high) / 2
            ok, status, u, s = self.solve(uhat, middle * tf)
            record['solves'] += 1
            record['seconds'] += s
            if ok:
                high, best = middle, (status, u)
            else:
                low = middle
        return dict(record, ok=True, factor=high, tf=high * tf, u=best[1], final_status=best[0])


def minimum_tf(projector, low, high, rel_tol=1e-6):
    """约束集合非空的最小 tf（与 û 无关）。要求 low 不可行、high 可行；返回 (tf_min 上界, low 端, 求解次数)。"""
    zero = np.zeros((K, 2))
    assert not projector.solve(zero, low)[0], 'lower bracket is feasible'
    assert projector.solve(zero, high)[0], 'upper bracket is infeasible'
    solves = 2
    while high - low > rel_tol * high:
        middle = (low + high) / 2
        solves += 1
        if projector.solve(zero, middle)[0]:
            high = middle
        else:
            low = middle
    return high, low, solves
