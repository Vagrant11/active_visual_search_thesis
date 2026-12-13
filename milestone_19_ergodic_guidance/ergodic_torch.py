"""可微的 ergodic metric（torch，float64），与 planner 的 get_ck + ErgodicMetric 对齐。

  u（49×2）→ 前向 Euler（dt = tf/N，p_0 = (0.1,0.1)，v_0 = 0）→ 50 个节点位置 p_k
  c_k = (1/N) Σ_节点 Π_d cos(k_d·x_d) / h_k      （planner get_ck：Σ fk / hk · dt/tf，dt/tf = 1/N；k 已含 π）
  E   = Σ_k λ_k (c_k − φ_k)²                       （ErgodicMetric）
k、h_k、λ_k 由 erg 环境从 planner 的 BasisFunc([8,8]) / ErgodicMetric 导出到 basis.npz，不在此重算。
位置用 p = p_0 + dt²·(M u)（M15 common.M_MAT），与逐步积分在 1e-16 量级一致。
"""
import numpy as np
import torch
from common import N, K, X0, M_MAT


class TorchErgodic:
    def __init__(self, basis):
        self.k = torch.tensor(basis['k_list'], dtype=torch.float64)       # 64×2
        self.hk = torch.tensor(basis['hk_list'], dtype=torch.float64)     # 64
        self.lamk = torch.tensor(basis['lamk'], dtype=torch.float64)      # 64
        self.M = torch.tensor(M_MAT, dtype=torch.float64)                 # 50×49
        self.x0 = torch.tensor(X0, dtype=torch.float64)

    def positions(self, u, tf):
        # u: (49,2) tensor；tf: 标量（float 或 0 维 tensor）
        dt = tf / N
        return self.x0 + dt**2 * (self.M @ u)

    def from_positions(self, xy, phi_k):
        fk = torch.prod(torch.cos(xy[:, None, :] * self.k[None, :, :]), dim=-1)   # 50×64
        ck = fk.sum(dim=0) / self.hk / N
        return torch.sum(self.lamk * (ck - phi_k)**2)

    def __call__(self, u, tf, phi_k):
        return self.from_positions(self.positions(u, tf), phi_k)

    def value(self, u, tf, phi_k):
        u = torch.as_tensor(np.asarray(u, dtype=float).reshape(K, 2), dtype=torch.float64)
        return float(self(u, float(tf), torch.as_tensor(np.asarray(phi_k, dtype=float))))

    def value_and_grad(self, u, tf, phi_k):
        # 返回 (E, ∂E/∂u)，tf 固定。采样在 torch.inference_mode 中进行，这里临时恢复求导。
        with torch.inference_mode(False), torch.enable_grad():
            u = torch.tensor(np.asarray(u, dtype=float).reshape(K, 2), dtype=torch.float64, requires_grad=True)
            e = self(u, float(tf), torch.tensor(np.asarray(phi_k, dtype=float)))
            e.backward()
            return float(e.detach()), u.grad.numpy().copy()
