# M19：ergodic guidance

M15–M18 的训练目标是 u 空间的均方误差，它并不直接衡量 ergodic metric E。M19 在**不重训**的前提下直接利用 E 的梯度，看它能否改善 u-diffusion，能否追上最近邻。结论见 [REPORT.md](REPORT.md)，自动生成的表见 [results/tables.md](results/tables.md)。不跑 ETO，不读 test。

## 方法

- **模型：** M17 的 `n480_r0_u8000`（宽度 256，训练 8000 次，权重只读），以及 480 个 φ 上的最近邻（规则同 M17）。
- **可微的 E**（`ergodic_torch.py`，torch float64）：u 做前向 Euler 积分得到 50 个节点的位置，再算 c_k，最后得到 E。basis 常数由 planner 导出。使用前，在 1280 条已存样本和 2080 条老师解上与 planner 的 `get_ck` + `ErgodicMetric` 对齐，要求误差 ≤ 1e-10（`results/alignment.json`）。
- **(a) 采样内 guidance：** 每个反向步，先把 x0 估计裁剪到物理范围，再做 u ← u − η_a ∇_u E，tf 固定，然后再裁剪一次，最后照常做 DDPM 更新。η_a = 0 时与 M15 的采样器逐位相同。
- **(b) 事后投影梯度下降：** 从投影后的 u 出发，迭代 K 步 u ← Proj(u − η_b ∇_u E)，Proj 是 M15 的全约束投影，tf 固定。返回起点和 K 步迭代中 E 最低的那一步。
- **格子：** D0 / Da / Db 是 diffusion，每个 φ 16 条；N0 / Nb 是最近邻，每个 φ 1 条。所有格子最后都做 M15 的全约束投影。
- **调参：** 沿 M14 一般 φ 的随机流再取 G_540–G_579（40 个），只计算 φ_k，不跑 ETO。η 的网格以这批 φ 上量出的梯度尺度为中心；K ∈ {5, 20, 50}。在这批 φ 上选 E 最低的参数，选定后在 val 上只评一次。
- **判读规则：** 运行前写入 `results/protocol.json`，由 `guidance.py` 自动判读。

## 文件

| 文件 | 作用 |
|---|---|
| `runtime.py` | 缓存放在本目录；把 `milestone_15_u_diffusion/` 加到 `sys.path` 以复用 M15 的模块 |
| `ergodic_torch.py` | 可微的 E |
| `guidance.py` | 各阶段：phik（erg）→ align → tune → val（ai）→ evaluate → report（erg） |
| `test_m19.py` | 位置与 Euler 积分一致；E 与 planner 一致；梯度与有限差分一致；η = 0 的采样器逐位复现已存样本；PGD 不会让 E 变差且结果可行 |
| `results/` | `tables.md`、`summary.json`、`tuning.json`、`alignment.json`、`reproduction.json`、`val_results.csv/json`、`figures/guidance.png`、`integrity.json` |
| `smoke/` | 运行检查，不作为结果 |

## 命令

```sh
/opt/miniconda3/envs/ai/bin/python -B milestone_19_ergodic_guidance/test_m19.py

# 已执行一次；各阶段有排他标记，再次执行会拒绝
nohup caffeinate -i /opt/miniconda3/envs/erg/bin/python -B milestone_19_ergodic_guidance/guidance.py --phase all > milestone_19_ergodic_guidance/run.log 2>&1 &

# 只从已存结果重建表格、图和判读
/opt/miniconda3/envs/erg/bin/python -B milestone_19_ergodic_guidance/guidance.py --phase report
```
