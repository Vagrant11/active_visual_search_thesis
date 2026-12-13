# M15：输出控制量的 diffusion + 投影

目标只有一个：让 diffusion 生成的轨迹满足 ETO 的全部动力学约束。数据、条件、网络与训练配方全部沿用 M14 双峰实验，只把输出从 50 个节点的位置换成控制量 u_0…u_48 和 tf；采样后在固定 tf 下做凸投影。只用 val；test 不读取。结论见 [REPORT.md](REPORT.md)。

## 离散化与投影

ETO 用上游 `DoubleIntegrator`、N=50、dt=tf/N 的前向 Euler（`p_{k+1}=p_k+dt·v_k`，`v_{k+1}=v_k+dt·u_k`），起终点速度为零。固定 tf 时，终端状态对 u 是仿射的，所以投影

```text
min ‖u − û‖²  s.t.  |u_k| ≤ 1，v_49 = 0，p_49 = (0.9, 0.9)，0 ≤ p_k ≤ 1，‖v_k‖ ≤ 1
```

是凸 SOCP（cvxpy 1.7.5 + Clarabel）。如果在采样的 tf 下不可行，就以最小倍数增大 tf（先倍增，再二分到相对 1e-6）。

## 文件

| 文件 | 作用 |
|---|---|
| `runtime.py` | 缓存放在本目录、不写字节码、线程数（`M15_THREADS`，默认 4） |
| `common.py` | 路径、IO、离散动力学（`integrate`、`terminal_affine`、`positions_to_u`）、可行性检查 `check`、M14 配方核对 |
| `students_u.py` | torch 部分：`configure`/`schedule`/`time_embedding`/`mlp` 从 M14 逐字复制（有测试）；训练与采样只改输出维度 |
| `projection.py` | `Projector`（参数化 SOCP，复用于所有样本）、tf 二分、`minimum_tf` |
| `pipeline.py` | prepare → train → project（ai 环境）→ evaluate → report（erg 环境） |
| `test_m15.py` | 配方/逐字复制、终端仿射、老师往返、时间缩放单调、投影与二分的单元测试 |
| `results/` | 正式结果：`tables.md`、`summary.csv/json`、`val_results.csv/json`、`modes.csv`、`figures/`、`protocol.json`、`conversion.json`、`integrity.json` |
| `smoke/` | 运行检查（200 更新、3 个 φ × 2 条），不作为结果 |
| `diagnose_train.py` | 诊断：同一模型在 40 个随机 train φ 上采样、投影、评测，与 val 并列，用于区分泛化差距和模型本身的限制 |
| `train_diagnosis/` | 诊断结果：`tables.md`、`summary.csv/json`、`bootstrap.json`、`train_results.csv/json`、`figures/per_phi_E.png`、`protocol.json`、`integrity.json` |
| `train_diagnosis_smoke/` | 诊断的运行检查（2 个 φ × 2 条），不作为结果 |
| `distance_analysis.py` | 零计算分析：val φ 到最近 train φ 的距离与 E 的 Spearman 相关；E 最差 5 个 φ 的几何特征与图 |
| `distance_analysis/` | 距离分析结果：`tables.md`、`correlations.csv`、`per_phi.csv`、`results.json`、`figures/`、`protocol.json` |
| `timing_analysis.py` | 零计算机制分析：按弧长拆成路径和时间分配，与同访问顺序的老师互换，Shapley 分解形状和时间的贡献 |
| `timing_analysis/` | 机制分析结果：`tables.md`、`per_sample.csv`、`per_phi.csv`、`summary.json`、`figures/`、`protocol.json` |

## 命令

```sh
# 单元测试（ai 环境：numpy + torch + cvxpy）
/opt/miniconda3/envs/ai/bin/python -B milestone_15_u_diffusion/test_m15.py

# 完整流程（已执行一次；各阶段有排他标记，再次执行会拒绝）
/opt/miniconda3/envs/erg/bin/python -B milestone_15_u_diffusion/pipeline.py --phase all

# 只从已存结果重建表格和图
/opt/miniconda3/envs/erg/bin/python -B milestone_15_u_diffusion/pipeline.py --phase report

# train φ 诊断（已执行一次；sample 在 ai 环境，evaluate 在 erg 环境）
/opt/miniconda3/envs/erg/bin/python -B milestone_15_u_diffusion/diagnose_train.py --phase all

# 零计算距离分析（只读已存结果，erg 环境，几秒）
/opt/miniconda3/envs/erg/bin/python -B milestone_15_u_diffusion/distance_analysis.py

# 零计算机制分析：形状 vs 时间分配（只读已存结果，erg 环境，约 1 分钟）
/opt/miniconda3/envs/erg/bin/python -B milestone_15_u_diffusion/timing_analysis.py
```

`--phase all` 在 ai 环境中运行 prepare/train/project，在 erg 环境中运行 evaluate/report。解释器路径可以用 `M15_AI_PYTHON`、`M15_ERG_PYTHON` 覆盖。ai 环境需要 cvxpy 1.7.5（见仓库根目录的 `environment-ai.yml`）。

M14 只读：数据和样本从 `milestone_14_imitation/bimodal_students/` 读取，sha256 记录在 `results/m14_inputs.json`；其他 milestone 与 `external/` 的大小/修改时间前后对照，记录在 `protected_before.json` 和 `integrity.json`。
