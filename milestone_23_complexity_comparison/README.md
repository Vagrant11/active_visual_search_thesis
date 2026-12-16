# M23：学习 vs 检索 vs 纯优化，随 φ 复杂度的变化

本里程碑在 M22 的复杂度分级 φ 族上（K = 1–4 个峰），比较五类候选来源，看哪一类得到的 E 最低，以及排序是否随复杂度改变。结论见 [REPORT.md](REPORT.md)，自动生成的表见 [results/tables.md](results/tables.md)。

不读 test，不跑 ETO。prep 阶段就把 M22 的 test 行丢弃，之后的各阶段都会断言数据里没有 test 行。

## 设计

- **对比方式：** 每个 K 分开训练、分开评测，每个 K 用 40 个 val φ。每个 val φ 的时长统一为 T，取该 φ 用时最短的那条老师解的 tf。
- **方法：**

  | 方法 | 候选数 / φ | 说明 |
  |---|---:|---|
  | ETO 老师（参照） | 1 | 用时最短的那条老师解 |
  | 默认初猜 + PGD | 16 | ETO 的 4 条 Bezier，加 12 条新 Bezier（M13 的生成规则，seed 2026121701） |
  | Prior-kNN | 16 | 按 Λ 距离最近的 16 个 train φ，各取 tf 最短的老师解 |
  | TrajRet | 16 | 按目标 φ 的 E 检索出的 16 条老师轨迹 |
  | MSE 回归 | 1 × 3 个 seed | 3×283 的 MLP，参数量与 diffusion 对齐 |
  | Diffusion | 16 × 3 个 seed | M17 的配方 |

- **统一后处理（同 M21）：**
  1. 保持节点位置不变，把 u 按 (tf/T)² 缩放到 T。
  2. 在 T 下做全约束投影。
  3. 做 PGD，K = 50，取 E 最低的一步。

  学习类方法的 η = 2.02，老师类方法和默认初猜的 η = 11.1。另外做两组次要检查：所有方法统一用 η = 2.02 跑一次，再统一用 11.1 跑一次，只看排序是否与主结果一致。
- **复现门槛：** 整套流程先用在 M17 的数据上，三级核对都通过才继续，否则停止：
  1. 重新训练出的权重和采出的样本与 M17 逐位相同。
  2. 修正后的候选与 M21 逐位相同。
  3. 每个 φ 的 best planner E 与 M21 一致。
- **判读规则：** 共四条（交叉、趋势、纯优化、多模态），外加一条 seed 敏感性检查。全部在运行前写入 `results/protocol.json`，运行后由 `comparison.py` 自动判读。

## 文件与命令

| 文件 | 作用 |
|---|---|
| `runtime.py` | 把 M15 和 M19 的目录加到 `sys.path`，复用其中的模块 |
| `comparison.py` | 五个阶段：prep（erg）→ train（ai）→ post（ai，6 个进程）→ evaluate → report（erg） |
| `test_m23.py` | Bezier 生成器用 M13 的 seed 能逐位复现 M13；默认初猜集合正确；回归网络的参数量与 diffusion 对齐 |
| `results/` | `tables.md`、`summary.json`、`summary.csv`、`figures/complexity.png`、`protocol.json`、`gate.json`、`train.json`、`post.json`、各条件的结果文件、`integrity.json` |
| `smoke/` | 每个 K 取 2 个 φ 的运行检查（复现门槛是完整执行的），不作为结果 |

```sh
/opt/miniconda3/envs/ai/bin/python -B milestone_23_complexity_comparison/test_m23.py
# 已执行一次（约 1.2 小时）；各阶段有排他标记，再次执行会拒绝
nohup caffeinate -i /opt/miniconda3/envs/erg/bin/python -B milestone_23_complexity_comparison/comparison.py --phase all > milestone_23_complexity_comparison/run.log 2>&1 &
/opt/miniconda3/envs/erg/bin/python -B milestone_23_complexity_comparison/comparison.py --phase report   # 只从已存结果重建
```
