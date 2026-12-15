# M22：复杂度可调的 φ 族与老师数据（试点）

M21 中，diffusion 赢的少数 φ 都是检索找不到相似训练数据的那些。M22 要建一个复杂度可调的 φ 族，用来检验"在检索失效的地方，学习更有用"。复杂度用峰数 K 表示。

结论见 [REPORT.md](REPORT.md)。已完成阶段 0（零计算预检）、阶段 1（试点）和正式运行（4 × 560 个 φ × 4 个初猜，共 8960 次求解，全部有效）。

新数据集自带 train / val / test；M14 的 test 不读，本数据集的 test 留到最终方法确定后才用。

## 设计

- **φ 族（`family.py`）：**
  - **峰数与随机流：** K ∈ {1, 2, 3, 4}，每个 K 用一条独立的随机流，seed 为 2026121601–04。随机流是前缀稳定的：以后加 φ，已有的 φ 不变。
  - **每个峰：** 中心在 [0.15, 0.85]² 内均匀抽取；σ 在 [0.07, 0.18] 内均匀抽取。
  - **权重：** w = 0.1 + (1 − 0.1K)·d，其中 d ~ Dirichlet(1_K)。
  - **密度：** 沿用 M14/M10 的峰高权重写法：Σ w_j·exp(−d²/2σ_j²) + 0.03，再归一化。峰可以重叠。
- **划分（按序号）：** 0–479 为 train，480–519 为 val，520–559 为 test；以后新增的序号 ≥ 560 全部归 train。
- **ETO：** 与 M14 完全相同：planner 不改，4 个共享的 Bezier 初猜，每次只解一次、不重试，失败照实保留。
- **"不同的解"的判定：** 把 M13 的访问顺序推广到 K 个峰。
  - **半径：** 第 j 个峰的进入半径主结果取 r = σ_j，另外报告 0.5σ_j 和 1.5σ_j 的结果。
  - **顺序：** 按各峰首次进入的时刻排序。
  - **并列与未访问：** 同一时刻进入多个重叠的峰记为并列；从未进入的峰单独计数。
  - **L2 距离：** 轨迹之间的 L2 距离只做描述性统计。
- **worker：** 改写自 M14 的 `generate_bimodal.py`。求解路径不变，只换了密度和分析两段。复现门槛要求它重解 M14 的 G_000 init 0/1 时与 M14 逐位相同。

## 文件与命令

| 文件 | 作用 |
|---|---|
| `family.py` | φ 族、密度、访问顺序分类、轨迹 L2 距离 |
| `generate.py` | 各阶段：precheck、reproduce、smoke、pilot、report |
| `common.py` | 从 M16 复制（其中 IO 和约束检查是逐字复制自 M14） |
| `test_m22.py` | 逐字复制、权重下限、前缀稳定、按序号划分、与 M13 的密度一致、访问顺序（含并列和未访问） |
| `precheck/` | 阶段 0：`precheck.json`、`tables.md`、`integrity.json` |
| `reproduction.json`、`reproduction/` | 复现门槛 |
| `smoke/` | K4_000 × 4 次求解（不作为结果） |
| `data/` | 全部 2240 个 φ 的冻结输入与 8960 次求解（`attempts/`）、`dataset.npz`、`runs.csv`、`verification.json`、`integrity.json`；试点汇总 `pilot_tables.md`、`pilot_summary.json`；全量汇总 `full_tables.md`、`full_summary.json`（只用 train 与 val） |

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_22_complex_phi/test_m22.py
/opt/miniconda3/envs/erg/bin/python -B milestone_22_complex_phi/generate.py --phase precheck
/opt/miniconda3/envs/erg/bin/python -B milestone_22_complex_phi/generate.py --phase reproduce
/opt/miniconda3/envs/erg/bin/python -B milestone_22_complex_phi/generate.py --phase smoke --confirm --workers 4
nohup caffeinate -i /opt/miniconda3/envs/erg/bin/python -B milestone_22_complex_phi/generate.py --phase pilot --confirm --workers 7 > milestone_22_complex_phi/pilot.log 2>&1 &
# 正式运行（已执行一次，约 4 小时；续用 data/，已完成的尝试跳过，中断的记为失败、不重试）
nohup caffeinate -i /opt/miniconda3/envs/erg/bin/python -B milestone_22_complex_phi/generate.py --phase full --confirm --workers 7 > milestone_22_complex_phi/full.log 2>&1 &
/opt/miniconda3/envs/erg/bin/python -B milestone_22_complex_phi/generate.py --phase full_report   # 全量汇总（train + val）
```
