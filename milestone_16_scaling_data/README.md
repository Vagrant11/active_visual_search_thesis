# M16：data scaling 用的新增 ETO 老师数据

为 data scaling 实验新造 240 个双峰 train φ（G_300–G_539），每个 φ 用 4 个初猜求解 ETO，共 960 次。

- **φ 的来源：** 接着 M14 一般 φ 的中心随机流（seed 2026102941，拒绝抽样）往后取。M14 的设计是前缀稳定的，第 i 个 φ 只取决于 seed 和 i。新 φ 全部作为 train，M14 的 train/val/test 和对称 φ 都不变。
- **求解：** 与 M14 完全相同。用未修改的 `milestone_3.planner.plan`，4 个共享的 Bezier 初猜 {0, 1, 4, 5}；每次求解是一个独立的单线程进程，只解一次、不重试，失败照实保留。

结果见 [data/REPORT.md](data/REPORT.md) 和 [REPORT.md](REPORT.md)。

## 跑之前的检查

| 检查 | 文件 | 内容 |
|---|---|---|
| 设计一致 | `check.json` | `design(300)` 与 M14 manifest 完全相同；前 300 个一般 φ 的中心逐位一致；初猜与 M14 冻结的一致；G_000 的 φ_k 逐位复现；新 φ 在范围内、峰距 ≥ 0.52、不与已有 φ 重复 |
| 距离预检 | `distance_precheck.json` | 不求解：val φ 到最近 train φ 的 z 距离（M15 的 z-score），240 个 train φ 对比 480 个 |
| 求解复现 | `reproduction.json` | 用本目录的代码重解 M14 的 G_000 init 0/1，与 M14 已存解逐位相同 |
| smoke | `smoke/` | G_300、G_301 × 4 次求解；正式运行后与 `data/` 中相同的 8 次逐位比较 |

## 文件

| 文件 | 作用 |
|---|---|
| `runtime.py` | 与 M14 相同的线程和 XLA 单线程设置（保证可复现），缓存放在本目录 |
| `common.py` | IO、`reconstruct`、`constraint_metrics` 从 M14 逐字复制；完整性清单 |
| `generate.py` | `design`、`worker`、`collect`、`verify`、`report` 等 10 个函数从 M14 `generate_bimodal.py` 逐字复制；`run_one`、`run`、`prepare`、`compare_smoke` 只改脚本路径、输出目录和 φ 列表；`check`、`reproduce`、`distance_precheck` 为新增 |
| `test_m16.py` | 逐字复制、`design(300)` 复现 M14 manifest、新 φ 的性质 |
| `data/` | 正式结果：`dataset.npz`（与 M14 相同格式，只有 train 行）、`runs.csv`、`per_phi.csv`、`summary.json`、`verification.json`、`smoke_comparison.json`、`integrity.json`、`attempts/` |

## 命令

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_16_scaling_data/test_m16.py
/opt/miniconda3/envs/erg/bin/python -B milestone_16_scaling_data/generate.py --phase check
/opt/miniconda3/envs/erg/bin/python -B milestone_16_scaling_data/generate.py --phase reproduce
/opt/miniconda3/envs/erg/bin/python -B milestone_16_scaling_data/generate.py --phase smoke --confirm --workers 7
# 已执行一次（约 45 分钟）；中断后重新执行会续跑：已完成的不重解，中断的记为失败
nohup caffeinate -i /opt/miniconda3/envs/erg/bin/python -B milestone_16_scaling_data/generate.py --phase run --confirm --workers 7 > milestone_16_scaling_data/run.log 2>&1 &
```

解释器路径可以用 `M16_ERG_PYTHON` 覆盖。
