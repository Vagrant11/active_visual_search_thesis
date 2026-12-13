# M17：data scaling

研究问题：训练用的 φ 数量怎样影响 M15 的 u-diffusion + 投影在 val 上的 E？它和最近邻的差距、它自己在 train 和 val 之间的差距，会不会随数据增多而缩小？

结论见 [REPORT.md](REPORT.md)，自动生成的表见 [results/tables.md](results/tables.md)。只用 train 和 val；test 不读取；不跑 ETO。

## 设计

- **数据：** M14 的 240 个 train φ（u 是 ETO 保存的 u_0…u_48，经 M15 的 `train_val_u.npz`）加 M16 的 240 个新 train φ，每个 φ 有 4 条老师解。
- **规模：** 60 / 120 / 240 / 480 个 φ，每个规模 3 次重复（r = 0, 1, 2）。
  - 60 和 120：每次用 `default_rng(20261217 + r)` 把 M14 的 240 个 φ 打乱，取前 60 或 120 个。同一次重复内，60 个 φ 是 120 个的子集。
  - 240 和 480：数据固定，只换训练 seed。
  - 所有规模的 r 都会改变训练 seed：网络初始化用 `SEED + 1000r`，取 batch 的随机流用 `DIFFUSION_RNG + 1000r`。
  - 另外，480 个 φ 在 r = 0 时加跑一次 16000 次更新。共 13 个模型。
- **配方：** 与 M15 完全相同。`common`、`students_u`、`projection` 直接从 `milestone_15_u_diffusion/` 导入，没有复制。主实验固定 8000 次更新。φ_k 的 z-score 和 tf 的缩放范围只用每个模型自己的训练行拟合。
- **复现门槛：** r = 0、240 个 φ 的模型用的是 M15 原来的 seed 和数据顺序，必须与 M15 逐位相同：权重、640 条 val 样本，以及每条样本的 E。它第一个运行，不一致就停止。
- **评测：**
  - 40 个 val φ × 16 条样本。采样 seed 规则与 M15 相同，所有模型共用同一组采样噪声。
  - 投影和评测与 M15 相同。
  - **train 诊断：** 每个模型从自己的训练 φ 里随机抽 40 个（`default_rng(20261218 + 1000r + size)`），每个采 16 条。
  - **最近邻对照：** 每个模型在自己的训练行中按 M14 的规则选一条老师解：Λ 加权距离；并列时取 tf 最短的，再并列取行号最小的。

## 文件

| 文件 | 作用 |
|---|---|
| `runtime.py` | 缓存放在本目录；把 `milestone_15_u_diffusion/` 加到 `sys.path` 以复用 M15 的模块 |
| `scaling.py` | prepare → run（ai 环境）→ evaluate → report（erg 环境） |
| `results/` | `tables.md`、`per_model.csv`、`per_size.csv`、`summary.json`、`figures/scaling.png`、`models.json`、`protocol.json`、`integrity.json`；每个模型一个子目录（权重、缩放参数、样本、评测结果） |
| `smoke/` | 运行检查：n60 和 n480，各 200 次更新，3 个 val φ × 2 条。不作为结果 |

## 命令

```sh
# 已执行一次；各阶段和每个模型目录都有排他标记，再次执行会拒绝
nohup caffeinate -i /opt/miniconda3/envs/erg/bin/python -B milestone_17_data_scaling/scaling.py --phase all > milestone_17_data_scaling/run.log 2>&1 &

# 只从已存结果重建表格和图
/opt/miniconda3/envs/erg/bin/python -B milestone_17_data_scaling/scaling.py --phase report
```
