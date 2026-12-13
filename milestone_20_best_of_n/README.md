# M20：best-of-N

M19 中，对 diffusion 样本做事后修正后，E 与最近邻已经分不出高下，而同样的修正用在最近邻上效果更好。diffusion 剩下的长处是：每个 φ 能给出多条不同的可行轨迹，包括不同的访问顺序。

M20 检验这种多样性在 best-of-N 下是否有价值。每个 val φ 给两种方法各 16 个候选，都按 M19 的方法修正，然后各取 E 最低的一条来比较：
- **Db：** M19 已有的 16 条 diffusion 样本。
- **kNN：** 训练集中离该 φ 最近的 16 个 φ 的老师解。

结论见 [REPORT.md](REPORT.md)，自动生成的表见 [results/tables.md](results/tables.md)。不重训、不跑 ETO、不读 test。

## 设计

- **Db：** 直接用 M19 的 16 条 diffusion + (b) 样本（η_b 用 M19 为 diffusion 选定的值，K = 50，取 E 最低的一步），不再计算。
- **kNN：** 按 M17 的规则（Λ 加权的 φ_k 距离），取最近的 16 个不同的 train φ（共 480 个）。每个 φ 取 tf 最短的那条老师解；tf 相同时取行号最小的。然后做与 M19 Nb 相同的修正：η_b 用 M19 为最近邻选定的值，K = 50。按这个规则，第 1 个邻居就是 M19 的最近邻。
- **best-of-N：** N ∈ {1, 2, 4, 8, 16}。diffusion 取 sample_id 0 到 N−1，kNN 取距离最近的前 N 个；在其中选 planner E 最低的一条。
- **主比较与判读：** 比较 N = 16 时的 Db-best − kNN-best，在 40 个 val φ 上配对做 bootstrap，求 95% 区间。判读规则在运行前写入 `results/protocol.json`：

  | 区间 | 判读 |
  |---|---|
  | 不含 0，且 Db-best 更低 | 多样性有价值 |
  | 含 0 | 无差别 |
  | 不含 0，且 kNN-best 更低 | 该设定下查表 + 优化已足够 |

- **复现门槛：** kNN 第 1 个邻居的起点必须与 M19 的 N0 相同；修正后每个 φ 的 planner E 必须与 M19 的 Nb 逐条相同。

## 文件与命令

| 文件 | 作用 |
|---|---|
| `runtime.py` | 把 M15、M19 的目录加到 `sys.path`，复用 M15 的投影和 M19 的 torch 版 E；M19 的 `guidance.py` 按路径只读导入 |
| `bestofn.py` | 各阶段：run（ai 环境）→ evaluate → report（erg 环境） |
| `test_m20.py` | 检查第 1 个邻居与 M17 最近邻、M19 N0 一致；检查 16 个邻居是不同的 φ、按距离排序，且每个取的都是 tf 最短的解 |
| `results/` | `tables.md`、`summary.json`、`best_of_n.csv`、`diversity.csv`、`knn_candidates.csv/npz`、`knn_results.json`、`figures/best_of_n.png`、`integrity.json` |

```sh
/opt/miniconda3/envs/ai/bin/python -B milestone_20_best_of_n/test_m20.py
# 已执行一次；再次执行会拒绝
nohup caffeinate -i /opt/miniconda3/envs/erg/bin/python -B milestone_20_best_of_n/bestofn.py --phase all > milestone_20_best_of_n/run.log 2>&1 &
/opt/miniconda3/envs/erg/bin/python -B milestone_20_best_of_n/bestofn.py --phase report   # 只从已存结果重建
```
