# M21：固定时长的公平对照

M20 中，kNN-best 选中的轨迹比老师平均长 3.4%，Db-best 只长 0.2%。tf 越长，在 |u| ≤ 1 下可行的轨迹越多，所以那次比较对两种方法并不公平。M21 给每个 val φ 统一一个时长 T，再比较三种候选来源，为 M15–M20 收尾。结论见 [REPORT.md](REPORT.md)，自动生成的表见 [results/tables.md](results/tables.md)。不重训、不跑 ETO、不读 test。

## 设计

- **时长 T：**
  - **主设定：** T = 该 φ 有效老师解中最短的 tf。ETO 正是在这个时长下给出 E = 0.05 的时间最优解，所以 E ≤ 0.05 就相当于在同样时长下追平了老师。
  - **敏感性（只作参照）：** T = train 中最大的 tf，6.971 s。
- **候选（每个 φ、每种来源各 16 条）：**
  - **Diffusion：** 用 M17 `n480_r{0,1,2}_u8000` 已存的原始样本，三个 seed 分开计算。
  - **Prior-kNN：** 规则与 M20 相同，取 φ 距离最近的 16 个 train φ，每个取 tf 最短的老师解。
  - **TrajRet：** 用 planner 的 `get_ck`，由 1920 条老师轨迹的节点算出 c_k，再对目标 φ 求 E，取 E 最小的 16 条。
- **统一到 T：** 节点位置保持不变，令 u′ = u·(tf/T)²。然后在 T 下做 M15 的全约束投影，再做 M19 的 (b) PGD（取 E 最低的一步）。
  - **步长 η：** diffusion 沿用 M19 为它选的 2.02；kNN 和 TrajRet 沿用 M19 为最近邻选的 11.1。
  - **步数 K：** 主结果用 K = 50；K = 100 是次要结果，事先登记，不用来下结论。
  - **次要检查：** 所有来源统一用 η = 2.02 跑一次，再统一用 η = 11.1 跑一次，看三种来源的排序是否和主结果一致。
- **复现门槛：** 让 T 取候选自身的 tf，缩放系数就是 1.0。这时 kNN 第 1 个邻居的结果必须与 M19 的 Nb 一致（planner E 误差 ≤ 1e-12）。
- **判读规则：** 运行前写入 `results/protocol.json`，由 `fixedT.py` 自动判读。

## 文件与命令

| 文件 | 作用 |
|---|---|
| `runtime.py` | 把 M15、M19 的目录加到 `sys.path`，复用 M15 的投影和 M19 的 torch E；M20 的 `bestofn.py` 按路径只读导入，用于找最近邻 |
| `fixedT.py` | prep（erg）→ run（ai，6 个进程并行，每个 torch 1 线程）→ evaluate → report（erg） |
| `test_m21.py` | 缩放后位置不变、速度按 tf/T 缩放；系数为 1 时 u 逐位不变；在最短老师 tf 下投影可行；检索 E 与 torch E 一致 |
| `results/` | `tables.md`、`summary.json`、`best_of_n.csv`、`per_phi_wins.csv`、`candidates.json`、`run.json`、各条件的结果文件、`figures/fixed_T.png`、`integrity.json` |

```sh
/opt/miniconda3/envs/ai/bin/python -B milestone_21_fixed_T/test_m21.py
# 已执行一次；再次执行会拒绝
nohup caffeinate -i /opt/miniconda3/envs/erg/bin/python -B milestone_21_fixed_T/fixedT.py --phase all > milestone_21_fixed_T/run.log 2>&1 &
/opt/miniconda3/envs/erg/bin/python -B milestone_21_fixed_T/fixedT.py --phase report   # 只从已存结果重建
```
