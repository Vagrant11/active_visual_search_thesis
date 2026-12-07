# 初始猜测敏感度实验

场景 `cx0.25_cy0.25_layoutB`；oracle；γ=0.05。

Baseline 精确复现检查通过。10 个随机初猜各运行一次：10/10 有效；未重试。

## 固定设置与初猜

seed 0–9；偶数为 lower_right，奇数为 upper_left。两中间路点各坐标独立加 Uniform(-0.10,+0.10)；不裁剪、不避障修正、不重采样。
起终点、50 个节点、全零初始速度与控制、tf 初猜及所有求解设置均保留原 planner 值。baseline 不进入以下随机运行统计。

## 检测时间口径

主指标复用 first_seen_grid 与 weighted_detection_stats，权重为冻结 oracle。
tf 列：把评测 Environment 的 budget 设为各自 tf，观察 0,0.05,...<tf，并追加精确 tf 端点。
15s 列：原冻结环境的 15 s 预算，包含该端点；到达终点后仍原地扫描。
两种 cutoff 均为独立完整重放，不通过截断保存的 15s first_seen 近似 tf。无检测质量时条件时间为空；invalid 不进入搜索指标。

## 有效随机运行的范围与标准差

标准差为这组有效运行的描述性总体标准差（ddof=0），不是总体推断；每个指标单独报告可用 n。

| Metric | n | Min | Max | Std (ddof=0) |
|---|---:|---:|---:|---:|
| tf | 10 | 4.37536600303 | 6.92787920635 | 1.24946610143 |
| ergodicity | 10 | 0.0500000000008 | 0.0500000000129 | 3.62351632574e-12 |
| detection_probability_tf | 10 | 0.792722783519 | 0.897072881968 | 0.0373943144384 |
| weighted_mean_t_find_tf | 10 | 0.821491412565 | 1.19862775001 | 0.148768178221 |
| detection_probability_15s | 10 | 0.804770307314 | 0.908973447838 | 0.0373108983407 |
| weighted_mean_t_find_15s | 10 | 0.889458610955 | 1.29861647183 | 0.164336700528 |

## 初猜与最终绕行侧别

侧别按轨迹与过障碍中心的截线 x+y=cx+cy（本场景 x+y=1）的所有线段交点定义：x>cx 为 lower_right；x<cx 为 upper_left。
存在两侧交点时标记 mixed；穿中心标记 through_center；不强行归为某一侧。每次运行的 route_side.json 保留交点坐标。
初猜碰撞分别检查真实矩形和含 clearance 的保守碰撞圆；越界检查整个折线的端点坐标，未进行修正。

| Seed | 初猜组 | 穿矩形 | 穿碰撞圆 | 越界 | Valid | 最终侧别 |
|---:|---|---|---|---|---|---|
| 0 | lower_right | False | False | False | True | mixed |
| 1 | upper_left | False | False | False | True | upper_left |
| 2 | lower_right | False | False | False | True | lower_right |
| 3 | upper_left | False | False | False | True | mixed |
| 4 | lower_right | False | False | False | True | lower_right |
| 5 | upper_left | False | False | False | True | mixed |
| 6 | lower_right | False | False | False | True | mixed |
| 7 | upper_left | False | False | False | True | mixed |
| 8 | lower_right | False | False | False | True | mixed |
| 9 | upper_left | False | False | False | True | upper_left |

## 两两平均距离

d(i,j)=mean_k ||xy_i[k]-xy_j[k]||，对齐相同节点 k，即归一化时刻 k/N；不代表相同物理时刻。单位为 workspace units。
分组按初猜组定义；初猜距离包含所有有初猜的运行，最终距离仅包含双方均有效的配对。未定义值留空。

| Group | 初猜配对 n | 初猜平均距离 | 有效最终配对 n | 最终平均距离 |
|---|---:|---:|---:|---:|
| all | 45 | 0.203553592338 | 45 | 0.182189360509 |
| within_all | 20 | 0.0690661498763 | 20 | 0.167704470275 |
| within_lower_right | 10 | 0.073896699728 | 10 | 0.170091058243 |
| within_upper_left | 10 | 0.0642356000245 | 10 | 0.165317882307 |
| between | 25 | 0.311143546307 | 25 | 0.193777272695 |

![Initial and final trajectories](trajectories_overlay.png)

文件：runs.csv（含 baseline）、pairwise_distances.csv、distance_summary.json（完整矩阵）、valid_run_summary.csv（含分组统计）。
每次运行保存初猜、注入后的完整初始变量、求解结果、诊断、两个 cutoff 的 first_seen 和侧别交点。
源码及已有文件完整性见 source_integrity.json；实验不修改 milestone_3、milestone_4、external 的已有文件。
