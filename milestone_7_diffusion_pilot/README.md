# 最小条件 diffusion 试点

训练、采样和评测都在一个带中文注释的文件 `pilot.py` 中。`complete_dataset.py` 仅负责把原 M6 worker 的输出路径重定向到 M6 新建的 `full/`；没有重写 planner、初猜或检测 harness。M3/4/5、external 和 M6 原文件（尤其 smoke）保持只读。

## 当前运行方式

全量数据串行补齐；已有 15 次结果复制到 `milestone_6_dataset_pilot/full/attempts/`，其余 585 次每次只解一次。日志在 `milestone_6_dataset_pilot/full/generation.log`，进度在 `progress.json`。全部完成、汇总和保护目录哈希验证通过后才写 `COMPLETE.json`。

现在由 `background_runner.py` 独立管理数据补齐→校验→正式训练→最终评测。管理器使用新 session、无控制终端、忽略 SIGHUP，启动后父进程为系统 PID 1。原数据进程继续当前求解；如果旧会话退出导致它中断，管理器先等待遗留 worker 结束，再仅补齐未开始的尝试。它不会重试训练或重复最终 test 评测。电脑必须保持开机、不休眠。

查看当前状态（`complete` 表示全部完成，`stopped_with_error` 表示需要检查日志）：

```sh
cat milestone_7_diffusion_pilot/background_status.json
```

日志：M6 `full/generation.log` 为数据求解日志；M7 `background.log` 为管理日志；M7 `formal_pipeline.log` 为训练/评测日志。最终报告在 M7 `formal/REPORT.md`。后台管理器活着时不要再手动启动数据任务。

如果管理器已经停止，可从自己的终端重新启动管理器（不会覆盖已有正式训练结果）：

```sh
/opt/miniconda3/envs/ai/bin/python -B milestone_7_diffusion_pilot/background_runner.py --launch
```

仅在不使用管理器、确认原主进程和 worker 都结束后，才使用单独的数据续跑命令：

```sh
nohup /opt/miniconda3/envs/erg/bin/python -B milestone_7_diffusion_pilot/complete_dataset.py >> milestone_6_dataset_pilot/full/generation.log 2>&1 </dev/null &
```

已存在的尝试不重新求解。没有结束记录的旧尝试标为 interrupted，按失败保留。不得同时启动两份补齐任务。

## 阅读训练代码的顺序

1. `masks_for_phase`：正式数据按原 train/val/test 划分，训练只用 valid。smoke 没有 val，故从正式 train 的四个 φ 中临时分出互不重叠的训练/模拟 val/模拟 test；正式 test 的 φ seed 4 仅检查数据格式，不训练或评测。
2. `normalization`：位置展平再拼接 tf，共 101 维；条件是 64 个 Fourier 系数。均值/标准差只取 valid train，尺度下限 0.001。位置和 tf 都做仿射变换，采样后不裁剪、钉端点、截断 tf 或做任何可行性投影。
3. `train_models`：三个隐藏层的 MLP，SiLU，Adam，学习率 0.001，batch 64，CPU 两线程，固定种子 20261009。正式训练各 1000 epoch；同一结构只训练一次。smoke 各 3 epoch，只用于运行检查。
4. `time_embedding`：32 维固定正余弦扩散步数编码。
5. `sample_diffusion`：100 步标准 DDPM 祖先采样，预测 epsilon。使用余弦 alpha-bar 日程（s=0.008，beta 上限 0.999）、标准后验方差；末步不再加噪。没有 DDIM、guidance 或样本筛选。
6. `generate`：每个 φ 保存 diffusion 全部 8 条、回归 1 条、最近邻 1 条及全部 3 条 ETO。最近邻在 valid train 中用**原始 Fourier 系数的欧氏距离**查询，并列时选最早训练行，不按轨迹效果挑选。
7. `geometry_metrics`、`evaluate`：原 metric 和检测 harness 加位置到速度/加速度的重建检查。逐条保留所有失败。
8. `make_report`：方法汇总、同 φ 对照、两两多样性和失败分类。smoke 不输出性能汇总或结论。

Diffusion 的宽度为 256；回归输入只有条件，因此宽度为 283，使有效参数量分别为 208229 和 207823（相差约 0.2%）。两者深度、激活、优化器和 epoch 预算相同；没有通过无用输入凑参数数量。

验证集每 10 epoch 检查一次；diffusion 的验证噪声/步数预先固定为五组。各模型保留验证损失最小的 checkpoint。该选择规则在正式验证前固定；不是挑选生成样本。生成和评测 test 前保存模型/归一化指纹，之后验证这些文件没有改变。每个输出目录的 val/test 评测标记使用排他创建，禁止自动重复最终评测。

## 复用的指标及约束出处

| 项目 | 代码出处 |
|---|---|
| 实际 planner metric 调用 | `milestone_3/planner.py:87`：`ErgodicMetric(basis)(get_ck(xy,basis,tf,tf/N),phik)` |
| Fourier 系数与权重 | `external/time_optimal_ergodic_search/time_opt_erg_lib/fourier_utils.py:12`；`ergodic_metric.py:8,12` |
| 位置、速度、tf 限制 | `milestone_3/planner.py:60–61`；工作区[0,1]²、速度平方≤1、tf≥0.1 |
| 双积分器和 Euler | `external/time_optimal_ergodic_search/time_opt_erg_lib/dynamics.py:26,45`；`experiments/comparison_study/build_solver.py:97–101` |
| 控制限制 | 同一 `build_solver.py:117`：每个控制分量绝对值≤1，并非加速度欧氏范数≤1 |
| 起终点 | `milestone_3/planner.py:48`；位置(.1,.1)到(.9,.9)，两端速度零；M4 的镜像常量也用于检查 |
| 数值容差 | `milestone_3/planner.py:91`：等式1e-5、不等式1e-6 |
| 检测 | `milestone_4/analyze_pilot.py:177` 的 `first_seen_grid` 和 `:43` 的 `weighted_detection_stats`；把 budget 替换为各自 tf |

重建使用 dt=tf/50：v0…v48 为前向位置差分；v49 用末端零速度条件补齐，再得到 u0…u48。u49 在原 Euler 等式中没有对应的下一状态，位置不能确定它。报告中的动力学检查是这种离散重建下的可行性检查，不声称恢复了所有原始控制量或验证了连续时间加速度。单元测试用已有 ETO 的速度和控制核对重建。

严格 E≤0.05 和容差 E≤0.050001 同时报告。位置越界提供原始/容差两个标志；速度按平方约束、加速度按分量约束检查。起始速度不满足零速度条件也归入动力学失败。端点位置报告欧氏误差，但判定使用与 planner 一致的逐分量容差。

有限且 tf>0 的生成轨迹即使不满足动力学，也照样计算几何检测指标，用于诊断。非有限/非正 tf 的记录保留并标记检测未评估。不能把高检测概率当作轨迹可执行。任何评测程序异常都记录到 CSV，不通过重采样消除。

## 命令与输出

```sh
# 这些检查不训练、不求解。
/opt/miniconda3/envs/ai/bin/python -B milestone_7_diffusion_pilot/test_pipeline.py

# 已执行的 smoke 流程；输出目录已存在时拒绝覆盖。
/opt/miniconda3/envs/ai/bin/python -B milestone_7_diffusion_pilot/pilot.py --phase smoke

# 全量完成后执行一次正式流程。
/opt/miniconda3/envs/ai/bin/python -B milestone_7_diffusion_pilot/pilot.py --phase formal
```

`formal/` 包含 `normalization.npz`、两个 checkpoint、训练设置/曲线、噪声日程、val/test 原始输出 NPZ、逐条结果 CSV/JSON、同 φ 对照 `per_phi_vs_eto.csv`、多样性 `diversity_pairs.csv`、图及 `REPORT.md`。缺失指标在 CSV 中保留为 nan/空，JSON 为 null；失败不删除。保存的 sample_seed 能定位全部 8 条采样，不选最好样本。

图中 φ 的选择使用固定种子 20261108，从 test φ 均匀抽 6 个，与结果无关；每个图都画全部 8 条 diffusion、全部 ETO、回归和最近邻，坐标不裁掉越界轨迹。推理逐条计时，包含反归一化、排除文件写入/评测/加载；ETO 使用 M6 保存的含编译求解时间。报告明确说明训练成本、环境数据量小及条件覆盖范围的限制。
