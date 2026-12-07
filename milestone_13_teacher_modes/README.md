# M13 ETO teacher modes

仅运行 ETO，不训练模型、无障碍物，不修改 `external/` 和已有 milestone 源码。

沿用 M6：σ=0.13、背景项=0.03、40×40 单元中心网格、N=50、γ=0.05、tf_init=10、速度与控制初猜全零、BasisFunc([8,8])、逐分量控制上限 1、速度范数上限 1。直接调用未修改的 `milestone_3.planner.plan`；实际优化器为 SLSQP，600 次迭代、ftol=1e-9，沿用原有效性标准。

A/B/C 共 10/10/20 个 φ；各有 8 条固定共享 cubic Bezier 位置初猜。seed、峰坐标、权重、抽样次数、全部控制点及初猜冻结在 config.json、manifest.json、inputs/。B 组峰 1 为左上峰；C 组峰编号按抽样顺序。双峰最小距离 0.52。

执行（现有 erg 环境，无需安装）：

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_13_teacher_modes/test_analysis.py
/opt/miniconda3/envs/erg/bin/python -B milestone_13_teacher_modes/run_experiment.py --phase full
```

默认先运行 A_00、B_00 全部 16 次冒烟求解，检查输入、注入、动力学可行性、三个半径的分类和同 φ 镜像 E；每个冒烟 φ 至少一个有效解且无流程异常才通过。通过后直接运行全量，复用 16 次冒烟记录，总计 320 次。每次求解新建独立进程、只调用一次 planner、不重试、不设置截断慢求解的超时。存在未完成尝试时记作失败，不再运行。

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_13_teacher_modes/verify.py
/opt/miniconda3/envs/erg/bin/python -B milestone_13_teacher_modes/summarize.py
```

以上两个命令只核查/重建分析导出，不求解。`runs.csv` 中 success 为 M6 的 valid：求解器成功且通过原可行性检查。失败保留原因、可用的原始 tf/E、轨迹和诊断，模态与 τ 留空。`solve_seconds` 包含 planner 编译，`optimization_seconds` 仅优化时间，`attempt_wall_seconds` 包含进程启动和分析。`phi_norm2_Lambda` 使用上游 lamk 和实际 phi_k，含零频项。

`dt=tf/N`，节点 k 时刻为 k·tf/N，末节点保持至 tf。到达半径分别为 0.065/0.13/0.195。细时间网格最大步长 0.001 s，额外包含节点与 tf；以细网格线段与闭圆盘的首次交点确定 τ（能够捕捉采样点间进出）。距离采用各自归一化时间 s∈[0,1] 的 2001 点、含终点停留，以梯形积分计算 L2 范数；不对齐空间、不按弧长重采样。

镜像测试直接使用 planner 引入的 get_ck 与 ErgodicMetric，在同一 phi_k 下计算 E。容差在求解前固定为 atol=1e-12、rtol=1e-10。失败记录不进入模态/距离均值；无可用配对时留空。每个 φ 没有有效解时模态数记录为 0。

输出包括 REPORT.md、逐求解/逐 φ/逐模态 CSV、三个半径的分类和统计、同类/异类轨迹距离、B 组镜像检查，以及 PNG/PDF 图。示例固定为 A_00、B_00、B_01、C_00、C_01，不按求解结果挑选。全部 upstream 文件（含已有缓存）及复用源文件均以 SHA-256 前后对照，记录在 protected_before.json、integrity.json。
