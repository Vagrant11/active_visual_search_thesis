# M14：ETO 老师轨迹的模仿学习

输入 φ 的 Fourier 系数 φ_k（BasisFunc([8,8])，64 维），输出整条开环轨迹：50 个节点的位置 + tf。起点、终点固定，无障碍。
对比三种学生：最近邻、MSE 回归、条件 diffusion。只用 train/val，不使用 test。CPU 线程默认 2，`M14_THREADS` 可覆盖（`runtime.py`；双峰训练用 4）。
本目录之外的文件不改；milestone_13 只读一次，用于复制函数和比对初猜。

## 文件

| 文件 | 作用 |
|---|---|
| `runtime.py` | 缓存放在本目录，不写字节码，线程数 2，XLA 单线程 |
| `common.py` | 路径、IO、学生配方常量、线性 [-1,1] 缩放、Λ 最近邻、由位置差分重建速度/控制、原始输出约束检查、时间缩放倍数 |
| `students.py` | diffusion / 回归的 torch 部分（日程、网络、训练循环、采样器），第 1 步与双峰共用；移出后重训 M6 与原结果逐位相同 |
| `m13_functions.py` | 从 M13 `common.py` 逐字复制的分类 / Bezier / 密度函数，r 只用 σ |
| `copy_provenance.py` → `m13_provenance.json` | 复制时 M13 源文件和各函数的 SHA-256（一次性） |
| `test_modes.py` | 分类单元测试（已知顺序的构造轨迹，首次进入时刻的解析值） |
| `m6_pipeline.py` | 第 1–2 步：M6 上训练、生成、评测、报告；结果在 `m6/`，运行检查在 `m6_smoke/` |
| `bimodal_students.py` | 第 5 步：双峰 train 训练、val 分三组评测、老师平均轨迹诊断、示例图；结果在 `bimodal_students/`，运行检查在 `bimodal_students_smoke/` |
| `bimodal_figures.py` | 只读第 5 步结果画补充图：S_02 单行高清版、S_02 老师 vs diffusion 的控制量对比（dpi 300） |
| `generate_bimodal.py` | 第 3 步：双峰 ETO 数据生成；`--phase check` 结果在 `bimodal_check.json`，冒烟 8 次在 `bimodal_smoke/`，全量 1280 次在 `bimodal/`（7 worker，已执行一次） |

## 命令

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_14_imitation/test_modes.py
/opt/miniconda3/envs/erg/bin/python -B milestone_14_imitation/m6_pipeline.py --phase all      # 已执行一次；再次执行会因排他标记拒绝
/opt/miniconda3/envs/erg/bin/python -B milestone_14_imitation/m6_pipeline.py --phase report   # 只重建报告
/opt/miniconda3/envs/erg/bin/python -B milestone_14_imitation/generate_bimodal.py --phase check
/opt/miniconda3/envs/erg/bin/python -B milestone_14_imitation/bimodal_students.py --phase all     # 已执行一次（4 线程）；--phase report 只重建报告
# 已执行（冒烟与全量各一次）：
/opt/miniconda3/envs/erg/bin/python -B milestone_14_imitation/generate_bimodal.py --phase run --confirm --workers 7
```

`m6_pipeline.py` 的 prepare/evaluate/report 在 `erg` 环境（jax）运行，train 在 `ai` 环境（torch）运行，由 `--phase all` 自动切换。

## 约定

- diffusion：M7 debug stage 4 配方。预测 x0；常量维（节点 0、1、49 的 xy）不加噪、不进损失；每一步把 x0 裁剪到 [-1,1]；随机 DDPM 100 步；8000 次更新取最后权重。重新训练得到的权重与 M7 保存的权重逐位相同。
- 回归：M9 regression_fixed_constants 的结构（宽 283、95 维输出）。目标改为同样的线性 [-1,1]，取第 8000 次更新的最后权重，不用 val 选 checkpoint。
- 最近邻：主结果用 Λ 加权距离 Σ_k Λ_k(φ_k−φ'_k)²，同一 φ 的多条解中取 tf 最短的。对照组用无权距离，并列时取最早的 train 行（M7 规则）。
- E：直接调用 planner 的 `get_ck` + `ErgodicMetric`，dt=tf/50。主口径为 ≤0.05+1e-6，另报严格 ≤0.05、≤0.055、≤0.06。
- 约束：只检查原始输出。v_0…v_48 = diff(p)/dt，v_49 = 0；u_0…u_48 = diff(v)/dt，u_49 无法由位置确定。tf 放大倍数 = max(1, max‖v‖, √max|u|)。
- 模态：r = σ = 0.13。单峰分为 到达/未到达；双峰分为 1→2、2→1、只到 1、只到 2、都没到。
