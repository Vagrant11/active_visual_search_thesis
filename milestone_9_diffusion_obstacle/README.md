# M9：障碍环境的条件轨迹模型

训练和评测代码集中在有中文注释的 `pilot.py`。所有新增输出和缓存均在本目录，旧M3–M8及external文件完整性检查通过。

- 数据：M8全部796条有效train解；20个val φ的100条ETO参照。不打开test轨迹或φ文件。
- Diffusion：复用M7第4项修复，8000更新、最终非EMA权重；100步预测干净样本，线性缩放、常量维写回、采样裁剪。
- 回归：M7逐维zscore、同量级MLP和val MSE选择；8000更新，固定有放回抽样，每80次更新验证。最近邻查询全部有效train解的原始Fourier系数。
- 所有160条diffusion样本保留，回归/最近邻各20条，无择优、无重采样、无新规划。

结果入口：`REPORT.md`、`summary.csv`、`val_results.csv`、`route_coverage.csv`、`per_phi_vs_ETO.csv`。`val_samples.npz`保存全部生成位置和tf，`val_first_seen.npz`保存检测重放。模型和归一化参数在各自的`.pt`与`*_scaling.npz`。

图：`all_val_trajectories.png`展示全部20个val φ；`selected_val_trajectories.png`展示事前约定的前6个；`training_curves.png`展示两模型的训练和验证曲线。

注意碰撞口径：保留原几何检查的严格接触/侵入结果，另外按planner的平方距离不等式容差1e-6报告安全圆违反。ETO在边界的约1e-11距离误差不代表穿过矩形。绕行覆盖同时保存严格几何、planner净空容差与全部可检查约束通过三种口径。

首次完整流程命令（已完成；再次运行会拒绝覆盖）：

```bash
/opt/miniconda3/envs/erg/bin/python -B milestone_9_diffusion_obstacle/pilot.py --phase run
```

仅重新生成报告或核查，不训练、不采样、不运行planner：

```bash
/opt/miniconda3/envs/erg/bin/python -B milestone_9_diffusion_obstacle/pilot.py --phase report
/opt/miniconda3/envs/erg/bin/python -B milestone_9_diffusion_obstacle/pilot.py --phase verify
```

`PROTOCOL.json`冻结来源、种子、训练规则；`verification.json`记录检查结果。日志保留了训练开始前的一次配置解析错误及修复后的流程；模型各只训练一次。训练完成后仅追加了安全圆数值容差诊断，没有重新训练、生成或计算检测指标。
