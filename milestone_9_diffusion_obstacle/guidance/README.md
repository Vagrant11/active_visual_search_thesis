# 固定M9权重的val采样引导

入口：`REPORT.md`。代码在`experiment.py`，汇总和图在`report.py`。所有文件、缓存只写入本目录。

实验已完成，没有训练或planner求解，未使用test：

- 四个η：0、0.05、0.2、0.5；每个设置沿用M9同φ同sample_id种子生成160条。
- 每条同时保存无投影和单次径向投影版本，共1280条diffusion结果。
- 原回归、仅投影、GD100步长0.2后投影，各20条。
- 100条原ETO作为参照。基础评测共1440行。
- 选中的diffusion设置和上述三种回归结果，复用M7平滑加时间缩放，共220行。

`PROTOCOL.json`在采样前冻结规则和源文件哈希。`selection.json`完整记录val选择依据；`gradient_checks.json`为自动微分的有限差分核查；`verification.json`记录原M9基线逐位复现、旧文件不变、节点投影及时间缩放核查。

数据：`base/val_samples.npz`和`post/val_samples.npz`。完整逐条指标、摘要、逐φ指标与多样性都在对应子目录。`paired_effects.csv`和`paired_summary.csv`区分同η投影增量、相对无引导的增量，以及回归GD相对仅投影的增量。

图：`paired_diffusion_detail.png`固定前6个val φ、sample_id=0；`diffusion_all_val.png`和`regression_all_val.png`展示所有20个φ的固定样本；`guidance_tradeoffs.png`展示全部η和投影开关。

首次完整运行命令（本实验已完成，再次执行会拒绝覆盖）：

```bash
/opt/miniconda3/envs/erg/bin/python -B milestone_9_diffusion_obstacle/guidance/experiment.py --phase run
```

仅重生成报告或核查，不生成新轨迹：

```bash
/opt/miniconda3/envs/erg/bin/python -B milestone_9_diffusion_obstacle/guidance/experiment.py --phase report
/opt/miniconda3/envs/erg/bin/python -B milestone_9_diffusion_obstacle/guidance/experiment.py --phase verify
```

日志保留了一次评测初始化依赖遗漏；修正时复用了全部已保存样本，没有重新采样。旧模型、M9结果和M3–M8/external文件均保持不变。
