# 固定常量维的回归对照

结果入口：`REPORT.md`。新文件全部限定在本目录；M9原回归、diffusion、guidance及更早实验文件均未修改。

`experiment.py`包含带中文注释的训练、预测和后处理代码，评测原样复用M9/guidance函数。新模型只有95个输出，常量维 `[0,1,2,3,98,99]` 不参与预测或损失，输出时精确填回已知值。

训练：原M9全部796条有效train解，原归一化、共有参数相同初值、相同batch随机流、8000更新；每80更新按val MSE选择checkpoint。仅训练一次，选中更新3360。只评测20个val φ，test未使用。

每个模型有六种评测：原始、仅投影、GD100步长0.2后投影，以及这三者各自的M7平滑加时间缩放。没有改变guidance参数，没有平滑后的额外投影。

- `comparison_summary.csv`：所有指标的新旧并列表。
- `comparison_rows.csv`：240条新旧回归结果；`paired_differences.csv`：120个逐φ配对。
- `per_phi_vs_ETO.csv`：绕行类别、相对同φ五条ETO的比较。
- `base/`、`post/`：新模型全部轨迹、检测first_seen及评测结果。
- `regression.pt`：val选择的95维模型；`regression_last.pt`：第8000次更新模型。
- `scaling.npz`：原尺度、活动维索引、常量维索引及已知物理值；推理须按这些索引重建101维轨迹。
- `initialization.json`、`PROTOCOL.json`、`verification.json`：初始化一致性、冻结规则和完整性核查。
- `base_all_val_comparison.png`、`post_all_val_comparison.png`：全部20个val条件的新旧对照；橙色虚线为旧模型，蓝色实线为固定常量模型。

首次完整流程（已完成，再执行会拒绝覆盖启动标记）：

```bash
/opt/miniconda3/envs/erg/bin/python -B milestone_9_diffusion_obstacle/regression_fixed_constants/experiment.py --phase run
```

仅重建报告或核查，不再训练、预测或规划：

```bash
/opt/miniconda3/envs/erg/bin/python -B milestone_9_diffusion_obstacle/regression_fixed_constants/experiment.py --phase report
/opt/miniconda3/envs/erg/bin/python -B milestone_9_diffusion_obstacle/regression_fixed_constants/experiment.py --phase verify
```
