# M12：丰富 φ 的条件轨迹模型

主结论和按K分组表在 [REPORT.md](REPORT.md)。数据仅来自M10的train/val逐次目录：1434条有效训练轨迹、60个val φ及180条ETO参照。未打开test轨迹或含test的M10全量NPZ。

四组生成结果：Diffusion480条、同种子引导(.5、无末次投影)480条、常量/端点固定回归60条、最近邻60条，加180条ETO，共1260条。

入口为 `experiment.py`，报告为 `report.py`。沿用M9原训练循环、MLP/时间编码、M7修复后的DDPM sampler、M9引导函数和完整评测函数。训练的三处适配为：回归删去6个常量输出、回归损失只含95个活动维、两网络均取第8000步权重。实际执行的训练源码保存于 `training_reused.py.txt`，其中旧注释中的796条及val选择说明属于原M9背景，当前数据规模/权重选择以PROTOCOL和实际代码为准。

常量回归沿用原M9的train逐维zscore，Diffusion使用全局线性映射。两者条件均用train拟合的64维Fourier zscore。没有调参、重训、挑样本或事后平滑/时间缩放。

原M9回归按val最小MSE选checkpoint；本次按“不挑结果”使用最终第8000步，差异已显式记入报告。val只作曲线与最终评测，不选择权重。初始化、batch RNG、采样seed与M9同规则。

初次完整流程（已有排他标记会拒绝重跑训练/生成/评测）：

```sh
/opt/miniconda3/envs/erg/bin/python -u -B milestone_12_diffusion_rich/experiment.py
```

只从已保存结果重建报告或检查（不训练、不采样、不求解）：

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_12_diffusion_rich/experiment.py --phase report
/opt/miniconda3/envs/erg/bin/python -B milestone_12_diffusion_rich/experiment.py --phase verify
```

本次训练、生成、评测全部各执行一次；报告脚本尚未写完时流程抵达报告入口而暂停，随后只执行报告阶段并审计。原日志保留，不隐去错误，不影响模型或样本。

主要产物：

- `val_samples.npz`、`val_results.csv/json`、`val_first_seen.npz`：所有样本及逐条结果。
- `summary.csv/json`：全val及K=1/2/3分组；`per_phi.csv`：逐φ、相对ETO、多样性和绕行覆盖。
- `nearest_distances.csv/json`、`distance_summary.csv/json`：M8/M9与M10/M12的原始Fourier最近邻距离。
- `comparisons.csv/json`、`paired_vs_NN.csv`：按φ平均后bootstrap，固定种子，无样本择优。
- `comparison_by_K.png/pdf`、`comparison_by_method.png`：训练前固定每K最小的两个val seeds，全部轨迹显示。
- `training_curve.png/csv`、`*_scaling.npz`、`*.pt`、`PROTOCOL.json`及`verification.json`：训练与审计记录。

原始L2距离不是ergodic metric；物理可行性也不等同于E阈值通过。碰撞/动力学失败轨迹的检测概率仅为几何回放指标。M9只有20个val φ，M12有60个且训练条件数量也不同；bootstrap区间为探索性描述，不作单一因素因果推断。
