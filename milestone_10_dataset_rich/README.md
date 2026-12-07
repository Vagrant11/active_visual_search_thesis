# M10：混合高斯搜索数据集

600个φ，每个3次单次求解；先跑seed0…4，15次中valid≥12自动继续剩余1785次，否则停止。无需人工确认。全量包含冒烟结果，不重跑。

启动或断点续跑（从仓库根目录执行）：

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_10_dataset_rich/start.py
```

启动器内部使用 `nohup caffeinate -i`，创建独立进程会话、重定向stdin和日志；关闭终端/会话后继续。防止空闲休眠不代表断电、重启或合盖强制休眠后仍运行。

查看进度：

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_10_dataset_rich/progress.py
```

日志为 `full/run.log`，launcher PID/进程组见 `full/launcher.json`，实际Python runner PID见 `full/process.json`。失败或中断无结果的尝试照实记为失败，不重试；已经有row.json的尝试不会再求解。若旧worker尚存活，锁和进程组检查阻止重复启动。

采样：K等概率取1/2/3；中心沿用M8在[.15,.85]²内自由空间均匀拒绝采样；σ独立均匀[.06,.18]；权重Dirichlet(1,…,1)。沿用M8的单位峰值高斯核，权重相加后加背景.03，再用原自由掩码清零安全圆区域并归一化。**权重是核幅度权重，非截断后的质量权重**。随机源default_rng(phi_seed)，所有参数保存，不作求解后的筛选。

γ=.05，50节点，默认与M5两个绕行方向初猜各一次，位置注入、初始tf/速度/控制、solver与检测harness沿用M8/M6。train/val/test按φ固定划分480/60/60；没有训练任何模型。

数据：`inputs/phi_*.npz`、`attempts/phi_*/init_*/arrays.npz`及`row.json`每次单独落盘；冒烟与全量结束时分别生成 `smoke/`、`full/` 下的 `dataset.npz`、`index.csv`、`REPORT.md`、轨迹图、同φ配对差、tf–检测关系、绕行分类、最短tf/最高Pdet标记、按K分组统计。所有失败保留在分母。

多组件元数据为gaussian_count、component_centers、component_sigmas、component_weights和component_center_proposals。为兼容旧格式，center字段保存组件中心的权重平均；它不表示唯一高斯中心。NaN padding支持无pickle读取。

与M6/M8仅做描述性总体比较，因为φ分布和样本数量不同；不把相同seed冒充相同φ。所有新增文件和缓存限制在本目录，旧文件只读。求解和注入复用M6原worker（M8同样调用它），数据汇总复用原aggregate，时间关系/侧别统计复用M8原函数，仅把报告中的5初猜适配为3。
