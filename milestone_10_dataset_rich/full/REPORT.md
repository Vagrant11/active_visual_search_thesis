# M10 混合高斯带障碍物数据集：全量

600个φ，1800次求解，solver_success=1794，有效=1794/1800（99.7%）。每次只解一次，全部保留，不择优、不重试。

φ的K在1/2/3中等概率抽取，各组件中心在[.15,.85]²内均匀拒绝采样，排除layoutB的安全圆；σ独立均匀采样[.06,.18]，各向同性；权重Dirichlet(1,…,1)。所有随机量由default_rng(phi_seed)按K、中心、σ、权重的固定顺序产生。核为M8相同的单位峰值exp(-d²/(2σ²))，按权重相加后加背景.03，再乘自由掩码并整体归一化。权重是高斯核幅度权重，非截断后各组件实际概率质量；较宽组件积分质量更大。K=1时退化为M8原gaussian_density形式，但σ仍随机。

环境、相机、起终点、50节点、γ=.05、maxiter=600及约束沿用M8/M3。安全圆比实际矩形大，按M8原scene_grid将圆内连同矩形内概率置零；遮挡仍按实际矩形。默认初猜及M5 seeds=2*phi、2*phi+1各一次，位置注入方式、初始tf/速度/控制与M8前3组完全一致。φ seeds=0…599；split seed沿用20261007，按φ随机划分480/60/60，同φ三个初猜不跨split。

冒烟固定seed0…4，共15次；valid≥12自动继续剩余1785次，低于12停止并记录原因。全量包含冒烟15次，断点续跑不重跑已完成尝试；中断而无完成标记的尝试计为失败。冒烟K分组可能为空，写NA，不能用5个φ判断全600个φ的有效率。

## 按高斯个数分组（有效解的指标；失败计入有效率分母）

|K|φ数|有效/尝试|有效率|tf均值(s)|Pdet均值|条件Tfind均值(s)|解间绝对tf差均值|解间绝对Pdet差均值|轨迹节点距离均值|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|204|608/612|0.993464|5.420089|0.773218|1.750902|0.892893|0.055231|0.129869|
|2|193|579/579|1.000000|5.034132|0.721585|1.822446|0.595217|0.060213|0.139912|
|3|203|607/609|0.996716|4.844518|0.692319|1.853059|0.479062|0.056840|0.147088|

每φ3对结果全部保留；仅双方均有效时计算最终解之间的指标。within_phi_pairs.csv、per_phi.csv和by_gaussian_count.csv/json保存范围、标准差、分位数、初猜/最终轨迹差及检测时间差；同φ的配对并不独立。

## 与M6、M8已有数据的描述性比较

|数据|有效/尝试|有效tf均值(s)|有效Pdet均值|条件Tfind均值(s)|
|---|---:|---:|---:|---:|
|M6_no_obstacles_3_inits|600/600|4.741249|0.772745|1.553244|
|M8_layoutB_5_inits|996/1000|5.484411|0.784821|1.800883|
|M8_layoutB_first3_inits|598/600|5.467645|0.785588|1.794272|
|M10_rich_3_inits|1794/1800|5.100780|0.729182|1.808557|

冒烟只取M6/M8相同seed0…4的旧结果，全量比较M6/M8各自全部200个φ；M8另外列前3种初猜以与M10初猜类型一致。M10 φ数量、中心、σ和形状均不同，M6还没有障碍物；不作逐seed配对，不将总体差异解释为单一因素的因果效应。

## 同φ时长、检测关系和绕行分类

以下只用有效解进行指标比较。每个φ单独计算Pearson和Spearman相关；有效样本不足3条或指标近似常量时记为空。另报告减去各φ均值后的合并相关，不混入不同φ的均值差异。相关和配对比例均为描述性统计，同一φ内的配对不独立。

共1788对有效解，其中tf差异超过0.0001秒的有1370对。
tf较长的解中，检测概率更高/更低/相同的配对数分别为946/424/0；更高比例为69.05%（可比较1370对）。
tf较长的解中，条件平均检测时间更高/更低/相同的配对数分别为1022/348/0；更高比例为74.60%（可比较1370对）。

φ内中心化相关：detection_probability_tf=0.4514；weighted_mean_t_find_tf=0.7305

检测采用各自tf，较长的解有更长的观测时间；条件平均检测时间只对已检测概率质量归一化，检测对象集合也会变化。这里比较的是不同轨迹，并非固定轨迹延长时间的因果实验。Pdet相同容差为1e-12，条件平均检测时间相同容差为1e-6秒。

绕行分类逐条复用M5 route_side：检查轨迹与穿过障碍中心的x+y=cx+cy直线的全部交点。lower_right为右下侧，upper_left为左上侧，mixed表示两侧均有交点；through_center/no_crossing/nonfinite/missing照实保留。分类是几何描述，不能视为严格的同伦类别。route_crossings.json保存每个交点；route_sequence压缩连续重复侧别，另外统计侧别序列种数。

每φ标记有效解中tf最短和Pdet最高的一条；比较保存的原始数值，完全相同时取init_id最小者。无有效解则不标记。全部三次都保留；标记写入index.csv和trajectory_annotations.csv。

完整逐φ表见RELATIONSHIPS.md、per_phi_relationships.csv；每条解侧别、最短tf和最高Pdet标记在index.csv/trajectory_annotations.csv中。只标记，不删除其他解。

## 文件、失败和耗时

求解尝试墙钟时间合计16274.47s。按已记录尝试均值估计剩余耗时：0.000000s；复杂混合φ的求解时间可能不同，不是保证。

dataset.npz和index.csv保持M8/M6原有字段，另存gaussian_count、component_centers(3×2)、component_sigmas(3)、component_weights(3)、component_center_proposals(3)。不足3组件用NaN填充，拒绝次数填0；center/center_x/center_y兼容字段改为组件中心的幅度权重平均，实际组件参数以新增字段为准。逐次arrays.npz还保存初始tf/速度/控制、起终点和first_seen_grid。各次求解后即落盘，不必等汇总NPZ。

检测复用原first_seen_grid、weighted_detection_stats；只评测valid轨迹，用当前φ加权、各自tf为截止，条件平均只含已检测质量。无效解保留返回轨迹和诊断；没有轨迹填NaN。检测未评测记缺失，不记0。失败和中断始终计入有效率分母。

固定PLOT_SEED随机抽最多12个φ，画出其全部三次返回，虚线为无效；不按效果挑图。采样和solver配置/源码哈希在config.json，后台进程和状态在full/，旧文件stat核查在full/integrity.json。

失败明细：[{"phi_seed": 10, "init_id": 0, "gaussian_count": 3, "status": "invalid", "solver_message": "Iteration limit reached", "error": ""}, {"phi_seed": 83, "init_id": 1, "gaussian_count": 3, "status": "invalid", "solver_message": "Iteration limit reached", "error": ""}, {"phi_seed": 117, "init_id": 0, "gaussian_count": 1, "status": "invalid", "solver_message": "Iteration limit reached", "error": ""}, {"phi_seed": 366, "init_id": 2, "gaussian_count": 1, "status": "invalid", "solver_message": "Iteration limit reached", "error": ""}, {"phi_seed": 450, "init_id": 1, "gaussian_count": 1, "status": "invalid", "solver_message": "Positive directional derivative for linesearch", "error": ""}, {"phi_seed": 562, "init_id": 1, "gaussian_count": 1, "status": "invalid", "solver_message": "Iteration limit reached", "error": ""}]
