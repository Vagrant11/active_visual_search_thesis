
## 同一φ内的时间、检测指标和绕行方式

以下只用有效解进行指标比较。每个φ单独计算Pearson和Spearman相关；有效样本不足3条或指标近似常量时记为空。另报告减去各φ均值后的合并相关，不混入不同φ的均值差异。相关和配对比例均为描述性统计，同一φ内的配对不独立。

共50对有效解，其中tf差异超过0.0001秒的有40对。
tf较长的解中，检测概率更高/更低/相同的配对数分别为30/10/0；更高比例为75.00%（可比较40对）。
tf较长的解中，条件平均检测时间更高/更低/相同的配对数分别为37/3/0；更高比例为92.50%（可比较40对）。

φ内中心化相关：detection_probability_tf=0.6669；weighted_mean_t_find_tf=0.6878

检测采用各自tf，较长的解有更长的观测时间；条件平均检测时间只对已检测概率质量归一化，检测对象集合也会变化。这里比较的是不同轨迹，并非固定轨迹延长时间的因果实验。Pdet相同容差为1e-12，条件平均检测时间相同容差为1e-6秒。

绕行分类逐条复用M5 route_side：检查轨迹与穿过障碍中心的x+y=cx+cy直线的全部交点。lower_right为右下侧，upper_left为左上侧，mixed表示两侧均有交点；through_center/no_crossing/nonfinite/missing照实保留。分类是几何描述，不能视为严格的同伦类别。route_crossings.json保存每个交点；route_sequence压缩连续重复侧别，另外统计侧别序列种数。

每φ标记有效解中tf最短和Pdet最高的一条；比较保存的原始数值，完全相同时取init_id最小者。无有效解则不标记。全部五次都保留；标记写入index.csv和trajectory_annotations.csv。

|φ seed|有效|init 0/1/2/3/4 的侧别|侧别种数/序列种数（有效）|最短tf init|最高Pdet init|tf–Pdet Pearson|tf–条件Tfind Pearson|
|---|---:|---|---:|---:|---:|---:|---:|
|0|5/5|lower_right, lower_right, mixed, lower_right, mixed|2/2|3|0|-0.3436|0.5359|
|1|5/5|lower_right, lower_right, upper_left, lower_right, upper_left|2/2|4|0|1.0000|1.0000|
|2|5/5|mixed, lower_right, mixed, mixed, upper_left|3/4|4|0|0.8376|0.9083|
|3|5/5|mixed, mixed, mixed, lower_right, mixed|2/3|3|4|0.9544|0.6650|
|4|5/5|lower_right, lower_right, upper_left, lower_right, upper_left|2/2|1|2|1.0000|1.0000|
