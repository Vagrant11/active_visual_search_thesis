
## 同一φ内的时间、检测指标和绕行方式

以下只用有效解进行指标比较。每个φ单独计算Pearson和Spearman相关；有效样本不足3条或指标近似常量时记为空。另报告减去各φ均值后的合并相关，不混入不同φ的均值差异。相关和配对比例均为描述性统计，同一φ内的配对不独立。

共15对有效解，其中tf差异超过0.0001秒的有11对。
tf较长的解中，检测概率更高/更低/相同的配对数分别为6/5/0；更高比例为54.55%（可比较11对）。
tf较长的解中，条件平均检测时间更高/更低/相同的配对数分别为8/3/0；更高比例为72.73%（可比较11对）。

φ内中心化相关：detection_probability_tf=0.4403；weighted_mean_t_find_tf=0.9779

检测采用各自tf，较长的解有更长的观测时间；条件平均检测时间只对已检测概率质量归一化，检测对象集合也会变化。这里比较的是不同轨迹，并非固定轨迹延长时间的因果实验。Pdet相同容差为1e-12，条件平均检测时间相同容差为1e-6秒。

绕行分类逐条复用M5 route_side：检查轨迹与穿过障碍中心的x+y=cx+cy直线的全部交点。lower_right为右下侧，upper_left为左上侧，mixed表示两侧均有交点；through_center/no_crossing/nonfinite/missing照实保留。分类是几何描述，不能视为严格的同伦类别。route_crossings.json保存每个交点；route_sequence压缩连续重复侧别，另外统计侧别序列种数。

每φ标记有效解中tf最短和Pdet最高的一条；比较保存的原始数值，完全相同时取init_id最小者。无有效解则不标记。全部三次都保留；标记写入index.csv和trajectory_annotations.csv。

|φ seed|有效|init 0/1/2 的侧别|侧别种数/序列种数（有效）|最短tf init|最高Pdet init|tf–Pdet Pearson|tf–条件Tfind Pearson|
|---|---:|---|---:|---:|---:|---:|---:|
|0|3/3|lower_right, lower_right, upper_left|2/2|0|2|1.0000|1.0000|
|1|3/3|lower_right, lower_right, mixed|2/2|1|2|0.9999|1.0000|
|2|3/3|mixed, mixed, mixed|1/2|2|2|-1.0000|-1.0000|
|3|3/3|mixed, mixed, mixed|1/2|2|2|-1.0000|1.0000|
|4|3/3|mixed, mixed, upper_left|2/2|2|0|0.8373|0.9949|
