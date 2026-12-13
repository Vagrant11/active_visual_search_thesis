# M18：容量检验

M17 中，train φ 增加到 480 个时，val 上的 E 不再下降，而模型在自己 train φ 上的 E 反而升高。M18 要判断这是网络容量或训练量不够，还是这个方法在当前设定下的上限。结论见 [REPORT.md](REPORT.md)，自动生成的表见 [results/tables.md](results/tables.md)。不跑 ETO，不读 test。

## 设计

- **数据：** 使用 M17 的 `results/data.npz`（M14 的 240 个 train φ 加 M16 的 240 个），只读，并核对 sha256。
- **2×2 × 3 个 seed，共 12 个模型：**
  - 网络宽度 {256, 1024}，都是 3 个隐藏层，参数量分别是 207,203 和 2,401,379。
  - 更新次数 {8000, 32000}。
  - 每格 3 个 seed r = 0, 1, 2，seed 规则与 M17 相同。
  - 其余配方（学习率 1e-3、batch 64 等）与 M15/M17 相同，没有为宽网络另外调参。
- **复现门槛：** 宽度 256、8000 次更新的 3 个模型，必须与 M17 的 `n480_r{r}_u8000` 逐位相同（权重、样本、每条样本的 E）。这 3 个模型最先运行，任何一个不一致就停止。
- **评测：** 与 M17 相同。
  - **val：** 40 个 val φ，每个 φ 16 条样本。
  - **自身 train φ：** 每个 seed 抽 40 个 train φ，各 16 条样本；同一个 seed 下四个格子用的是同一批 φ。
  - **最近邻对照。**
- **判读规则：** 在运行前写入 `results/protocol.json`，运行后由 `capacity.py` 自动给出结论。完整规则见 `capacity.py` 的文件说明。

## 命令

```sh
# 已执行一次；每个模型目录有排他标记，再次执行会拒绝
nohup caffeinate -i /opt/miniconda3/envs/erg/bin/python -B milestone_18_capacity/capacity.py --phase all > milestone_18_capacity/run.log 2>&1 &

# 只从已存结果重建表格、图和判读
/opt/miniconda3/envs/erg/bin/python -B milestone_18_capacity/capacity.py --phase report
```

`runtime.py` 把 `milestone_15_u_diffusion/` 加到 `sys.path`，以复用 M15 的模块。M17 的 `scaling.py` 按文件路径只读导入，复用其中的辅助函数。
