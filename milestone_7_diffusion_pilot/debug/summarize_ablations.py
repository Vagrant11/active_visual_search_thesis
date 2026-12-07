"""汇总已完成的消融、配对结果和完整性检查；不训练，不访问test。"""
import csv
import json
import numpy as np
import ablate as a
import diagnose as d


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    train=d.allowed_data('train')
    constant=np.flatnonzero(np.ptp(train['targets'],axis=0)==0)
    rows=[]
    audits=[]
    for stage,spec in a.STAGES.items():
        folder=a.path_for(stage)
        summary=json.loads((folder/'summary.json').read_text())
        for result in summary['results']:
            n=result['train_rows']
            run=folder/f'train_{n}'
            v=result['val']
            rows.append(dict(stage=stage,change=spec['name'],train_rows=n,
                reproduced=result['reproduced'],reproduction_samples=result['reproduction_samples'],
                gate_passed=summary['gate_passed'],max_node_error=result['max_node_error'],max_tf_error=result['max_tf_error'],
                **v))
            with np.load(run/'val_samples.npz') as archive:
                y=archive['values']
                violation=float(np.maximum(-y[:,:100],y[:,:100]-1).clip(0).max())
                error=float(abs(y[:,constant]-train['targets'][0,constant]).max())
                if spec['fixed']:
                    assert error==0
                if spec['scale']=='linear':
                    assert violation==0
                audits.append(dict(stage=stage,train_rows=n,val_max_bound_violation=violation,
                    val_max_constant_coordinate_error=error))
            # 配对采样的种子、条件顺序从第一项到最后一项完全相同。
            if n<480:
                original=read_csv(d.HERE/f'step3_overfit_{n}'/'samples.csv')
                now=read_csv(run/'reproduction.csv')
                assert [(r['phi_seed'],r['sample_id'],r['sample_seed']) for r in original]==[
                    (r['phi_seed'],r['sample_id'],r['sample_seed']) for r in now]
            with np.load(run/'val_samples.npz') as now:
                for i,phi in enumerate(now['phi_seed']):
                    assert now['sample_seed'][i]==20261009+10000+int(phi)*8+int(now['sample_id'][i])
    d.write_csv(a.OUT/'summary.csv',rows)
    d.write_csv(a.OUT/'numerical_audit.csv',audits)
    # 检查延长训练保留已有曲线；EMA推理权重逐元素等于同一次训练的影子。
    torch,_,_=d.torch_environment()
    for n in (1,8,480):
        short=a.path_for('4')/f'train_{n}'/'training_state.pt'
        long=a.path_for('5a')/f'train_{n}'/'training_state.pt'
        ema=a.path_for('5b')/f'train_{n}'/'model.pt'
        if long.exists():
            initial=torch.load(short,weights_only=True)
            final=torch.load(long,weights_only=True)
            assert initial['curves']==final['curves'][:len(initial['curves'])]
            assert initial['updates']==8000 and final['updates']==40000
            if ema.exists():
                used=torch.load(ema,weights_only=True)
                assert all(torch.equal(used[k],final['shadow'][k]) for k in used)
    # 仅改采样器时用同一旧480条权重，保存逐条前后配对值。
    old=[r for r in read_csv(d.FORMAL/'val_results.csv') if r['method']=='diffusion']
    new=read_csv(a.path_for('1')/'train_480'/'val_results.csv')
    lookup={(r['phi_seed'],r['sample_id']):r for r in old}
    pairs=[]
    for r in new:
        o=lookup[(r['phi_seed'],r['sample_id'])]
        pairs.append(dict(phi_seed=r['phi_seed'],sample_id=r['sample_id'],sample_seed=o['sample_seed'],
            original_tf=o['tf'],clipped_tf=r['tf'],original_out_of_bounds=o['out_of_bounds'],
            clipped_out_of_bounds=r['out_of_bounds'],original_out_of_bounds_tolerance=o['out_of_bounds_tolerance'],
            clipped_out_of_bounds_tolerance=r['out_of_bounds_tolerance'],
            original_ergodic=float(o['ergodic_metric']),clipped_ergodic=float(r['ergodic_metric'])))
    d.write_csv(a.OUT/'sampler_paired_val.csv',pairs)
    common=[r for r in pairs if np.isfinite(r['original_ergodic'])]
    paired=dict(n=len(pairs),common_metric_n=len(common),
        original_out_of_bounds_rate=np.mean([r['original_out_of_bounds']=='True' for r in pairs]),
        clipped_out_of_bounds_rate=np.mean([r['clipped_out_of_bounds']=='True' for r in pairs]),
        clipped_out_of_bounds_tolerance_rate=np.mean([r['clipped_out_of_bounds_tolerance']=='True' for r in pairs]),
        original_positive_tf=sum(float(r['original_tf'])>0 for r in pairs),
        original_ergodic_mean_common=np.mean([r['original_ergodic'] for r in common]),
        clipped_ergodic_mean_common=np.mean([r['clipped_ergodic'] for r in common]),
        clipped_ergodic_mean_all=np.mean([r['clipped_ergodic'] for r in pairs]))
    d.write_json(a.OUT/'sampler_paired_summary.json',paired)
    assert d.formal_metadata()==json.loads((d.HERE/'formal_metadata_before.json').read_text())
    d.write_json(a.OUT/'verification.json',dict(formal_unchanged=True,test_used=False,
        sample_seeds_and_conditions_matched=True,fixed_coordinates_exact=True,
        linear_output_bounds_exact=True,constant_dimensions=constant))
    lines=['# M7 train/val累计消融', '',
        '所有新代码和输出均在debug/；formal保持不变，未使用test。每个阶段只增加一项变化，固定种子、噪声日程、网络大小、Adam学习率0.001及batch64。没有重试、挑样本或选择最优checkpoint。', '',
        '本轮结果：第4项首次通过1条和8条的全部复现门槛，随后运行480条训练；第5a项仍通过，但480条模型的val E达标率由10%降至1.25%。第5b项EMA的单条复现失败（0/8），因此没有该项480条模型评测。数值稳定和可记忆已得到验证，但不能据此认定模型已能稳定生成合格搜索轨迹。', '',
        '复现定义：50个节点的最大欧氏误差≤0.01且|tf误差|≤0.01秒。1条用8个固定噪声样本、8条每条8个共64个样本，必须8/8及64/64才允许该阶段新训练480条。每个模型在全部20个val φ上各采8条，共160条。仅训练1/8条的val结果是外推诊断，不代表全数据模型的泛化。', '',
        '第1项复用旧权重；第2项开始的新训练均用有放回batch64抽样和最后权重；第1项旧480条权重原来用逐epoch打乱并按val噪声损失选checkpoint。因此旧480条与新480条并非严格单因素训练对照。1/8条累计消融的数据、训练抽样、初始化及采样噪声严格配对。', '',
        f'位置裁剪为[0,1]；tf裁剪为train范围[{train["tf"].min():.12f}, {train["tf"].max():.12f}]秒。后者是数据包络，不是planner的tf上限，会限制外推。第2项将这些区间线性映射到[-1,1]，phi Fourier条件的归一化始终不变。', '',
        '第4项排除维度0、1、2、3、98、99：首节点xy、第二节点xy、末节点xy。第二节点恒定源于零初速度与前向Euler离散。它们不加噪、不进入损失，初始化及每个反向步都写回已知值，保留101维网络大小以免同时改变容量。', '',
        '第5a项将8000更新延续到40000更新（保留优化器和随机数状态）；5b仅使用同一次训练的EMA影子权重，decay=0.999，不重新训练。EMA从第4项开始跟踪，但只在5b使用。', '',
        '|步骤|训练条数|复现|val越界率（严格 / 1e-6）|val E均值|val E中位数|E≤0.05|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        repro=f'{r["reproduced"]}/{r["reproduction_samples"]}' if r['reproduction_samples'] else '—'
        lines.append(f'|{r["stage"]} {r["change"]}|{r["train_rows"]}|{repro}|{r["out_of_bounds_rate"]:.2%} / {r["out_of_bounds_tolerance_rate"]:.2%}|{r["ergodic_mean"]:.6f}|{r["ergodic_median"]:.6f}|{r["ergodic_pass_rate"]:.2%}|')
    lines.extend(['', '复现的逐条误差、所有val轨迹和指标在各stage/train_N/中；summary.csv为机器可读汇总。E调用milestone_3/planner.py:87实际使用的get_ck与ErgodicMetric，dt=tf/50、basis=[8,8]，没有重新规划。', '',
        '## 仅改采样器的配对验证', '',
        f'同一旧480条权重、同一条件、同一采样种子：越界率由{paired["original_out_of_bounds_rate"]:.2%}变为{paired["clipped_out_of_bounds_rate"]:.2%}，允许1e-6舍入误差后为{paired["clipped_out_of_bounds_tolerance_rate"]:.2%}。原来只有{paired["original_positive_tf"]}/160条tf>0，E只对{len(common)}条有定义；在这同一子集上E均值由{paired["original_ergodic_mean_common"]:.6f}降为{paired["clipped_ergodic_mean_common"]:.6f}，裁剪后全160条E均值为{paired["clipped_ergodic_mean_all"]:.6f}。原始与裁剪后逐条结果见sampler_paired_val.csv。', '',
        '采样器将预测x0裁剪后代入q(x前一步|x当前,x0)的后验均值；没有额外修正轨迹。等价后验系数使用float32；最后一步显式用精确系数1、0。标准化尺度逆映射会产生极小边界舍入，严格与容差越界率同时保留，具体最大误差见numerical_audit.csv。', '',
        '## 为什么最高噪声步RMSE仍为0.329', '',
        '前向公式为x_t=√ᾱ_t x0+√(1−ᾱ_t) ε。ᾱ_99=2.42854e−7，因此x_t几乎就是ε。恒等预测ε_hat=x_t不需要训练，val RMSE仅0.000458932；旧网络为0.329397，约718倍。train也为0.329385，不能主要归因于val泛化差；网络连这一步容易的恒等关系也没有准确实现。详见../terminal_noise_identity/comparison.csv。', '',
        '原MLP没有输入到噪声输出的恒等残差连接，要用3层SiLU学出它（pilot.py:139–147）；训练在100个步数间均匀抽样（pilot.py:194），最高噪声步在期望上只占1%的目标，checkpoint按所有步数的综合val损失选择。这里的观测支持“模型近似/优化误差主导”；不能凭现有对照断言学习率、容量或训练长度中的哪一项是唯一原因。', '',
        '该误差经x0_hat=(x_t−√(1−ᾱ_t) ε_hat)/√ᾱ_t放大约2029倍，在首个反向后验均值中放大约31.6倍。0.329并不是这个任务不可避免的随机噪声，也不是已证实的采样索引/后验公式错误；此前用精确ε替换网络时，原采样器能以约10⁻⁷误差复现轨迹。', '',
        '## 解释边界', '',
        '裁剪带来的0%越界是显式约束的结果，不等于模型学会了动力学或覆盖。过拟合通过也只证明固定8条train轨迹的复现能力。当前每个阶段只运行一个固定训练种子；小样本外推波动不能证明泛化提升。此轮未重新评估test，也未把E达标称为全部planner约束达标。'])
    (a.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    # 展示全部复现误差，避免只画看起来好的采样。
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    stages=list(a.STAGES)
    for axis,key,title in zip(axes,('max_node_distance','abs_tf_error'),('Maximum node error','Absolute tf error (s)')):
        for j,stage in enumerate(stages):
            for count,offset,color in ((1,-.14,'tab:blue'),(8,.14,'tab:orange')):
                samples=read_csv(a.path_for(stage)/f'train_{count}'/'reproduction.csv')
                values=np.array([float(r[key]) for r in samples])
                x=j+offset+np.linspace(-.055,.055,len(values))
                axis.scatter(x,values,s=10,alpha=.65,color=color,label=f'{count} training rows' if j==0 else None)
        axis.axhline(.01,color='black',linestyle='--',label='Threshold 0.01')
        axis.set_yscale('log')
        axis.set_xticks(range(len(stages)),stages)
        axis.set_xlabel('Cumulative stage')
        axis.set_title(title)
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(a.OUT/'all_reproduction_errors.png',dpi=180)
    plt.close(fig)
    print(json.dumps(paired,indent=2))


if __name__=='__main__':
    main()
