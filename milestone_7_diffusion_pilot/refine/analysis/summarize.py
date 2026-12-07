"""从已保存的val分析生成分布、图和报告，不再求解。"""
import csv
import json
import numpy as np
import run_analysis as r


def describe(values):
    a=np.asarray([v for v in values if v is not None and np.isfinite(v)],dtype=float)
    if not len(a): return dict(n=0)
    return dict(n=len(a),mean=float(a.mean()),std=float(a.std()),min=float(a.min()),
        p05=float(np.quantile(a,.05)),p25=float(np.quantile(a,.25)),median=float(np.median(a)),
        p75=float(np.quantile(a,.75)),p95=float(np.quantile(a,.95)),max=float(a.max()))


def flatten(row,subset,fields):
    for key in fields:
        row.update({key+'_'+k:v for k,v in describe([a.get(key) for a in subset]).items()})


def read_csv(path):
    with path.open() as handle: return list(csv.DictReader(handle))


def scaling_summary():
    rows=json.loads((r.HERE/'scaling_results.json').read_text())
    summary=[]
    fields=('scale_factor','scaled_tf','ratio_to_ETO_mean','ratio_to_ETO_min','E_original','E_variant','E_change','max_position_change','initial_speed_after_scaling')
    for method in ('diffusion','regression'):
        for variant in ('raw','smoothed'):
            selected=[a for a in rows if a['method']==method and a['variant']==variant]
            row=dict(method=method,variant=variant,n=len(selected),phi_count=len({a['phi_seed'] for a in selected}))
            flatten(row,selected,fields)
            row.update(E_increased_n=sum(a['E_change']>1e-12 for a in selected),E_decreased_n=sum(a['E_change']< -1e-12 for a in selected))
            for label in ('050','055','060'): row['E_le_'+label+'_rate']=np.mean([a['E_le_'+label] for a in selected])
            summary.append(row)
    r.write_csv(r.HERE/'scaling_summary.csv',summary); r.write_json(r.HERE/'scaling_summary.json',summary)
    per_phi=[]
    for phi in sorted({x['phi_seed'] for x in rows}):
        for method in ('diffusion','regression'):
            for variant in ('raw','smoothed'):
                s=[x for x in rows if x['phi_seed']==phi and x['method']==method and x['variant']==variant]
                row=dict(phi_seed=phi,method=method,variant=variant)
                flatten(row,s,fields); per_phi.append(row)
    r.write_csv(r.HERE/'scaling_per_phi.csv',per_phi)
    pairs=read_csv(r.HERE/'scaling_ratios_each_ETO.csv')
    pair_summary=[]
    for method in ('diffusion','regression'):
        for variant in ('raw','smoothed'):
            values=[float(x['ratio']) for x in pairs if x['method']==method and x['variant']==variant]
            pair_summary.append(dict(method=method,variant=variant,**describe(values)))
    r.write_csv(r.HERE/'scaling_each_ETO_distribution.csv',pair_summary)
    lines=['# val时间缩放与逐迭代收敛分析','',
        '仅用20个val φ。时间缩放使用A已有的160条diffusion和20条回归轨迹，没有重新采样或求解；收敛分析对原默认、diffusion sample0完整初猜、最近邻完整初猜各重跑20次。所有新文件在refine/analysis/，旧文件不变。', '',
        '## 时间缩放','',
        '沿用dt=tf/50及零末端速度的重建。令V=max||v||₂，A=max|u分量|（可识别的u0…u48），缩放系数s=max(1,V,sqrt(A))。因为tf乘s后v除以s、u除以s²，这给出不缩短时间且满足物理速度与控制上限1的最小统一系数。计算后逐条重建复核，上限仅允许1e-12数值舍入。', '',
        '轻度平滑固定为一次三点滤波p̃_i=0.25p_(i−1)+0.5p_i+0.25p_(i+1)，只更新0基编号2…48；节点0、1、49保持输入原值。没有调参或重复平滑；保留首两节点使已有初速度关系不被改变。', '',
        '主参照为同一φ三条有效ETO解的tf均值，没有挑选最好的一条。下表是逐生成轨迹分布；diffusion每φ8条、回归每φ1条，因此各方法内φ等权。与三条ETO逐一比较、以及与最小ETO tf比较的分布也分别保留在CSV。', '',
        '|方法|处理|条数|s均值|缩放后tf/ETO均值：均值|中位数|P5—P95|范围|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for x in summary:
        lines.append(f'|{x["method"]}|{x["variant"]}|{x["n"]}|{x["scale_factor_mean"]:.4f}|{x["ratio_to_ETO_mean_mean"]:.4f}|{x["ratio_to_ETO_mean_median"]:.4f}|{x["ratio_to_ETO_mean_p05"]:.4f}—{x["ratio_to_ETO_mean_p95"]:.4f}|{x["ratio_to_ETO_mean_min"]:.4f}—{x["ratio_to_ETO_mean_max"]:.4f}|')
    lines.extend(['', '|方法|原E均值|平滑后E均值|ΔE均值|ΔE范围|E升高条数|', '|---|---:|---:|---:|---:|---:|'])
    for x in [a for a in summary if a['variant']=='smoothed']:
        lines.append(f'|{x["method"]}|{x["E_original_mean"]:.6f}|{x["E_variant_mean"]:.6f}|{x["E_change_mean"]:+.6f}|{x["E_change_min"]:+.6f}—{x["E_change_max"]:+.6f}|{x["E_increased_n"]}/{x["n"]}|')
    lines.extend(['', '单纯时间缩放不改变E：原get_ck函数乘dt/tf，而dt=tf/50，因此比例恒为1/50。已用原函数逐条计算确认；平滑改变位置，故E可能增大或减小。来源：external/time_optimal_ergodic_search/time_opt_erg_lib/fourier_utils.py:12；度量调用与milestone_3/planner.py:87相同。', '',
        '缩放只解决速度/加速度上限，不自动修复覆盖、位置端点或严格初速度边界。回归原有的端点偏差仍然保留，不能把这些轨迹统称为planner有效解；未重新计算检测概率。', '',
        '明细：scaling_results.csv；分布：scaling_summary.csv、scaling_each_ETO_distribution.csv；逐φ：scaling_per_phi.csv；处理后的轨迹：scaled_trajectories.npz。'])
    return lines,rows


def convergence_summary(lines):
    rows=json.loads((r.HERE/'convergence_results.json').read_text())
    assert len(rows)==60
    summary=[]
    fields=('first_hit_iteration','first_hit_wall_seconds','first_hit_excluding_logging_seconds','iterations',
        'optimizer_wall_seconds','optimizer_excluding_logging_seconds','callback_logging_seconds','initial_logging_seconds','planning_seconds_including_compile')
    for group,name in r.GROUPS.items():
        s=[a for a in rows if a['group']==group]
        row=dict(group=group,name=name,n=len(s),valid_n=sum(a['valid'] for a in s),criterion_reached_n=sum(bool(a.get('criterion_reached')) for a in s),
            first_hit_not_sustained_n=sum(a.get('criterion_reached',False) and not a.get('stayed_within_after_first_hit',False) for a in s))
        flatten(row,s,fields); summary.append(row)
    r.write_csv(r.HERE/'convergence_summary.csv',summary); r.write_json(r.HERE/'convergence_summary.json',summary)
    traces=[]
    for row in rows:
        path=r.HERE/'runs'/f'phi_{row["phi_seed"]:03d}'/f'group_{row["group"]}'/'convergence.csv'
        if path.exists():
            for entry in read_csv(path): traces.append(dict(phi_seed=row['phi_seed'],group=row['group'],**entry))
    r.write_csv(r.HERE/'all_iterations.csv',traces)
    lines.extend(['', '## 收敛记录','',
        '复用上次B的默认组、diffusion sample0完整注入、最近邻完整注入的已存初猜；固定γ=0.05、50节点、maxiter=600。60次独立进程串行运行，保持上次冻结顺序的相对次序，每组每φ仅一次，不重试。没有用平滑/缩放轨迹作初猜。', '',
        '通过原scipy SLSQP callback记录每个主迭代，不记录线搜索内部试探步；另记初始状态为迭代0。E直接从planner实际约束向量的首项gamma−E读取，等式取max|eq|，不等式取max(0,−min(ineq_scipy))，包含覆盖、控制、工作空间、速度、tf和全部动力学/边界约束。', '',
        '首次命中条件：max|eq|≤1e-3且最大不等式违反≤1e-3且|tf_k−tf_final|/|tf_final|≤0.01。tf_final是本次求解自己的最终值，不是别组或最好ETO值。final单独记录核对，不伪造额外迭代。', '',
        '|组|有效/尝试|命中/尝试|首次回调更新数：均值/中位数/范围|首次时间(s)：均值/中位数/范围（扣记录开销）|首次墙钟均值(s)|最终SLSQP nit均值|命中后再次离开条件|',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for x in summary:
        k='first_hit_iteration';t='first_hit_excluding_logging_seconds'
        if x[k+'_n']:
            iterations=f'{x[k+"_mean"]:.2f} / {x[k+"_median"]:.1f} / {x[k+"_min"]:.0f}—{x[k+"_max"]:.0f}'
            timing=f'{x[t+"_mean"]:.4f} / {x[t+"_median"]:.4f} / {x[t+"_min"]:.4f}—{x[t+"_max"]:.4f}'
        else: iterations=timing='未达到'
        lines.append(f'|{x["name"]}|{x["valid_n"]}/{x["n"]}|{x["criterion_reached_n"]}/{x["n"]}|{iterations}|{timing}|{x.get("first_hit_wall_seconds_mean",float("nan")):.4f}|{x.get("iterations_mean",float("nan")):.1f}|{x["first_hit_not_sustained_n"]}|')
    lines.extend(['', '时间从进入SLSQP优化器开始，初始状态迭代0记为0秒，不含JAX编译。墙钟时间取callback入口；校正时间减去此前累计测得的callback约束计算、记录和写入开销，两种值都保留。逐次求解的初始记录开销、全部callback开销、优化总时间及含编译时间也保留。扣除记录开销是时间估计，并不能完全消除缓存或调度影响。', '',
        '迭代编号说明：CSV的iteration在initial/callback行表示连续的回调更新序号；final行记录求解器返回的nit。57次运行两者一致，3次不一致：φ53最近邻409次回调、nit=410；φ143默认345次回调、nit=346；φ128默认239次回调、nit=240。因此首次命中表明确按实际回调更新次数统计，不能把这3条的回调序号当作已核实的SLSQP内部编号。全部实际回调和最终状态均保留，没有猜测内部缺号位置或追加求解；对照见callback_count_audit.csv。', '',
        '这是使用最终tf作参照的事后收敛诊断，不是可以直接在线使用的停机规则。1e-3也比原planner的等式1e-5、不等式1e-6容差宽松。首次命中不要求之后一直满足；表中另列命中后离开条件的次数。失败或未达到者保留在20的分母中，首次时间缺失不记成0。', '',
        '逐次结果：convergence_results.csv；分布：convergence_summary.csv；所有迭代：all_iterations.csv；每次的原始记录和最终解：runs/phi_*/group_*/。'])
    return traces


def plot_scaling(rows):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for method,color in (('diffusion','tab:blue'),('regression','tab:orange')):
        for variant,style in (('raw','-'),('smoothed','--')):
            values=np.sort([a['ratio_to_ETO_mean'] for a in rows if a['method']==method and a['variant']==variant])
            axes[0].step(values,np.arange(1,len(values)+1)/len(values),where='post',color=color,ls=style,label=f'{method} {variant}')
        s=[a for a in rows if a['method']==method and a['variant']=='smoothed']
        axes[1].scatter([a['E_original'] for a in s],[a['E_variant'] for a in s],s=12,alpha=.65,color=color,label=method)
    axes[0].set(xlabel='Scaled tf / same-phi mean ETO tf',ylabel='Empirical CDF'); axes[0].axvline(1,color='grey',lw=1)
    axes[1].plot([.045,.095],[.045,.095],color='grey',ls='--')
    axes[1].set(xlabel='E before smoothing',ylabel='E after smoothing')
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.savefig(r.HERE/'scaling_distribution.png',dpi=180); plt.close(fig)


def plot_convergence(traces):
    import matplotlib.pyplot as plt
    for xkey,filename in (('iteration','convergence_by_iteration.png'),('elapsed_optimizer_excluding_logging_seconds','convergence_by_time.png')):
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        keys=('relative_tf_error_to_final','ergodic_metric','max_equality_residual','max_inequality_violation')
        for group,color in ((1,'tab:grey'),(3,'tab:blue'),(8,'tab:green')):
            for n,phi in enumerate(sorted({a['phi_seed'] for a in traces})):
                selected=[a for a in traces if a['group']==group and a['phi_seed']==phi and a['event']!='final']
                for ax,key in zip(axes.ravel(),keys):
                    values=np.array([float(a[key]) for a in selected])
                    ax.plot([float(a[xkey]) for a in selected],np.maximum(values,1e-16),color=color,alpha=.35,lw=.8,label=r.GROUPS[group] if n==0 else None)
        for ax,key,threshold in zip(axes.ravel(),keys,(.01,.051,.001,.001)):
            ax.set_yscale('log'); ax.set(xlabel='Callback update count' if xkey=='iteration' else xkey,ylabel=key)
            ax.axhline(threshold,color='black',ls='--',lw=.8); ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        fig.savefig(r.HERE/filename,dpi=170); plt.close(fig)


if __name__=='__main__':
    lines,rows=scaling_summary(); plot_scaling(rows)
    if (r.HERE/'convergence_results.json').exists():
        traces=convergence_summary(lines); plot_convergence(traces)
    else: lines.extend(['','60次收敛记录仍在运行，尚不汇总未完成的组间结果。'])
    (r.HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Analysis report updated without new sampling or optimization.',flush=True)
