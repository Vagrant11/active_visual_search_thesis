"""仅汇总refine中的train/val结果，不训练、不求解、不选择更好样本。"""
import itertools
import json
import numpy as np
import experiment as e


def stats(values):
    v=np.asarray([x for x in values if x is not None and np.isfinite(x)],dtype=float)
    return dict(n=len(v),mean=float(v.mean()) if len(v) else None,median=float(np.median(v)) if len(v) else None,
                min=float(v.min()) if len(v) else None,max=float(v.max()) if len(v) else None,
                std=float(v.std()) if len(v) else None)


def flatten_stats(row,records,fields):
    for field in fields:
        row.update({field+'_'+k:v for k,v in stats([r.get(field) for r in records]).items()})


def fmt(x,digits=5):
    return 'NA' if x is None else f'{x:.{digits}f}'


def sci(x):
    return 'NA' if x is None else f'{x:.3e}'


def summarize_A():
    rows=json.loads((e.HERE/'A_results.json').read_text())
    samples=e.load(e.HERE/'A_samples.npz')
    summaries=[]
    fields=('ergodic_metric','max_speed','max_abs_acceleration_component','start_error','end_error','endpoint_max_component_error',
            'detection_probability','conditional_mean_t_find','generation_seconds','tf')
    for method in ('diffusion','regression','nearest_neighbor','ETO'):
        r=[x for x in rows if x['method']==method]
        summary=dict(method=method,n=len(r),phi_count=len({x['phi_seed'] for x in r}),
            evaluation_errors=sum(bool(x['evaluation_error']) for x in r))
        for flag in ('E_le_050','E_le_055','E_le_060','out_of_bounds','out_of_bounds_tolerance','speed_fail','acceleration_fail','endpoint_fail','initial_velocity_fail','dynamics_fail'):
            summary[flag+'_rate']=sum(bool(x[flag]) for x in r)/len(r)
        summary['E_le_050_plus_1e6_rate']=np.mean([x['ergodic_metric'] is not None and x['ergodic_metric']<=.050001 for x in r])
        flatten_stats(summary,r,fields)
        summaries.append(summary)
    e.write_csv(e.HERE/'A_summary.csv',summaries)
    e.write_json(e.HERE/'A_summary.json',summaries)
    pairs=[]; per_phi=[]
    for phi in np.unique(samples['phi_seed']):
        eto=[r for r in rows if r['phi_seed']==phi and r['method']=='ETO']
        eto_mean={field:stats([r[field] for r in eto])['mean'] for field in ('ergodic_metric','detection_probability','conditional_mean_t_find','tf')}
        for method in ('diffusion','regression','nearest_neighbor','ETO'):
            ids=np.flatnonzero((samples['phi_seed']==phi)&(samples['method']==method))
            selected=[rows[i] for i in ids]
            row=dict(phi_seed=int(phi),method=method,n=len(selected))
            flatten_stats(row,selected,fields)
            for flag in ('E_le_050','E_le_055','E_le_060','speed_fail','acceleration_fail','endpoint_fail'):
                row[flag+'_rate']=sum(bool(r[flag]) for r in selected)/len(selected)
            for field in eto_mean:
                row['delta_vs_eto_mean_'+field]=row[field+'_mean']-eto_mean[field] if row[field+'_mean'] is not None else None
            per_phi.append(row)
            for i,j in itertools.combinations(ids,2):
                a,b=samples['values'][i],samples['values'][j]
                pairs.append(dict(phi_seed=int(phi),method=method,sample_a=int(samples['sample_id'][i]),sample_b=int(samples['sample_id'][j]),
                    mean_node_distance=float(np.linalg.norm((a[:100]-b[:100]).reshape(50,2),axis=1).mean()),abs_tf_difference=float(abs(a[100]-b[100]))))
    e.write_csv(e.HERE/'A_per_phi_vs_ETO.csv',per_phi)
    e.write_csv(e.HERE/'A_diversity_pairs.csv',pairs)
    diversity={method:{field:stats([r[field] for r in pairs if r['method']==method]) for field in ('mean_node_distance','abs_tf_difference')} for method in ('diffusion','ETO')}
    e.write_json(e.HERE/'A_diversity_summary.json',diversity)
    lines=['# M7 refine：完整评测及八组热启动','',
        '仅使用train/val；新增代码、结果和缓存均在refine/。原模型与数据文件保持不变，没有重新训练或使用test。', '',
        'A使用20个val φ：第4项修复后的8000更新非EMA diffusion每φ8条，原回归与最近邻每φ1条，并保留已存ETO每φ3条。全部输出经固定种子重放，与旧输出在绝对误差1e-7内一致。', '',
        '## A：补全评测','',
        '|方法|轨迹数|E均值|E≤0.05|E≤0.055|E≤0.06|速度超限|加速度超限|Pdet均值|条件Tfind均值(s)|生成/求解均值(s)|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f'|{r["method"]}|{r["n"]}|{fmt(r["ergodic_metric_mean"])}|{r["E_le_050_rate"]:.2%}|{r["E_le_055_rate"]:.2%}|{r["E_le_060_rate"]:.2%}|{r["speed_fail_rate"]:.2%}|{r["acceleration_fail_rate"]:.2%}|{fmt(r["detection_probability_mean"])}|{fmt(r["conditional_mean_t_find_mean"])}|{fmt(r["generation_seconds_mean"],7)}|')
    lines.extend(['', '这些是逐轨迹宏平均；每个方法内部各φ权重相同，条件Tfind仅在该条轨迹检测到的φ概率质量上求平均。没有按可行性过滤生成轨迹；不可计算的值和计数单独保留。Pdet较高不代表运动约束可行。', '',
        'E复用milestone_3/planner.py:87实际函数；检测复用milestone_4/analyze_pilot.py:177和:43，cutoff为各自tf，权重为当前val φ。原ETO三次解的E、检测概率和条件时间均与数据集保存值在1e-12内一致。', '',
        '原ETO的严格E≤0.05比例为0%，是因为全部结果仅以约10⁻¹¹量级超出边界；在planner允许的1e-6不等式容差下为100%。未将严格阈值偷偷替换为容差口径；两列均保存在A_summary.csv。', '',
        '|方法|起点误差均值/最大值|终点误差均值/最大值|端点超限率|',
        '|---|---:|---:|---:|'])
    for r in summaries:
        lines.append(f'|{r["method"]}|{r["start_error_mean"]:.8g} / {r["start_error_max"]:.8g}|{r["end_error_mean"]:.8g} / {r["end_error_max"]:.8g}|{r["endpoint_fail_rate"]:.2%}|')
    lines.extend(['', '速度v0…v48由位置差分除以dt=tf/50获得，v49使用零速度边界；加速度检查u0…u48。u49无法由位置恢复，因此A未声称检查了这个未识别控制量。速度检查||v||²≤1+1e-6，控制分量检查|u|≤1+1e-6；端点逐分量误差容差1e-5，表中误差是欧氏距离。', '',
        '|同一φ的两两差异|对数|节点平均距离均值|绝对tf差均值(s)|',
        '|---|---:|---:|---:|'])
    for method,v in diversity.items():
        lines.append(f'|{method}|{v["mean_node_distance"]["n"]}|{fmt(v["mean_node_distance"]["mean"],8)}|{fmt(v["abs_tf_difference"]["mean"],8)}|')
    lines.extend(['', '节点距离采用相同归一化时间节点k/50上的欧氏距离再平均。diffusion共20×28=560对，ETO共20×3=60对。没有对齐或挑选最相近的轨迹。', '',
        '生成时间为CPU单条推理（diffusion完整100步）及逆归一化，不包括加载模型和文件IO；最近邻包含对有效train数据的查询。表中ETO时间是已存含编译求解时间，纯优化时间可在数据索引和B表查看。首条推理未剔除，不进行反复计时择优。', '',
        '明细：A_results.csv、A_summary.csv、A_per_phi_vs_ETO.csv、A_diversity_pairs.csv；全部轨迹在A_samples.npz。'])
    return lines


def summarize_B(lines):
    rows=json.loads((e.HERE/'B_results.json').read_text())
    assert len(rows)==160 and len({(r['phi_seed'],r['group']) for r in rows})==160
    summary=[]
    all_fields=('iterations','optimizer_seconds_excluding_audit','planning_seconds_excluding_audit','generation_plus_planning_seconds',
        'initial_max_equality_residual','initial_max_inequality_violation','initial_to_final_mean_node_distance','initial_to_final_max_node_distance','initial_to_final_abs_tf_difference')
    for group,name in e.GROUPS.items():
        selected=[r for r in rows if r['group']==group]
        valid=[r for r in selected if r['valid']]
        row=dict(group=group,name=name,n=len(selected),valid_n=len(valid),valid_rate=len(valid)/len(selected),
            solver_success_n=sum(bool(r['solver_success']) for r in selected),exception_n=sum(bool(r.get('error')) for r in selected))
        flatten_stats(row,selected,all_fields)
        for label,subset in (('valid',valid),('all_returned',selected)):
            tmp={}; flatten_stats(tmp,subset,('tf','ergodicity','detection_probability','conditional_mean_t_find'))
            row.update({label+'_'+k:v for k,v in tmp.items()})
        summary.append(row)
    e.write_csv(e.HERE/'B_summary.csv',summary)
    e.write_json(e.HERE/'B_summary.json',summary)
    lookup={(r['phi_seed'],r['group']):r for r in rows}
    paired=[]
    for (phi,g),r in sorted(lookup.items()):
        baseline=lookup[(phi,1)]
        p=dict(phi_seed=phi,group=g,default_valid=baseline['valid'],valid=r['valid'],both_valid=bool(baseline['valid'] and r['valid']))
        for key in ('tf','iterations','optimizer_seconds_excluding_audit','planning_seconds_excluding_audit','generation_plus_planning_seconds','detection_probability','conditional_mean_t_find'):
            a,b=r.get(key),baseline.get(key)
            p['delta_'+key]=a-b if a is not None and b is not None else None
        a,b=r.get('optimizer_seconds_excluding_audit'),baseline.get('optimizer_seconds_excluding_audit')
        p['optimization_speedup']=b/a if a and b else None
        paired.append(p)
    e.write_csv(e.HERE/'B_paired_vs_default.csv',paired)
    # 与同一φ默认组配对，避免仅比较各组均值而掩盖局部解差异。
    paired_summary=[]
    for group,name in e.GROUPS.items():
        chosen=[r for r in paired if r['group']==group and r['both_valid']]
        r=dict(group=group,name=name,both_valid_n=len(chosen))
        flatten_stats(r,chosen,('delta_tf','delta_iterations','delta_optimizer_seconds_excluding_audit',
            'delta_planning_seconds_excluding_audit','delta_detection_probability','delta_conditional_mean_t_find','optimization_speedup'))
        paired_summary.append(r)
    e.write_csv(e.HERE/'B_paired_summary.csv',paired_summary)
    lines.extend(['', '## B：八组各20次独立求解','',
        '固定顺序种子20261011；每次一个独立进程串行执行，gamma=0.05、50节点、maxiter=600。失败和异常计入20的有效率分母，不重试。diffusion sample_id=0固定；第4组在求解前仅依据8条样本的原始E选最小，平局按sample_id，选择依据在B_selection.json。', '',
        '位置组只替换xy，其余保持planner默认v=0、u=0、tf=10。完整组使用预测tf，v0…48=diff(xy)/(tf/50)，v49=0，u0…48=diff(v)/(tf/50)，未识别的u49设为0。最近邻完整组直接用对应train ETO解的全部x、u、tf。均不额外修正位置、端点或超限控制。', '',
        '|组|方法|有效|迭代均值|纯优化均值(s)|含编译均值(s)|生成+选择+规划均值(s)|有效tf均值|有效Pdet均值|有效条件Tfind均值(s)|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in summary:
        lines.append(f'|{r["group"]}|{r["name"]}|{r["valid_n"]}/{r["n"]}|{fmt(r["iterations_mean"],1)}|{fmt(r["optimizer_seconds_excluding_audit_mean"],3)}|{fmt(r["planning_seconds_excluding_audit_mean"],3)}|{fmt(r["generation_plus_planning_seconds_mean"],3)}|{fmt(r["valid_tf_mean"])}|{fmt(r["valid_detection_probability_mean"])}|{fmt(r["valid_conditional_mean_t_find_mean"])}|')
    lines.extend(['', '迭代及耗时包含所有有返回值的尝试；tf、检测概率及条件Tfind主表仅汇总有效解。CSV另存全部可评测返回轨迹的结果与各指标有效计数；无效轨迹的检测概率不冒充可执行方案。纯优化计时直接包围原scipy minimize；含编译规划计时扣除新增初猜约束审计的耗时，同时保留原始计时字段。第4组总时间含8条生成和8次E计算及选择，不含为报告计算的检测指标。', '',
        '|组|初猜最大等式残差：均值/最大|初猜最大不等式违反：均值/最大|初猜→最终节点平均距离：均值|绝对tf变化：均值|',
        '|---|---:|---:|---:|---:|'])
    for r in summary:
        lines.append(f'|{r["group"]}|{sci(r["initial_max_equality_residual_mean"])} / {sci(r["initial_max_equality_residual_max"])}|{sci(r["initial_max_inequality_violation_mean"])} / {sci(r["initial_max_inequality_violation_max"])}|{fmt(r["initial_to_final_mean_node_distance_mean"],6)}|{fmt(r["initial_to_final_abs_tf_difference_mean"],6)}|')
    lines.extend(['', '初猜残差直接调用planner传给SLSQP的已编译约束（phik已替换为当前val φ），没有另写约束近似：等式取max|eq|；scipy不等式约定为≥0，违反取max(0,−min(ineq))。完整残差向量、实际注入x/u/tf及最终轨迹保存在B_runs/phi_*/group_*/。', '',
        '原始值、组内min/max/std与缺失计数见B_summary.csv；每个φ相对默认组的迭代、时间、tf、检测差异见B_paired_vs_default.csv。', '',
        '此实验只有20个val φ和每组一次求解；不据此宣称test泛化或稳定的硬件加速比。初猜E最小不保证动力学违反最小，也不保证最终时间最短。'])
    by_group={r['group']:r for r in summary}
    baseline=by_group[1]['optimizer_seconds_excluding_audit_mean']
    lines.extend(['', '## 本轮观察与核查', '',
        'diffusion的覆盖指标已接近目标，但全部160条都存在重建加速度超限；回归也全部超限。两者直接输出仍不能视为可执行轨迹。最近邻保留了训练ETO解的动力学可行性，但换到当前φ后覆盖约束可能违反。', '',
        f'完整热启动中，diffusion sample0相对默认的平均纯优化时间降低{1-by_group[3]["optimizer_seconds_excluding_audit_mean"]/baseline:.2%}；最近邻完整注入降低{1-by_group[8]["optimizer_seconds_excluding_audit_mean"]/baseline:.2%}，20个φ中有{sum(r["optimization_speedup"]>1 for r in paired if r["group"]==8)}个更快。时间比是单次CPU实验的观测，不是重复基准测试。', '',
        f'最小E完整注入相对sample0完整注入：平均优化时间{by_group[3]["optimizer_seconds_excluding_audit_mean"]:.3f}→{by_group[4]["optimizer_seconds_excluding_audit_mean"]:.3f}秒，平均tf {by_group[3]["valid_tf_mean"]:.5f}→{by_group[4]["valid_tf_mean"]:.5f}秒，平均Pdet {by_group[3]["valid_detection_probability_mean"]:.5f}→{by_group[4]["valid_detection_probability_mean"]:.5f}。没有观察到进一步的平均求解加速。', '',
        '完整diffusion初猜的动力学和端点等式残差接近浮点精度，但主要不等式违反来自重建控制量。完整回归还保留了预测端点/初速度误差；最近邻完整初猜主要违反当前φ的覆盖约束。分项证据见B_initial_constraint_breakdown.csv。', '',
        'verification.json记录160次注入核查；default_vs_saved_ETO.csv记录20个默认解与原数据的逐项比较。默认解的位置、速度、控制量、tf全部逐项相同；全部旧文件的大小与修改时间保持不变。B_complete.json记录160次串行实验的墙钟用时。'])
    return summary


def plots():
    import matplotlib.pyplot as plt
    samples=e.load(e.HERE/'A_samples.npz')
    # 全部20个φ都画，不选择看起来好的案例。
    fig,axes=plt.subplots(4,5,figsize=(17,13),layout='constrained')
    colors=dict(diffusion='tab:blue',regression='tab:orange',nearest_neighbor='tab:green',ETO='black')
    for ax,phi in zip(axes.ravel(),np.unique(samples['phi_seed'])):
        for method in ('ETO','diffusion','regression','nearest_neighbor'):
            ids=np.flatnonzero((samples['phi_seed']==phi)&(samples['method']==method))
            for k,i in enumerate(ids):
                xy=samples['values'][i,:100].reshape(50,2)
                ax.plot(xy[:,0],xy[:,1],color=colors[method],alpha=.45 if method in ('diffusion','ETO') else .85,
                        lw=1,label=method if k==0 else None)
        ax.set(xlim=(0,1),ylim=(0,1),title=f'val phi {phi}',aspect='equal')
    axes[0,0].legend(fontsize=7)
    fig.savefig(e.HERE/'A_all_val_trajectories.png',dpi=150)
    plt.close(fig)
    if not (e.HERE/'B_results.json').exists(): return
    rows=json.loads((e.HERE/'B_results.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for ax,key in zip(axes,('optimizer_seconds_excluding_audit','tf','initial_to_final_mean_node_distance')):
        for phi in sorted({r['phi_seed'] for r in rows}):
            selected=sorted([r for r in rows if r['phi_seed']==phi],key=lambda r:r['group'])
            ax.plot([r['group'] for r in selected],[r.get(key,np.nan) for r in selected],'.-',alpha=.3,lw=.7)
        ax.set(xlabel='Group',title=key,xticks=list(e.GROUPS))
        ax.grid(alpha=.2)
    fig.savefig(e.HERE/'B_all_phi_paired.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    lines=summarize_A()
    if (e.HERE/'B_results.json').exists(): summarize_B(lines)
    else: lines.extend(['','B仍在运行；本报告暂不包含未完成的组间结论。'])
    (e.HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    plots()
    print('Report and summaries updated; no generation or planner call.',flush=True)
