"""引导实验汇总与配对图；只读取guidance和M9已保存的val结果。"""
import csv
import itertools
import json
import numpy as np
import experiment as e


def fmt(x,n=5):return 'NA' if x is None else f'{x:.{n}f}'


def route_diversity(folder,reference):
    rows=json.loads((folder/'val_results.json').read_text());samples=e.load(folder/'val_samples.npz')
    per_phi=[];pairs=[]
    for setting in dict.fromkeys(r['setting'] for r in rows):
        for phi in sorted({r['phi_seed'] for r in rows if r['setting']==setting}):
            ids=[i for i,r in enumerate(rows) if r['setting']==setting and r['phi_seed']==phi]
            r=[rows[i] for i in ids]
            raw={a['route_side'] for a in r if a['finite']}
            safe={a['route_side'] for a in r if a['finite'] and not a['rectangle_collision'] and not a['safety_circle_fail_planner_tolerance']}
            eto={a['route_side'] for a in reference if a['phi_seed']==phi and a['method']=='ETO' and a['eto_valid']}
            entry=dict(setting=setting,phi_seed=phi,n=len(r),raw_categories=';'.join(sorted(raw)),raw_category_count=len(raw),
                safe_categories=';'.join(sorted(safe)),safe_category_count=len(safe),ETO_categories=';'.join(sorted(eto)),ETO_category_count=len(eto),
                ETO_categories_recovered=len(safe&eto),covers_all_ETO_categories=bool(eto and eto<=safe),
                safe_trajectory_count=sum(a['finite'] and not a['rectangle_collision'] and not a['safety_circle_fail_planner_tolerance'] for a in r))
            entry.update(e.summarize_rows(r))
            per_phi.append(entry)
            for i,j in itertools.combinations(ids,2):
                a,b=samples['values'][i],samples['values'][j]
                pairs.append(dict(setting=setting,phi_seed=phi,sample_a=rows[i]['sample_id'],sample_b=rows[j]['sample_id'],
                    mean_node_distance=float(np.linalg.norm((a[:100]-b[:100]).reshape(50,2),axis=1).mean()),abs_tf_difference=float(abs(a[100]-b[100]))))
    e.write_csv(folder/'per_phi.csv',per_phi);e.write_csv(folder/'diversity_pairs.csv',pairs)
    summary=[]
    for setting in dict.fromkeys(r['setting'] for r in rows):
        selected=[r for r in per_phi if r['setting']==setting]
        entry=dict(setting=setting,phi_count=len(selected),covers_all_ETO_phi=sum(r['covers_all_ETO_categories'] for r in selected),
            mean_raw_category_count=float(np.mean([r['raw_category_count'] for r in selected])),
            mean_safe_category_count=float(np.mean([r['safe_category_count'] for r in selected])))
        for key in ('mean_node_distance','abs_tf_difference'):
            entry.update({key+'_'+k:v for k,v in e.stats([r[key] for r in pairs if r['setting']==setting]).items()})
        summary.append(entry)
    e.write_csv(folder/'route_diversity_summary.csv',summary);e.write_json(folder/'route_diversity_summary.json',summary)
    return per_phi,summary


def paired_effects(rows,samples):
    lookup={(r['setting'],r['phi_seed'],r['sample_id']):i for i,r in enumerate(rows)}
    pairs=[]
    def add(before,after,kind):
        for key,i in lookup.items():
            if key[0]!=after:continue
            j=lookup[(before,key[1],key[2])]
            a,b=rows[j],rows[i]
            pair=dict(comparison=kind,before=before,after=after,phi_seed=key[1],sample_id=key[2],
                same_sample_seed=a['sample_seed']==b['sample_seed'],
                fixed_rectangle_collision=bool(a['rectangle_collision'] and not b['rectangle_collision']),
                introduced_rectangle_collision=bool(not a['rectangle_collision'] and b['rectangle_collision']),
                fixed_circle_violation=bool(a['safety_circle_fail_planner_tolerance'] and not b['safety_circle_fail_planner_tolerance']),
                introduced_circle_violation=bool(not a['safety_circle_fail_planner_tolerance'] and b['safety_circle_fail_planner_tolerance']),
                mean_node_distance=float(np.linalg.norm((samples['values'][i,:100]-samples['values'][j,:100]).reshape(50,2),axis=1).mean()))
            for metric in ('ergodic_metric','detection_probability','conditional_mean_t_find','generation_seconds','tf'):
                pair['delta_'+metric]=b[metric]-a[metric] if b[metric] is not None and a[metric] is not None else None
            pairs.append(pair)
    for eta in e.STRENGTHS:
        add(e.group_name(eta,False),e.group_name(eta,True),'projection_only')
        if eta:
            add(e.group_name(0.,False),e.group_name(eta,False),'guidance_without_projection')
            add(e.group_name(0.,True),e.group_name(eta,True),'guidance_with_projection')
    add('reg_raw','reg_project','regression_projection_only')
    add('reg_raw','reg_gd100_project','regression_GD_plus_projection')
    add('reg_project','reg_gd100_project','regression_GD_added_to_projection')
    e.write_csv(e.HERE/'paired_effects.csv',pairs)
    summary=[]
    for before,after in dict.fromkeys((r['before'],r['after']) for r in pairs):
        selected=[r for r in pairs if r['before']==before and r['after']==after]
        entry=dict(before=before,after=after,n=len(selected),comparison=selected[0]['comparison'])
        for flag in ('fixed_rectangle_collision','introduced_rectangle_collision','fixed_circle_violation','introduced_circle_violation'):
            entry[flag+'_count']=sum(r[flag] for r in selected)
        for k in ('delta_ergodic_metric','delta_detection_probability','delta_conditional_mean_t_find','delta_generation_seconds','delta_tf','mean_node_distance'):
            entry.update({k+'_'+field:value for field,value in e.stats([r[k] for r in selected]).items()})
        summary.append(entry)
    e.write_csv(e.HERE/'paired_summary.csv',summary)
    return summary


def report():
    rows=json.loads((e.HERE/'base/val_results.json').read_text())
    summaries=json.loads((e.HERE/'base/summary.json').read_text())
    samples=e.load(e.HERE/'base/val_samples.npz')
    post=json.loads((e.HERE/'post/summary.json').read_text())
    selection=json.loads((e.HERE/'selection.json').read_text())['selected']
    selected=selection['setting']
    per_phi,diversity=route_diversity(e.HERE/'base',rows)
    route_diversity(e.HERE/'post',rows)
    paired=paired_effects(rows,samples)
    table={r['setting']:r for r in summaries}
    baseline=table['diff_eta0_raw'];projection=table['diff_eta0_project'];winner=table[selected]
    lines=['# M9固定权重：避障引导与事后修正（仅val）','',
        '使用原M9 diffusion.pt，无重新训练、无新规划、无重采样或择优删样本。只使用20个val φ；每个diffusion设置160条，回归设置20条，100条已存ETO作参照。test未使用。', '',
        '## 冻结设置与实现', '',
        '安全圆直接取planner实际Environment.collision_disks：中心(0.5,0.5)，半径0.11399494936611662，含0.015安全余量。'
        '出处：milestone_3/experiment.py:20、26–27；planner.py:54、62–67检查完整线段的最短距离。', '',
        '损失为50个节点加49个相邻中点的sum(relu(r−distance)^2)，不取平均。在每个DDPM步的预测干净轨迹上，先反归一化为物理单位，'
        '沿负梯度修正一次，再恢复[0,1]位置范围和固定坐标，转回归一化单位继续原DDPM后验。中点梯度自动各分配一半给相邻节点。'
        '只对位置叶子张量求梯度，不穿过MLP，不对tf求梯度，权重冻结。后续网络仍可能间接改变最终tf，配对表保留Δtf。'
        '圆心退化情况固定沿+x向外处理，次数记入gradient_traces.csv。', '',
        '引导步长η=0、0.05、0.2、0.5，每步一次，无步长退火。每个φ/sample使用M9同一种子；η=0的160条输出已与原M9逐位一致，'
        '噪声随机调用顺序不变。新的有无末次投影版本来自同一条已生成轨迹，无重复采样。', '',
        '末次投影：圆内节点沿径向推至r+1e-6，只做一次，不投影中点或修复线段。投影节点在圆外不保证连接线段在圆外，最终仍用原M5完整线段碰撞检查。', '',
        '回归对照使用M9已保存的20条原始输出：(a)仅末次投影；(b)同一节点+中点损失、100步GD、步长0.2，然后一次投影。'
        'GD冻结首两节点和末节点原有坐标，保留原tf，不把回归端点写回精确边界；因此原回归的端点/初速度误差仍可能使完整约束失败。'
        '其余节点每步同样限制在[0,1]。以上步数和步长在看新结果前固定，不作val搜索。', '',
        '## 原始与投影后的指标', '',
        '|设置|n|实际矩形碰撞|安全圆违反¹|严格圆接触/侵入|E均值|E≤.05|E≤.055|E≤.06|Pdet|条件Tfind(s)|单条生成+处理(s)|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f'|{r["setting"]}|{r["n"]}|{r["rectangle_collision_rate"]:.2%}|{r["safety_circle_fail_planner_tolerance_rate"]:.2%}|'
            f'{r["safety_circle_collision_rate"]:.2%}|{fmt(r["ergodic_metric_mean"])}|{r["E_le_050_rate"]:.2%}|{r["E_le_055_rate"]:.2%}|{r["E_le_060_rate"]:.2%}|'
            f'{fmt(r["detection_probability_mean"])}|{fmt(r["conditional_mean_t_find_mean"])}|{fmt(r["generation_seconds_mean"],6)}|')
    lines.extend(['', '¹ 主口径沿用planner平方距离不等式容差：max(0,r²−d_min²)>1e-6。另保留原geometry_audit的严格接触/侵入率；ETO的边界浮点误差不当作明显穿障。'
        '实际矩形碰撞没有安全圆容差替代。所有比例都以该设置的全部样本为分母，未通过样本不剔除。', '',
        'E及检测完全复用M9评测函数，其中调用planner实际Fourier度量和M4 first_seen_grid/weighted_detection_stats。'
        'Pdet权重为当前val φ、截止各自tf；对碰撞轨迹仍保留几何重放数值，不能据此认为它可执行。所有阈值、端点、越界、动力学及逐φ指标见base/val_results.csv和base/per_phi.csv。', '',
        '## val选择与配对归因', '',
        f'按预先声明的规则选出 **{selected}**：先最低安全圆违反率，再最高E≤.055比例，再最低E均值；完全相同时取更小η、再取无投影。'
        '只在8个diffusion设置之间选择；选择使用val，因此结果是调参集上的描述，不能当作独立验证或test泛化。', '',
        f'同一批种子：无引导无投影的安全圆违反率{baseline["safety_circle_fail_planner_tolerance_rate"]:.2%}；'
        f'仅事后投影{projection["safety_circle_fail_planner_tolerance_rate"]:.2%}；选中设置{winner["safety_circle_fail_planner_tolerance_rate"]:.2%}。'
        f'对应实际矩形碰撞率为{baseline["rectangle_collision_rate"]:.2%}、{projection["rectangle_collision_rate"]:.2%}、{winner["rectangle_collision_rate"]:.2%}。', '',
        '|配对：之前→之后|修复矩形碰撞条数|新增矩形碰撞条数|修复安全圆违反条数|新增安全圆违反条数|平均ΔE|平均ΔPdet|',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for r in paired:
        lines.append(f'|{r["before"]}→{r["after"]}|{r["fixed_rectangle_collision_count"]}|{r["introduced_rectangle_collision_count"]}|'
            f'{r["fixed_circle_violation_count"]}|{r["introduced_circle_violation_count"]}|{fmt(r["delta_ergodic_metric_mean"])}|{fmt(r["delta_detection_probability_mean"])}|')
    lines.extend(['', 'guidance_with_projection比较每个η+投影与η=0+投影，隔离单纯投影之外的差异；projection_only比较同η的投影前后。'
        '回归GD+投影与仅投影的配对差异单列。不同模型间并非仅一个因素不同，不能仅凭回归/diffusion横向差异宣称引导机制的因果优势。', '',
        '## 绕行类别和采样差异', '',
        '侧别复用M8使用的M5 route_side：右下、左上、mixed（两侧均经过），并保存交点序列。不是严格同伦分类。'
        '安全类别只计矩形无碰撞且满足planner净空容差的样本；ETO参照为同φ全部五条有效解。', '',
        '|设置|平均原始类别数|平均安全类别数|覆盖全部ETO类别的φ数|两两距离均值|两两tf差均值(s)|',
        '|---|---:|---:|---:|---:|---:|'])
    for r in diversity:
        lines.append(f'|{r["setting"]}|{r["mean_raw_category_count"]:.2f}|{r["mean_safe_category_count"]:.2f}|{r["covers_all_ETO_phi"]}/20|'
            f'{fmt(r["mean_node_distance_mean"])}|{fmt(r["abs_tf_difference_mean"])}|')
    lines.extend(['', '每个diffusion设置20×28个配对，ETO为20×10个配对；位置按相同归一化时间节点对齐，未挑选或匹配最近轨迹。'
        '回归每φ只有一条，因此样本间差异为NA。每φ的类别、覆盖数和全部指标在base/per_phi.csv；所有两两距离在base/diversity_pairs.csv。', '',
        '## M7平滑加时间缩放后的结果', '',
        '对选中diffusion组及回归原始/仅投影/GD+投影三组，原样复用M7一次[.25,.5,.25]低通平滑，只改节点2…48、保留0、1、49。'
        '然后用s=max(1,max_speed,sqrt(max_abs_control_component))将tf乘s。dt=tf/50，末端速度取0；u49不能由位置恢复。'
        '平滑后不再做投影，重新检查完整线段，允许并如实报告平滑重新引入碰撞。'
        '另核查平滑后相同位置在缩放前后E保持一致（1e-12以内），因此E变化来自平滑而非tf变长。', '',
        '物理通过包括：位置有限且不越界、tf≥0.1、起终点及初速度满足M7容差、所有可重建速度/控制满足planner限制、实际矩形无碰撞且安全圆满足planner容差。'
        '另列速度/加速度单独通过率，避免将回归原有边界误差误解为时间缩放失败。E阈值不包含在物理通过定义中。', '',
        '|组|n|速度/加速度通过|全部物理约束通过|其中E≤.055|物理且E≤.055/全部|tf/ETO均值（全部）|tf/ETO均值（物理通过）|平滑新增圆违反条数|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in post:
        conditional='NA（无通过者）' if r['E055_given_physical_pass_rate'] is None else f'{r["E055_given_physical_pass_rate"]:.2%}'
        lines.append(f'|{r["setting"]}|{r["n"]}|{r["speed_acceleration_pass_rate"]:.2%}|{r["physical_pass_rate"]:.2%}|{conditional}|'
            f'{r["physical_and_E055_rate"]:.2%}|{fmt(r["all_ratio_to_ETO_mean_mean"])}|{fmt(r["physical_pass_ratio_to_ETO_mean_mean"])}|{r["new_circle_violations_after_smoothing"]}|')
    lines.extend(['', '每条tf比值以同φ五条有效ETO的tf均值为分母；post/summary.csv同时给出全部样本、物理通过子集、物理且E≤.055子集的n/min/median/max/std，'
        '以及相对最短ETO的比值；逐一相对五条ETO的比值见post/ratios_each_ETO.csv。没有通过者时写NA，不补零。', '',
        '|后处理组|矩形碰撞|安全圆违反|E均值|E≤.05/.055/.06|端点失败|初速度失败|Pdet|条件Tfind(s)|',
        '|---|---:|---:|---:|---|---:|---:|---:|---:|'])
    for r in post:
        lines.append(f'|{r["setting"]}|{r["rectangle_collision_rate"]:.2%}|{r["safety_circle_fail_planner_tolerance_rate"]:.2%}|{fmt(r["ergodic_metric_mean"])}|'
            f'{r["E_le_050_rate"]:.2%}/{r["E_le_055_rate"]:.2%}/{r["E_le_060_rate"]:.2%}|{r["endpoint_fail_rate"]:.2%}|{r["initial_velocity_fail_rate"]:.2%}|'
            f'{fmt(r["detection_probability_mean"])}|{fmt(r["conditional_mean_t_find_mean"])}|')
    lines.extend(['', '## 解释边界与计时', '',
        '引导惩罚检查节点和中点，实际评测检查整段线段，所以损失小不保证完全避障。单次径向投影也不能保证连接线段安全。'
        '平滑可能重新穿入安全圆，时间缩放只能改变速度/加速度，不改变几何，也不修复已有端点误差。', '',
        'Diffusion计时是本次逐条完整100步推理及引导，不含模型加载、sampler构造和IO；投影加实际增量耗时。'
        '回归使用旧输出，计时为原M9记录的生成耗时加本次处理耗时，不冒充重新测得的回归推理；另存postprocessing_seconds。'
        '平滑/缩放增量也单列；没有重复运行择优计时。', '',
        '样本只有20个val条件，每个8条，且引导强度和投影开关在这批val上选择。未做独立test评测，不能据此推断真实泛化率。'
        '对碰撞与低覆盖样本均完整保留；模型文件与所有旧结果不改。', '',
        '主要文件：base/val_results.csv、post/val_results.csv（逐条结果）；base/val_samples.npz、post/val_samples.npz（全部轨迹）；'
        'paired_effects.csv（同φ同seed配对）；selection.json（选择依据）；PROTOCOL.json（冻结规则）；verification.json（核查）。'
        '对照图固定sample_id=0，全部20个φ另有图，未按好坏选择案例。'])
    (e.HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    plots(samples,selected)
    e.write_json(e.HERE/'report_complete.json',dict(selected=selected,paired_comparisons=len(paired),only_val=True))


def plots(samples,selected):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle
    selection=json.loads((e.HERE/'selection.json').read_text())['selected']
    data=e.load(e.HERE/'val_inputs.npz');protocol=json.loads((e.HERE/'PROTOCOL.json').read_text())
    seeds=np.unique(samples['phi_seed'])
    def background(ax,phi):
        i=int(np.flatnonzero(data['phi_seed']==phi)[0])
        ax.imshow(data['phi_grid'][i],origin='lower',extent=(0,1,0,1),cmap='Greys',alpha=.35)
        for o in protocol['environment']['obstacles']:
            ax.add_patch(Rectangle((o['xmin'],o['ymin']),o['xmax']-o['xmin'],o['ymax']-o['ymin'],fc='0.5',alpha=.6))
        for cx,cy,r in protocol['collision_disks']:ax.add_patch(Circle((cx,cy),r,fill=False,ec='red',ls=':'))
        ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',title=f'val phi {phi}, sample 0')
    def lines(ax,phi,settings):
        for setting,color,style,label in settings:
            ids=np.flatnonzero((samples['phi_seed']==phi)&(samples['setting']==setting)&(samples['sample_id']==0))
            assert len(ids)==1
            xy=samples['values'][ids[0],:100].reshape(50,2)
            ax.plot(xy[:,0],xy[:,1],color=color,ls=style,lw=1.4,label=label)
    diffusion=[('diff_eta0_raw','tab:blue','-','No guide'),('diff_eta0_project','tab:cyan','--','Projection only'),
        (e.group_name(selection['eta'],False),'tab:orange','-',f'Guidance eta={selection["eta"]:g}'),
        (e.group_name(selection['eta'],True),'tab:red','--','Guidance + projection')]
    regression=[('reg_raw','tab:blue','-','Regression raw'),('reg_project','tab:cyan','--','Projection only'),
        ('reg_gd100_project','tab:orange','-','GD100 + projection')]
    for filename,chosen,settings,columns in (('diffusion_all_val',seeds,diffusion,5),('regression_all_val',seeds,regression,5),
                                          ('paired_diffusion_detail',seeds[:6],diffusion,3)):
        fig,axes=plt.subplots(int(np.ceil(len(chosen)/columns)),columns,figsize=(3.7*columns,3.7*int(np.ceil(len(chosen)/columns))),
            layout='constrained',squeeze=False)
        for ax,phi in zip(axes.flat,chosen):background(ax,phi);lines(ax,phi,settings)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle('Paired outputs: same phi and M9 sample seed; no sample selection\nActual rectangle and planner safety circle')
        fig.savefig(e.HERE/(filename+'.png'),dpi=160);fig.savefig(e.HERE/(filename+'.pdf'));plt.close(fig)
    # η与投影的完整消融，以安全圆率和E变化直观展示收益及代价。
    summary=json.loads((e.HERE/'base/summary.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for projected in (False,True):
        chosen=[next(r for r in summary if r['setting']==e.group_name(eta,projected)) for eta in e.STRENGTHS]
        for ax,key in zip(axes,('rectangle_collision_rate','safety_circle_fail_planner_tolerance_rate','ergodic_metric_mean')):
            ax.plot(e.STRENGTHS,[r[key] for r in chosen],'o-',label='Projection' if projected else 'No projection')
            ax.set(xlabel='Guidance strength',title=key);ax.grid(alpha=.2)
    axes[0].legend();fig.savefig(e.HERE/'guidance_tradeoffs.png',dpi=160);plt.close(fig)


if __name__=='__main__':report()
