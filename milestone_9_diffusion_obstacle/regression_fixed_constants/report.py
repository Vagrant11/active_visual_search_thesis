"""新旧回归在相同val上的全部指标、逐φ配对和图。"""
import csv
import json
import numpy as np
import experiment as e


def fmt(x,n=5):return 'NA' if x is None else f'{x:.{n}f}'


def report():
    combined=[];summaries=[];paired=[];routes=[];paired_paths=[]
    data=e.load(e.HERE/'val_inputs.npz')
    for phase in ('base','post'):
        new=json.loads((e.HERE/phase/'val_results.json').read_text())
        old=json.loads((e.GUIDE/phase/'val_results.json').read_text())
        new=[r for r in new if r['method']=='regression'];old=[r for r in old if r['method']=='regression']
        assert len(new)==len(old)==60
        new_samples=e.load(e.HERE/phase/'val_samples.npz');old_samples=e.load(e.GUIDE/phase/'val_samples.npz')
        def index(samples,r):
            return int(np.flatnonzero((samples['phi_seed']==r['phi_seed'])&(samples['setting']==r['setting'])).item())
        for label,rows in (('original',old),('fixed_constants',new)):
            source_summary=json.loads(((e.GUIDE if label=='original' else e.HERE)/phase/'summary.json').read_text())
            for s in source_summary:
                if not s['setting'].startswith('reg_'):continue
                summaries.append(dict(model=label,phase=phase,**s))
            for r in rows:
                combined.append(dict(model=label,phase=phase,**r))
                eto=json.loads((e.HERE/'base/val_results.json').read_text())
                eto=[a for a in eto if a['method']=='ETO' and a['phi_seed']==r['phi_seed']]
                categories={a['route_side'] for a in eto}
                safe=r['finite'] and not r['rectangle_collision'] and not r['safety_circle_fail_planner_tolerance']
                route=dict(model=label,phase=phase,setting=r['setting'],phi_seed=r['phi_seed'],route_side=r['route_side'],
                    safe=bool(safe),ETO_category_count=len(categories),ETO_categories=';'.join(sorted(categories)),
                    ETO_categories_recovered=int(safe and r['route_side'] in categories),
                    covers_all_ETO_categories=bool(safe and categories=={r['route_side']}))
                for metric in ('ergodic_metric','tf','detection_probability','conditional_mean_t_find'):
                    mean=float(np.mean([a[metric] for a in eto]))
                    route[metric]=r[metric];route[metric+'_ETO_mean']=mean
                    route[metric+'_delta_vs_ETO_mean']=r[metric]-mean
                routes.append(route)
        lookup={(r['setting'],r['phi_seed']):r for r in old}
        for r in new:
            old_r=lookup[(r['setting'],r['phi_seed'])]
            i=index(new_samples,r);j=index(old_samples,old_r)
            p=dict(phase=phase,setting=r['setting'],phi_seed=r['phi_seed'],
                mean_node_distance=float(np.linalg.norm((new_samples['values'][i,:100]-old_samples['values'][j,:100]).reshape(50,2),axis=1).mean()))
            for key in ('rectangle_collision','safety_circle_fail_planner_tolerance','endpoint_fail','initial_velocity_fail','physical_pass','physical_and_E055'):
                p['old_'+key]=old_r[key];p['new_'+key]=r[key]
            for key in ('ergodic_metric','tf','detection_probability','conditional_mean_t_find','generation_seconds','start_error','end_error'):
                p['old_'+key]=old_r[key];p['new_'+key]=r[key];p['delta_'+key]=r[key]-old_r[key]
            paired.append(p)
            paired_paths.append(dict(phase=phase,setting=r['setting'],phi_seed=r['phi_seed'],new_index=i,old_index=j))
    e.write_csv(e.HERE/'comparison_rows.csv',combined)
    e.write_csv(e.HERE/'comparison_summary.csv',summaries);e.write_json(e.HERE/'comparison_summary.json',summaries)
    e.write_csv(e.HERE/'paired_differences.csv',paired)
    e.write_csv(e.HERE/'per_phi_vs_ETO.csv',routes)
    table={(r['model'],r['phase'],r['setting']):r for r in summaries}
    runtime=json.loads((e.HERE/'training_runtime.json').read_text())
    initialization=json.loads((e.HERE/'initialization.json').read_text())
    lines=['# 固定常量维回归对照：M9及guidance完整评测','',
        '仅训练一个新的回归模型。使用与M9相同的796条有效train轨迹（160个φ），只在同一20个val φ上评测。没有使用test、重训diffusion或调用planner求解；旧模型和结果保持不变。', '',
        '## 单项变化及训练一致性', '',
        '从train精确识别常量维[0,1,2,3,98,99]，即首两个位置节点及终点。新网络只输出其余95维（含tf），常量不在输出头、不进入训练或验证损失；逆归一化后精确填回已知值。'
        '首两个节点相同确保初始差分速度恰好为0。旧回归的101维输出含这些坐标，存在预测偏差。', '',
        f'隐藏层仍为3层、宽283、SiLU；新参数量{initialization["new_parameters"]}，旧参数量{initialization["old_parameters"]}，差异只来自删除6个输出。'
        '复现原M9初始化随机数流，并截取旧输出头的95个对应行；隐藏层及共有输出行的初始权重逐位相同。', '',
        '条件和输出沿用原M9 train-only zscore，std下限0.001；没有改成diffusion的全局线性缩放。Adam lr=0.001、batch64、有放回等权抽样、8000更新，'
        '初始化seed=20261009，batch RNG seed=20261011，与原回归相同。每80更新验证，仍选择最小val MSE，但新损失只含95个活动维。', '',
        f'新回归选择更新{runtime["selected_update"]}，旧回归为3360。新训练耗时{runtime["seconds"]:.3f}秒，仅训练一次。'
        'checkpoint分别按预先固定的同一规则选择；不是强行使用同一训练步，也没有查看test选择权重。', '',
        '## M9原始输出与guidance事后处理', '',
        '各模型均评测：原始输出、一次径向投影、100步GD（步长0.2）后投影。全部复用guidance原函数、同一节点+中点损失与r+1e-6投影规则。'
        '旧对照读取已存结果，不重新训练或重新采样。每个设置固定20条，全部保留。', '',
        '|设置|模型|矩形碰撞|安全圆违反¹|E均值|E≤.05|E≤.055|E≤.06|Pdet|条件Tfind(s)|端点失败|初速度失败|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for setting in ('reg_raw','reg_project','reg_gd100_project'):
        for model in ('original','fixed_constants'):
            r=table[(model,'base',setting)]
            lines.append(f'|{setting}|{model}|{r["rectangle_collision_rate"]:.1%}|{r["safety_circle_fail_planner_tolerance_rate"]:.1%}|{fmt(r["ergodic_metric_mean"])}|'
                f'{r["E_le_050_rate"]:.1%}|{r["E_le_055_rate"]:.1%}|{r["E_le_060_rate"]:.1%}|{fmt(r["detection_probability_mean"])}|{fmt(r["conditional_mean_t_find_mean"])}|'
                f'{r["endpoint_fail_rate"]:.1%}|{r["initial_velocity_fail_rate"]:.1%}|')
    lines.extend(['', '¹ 安全圆违反按planner平方距离容差max(0,r²−d_min²)>1e-6，检查完整线段；另存严格圆接触/侵入率。实际矩形检查原样复用。'
        'E严格阈值与.050001容差口径均保留。检测使用各自tf、当前φ权重和原遮挡/扫描harness；碰撞轨迹的检测数值不代表可执行。', '',
        '|设置|模型|tf均值(s)|速度超限|加速度超限|越界（容差）|起点误差最大|终点误差最大|生成+处理均值(s)|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for setting in ('reg_raw','reg_project','reg_gd100_project'):
        for model in ('original','fixed_constants'):
            r=table[(model,'base',setting)]
            lines.append(f'|{setting}|{model}|{fmt(r["tf_mean"])}|{r["speed_fail_rate"]:.1%}|{r["acceleration_fail_rate"]:.1%}|{r["out_of_bounds_tolerance_rate"]:.1%}|'
                f'{r["start_error_max"]:.3g}|{r["end_error_max"]:.3g}|{fmt(r["generation_seconds_mean"],7)}|')
    lines.extend(['', '## 平滑加时间缩放：新旧并列', '',
        '三组全部复用M7一次[.25,.5,.25]平滑，保留节点0、1、49；然后s=max(1,max_speed,sqrt(max_abs_control_component))，tf←s·tf。'
        '平滑后不补投影，所有线段重新检查。速度使用dt=tf/50、末端速度0；检查可重建的u0…48，u49无法由位置识别。', '',
        '物理通过包括边界、端点、初速度、速度/加速度、实际矩形避障和安全圆净空，采用原M9容差；不含E门槛。'
        'E≤.055既报告物理通过者内的条件比例，也报告占全部20条的联合比例。', '',
        '|设置|模型|速度/加速度通过|物理通过|其中E≤.055|物理且E≤.055/全部|tf/ETO（全部均值）|tf/ETO（通过者均值）|',
        '|---|---|---:|---:|---:|---:|---:|---:|'])
    for base in ('reg_raw','reg_project','reg_gd100_project'):
        setting=base+'_smooth_scale'
        for model in ('original','fixed_constants'):
            r=table[(model,'post',setting)]
            conditional='NA' if r['E055_given_physical_pass_rate'] is None else f'{r["E055_given_physical_pass_rate"]:.1%}'
            lines.append(f'|{base}|{model}|{r["speed_acceleration_pass_rate"]:.1%}|{r["physical_pass_rate"]:.1%}|{conditional}|{r["physical_and_E055_rate"]:.1%}|'
                f'{fmt(r["all_ratio_to_ETO_mean_mean"])}|{fmt(r["physical_pass_ratio_to_ETO_mean_mean"])}|')
    lines.extend(['', 'tf比值对每条轨迹先除以同φ五条有效ETO的平均tf，再汇总；不是两个全局均值相除。'
        '新旧summary另有n/min/median/max/std、相对最短ETO比值，以及物理通过且E≤.055子集；空子集写NA。', '',
        '|平滑缩放组|模型|矩形碰撞|安全圆违反|E均值|E≤.05/.055/.06|Pdet|条件Tfind(s)|端点失败|初速度失败|',
        '|---|---|---:|---:|---:|---|---:|---:|---:|---:|'])
    for base in ('reg_raw','reg_project','reg_gd100_project'):
        setting=base+'_smooth_scale'
        for model in ('original','fixed_constants'):
            r=table[(model,'post',setting)]
            lines.append(f'|{base}|{model}|{r["rectangle_collision_rate"]:.1%}|{r["safety_circle_fail_planner_tolerance_rate"]:.1%}|{fmt(r["ergodic_metric_mean"])}|'
                f'{r["E_le_050_rate"]:.1%}/{r["E_le_055_rate"]:.1%}/{r["E_le_060_rate"]:.1%}|{fmt(r["detection_probability_mean"])}|{fmt(r["conditional_mean_t_find_mean"])}|'
                f'{r["endpoint_fail_rate"]:.1%}|{r["initial_velocity_fail_rate"]:.1%}|')
    lines.extend(['', '## 绕行类别与逐φ比较', '',
        'per_phi_vs_ETO.csv列出每条新旧输出的绕行侧别、是否安全、相对同φ ETO的E/tf/检测指标差异和类别覆盖。'
        '复用M8所用M5 route_side，保留右下、左上、mixed等几何分类；不宣称它们是严格同伦类别。回归每φ只有一条，组内采样多样性为NA，不复制20个相同输出伪造样本。'
        'paired_differences.csv保存新旧对应φ的节点距离和各项指标差值。', '',
        '|阶段/设置|模型|安全轨迹数|恢复的ETO侧别总数|覆盖全部ETO侧别的φ数|',
        '|---|---|---:|---:|---:|'])
    for phase in ('base','post'):
        for base in ('reg_raw','reg_project','reg_gd100_project'):
            setting=base+('_smooth_scale' if phase=='post' else '')
            for model in ('original','fixed_constants'):
                selected=[r for r in routes if r['phase']==phase and r['setting']==setting and r['model']==model]
                lines.append(f'|{phase}/{base}|{model}|{sum(r["safe"] for r in selected)}/20|{sum(r["ETO_categories_recovered"] for r in selected)}|'
                    f'{sum(r["covers_all_ETO_categories"] for r in selected)}/20|')
    old=table[('original','base','reg_raw')];new=table[('fixed_constants','base','reg_raw')]
    lines.extend(['', '## 结论与限制', '',
        f'常量维修复使所有新输出及后处理版本的起终点误差、初速度误差精确为0。原始输出的实际碰撞率从{old["rectangle_collision_rate"]:.1%}变为{new["rectangle_collision_rate"]:.1%}，'
        f'安全圆违反率从{old["safety_circle_fail_planner_tolerance_rate"]:.1%}变为{new["safety_circle_fail_planner_tolerance_rate"]:.1%}，E均值从{old["ergodic_metric_mean"]:.5f}变为{new["ergodic_metric_mean"]:.5f}。'
        '端点/初速度修复与避障、覆盖是不同检查，不能用端点通过代替轨迹可执行。', '',
        '新旧共用训练数据、归一化、共有初始权重、batch随机流和更新预算；去掉常量维也改变了损失的维数归一化及val checkpoint选择，这是本次改动的一部分。'
        '单次固定种子、160个train条件和20个val条件不能支持普遍优势结论。未使用test，未作额外调参或挑选较好轨迹。', '',
        '新时间为本次CPU测量；旧回归与旧后处理时间直接引用原记录，未重新计时。它们可用于数量级参考，不能当作重复硬件性能基准。'
        '投影和GD规则未改变，平滑可能重新引入碰撞。', '',
        '代码集中在experiment.py（训练有中文注释）；旧评测函数按原AST复用，所有输出写入本目录。'
        'comparison_summary.csv是完整新旧并列表，comparison_rows.csv是240条新旧回归评测行，paired_differences.csv是120个逐φ配对。'
        'base/、post/分别保存新轨迹、first_seen_grid和完整评测；PROTOCOL.json与verification.json记录冻结设置和完整性检查。'])
    (e.HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    plots()


def plots():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle
    data=e.load(e.HERE/'val_inputs.npz');protocol=json.loads((e.HERE/'PROTOCOL.json').read_text())
    seeds=np.unique(data['phi_seed'])
    for phase in ('base','post'):
        new=e.load(e.HERE/phase/'val_samples.npz');old=e.load(e.GUIDE/phase/'val_samples.npz')
        fig,axes=plt.subplots(4,5,figsize=(18,14),layout='constrained')
        setting='reg_raw' if phase=='base' else 'reg_gd100_project_smooth_scale'
        for ax,phi in zip(axes.flat,seeds):
            source=int(np.flatnonzero(data['phi_seed']==phi)[0])
            ax.imshow(data['phi_grid'][source],origin='lower',extent=(0,1,0,1),cmap='Greys',alpha=.3)
            for o in protocol['environment']['obstacles']:ax.add_patch(Rectangle((o['xmin'],o['ymin']),o['xmax']-o['xmin'],o['ymax']-o['ymin'],fc='0.5',alpha=.6))
            for cx,cy,r in protocol['collision_disks']:ax.add_patch(Circle((cx,cy),r,fill=False,ec='red',ls=':'))
            for j in np.flatnonzero(data['phi_seed']==phi):ax.plot(data['positions'][j,:,0],data['positions'][j,:,1],c='black',alpha=.25,lw=.8)
            for samples,color,label in ((old,'tab:orange','Original regression'),(new,'tab:blue','Fixed constants')):
                i=int(np.flatnonzero((samples['phi_seed']==phi)&(samples['setting']==setting)).item())
                xy=samples['values'][i,:100].reshape(50,2)
                ax.plot(xy[:,0],xy[:,1],c=color,lw=2.5 if label.startswith('Original') else 1.2,
                    ls='--' if label.startswith('Original') else '-',label=label)
            ax.set(title=f'val phi {phi}',xlim=(0,1),ylim=(0,1),aspect='equal')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.02),ncol=2,fontsize=10)
        fig.suptitle(setting+'; all 20 val phi; gray lines = five ETO solutions')
        fig.savefig(e.HERE/(phase+'_all_val_comparison.png'),dpi=150,bbox_inches='tight')
        fig.savefig(e.HERE/(phase+'_all_val_comparison.pdf'),bbox_inches='tight');plt.close(fig)
    with (e.HERE/'training_curve.csv').open() as f:new=list(csv.DictReader(f))
    with (e.M9/'training_curve.csv').open() as f:old=[r for r in csv.DictReader(f) if r['model']=='regression']
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,rows,title in zip(axes,(old,new),('Original: loss over 101 dims','Fixed constants: loss over 95 dims')):
        for key in ('train_loss','val_loss'):ax.plot([int(r['update']) for r in rows],[float(r[key]) for r in rows],label=key)
        ax.set(title=title,xlabel='Updates',ylabel='Normalized MSE',yscale='log');ax.legend()
    fig.savefig(e.HERE/'training_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':report()
