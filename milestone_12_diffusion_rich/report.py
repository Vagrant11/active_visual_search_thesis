"""只读val结果；逐φ配对、跨M9描述性比较及预先固定的绘图。"""
import itertools
import json
import numpy as np
import experiment as e

LABEL = dict(diffusion='Diffusion', diffusion_guided='Diffusion＋引导0.5', regression='固定端点回归',nearest_neighbor='最近邻',ETO='ETO')
METRICS = ('ergodic_metric','tf','detection_probability','conditional_mean_t_find','generation_seconds')


def fmt(v,n=5): return 'NA' if v is None else f'{v:.{n}f}'


def augment(rows,radius):
    for r in rows:
        clearance=r['min_safety_circle_clearance']
        violation=max(0.,radius**2-(radius+clearance)**2) if clearance is not None else None
        r['safety_circle_violation_squared']=violation
        r['safety_circle_fail_planner_tolerance']=bool(violation is None or violation>1e-6)
        r['physical_pass']=bool(r['finite'] and not (r['out_of_bounds_tolerance'] or r['endpoint_fail'] or r['dynamics_fail']
            or r['rectangle_collision'] or r['safety_circle_fail_planner_tolerance'] or r['evaluation_error']))
        r['qualified_tolerance']=bool(r['physical_pass'] and r['E_le_050_tolerance'])
        r['physical_and_E055']=bool(r['physical_pass'] and r['E_le_055'])
    return rows


def summary(rows):
    result=e.summarize_rows(rows)
    result['physical_pass_rate']=float(np.mean([r['physical_pass'] for r in rows]))
    result['physical_and_E055_rate']=float(np.mean([r['physical_and_E055'] for r in rows]))
    return result


def boot_difference(a,b,paired,seed=20261012):
    a,b=np.asarray(a,float),np.asarray(b,float)
    rng=np.random.default_rng(seed)
    if paired:
        assert len(a)==len(b)
        d=a-b;reps=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
    else:
        reps=a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)-b[rng.integers(len(b),size=(10000,len(b)))].mean(axis=1)
    return dict(mean_difference=float(a.mean()-b.mean()),ci95_low=float(np.quantile(reps,.025)),ci95_high=float(np.quantile(reps,.975)),
                n_a=len(a),n_b=len(b),paired=paired,replicates=10000,seed=seed)


def per_phi_rows(rows,dataset):
    result=[]
    for phi in sorted({r['phi_seed'] for r in rows}):
        eto=[r for r in rows if r['phi_seed']==phi and r['method']=='ETO']
        for method in dict.fromkeys(r['method'] for r in rows):
            selected=[r for r in rows if r['phi_seed']==phi and r['method']==method]
            if not selected: continue
            entry=dict(dataset=dataset,phi_seed=phi,method=method,gaussian_count=selected[0].get('gaussian_count',1),**summary(selected))
            for key in METRICS:
                ref=e.stats([r[key] for r in eto])['mean']
                value=entry[key+'_mean']
                entry['ETO_mean_'+key]=ref
                entry['delta_vs_ETO_'+key]=value-ref if value is not None and ref is not None else None
            result.append(entry)
    return result


def report():
    protocol=json.loads((e.HERE/'PROTOCOL.json').read_text())
    rows=json.loads((e.HERE/'val_results.json').read_text())
    data=e.load(e.HERE/'train_val.npz');samples=e.load(e.HERE/'val_samples.npz')
    radius=protocol['collision_disks'][0][2]
    rows=augment(rows,radius)
    assert len(rows)==1260 and not any(r['evaluation_error'] for r in rows)
    assert set(data['split'])=={'train','val'}
    for method,n in (('diffusion',480),('diffusion_guided',480),('regression',60),('nearest_neighbor',60),('ETO',180)):
        selected=[r for r in rows if r['method']==method]
        assert len(selected)==n
        assert all(r['start_error']==r['end_error']==0 and r['initial_velocity_max_error']==0 for r in selected)
    distances=json.loads((e.HERE/'nearest_distances.json').read_text())
    for r in rows:
        if r['method']=='nearest_neighbor':
            expected=next(a for a in distances if a['dataset']=='M12_rich' and a['phi_seed']==r['phi_seed'])
            assert r['nearest_train_row']==expected['nearest_train_row']
    # 两个采样组按完全相同的φ/sample_id/seed配对，全部保留。
    for phi in sorted({r['phi_seed'] for r in rows}):
        for sid in range(8):
            a=next(r for r in rows if r['phi_seed']==phi and r['sample_id']==sid and r['method']=='diffusion')
            b=next(r for r in rows if r['phi_seed']==phi and r['sample_id']==sid and r['method']=='diffusion_guided')
            assert a['sample_seed']==b['sample_seed']
    e.write_json(e.HERE/'val_results.json',rows);e.write_csv(e.HERE/'val_results.csv',rows)
    summaries=[]
    for group in ('all',1,2,3):
        for method in e.METHODS:
            selected=[r for r in rows if r['method']==method and (group=='all' or r['gaussian_count']==group)]
            summaries.append(dict(group=str(group),method=method,**summary(selected)))
    e.write_json(e.HERE/'summary.json',summaries);e.write_csv(e.HERE/'summary.csv',summaries)
    old=augment(json.loads((e.M9/'val_results.json').read_text()),radius)
    per_phi=per_phi_rows(rows,'M12_rich')
    old_per_phi=per_phi_rows(old,'M9_single_gaussian')
    for r in per_phi:
        ids=np.flatnonzero((samples['phi_seed']==r['phi_seed'])&(samples['method']==r['method']))
        pairs=[float(np.linalg.norm((samples['values'][i,:100]-samples['values'][j,:100]).reshape(50,2),axis=1).mean())
               for i,j in itertools.combinations(ids,2)]
        r['sample_mean_node_distance']=float(np.mean(pairs)) if pairs else None
        ref={a['route_side'] for a in rows if a['phi_seed']==r['phi_seed'] and a['method']=='ETO'}
        selected=[a for a in rows if a['phi_seed']==r['phi_seed'] and a['method']==r['method']]
        safe={a['route_side'] for a in selected if not a['rectangle_collision'] and not a['safety_circle_fail_planner_tolerance']}
        r.update(ETO_route_count=len(ref),safe_route_count=len(safe),ETO_routes_recovered=len(ref&safe))
    e.write_csv(e.HERE/'per_phi.csv',per_phi)
    nn_new=[r for r in per_phi if r['method']=='nearest_neighbor'];nn_old=[r for r in old_per_phi if r['method']=='nearest_neighbor']
    comparisons=[];paired=[]
    for metric in METRICS[:-1]:
        a=[r['delta_vs_ETO_'+metric] for r in nn_new];b=[r['delta_vs_ETO_'+metric] for r in nn_old]
        result=dict(comparison='M12_NN_minus_ETO_gap_vs_M9',metric=metric,M12_gap=float(np.mean(a)),M9_gap=float(np.mean(b)),**boot_difference(a,b,False))
        comparisons.append(result)
    for method in ('diffusion','diffusion_guided','regression'):
        for metric in METRICS[:-1]:
            a=[];b=[]
            for nn in nn_new:
                other=next(r for r in per_phi if r['phi_seed']==nn['phi_seed'] and r['method']==method)
                a.append(other[metric+'_mean']);b.append(nn[metric+'_mean'])
                paired.append(dict(phi_seed=nn['phi_seed'],gaussian_count=nn['gaussian_count'],method=method,metric=metric,
                    method_mean=other[metric+'_mean'],NN=nn[metric+'_mean'],delta=other[metric+'_mean']-nn[metric+'_mean']))
            comparisons.append(dict(comparison=method+'_minus_NN',metric=metric,**boot_difference(a,b,True)))
    e.write_json(e.HERE/'comparisons.json',comparisons);e.write_csv(e.HERE/'comparisons.csv',comparisons)
    e.write_csv(e.HERE/'paired_vs_NN.csv',paired)
    e.write_csv(e.HERE/'M9_M12_NN_vs_ETO_per_phi.csv',nn_old+nn_new)
    distance_summaries=[]
    for dataset in ('M9_single_gaussian','M12_rich'):
        for group in ('all',1,2,3) if dataset=='M12_rich' else ('all',):
            selected=[r for r in distances if r['dataset']==dataset and (group=='all' or r['gaussian_count']==group)]
            values=[r['raw_fourier_l2'] for r in selected]
            distance_summaries.append(dict(dataset=dataset,group=str(group),**e.stats(values),
                p10=float(np.quantile(values,.1)),p90=float(np.quantile(values,.9))))
    e.write_json(e.HERE/'distance_summary.json',distance_summaries);e.write_csv(e.HERE/'distance_summary.csv',distance_summaries)
    # 引导前后逐条配对：有多少碰撞被消除、有多少新碰撞等，不只展示均值。
    guidance_pairs=[]
    for a in [r for r in rows if r['method']=='diffusion']:
        b=next(r for r in rows if r['method']=='diffusion_guided' and r['phi_seed']==a['phi_seed'] and r['sample_id']==a['sample_id'])
        entry=dict(phi_seed=a['phi_seed'],sample_id=a['sample_id'],gaussian_count=a['gaussian_count'])
        for k in ('rectangle_collision','safety_circle_fail_planner_tolerance','ergodic_metric','detection_probability','conditional_mean_t_find','tf'):
            entry['raw_'+k]=a[k];entry['guided_'+k]=b[k]
        guidance_pairs.append(entry)
    e.write_csv(e.HERE/'guidance_paired.csv',guidance_pairs)
    build_report(protocol,summaries,comparisons,distance_summaries,per_phi,old_per_phi)
    plots(protocol,data,samples,rows,distances,per_phi,old_per_phi)
    e.write_json(e.HERE/'evaluation_checks.json',dict(rows=1260,ETO_replay_metric_checks=180,
        all_endpoints_and_initial_velocities_exact=True,NN_choices_verified=60,paired_diffusion_seeds_verified=480,
        no_evaluation_errors=True,test_used=False))


def build_report(protocol,summaries,comparisons,distances,per_phi,old_per_phi):
    def find(method,group='all'):return next(r for r in summaries if r['method']==method and r['group']==str(group))
    def compare(name,metric):return next(r for r in comparisons if r['comparison']==name and r['metric']==metric)
    def ci(r):return f'[{r["ci95_low"]:.5f}, {r["ci95_high"]:.5f}]'
    gap=compare('M12_NN_minus_ETO_gap_vs_M9','ergodic_metric')
    pd=compare('M12_NN_minus_ETO_gap_vs_M9','detection_probability')
    old_nn=[r for r in old_per_phi if r['method']=='nearest_neighbor']
    old_e055=float(np.mean([r['E_le_055_rate'] for r in old_nn]))
    answer='E差距明显增大（本次描述性bootstrap区间全为正）' if gap['ci95_low']>0 else (
        'E差距减小（本次描述性bootstrap区间全为负）' if gap['ci95_high']<0 else 'E差距变化尚不明确（区间跨0），不能断言明显增大')
    lines=['# M12：丰富φ条件下的Diffusion可行性探测', '', '## 先回答两个问题', '',
        f'**1. 最近邻相对ETO的差距是否比M9明显变大？{answer}。** '
        f'M9平均E差值NN−ETO={gap["M9_gap"]:.5f}，M12={gap["M12_gap"]:.5f}，差距增量={gap["mean_difference"]:.5f}，95%区间{ci(gap)}。'
        f'检测概率差值NN−ETO由{pd["M9_gap"]:.5f}变为{pd["M12_gap"]:.5f}；变化={pd["mean_difference"]:.5f}，95%区间{ci(pd)}。'
        f'平均E差距数值上扩大到{gap["M12_gap"]/gap["M9_gap"]:.2f}倍；NN的E≤.055通过率由{old_e055:.1%}降至{find("nearest_neighbor")["E_le_055_rate"]:.1%}。'
        '因此覆盖阈值表现确有下降，但平均E差距增大仍有较大不确定性，检测概率差距没有明确变化。', '',
        '**2. Diffusion相对最近邻是变好、持平还是变差？作为可直接执行的搜索轨迹，本次两种diffusion都比NN差：它们全部加速度超限，NN全部物理可行；E指标尚无稳定的总体优势。** '
        '以下区分E表现和物理可行性，全部8条等权，不取最好一条。', '']
    nn=find('nearest_neighbor')
    for method in ('diffusion','diffusion_guided'):
        r=find(method);cmp=compare(method+'_minus_NN','ergodic_metric');det=compare(method+'_minus_NN','detection_probability')
        word='变差' if cmp['ci95_low']>0 else ('变好' if cmp['ci95_high']<0 else '差异未明确，不能当作已证明持平')
        lines.append(f'- {LABEL[method]}：按E看**{word}**；平均E−NN={cmp["mean_difference"]:.5f}，95%区间{ci(cmp)}；'
            f'检测概率−NN={det["mean_difference"]:.5f}，95%区间{ci(det)}。实际碰撞率{r["rectangle_collision_rate"]:.1%}（NN {nn["rectangle_collision_rate"]:.1%}），'
            f'物理通过率{r["physical_pass_rate"]:.1%}（NN {nn["physical_pass_rate"]:.1%}）。'
            '物理失败样本的E/检测数值只表示回放，不等于可执行搜索。')
    lines += ['', f'分组均值有不同趋势：K=3时引导diffusion的E={find("diffusion_guided",3)["ergodic_metric_mean"]:.5f}，低于NN的{find("nearest_neighbor",3)["ergodic_metric_mean"]:.5f}；'
        f'K=1时则为{find("diffusion_guided",1)["ergodic_metric_mean"]:.5f}，高于NN的{find("nearest_neighbor",1)["ergodic_metric_mean"]:.5f}。这些子组均值不代表物理约束已经通过。', '',
        '区间以φ为单位固定seed=20261012重采样10000次：M9(20φ)与M12(60φ)差距采用非配对bootstrap；M12方法对NN采用同φ配对。'
        '这些是探索性、未作多重比较校正的区间；跨0并非等效性证据。M12有480个train φ，M9只有160个；数据分布、样本量同时变化，不能只归因于多峰性。', '',
        '## 全val指标（先每φ平均，因每组样本数固定，与逐条等权一致）', '']
    table(lines,[find(m) for m in e.METHODS])
    for k in (1,2,3):
        lines += ['',f'## K={k}：{protocol["val_phi_by_gaussian_count"][str(k)]}个val φ','']
        table(lines,[find(m,k) for m in e.METHODS])
    lines += ['', 'E≤.05/.055/.06均为严格比较；summary.csv另存E≤.050001。ETO优化误差可能使E比.05高约1e-9，不能把严格阈值的失败直接解释为无效计划。'
        '实际碰撞复用矩形整段检查；安全圆违反按planner平方距离容差max(0,r²−d_min²)>1e-6，严格接触结果也保留。'
        '速度用dt=tf/50前向差分，末速度0；加速度检查可重建的u0…48，u49无法由位置识别。起点/终点、初速度和边界误差均另存。'
        '检测按各自tf、原φ加权，复用原相机90°FoV、半径.25、独立旋转π/2 rad/s、0.05s观测及实际矩形遮挡。', '',
        '## 最近邻到底有多近', '',
        '|数据/组|val φ数|距离均值|中位数|P10|P90|最小|最大|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in distances:
        lines.append(f'|{r["dataset"]}/{r["group"]}|{r["n"]}|{fmt(r["mean"])}|{fmt(r["median"])}|{fmt(r["p10"])}|{fmt(r["p90"])}|{fmt(r["min"])}|{fmt(r["max"])}|')
    old=next(r for r in distances if r['dataset']=='M9_single_gaussian')
    new=next(r for r in distances if r['dataset']=='M12_rich' and r['group']=='all')
    lines += ['', f'M12最近邻距离均值是M9的{new["mean"]/old["mean"]:.3f}倍，中位数是{new["median"]/old["median"]:.3f}倍。'
        '距离为原始64维Fourier系数欧氏距离，未用条件zscore、JS或图像距离替代；两个数据集的basis_k/hk逐项一致。'
        '重复初猜共享同一φ，不能把1434条轨迹当成1434个独立先验；实际候选为M10的480个train φ，对照M8/M9为160个。'
        '查到相同先验距离时按训练数组第一行取轨迹，没有按tf/E/检测概率选择。nearest_distances.csv记录所选φ和init。'
        'M10的K=1也随机改变σ，而M8固定σ=.13；K=1距离差异不能归因于多峰。原始L2只衡量系数邻近程度，不等价于轨迹质量或检测概率。', '',
        '## 固定训练及采样', '',
        f'训练使用M10全部1434条有效train轨迹，480个φ；val为60个φ共180条有效ETO解；未打开test逐次文件或包含test的全量dataset.npz。'
        '条件归一化只用train；条件64维。输出50节点(x,y)+tf，共101维。位置全局[0,1]映射[-1,1]，tf按train最小/最大映射[-1,1]；每步裁剪预测干净样本。'
        'train识别常量维[0,1,2,3,98,99]，不加噪、不计损失，采样每步写回已知值。', '',
        'Diffusion沿用M9三层256宽MLP、100步cosine DDPM、预测干净样本、Adam lr=.001、batch64有放回、8000次更新、无EMA。'
        '回归沿用固定常量版三层283宽、95维输出头，其他维精确填回；仍用M9回归的train逐维zscore（std下限.001），不额外裁剪或投影。'
        '按本次“不挑结果”，两网络均取第8000次更新；M9原回归按val最小MSE选checkpoint，此处差异显式记录。val曲线仅用于观察。', '',
        '两模型各只训练一次，固定初始化seed=20261009，训练batch RNG沿用M9；每φ8个样本seed=20261009+10000+phi_seed*8+sample_id。'
        '引导版本使用同一权重和逐样本相同seed；原M9函数每步对物理单位干净轨迹的节点/中点安全圆平方侵入损失做一步负梯度修正，强度.5，无末次投影。'
        '本次没有平滑、时间缩放、调参、重新规划或挑选样本。', '',
        '单条生成耗时在CPU同一进程测量，包含一次完整采样/引导或回归/NN查询，不包含训练、模型加载和离线评测。ETO引用M10原planning_seconds_including_compile，含编译；非严格同口径硬件基准。'
        '固定8000更新时，更大的训练集每条样本平均被抽到次数更少；这也是跨M9比较的限制。', '',
        '## 输出与验证', '',
        'val_results.csv/json共1260行：480 diffusion、480引导、60固定端点回归、60NN和180 ETO。全部样本及初猜参照保留。'
        'summary.csv/json为全体和K分组；per_phi.csv含各φ相对ETO差值、样本间平均节点距离与绕行覆盖；comparisons.csv/json和paired_vs_NN.csv提供重点问题的数值依据。', '',
        '训练曲线training_curve.png；每个K按seed排序前两个val φ（训练前固定）画全部ETO/diffusion/引导/回归/NN，见comparison_by_K.png/pdf和comparison_by_method.png。'
        '距离分布图nearest_distance_comparison.png；归一化参数和两模型权重均保存。本实验中E门槛通过与可执行性分开统计，单一模型种子和60个val条件不足以推断普遍优势。']
    runtime=json.loads((e.HERE/'training_runtime.json').read_text())
    lines += ['', '训练耗时：'+ '；'.join(f'{name} {r["seconds"]:.2f}s（{r["updates"]}次更新，选第{r["selected_update"]}次）' for name,r in runtime['methods'].items())+'。', '',
        '原M9评测函数逐字复用；180条ETO的E、Pdet和条件Tfind均核对原保存值，误差≤1e-12。所有方法端点及初速度精确满足已知常量；没有因失败重采样。']
    (e.HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


def table(lines,rows):
    lines += ['|方法|n|E均值|E≤.05|E≤.055|E≤.06|实际碰撞|安全圆违反|速度超限|加速度超限|Pdet|条件Tfind(s)|生成(s)|物理通过|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'|{LABEL[r["method"]]}|{r["n"]}|{fmt(r["ergodic_metric_mean"])}|{r["E_le_050_rate"]:.1%}|{r["E_le_055_rate"]:.1%}|{r["E_le_060_rate"]:.1%}|'
            f'{r["rectangle_collision_rate"]:.1%}|{r["safety_circle_fail_planner_tolerance_rate"]:.1%}|{r["speed_fail_rate"]:.1%}|{r["acceleration_fail_rate"]:.1%}|'
            f'{fmt(r["detection_probability_mean"])}|{fmt(r["conditional_mean_t_find_mean"],3)}|{fmt(r["generation_seconds_mean"],6)}|{r["physical_pass_rate"]:.1%}|')


def plots(protocol,data,samples,rows,distances,per_phi,old_per_phi):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle,Rectangle
    colors=dict(ETO='black',diffusion='#0072B2',diffusion_guided='#009E73',regression='#D55E00',nearest_neighbor='#CC79A7')
    english=dict(ETO='ETO',diffusion='Diffusion',diffusion_guided='Guided 0.5',regression='Fixed regression',nearest_neighbor='Nearest')
    selected=[(k,s) for k in (1,2,3) for s in protocol['plot_phi_seeds_by_K'][str(k)]]
    def background(ax,k,seed):
        i=int(np.flatnonzero(data['phi_seed']==seed)[0])
        ax.imshow(data['phi_grid'][i],origin='lower',extent=(0,1,0,1),cmap='Greys',alpha=.4)
        for o in protocol['environment']['obstacles']:
            ax.add_patch(Rectangle((o['xmin'],o['ymin']),o['xmax']-o['xmin'],o['ymax']-o['ymin'],fc='gray',alpha=.8))
        for cx,cy,r in protocol['collision_disks']: ax.add_patch(Circle((cx,cy),r,fill=False,ec='red',ls=':'))
        ax.scatter(.1,.1,c='lime',s=14);ax.scatter(.9,.9,c='red',marker='*',s=25)
        ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',title=f'K={k}, val phi {seed}')
    def paths(ax,seed,method):
        for i in np.flatnonzero((samples['phi_seed']==seed)&(samples['method']==method)):
            xy=samples['values'][i,:100].reshape(50,2)
            ax.plot(xy[:,0],xy[:,1],c=colors[method],alpha=.6 if method in ('diffusion','diffusion_guided') else .85,
                lw=.8 if method=='ETO' else 1.,ls='--' if method=='regression' else '-')
    fig,axes=plt.subplots(3,2,figsize=(12,16),layout='constrained')
    for ax,(k,seed) in zip(axes.flat,selected):
        background(ax,k,seed)
        for method in ('ETO',)+e.METHODS[:-1]: paths(ax,seed,method)
    handles=[Line2D([],[],c=colors[m],label=english[m]) for m in ('ETO',)+e.METHODS[:-1]]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.03),ncol=5)
    fig.suptitle('Two preselected val phi per K; all trajectories, including invalid samples')
    fig.savefig(e.HERE/'comparison_by_K.png',dpi=150,bbox_inches='tight')
    fig.savefig(e.HERE/'comparison_by_K.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(6,4,figsize=(16,23),layout='constrained')
    for axrow,(k,seed) in zip(axes,selected):
        for ax,method in zip(axrow,e.METHODS[:-1]):
            background(ax,k,seed);paths(ax,seed,'ETO');paths(ax,seed,method)
            ax.set_title(f'K={k} phi {seed}: '+english[method],fontsize=10)
    fig.suptitle('Same six phi separated by method; black = all ETO references')
    fig.savefig(e.HERE/'comparison_by_method.png',dpi=140,bbox_inches='tight');plt.close(fig)
    with (e.HERE/'training_curve.csv').open() as f: curves=list(e.csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,method in zip(axes,('diffusion','regression')):
        selected_rows=[r for r in curves if r['model']==method]
        for key in ('train_loss','val_loss'):ax.plot([int(r['update']) for r in selected_rows],[float(r[key]) for r in selected_rows],label=key)
        ax.set(title=method,xlabel='Updates',ylabel='Active-coordinate normalized MSE',yscale='log');ax.legend()
    fig.savefig(e.HERE/'training_curve.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for dataset,color in (('M9_single_gaussian','#777777'),('M12_rich','#0072B2')):
        dist=sorted(r['raw_fourier_l2'] for r in distances if r['dataset']==dataset)
        axes[0].step(dist,np.arange(1,len(dist)+1)/len(dist),where='post',label=dataset,c=color)
        source=old_per_phi if dataset.startswith('M9') else per_phi
        for r in distances:
            if r['dataset']!=dataset:continue
            ref=next(a for a in source if a['phi_seed']==r['phi_seed'] and a['method']=='nearest_neighbor')
            axes[1].scatter(r['raw_fourier_l2'],ref['delta_vs_ETO_ergodic_metric'],c=color,s=18,alpha=.7)
    axes[0].set(xlabel='Nearest raw Fourier L2 distance',ylabel='Empirical CDF');axes[0].legend()
    axes[1].set(xlabel='Nearest raw Fourier L2 distance',ylabel='NN E - same-phi mean ETO E');axes[1].axhline(0,c='black',lw=.5)
    fig.savefig(e.HERE/'nearest_distance_comparison.png',dpi=170);plt.close(fig)
