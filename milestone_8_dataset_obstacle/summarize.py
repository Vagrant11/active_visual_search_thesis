"""保留五次全部结果；配对比较M6，不调用planner。"""
from runtime import HERE,ROOT
import argparse
import csv
import itertools
import json
import numpy as np
from common import (M6,TOTAL_PHI,N_INITIALIZATIONS,PLOT_SEED,SPLIT_SEED,configuration,csv_write,
    distribution_summary,node_distance,run_directory,write_json,reuse,environment)

# 复用M6完整NPZ/CSV模式，只把aggregate中的初始化循环数量3改为5。
aggregate=reuse(M6/'summarize.py','aggregate',globals(),change_init_count=True)


def stats(values):
    result=distribution_summary(values)
    valid=[v for v in values if v is not None and np.isfinite(v)]
    result['p05_p25_p50_p75_p95']=np.quantile(valid,[.05,.25,.5,.75,.95]).tolist() if valid else []
    return result


def scalar_summary(rows,label):
    valid=[r for r in rows if r['valid']]
    result=dict(dataset=label,attempts=len(rows),valid=len(valid),valid_rate=len(valid)/len(rows))
    for key in ('tf','ergodicity','detection_probability_tf','weighted_mean_t_find_tf','planning_seconds_including_compile'):
        result[key]=stats([r.get(key) for r in valid])
    return result


def compare_M6(seeds,rows,data,output):
    # 只取当前φ子集；不重跑M6，也不查看M7模型或test评测。
    phase='smoke' if seeds==list(range(5)) else 'full'
    with (M6/phase/'index.csv').open() as f:
        old=list(csv.DictReader(f))
    old=[r for r in old if int(r['phi_seed']) in seeds]
    parsed=[]
    for row in old:
        p=dict(phi_seed=int(row['phi_seed']),init_id=int(row['init_id']),valid=row['valid']=='True',
            center_x=float(row['center_x']),center_y=float(row['center_y']))
        for key in ('tf','ergodicity','detection_probability_tf','weighted_mean_t_find_tf','planning_seconds_including_compile'):
            p[key]=float(row[key]) if row[key] else None
        parsed.append(p)
    assert len(parsed)==3*len(seeds)
    lookup={(r['phi_seed'],r['init_id']):r for r in parsed}
    pairs=[]
    with np.load(M6/phase/'dataset.npz',allow_pickle=False) as old_data:
        for i,r in enumerate(rows):
            if r['init_id']>=3: continue
            old=lookup[(r['phi_seed'],r['init_id'])]
            j=int(np.flatnonzero((old_data['phi_seed']==r['phi_seed'])&(old_data['init_id']==r['init_id'])).item())
            np.testing.assert_array_equal(data['initial_positions'][i],old_data['initial_positions'][j])
            p=dict(phi_seed=r['phi_seed'],init_id=r['init_id'],M8_valid=r['valid'],M6_valid=old['valid'],
                same_center=bool(np.array_equal(data['center'][i],old_data['center'][j])),same_initial_positions=True,
                phi_grid_L1_difference=float(np.sum(abs(data['phi_grid'][i]-old_data['phi_grid'][j]))))
            both=r['valid'] and old['valid'];p['both_valid']=both
            for key in ('tf','detection_probability_tf','weighted_mean_t_find_tf'):
                p['M8_'+key]=r[key];p['M6_'+key]=old[key]
                p['delta_'+key]=(r[key]-old[key]) if both and r[key] is not None and old[key] is not None else None
            pairs.append(p)
    csv_write(output/'M6_paired_comparison.csv',pairs)
    summary=[scalar_summary(parsed,'M6_no_obstacles_3_inits'),
        scalar_summary([r for r in rows if r['init_id']<3],'M8_obstacle_matched_3_inits'),
        scalar_summary(rows,'M8_obstacle_all_5_inits')]
    write_json(output/'M6_comparison_summary.json',summary)
    flat=[]
    for x in summary:
        row={k:x[k] for k in ('dataset','attempts','valid','valid_rate')}
        for field in ('tf','ergodicity','detection_probability_tf','weighted_mean_t_find_tf','planning_seconds_including_compile'):
            for name,value in x[field].items():
                if not isinstance(value,list):row[field+'_'+name]=value
        flat.append(row)
    csv_write(output/'M6_comparison_summary.csv',flat)
    return summary,pairs


def plot(seeds,rows,data,output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle
    selected=np.random.default_rng(PLOT_SEED).choice(seeds,min(12,len(seeds)),replace=False)
    fig,axes=plt.subplots(int(np.ceil(len(selected)/3)),3,figsize=(12,4*int(np.ceil(len(selected)/3))),squeeze=False,layout='constrained')
    colors=['tab:blue','tab:orange','tab:green','tab:red','tab:purple']
    names=['Default','Lower/right #1','Upper/left #1','Lower/right #2','Upper/left #2']
    env=environment()
    maximum=float(data['phi_grid'].max())
    for ax,seed in zip(axes.ravel(),selected):
        ids=np.flatnonzero(data['phi_seed']==seed)
        ax.imshow(data['phi_grid'][ids[0]],origin='lower',extent=(0,1,0,1),cmap='Greys',vmin=0,vmax=maximum)
        for o in env.obstacles: ax.add_patch(Rectangle((o.xmin,o.ymin),o.xmax-o.xmin,o.ymax-o.ymin,color='0.4',alpha=.7))
        for cx,cy,radius in env.collision_disks: ax.add_patch(Circle((cx,cy),radius,fill=False,ec='black',ls=':',lw=1))
        for i in ids:
            xy=data['positions'][i];init=int(data['init_id'][i])
            if np.isfinite(xy).all(): ax.plot(xy[:,0],xy[:,1],color=colors[init],ls='-' if rows[i]['valid'] else '--',lw=1.5,label=names[init])
        ax.scatter(*data['center'][ids[0]],marker='x',s=30,c='black')
        with np.load(run_directory(int(seed),0)/'arrays.npz') as a:
            if 'initial_state' in a:
                ax.scatter(*a['initial_state'][:2],c='lime',s=25)
                ax.scatter(*a['terminal_state'][:2],c='red',marker='*',s=55)
        ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',title=f'phi {seed}: valid {sum(rows[i]["valid"] for i in ids)}/5')
    for ax in axes.ravel()[len(selected):]:ax.set_visible(False)
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle('Layout B: all five attempts; dashed trajectories = invalid\nDotted circle = planner clearance region; cross = Gaussian center')
    fig.savefig(output/'trajectories.png',dpi=170);fig.savefig(output/'trajectories.pdf');plt.close(fig)
    return selected.tolist()


def summarize(seeds,output):
    rows,data=aggregate(seeds)
    env=environment()
    # 额外保存障碍物几何；其余M6数组、名称和行索引保持兼容。
    data['obstacles']=np.array([[o.xmin,o.ymin,o.xmax,o.ymax] for o in env.obstacles])
    data['collision_disks']=env.collision_disks
    data['center_proposals']=np.array([r.get('center_proposals',-1) for r in rows])
    np.savez_compressed(output/'dataset.npz',**data)
    csv_write(output/'index.csv',rows)
    pairs=[]; per_phi=[]
    for seed in seeds:
        ids=[i for i,r in enumerate(rows) if r['phi_seed']==seed]
        for i,j in itertools.combinations(ids,2):
            good=rows[i]['valid'] and rows[j]['valid']
            pairs.append(dict(phi_seed=seed,init_a=rows[i]['init_id'],init_b=rows[j]['init_id'],both_valid=good,
                initial_mean_node_distance=node_distance(data['initial_positions'][i],data['initial_positions'][j]),
                final_mean_node_distance=node_distance(data['positions'][i],data['positions'][j]) if good else None,
                abs_tf_difference=abs(rows[i]['tf']-rows[j]['tf']) if good else None,
                abs_pdet_difference=abs(rows[i]['detection_probability_tf']-rows[j]['detection_probability_tf'])
                    if good and rows[i]['detection_evaluated'] and rows[j]['detection_evaluated'] else None))
        valid=[rows[i] for i in ids if rows[i]['valid']]
        entry=dict(phi_seed=seed,valid_count=len(valid),split=rows[ids[0]]['split'],
            center_x=rows[ids[0]]['center_x'],center_y=rows[ids[0]]['center_y'])
        for key in ('tf','ergodicity','detection_probability_tf','weighted_mean_t_find_tf'):
            values=[r[key] for r in valid if r[key] is not None]
            entry.update({key+'_'+k:v for k,v in distribution_summary(values).items()})
            entry[key+'_range']=max(values)-min(values) if values else None
        per_phi.append(entry)
    csv_write(output/'within_phi_pairs.csv',pairs);csv_write(output/'per_phi.csv',per_phi)
    summary=scalar_summary(rows,'M8_layoutB')
    summary.update(phi_count=len(seeds),solver_success=sum(r['solver_success'] for r in rows),
        splits_phi={s:sum(r['split']==s for r in per_phi) for s in ('train','val','test')},
        within_phi={key:stats([r[key] for r in pairs]) for key in ('abs_tf_difference','abs_pdet_difference','final_mean_node_distance')},
        by_initialization={str(i):scalar_summary([r for r in rows if r['init_id']==i],str(i)) for i in range(N_INITIALIZATIONS)},
        summed_attempt_wall_seconds=sum(r['attempt_wall_seconds'] or 0 for r in rows),
        failures=[dict(phi_seed=r['phi_seed'],init_id=r['init_id'],status=r['status'],solver_message=r['solver_message'],error=r['error']) for r in rows if not r['valid']])
    mean_wall=summary['summed_attempt_wall_seconds']/len(rows)
    summary['projected_total_1000_seconds']=mean_wall*TOTAL_PHI*N_INITIALIZATIONS
    summary['projected_remaining_seconds']=mean_wall*(TOTAL_PHI-len(seeds))*N_INITIALIZATIONS
    comparison,matched=compare_M6(seeds,rows,data,output)
    summary['plot_phi_seeds']=plot(seeds,rows,data,output)
    write_json(output/'summary.json',summary)
    def fmt(x):return '未找到' if x is None else f'{x:.6f}'
    lines=['# M8 带障碍物数据集：'+('冒烟测试' if len(seeds)==5 else '全量'),'',
        f'{len(seeds)}个φ，{len(rows)}次单次求解；solver_success={summary["solver_success"]}/{len(rows)}，valid={summary["valid"]}/{len(rows)}（{summary["valid_rate"]:.1%}）。五次全部保留，无重试、无择优。', '',
        '环境为M5同一layoutB：矩形[0.43,0.57]×[0.43,0.57]；planner排除中心(0.5,0.5)、半径sqrt(0.07²+0.07²)+0.015的保守碰撞圆。自由概率支持沿用M4 scene_grid，因此矩形和圆内安全区域均置零；40×40网格有1532个自由格子、68个零质量格子。视线遮挡仍按实际矩形判断。', '',
        'φ由原gaussian_density构造：sigma=0.13，加背景底0.03，乘自由掩码后归一化。中心用RNG(phi_seed)在M6的[0.15,0.85]²内均匀提议，拒绝圆内及边界点；这是中心采样，不是求解重试。种子0…199，按原M6随机种子划分160/20/20，五次共享同一φ的split。', '',
        '每φ初猜编号0…4依次为：默认、M5 seed=2s、2s+1、2(s+200)、2(s+200)+1。奇偶方向与M5一致，各方向两次，jitter仍为±0.10。只替换位置，保留原速度/控制零值及初始tf=10；不修正越界或穿障碍的初猜，审计结果写入index。gamma=0.05、50节点、maxiter=600，起终点及全部约束沿用planner。', '',
        '## 同一φ五次结果差异（只统计有效解）','',
        '|φ seed|有效|tf范围(s)|tf极差(s)|Pdet范围|Pdet极差|','|---|---:|---:|---:|---:|---:|']
    for p in per_phi:
        lines.append(f'|{p["phi_seed"]}|{p["valid_count"]}/5|{fmt(p["tf_min"])}—{fmt(p["tf_max"])}|{fmt(p["tf_range"])}|{fmt(p["detection_probability_tf_min"])}—{fmt(p["detection_probability_tf_max"])}|{fmt(p["detection_probability_tf_range"])}|')
    lines.extend(['','每φ10对全部写入within_phi_pairs.csv；只有双方均有效的配对计算最终tf、Pdet及轨迹距离，失败对保留且指标缺失。', '',
        '## 与M6无障碍数据比较','',
        '|数据|有效/尝试|有效tf均值(s)|有效Pdet均值|有效条件Tfind均值(s)|','|---|---:|---:|---:|---:|'])
    for x in comparison:
        lines.append(f'|{x["dataset"]}|{x["valid"]}/{x["attempts"]}|{fmt(x["tf"]["mean"])}|{fmt(x["detection_probability_tf"]["mean"])}|{fmt(x["weighted_mean_t_find_tf"]["mean"])}|')
    lines.extend(['', f'M6只取相同φ seed集合的已存结果，没有重新求解。前3组的初猜逐点一致；{sum(p["same_center"] for p in matched)}/{len(matched)}对中心一致。默认+前两扰动的配对比较见M6_paired_comparison.csv，避免把M8五次与M6三次混成公平配对。', '',
        '这些任务的φ并非完全相同：M8将碰撞圆内概率清零并重新归一化，且有实际遮挡；全量中部分中心还会被拒绝后重采样。因此差异是两个数据集任务的比较，不能全部归因于单一几何因素。只有5个φ的冒烟结果不足以判断200个φ的总体有效率。', '',
        '## 保存、失败及耗时','',
        '沿用M6 NPZ字段：φ网格/Fourier系数、中心和seed、split/初猜编号、success/valid、tf/E/耗时、位置/速度/控制/初猜位置及检测指标。逐次arrays.npz另存实际初始tf/速度/控制、起终点和first_seen_grid；dataset.npz额外包含obstacles与collision_disks。', '',
        '检测只对有效轨迹使用原first_seen_grid和weighted_detection_stats，以该φ加权、各自tf为cutoff。失败返回的轨迹和诊断保留，未评测检测值为NaN而非0；无轨迹时位置/速度/控制为NaN，has_trajectory=False。失败始终计入有效率分母。', '',
        f'尝试墙钟时间合计{summary["summed_attempt_wall_seconds"]:.2f}秒。按当前样本线性估计全量1000次约{summary["projected_total_1000_seconds"]/3600:.2f}小时，剩余975次约{summary["projected_remaining_seconds"]/3600:.2f}小时；不是耗时保证。', '',
        '失败明细：'+json.dumps(summary['failures'],ensure_ascii=False), '',
        '冒烟只运行seed 0…4，展示全部5个φ的轨迹，虚线表示无效返回。全量需用户确认，确认后复用这25次结果，补齐975次，不重跑失败。', '',
        '复用出处：M6 common.py（保存字段与输入）、run_dataset.py:22（worker原函数）、summarize.py:13（aggregate，仅循环次数改为5）；M5 common.py:59/72（初猜/注入）；M4 scene_manifest.py:64/75（自由掩码/φ），analyze_pilot.py:177/43（检测）；M3 planner.py:37（求解）。代码哈希在config.json，旧文件核查在integrity.json。'])
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['smoke','full'],default='smoke');a=p.parse_args()
    summarize(list(range(5 if a.phase=='smoke' else TOTAL_PHI)),HERE/a.phase)
