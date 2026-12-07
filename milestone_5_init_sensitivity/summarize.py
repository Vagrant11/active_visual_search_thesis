"""Summaries of saved attempts; this module never calls the planner."""
from itertools import combinations
import json
import numpy as np
from common import (SCENE,GAMMA,SEEDS,write_json,node_distance,distribution_summary,bounds_from_grid)

METRICS=('tf','ergodicity','detection_probability_tf','weighted_mean_t_find_tf',
         'detection_probability_15s','weighted_mean_t_find_15s')


def summarize(output,rows,environment,inputs):
    from run_experiment import csv_write
    randomized=[r for r in rows if r.get('role')=='randomized']
    initial,final={},{}
    for row in randomized:
        directory=output/row['run_id']
        if (directory/'initial_guess.npz').exists():
            with np.load(directory/'initial_guess.npz') as data:
                initial[row['run_id']]=data['xy'].copy()
        if (directory/'trajectory.npz').exists():
            with np.load(directory/'trajectory.npz') as data:
                final[row['run_id']]=data['states'][:,:2].copy()
    pairs=[]
    for a,b in combinations(randomized,2):
        aid,bid=a['run_id'],b['run_id']
        group_a=a.get('initial_group','lower_right' if a['seed']%2==0 else 'upper_left')
        group_b=b.get('initial_group','lower_right' if b['seed']%2==0 else 'upper_left')
        valid=bool(a.get('valid') and b.get('valid') and aid in final and bid in final)
        pairs.append(dict(run_i=aid,run_j=bid,group_i=group_a,group_j=group_b,
            grouping='within_'+group_a if group_a==group_b else 'between',
            initial_distance=node_distance(initial[aid],initial[bid]) if aid in initial and bid in initial else None,
            final_distance=node_distance(final[aid],final[bid]) if valid else None,
            final_pair_valid=valid,final_side_i=a.get('final_route_side'),final_side_j=b.get('final_route_side')))
    csv_write(output/'pairwise_distances.csv',pairs)
    summaries={}
    for group in ('all','within_all','within_lower_right','within_upper_left','between'):
        selected=[p for p in pairs if group=='all' or p['grouping']==group
                  or (group=='within_all' and p['grouping'].startswith('within_'))]
        summaries[group]={'planned_pairs':len(selected),
            'initial':distribution_summary([p['initial_distance'] for p in selected]),
            'final_valid_only':distribution_summary([p['final_distance'] for p in selected])}
    matrices={}
    order=[r['run_id'] for r in randomized]
    for phase in ('initial','final'):
        matrix=[[None for _ in order] for _ in order]
        for i,r in enumerate(randomized):
            if (phase=='initial' and r['run_id'] in initial) or (phase=='final' and r.get('valid')):
                matrix[i][i]=0.
        for p in pairs:
            i,j=order.index(p['run_i']),order.index(p['run_j'])
            matrix[i][j]=matrix[j][i]=p[phase+'_distance']
        matrices[phase]=matrix
    write_json(output/'distance_summary.json',dict(definition='mean_k ||xy_i[k]-xy_j[k]||; aligned at k/N',
        group_definition='assigned initialization group, not final route side',order=order,
        matrices=matrices,group_summaries=summaries))
    stats=[]
    for group in ('all','lower_right','upper_left'):
        selected=[r for r in randomized if r.get('valid') and (group=='all' or r.get('initial_group')==group)]
        for metric in METRICS:
            stats.append(dict(group=group,metric=metric,valid_runs=len(selected),
                              **distribution_summary([r.get(metric) for r in selected])))
    csv_write(output/'valid_run_summary.csv',stats)
    plot_overlay(output,randomized,initial,final,environment,inputs)
    def number(x):
        return 'NA' if x is None else f'{x:.12g}'
    lines=['# 初始猜测敏感度实验','',f'场景 `{SCENE}`；oracle；γ={GAMMA}。',
        '',f'Baseline 精确复现检查通过。10 个随机初猜各运行一次：{sum(r.get("valid",False) for r in randomized)}/10 有效；未重试。',
        '', '## 固定设置与初猜', '',
        'seed 0–9；偶数为 lower_right，奇数为 upper_left。两中间路点各坐标独立加 Uniform(-0.10,+0.10)；不裁剪、不避障修正、不重采样。',
        '起终点、50 个节点、全零初始速度与控制、tf 初猜及所有求解设置均保留原 planner 值。baseline 不进入以下随机运行统计。',
        '', '## 检测时间口径', '',
        '主指标复用 first_seen_grid 与 weighted_detection_stats，权重为冻结 oracle。',
        'tf 列：把评测 Environment 的 budget 设为各自 tf，观察 0,0.05,...<tf，并追加精确 tf 端点。',
        '15s 列：原冻结环境的 15 s 预算，包含该端点；到达终点后仍原地扫描。',
        '两种 cutoff 均为独立完整重放，不通过截断保存的 15s first_seen 近似 tf。无检测质量时条件时间为空；invalid 不进入搜索指标。',
        '', '## 有效随机运行的范围与标准差', '',
        '标准差为这组有效运行的描述性总体标准差（ddof=0），不是总体推断；每个指标单独报告可用 n。', '',
        '| Metric | n | Min | Max | Std (ddof=0) |','|---|---:|---:|---:|---:|']
    for r in stats:
        if r['group']=='all':
            lines.append(f'| {r["metric"]} | {r["n"]} | {number(r["min"])} | {number(r["max"])} | {number(r["std_population_ddof0"])} |')
    lines+=['','## 初猜与最终绕行侧别','',
        '侧别按轨迹与过障碍中心的截线 x+y=cx+cy（本场景 x+y=1）的所有线段交点定义：x>cx 为 lower_right；x<cx 为 upper_left。',
        '存在两侧交点时标记 mixed；穿中心标记 through_center；不强行归为某一侧。每次运行的 route_side.json 保留交点坐标。',
        '初猜碰撞分别检查真实矩形和含 clearance 的保守碰撞圆；越界检查整个折线的端点坐标，未进行修正。', '',
        '| Seed | 初猜组 | 穿矩形 | 穿碰撞圆 | 越界 | Valid | 最终侧别 |',
        '|---:|---|---|---|---|---|---|']
    for r in randomized:
        lines.append(f'| {r["seed"]} | {r.get("initial_group","NA")} | {r.get("initial_intersects_rectangle","NA")} | {r.get("initial_intersects_collision_disk","NA")} | {r.get("initial_out_of_bounds","NA")} | {r.get("valid",False)} | {r.get("final_route_side","NA")} |')
    lines+=['','## 两两平均距离','',
        'd(i,j)=mean_k ||xy_i[k]-xy_j[k]||，对齐相同节点 k，即归一化时刻 k/N；不代表相同物理时刻。单位为 workspace units。',
        '分组按初猜组定义；初猜距离包含所有有初猜的运行，最终距离仅包含双方均有效的配对。未定义值留空。', '',
        '| Group | 初猜配对 n | 初猜平均距离 | 有效最终配对 n | 最终平均距离 |',
        '|---|---:|---:|---:|---:|']
    for group,s in summaries.items():
        a,b=s['initial'],s['final_valid_only']
        lines.append(f'| {group} | {a["n"]} | {number(a["mean"])} | {b["n"]} | {number(b["mean"])} |')
    lines+=['','![Initial and final trajectories](trajectories_overlay.png)','',
        '文件：runs.csv（含 baseline）、pairwise_distances.csv、distance_summary.json（完整矩阵）、valid_run_summary.csv（含分组统计）。',
        '每次运行保存初猜、注入后的完整初始变量、求解结果、诊断、两个 cutoff 的 first_seen 和侧别交点。',
        '源码及已有文件完整性见 source_integrity.json；实验不修改 milestone_3、milestone_4、external 的已有文件。','']
    (output/'REPORT.md').write_text('\n'.join(lines))


def plot_overlay(output,rows,initial,final,environment,inputs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle
    from matplotlib.lines import Line2D
    n=len(np.unique(inputs['points'][:,0]));bounds=bounds_from_grid(inputs['points'])
    extent=(*bounds[0],*bounds[1])
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    handles=[]
    for ax,title in zip(axes,('10 initial position guesses','Final returned trajectories')):
        ax.imshow(inputs['oracle'].reshape(n,n),origin='lower',extent=extent,cmap='Greys',alpha=.30)
        for o in environment.obstacles:
            ax.add_patch(Rectangle((o.xmin,o.ymin),o.xmax-o.xmin,o.ymax-o.ymin,fc='#777777',ec='black'))
        for cx,cy,radius in environment.collision_disks:
            ax.add_patch(Circle((cx,cy),radius,fill=False,ls=':',ec='#555555'))
        ax.set(title=title,xlabel='x',ylabel='y',xlim=bounds[0],ylim=bounds[1],aspect='equal')
    for r in rows:
        rid,seed=r['run_id'],r['seed']
        color=plt.get_cmap('tab10')(seed)
        if rid in initial:
            axes[0].plot(*initial[rid].T,color=color,lw=1.4)
        if rid in final and np.isfinite(final[rid]).all():
            axes[1].plot(*final[rid].T,color=color,lw=1.4,ls='-' if r.get('valid') else '--')
        else:
            axes[1].text(.02,.97-.04*seed,f'Seed {seed}: no finite returned trajectory',transform=axes[1].transAxes,fontsize=8)
        group='LR' if seed%2==0 else 'UL'
        side={'lower_right':'LR','upper_left':'UL'}.get(r.get('final_route_side'),r.get('final_route_side','NA'))
        handles.append(Line2D([0],[0],color=color,ls='-' if r.get('valid') else '--',
                             label=f'{seed}: {group} -> {side}'+('' if r.get('valid') else ' [invalid]')))
    axes[1].legend(handles=handles,loc='upper left',fontsize=8,framealpha=.85)
    fig.suptitle(f'{SCENE} | oracle | gamma={GAMMA} | one attempt per seed; baseline excluded')
    for extension in ('png','pdf'):
        fig.savefig(output/f'trajectories_overlay.{extension}',dpi=170)
    plt.close(fig)
