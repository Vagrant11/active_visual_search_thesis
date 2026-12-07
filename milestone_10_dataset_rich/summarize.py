"""M8 同口径汇总、绕行/时间关系，另按高斯个数分组。只读逐次结果。"""
from runtime import HERE, ROOT
import ast
from collections import Counter
import copy
import csv
import itertools
import json
import numpy as np
from scipy.stats import rankdata
from common import (M6, M8, TOTAL_PHI, N_INITIALIZATIONS, PLOT_SEED, SPLIT_SEED,
    configuration, csv_write, distribution_summary, node_distance, run_directory,
    write_json, reuse, environment, mixture, route_side, atomic_npz)

aggregate = reuse(M6/'summarize.py', 'aggregate', globals())
stats = reuse(M8/'summarize.py', 'stats', globals())
_scalar_summary = reuse(M8/'summarize.py', 'scalar_summary', globals())


def scalar_summary(rows, label):
    if rows: return _scalar_summary(rows, label)
    result = dict(dataset=label, attempts=0, valid=0, valid_rate=None)
    for key in ('tf', 'ergodicity', 'detection_probability_tf', 'weighted_mean_t_find_tf', 'planning_seconds_including_compile'):
        result[key] = stats([])
    return result


TF_TOL = 1e-4
PDET_TOL = 1e-12
TFIND_TOL = 1e-6
correlation = reuse(M8/'full_analysis.py', 'correlation', globals())


def load_annotation():
    # 原 M8 分析计算原样复用；只适配初始化个数与展示文字。
    tree = ast.parse((M8/'full_analysis.py').read_text())
    node = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'annotate'))
    class Count(ast.NodeTransformer):
        def visit_Call(self, call):
            if isinstance(call.func, ast.Name) and call.func.id == 'range' and len(call.args) == 1 \
                    and isinstance(call.args[0], ast.Constant) and call.args[0].value == 5:
                call.args = [ast.Constant(value=N_INITIALIZATIONS)]
            return self.generic_visit(call)
        def visit_Constant(self, value):
            if isinstance(value.value, str):
                value.value = value.value.replace('全部五次', '全部三次').replace('init 0/1/2/3/4', 'init 0/1/2').replace('/5|', '/3|')
            return value
    node = Count().visit(node)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(M8/'full_analysis.py'), 'exec'), globals())
    return globals()['annotate']


annotate = load_annotation()


def comparison(seeds, rows, output):
    values = []
    # 描述性总体比较：M10 φ不同，不伪造同seed的配对因果比较。
    for directory, label, count in ((M6, 'M6_no_obstacles_3_inits', 3), (M8, 'M8_layoutB_5_inits', 5)):
        with (directory/'full/index.csv').open() as f: saved = list(csv.DictReader(f))
        if len(seeds) == 5: saved = [r for r in saved if int(r['phi_seed']) in seeds]
        parsed = []
        for row in saved:
            new = dict(valid=row['valid'] == 'True', init_id=int(row['init_id']))
            for key in ('tf','ergodicity','detection_probability_tf','weighted_mean_t_find_tf','planning_seconds_including_compile'):
                new[key] = float(row[key]) if row[key] else None
            parsed.append(new)
        values.append(scalar_summary(parsed, label))
        if count == 5: values.append(scalar_summary([r for r in parsed if r['init_id'] < 3], 'M8_layoutB_first3_inits'))
    values.append(scalar_summary(rows, 'M10_rich_3_inits'))
    write_json(output/'M6_M8_comparison.json', values)
    csv_write(output/'M6_M8_comparison.csv', [flatten(v) for v in values])
    return values


def flatten(row):
    flat = {}
    for key, value in row.items():
        if isinstance(value, dict):
            for name, v in value.items():
                if not isinstance(v, (dict,list)): flat[key+'_'+name] = v
        elif not isinstance(value, list): flat[key] = value
    return flat


def plot(seeds, rows, data, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Rectangle
    selected = np.random.default_rng(PLOT_SEED).choice(seeds, min(12,len(seeds)), replace=False)
    fig, axes = plt.subplots(int(np.ceil(len(selected)/3)), 3,
        figsize=(12,4*int(np.ceil(len(selected)/3))), squeeze=False, layout='constrained')
    env = environment()
    colors = ['tab:blue','tab:orange','tab:green']
    for ax, seed in zip(axes.flat, selected):
        ids = np.flatnonzero(data['phi_seed'] == seed)
        i = ids[0]
        ax.imshow(data['phi_grid'][i], origin='lower', extent=(0,1,0,1), cmap='Greys')
        for o in env.obstacles: ax.add_patch(Rectangle((o.xmin,o.ymin),o.xmax-o.xmin,o.ymax-o.ymin,fc='gray'))
        for cx,cy,r in env.collision_disks: ax.add_patch(Circle((cx,cy),r,fill=False,ec='red',ls=':'))
        for j in ids:
            xy = data['positions'][j]
            if np.isfinite(xy).all(): ax.plot(xy[:,0],xy[:,1],c=colors[int(data['init_id'][j])],ls='-' if rows[j]['valid'] else '--',lw=1.3)
        n = int(data['gaussian_count'][i]); centers=data['component_centers'][i,:n]
        ax.scatter(centers[:,0],centers[:,1],marker='x',c='black',s=40)
        with np.load(run_directory(int(seed),0)/'arrays.npz',allow_pickle=False) as raw:
            if 'initial_state' in raw:
                ax.scatter(*raw['initial_state'][:2],c='lime',s=25)
                ax.scatter(*raw['terminal_state'][:2],c='red',marker='*',s=55)
        ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',title=f'phi {seed}: K={n}, valid {sum(rows[j]["valid"] for j in ids)}/3')
    for ax in list(axes.flat)[len(selected):]: ax.set_visible(False)
    fig.legend(handles=[Line2D([],[],c=c,label=l) for c,l in zip(colors,['Default','Lower/right','Upper/left'])],
        loc='lower center',bbox_to_anchor=(.5,-.045),ncol=3)
    fig.suptitle('M10: all three attempts; dashed = invalid; crosses = mixture centers\nEach panel has its own density scale')
    fig.savefig(output/'trajectories.png',dpi=160,bbox_inches='tight')
    fig.savefig(output/'trajectories.pdf',bbox_inches='tight');plt.close(fig)
    return selected.tolist()


def summarize(seeds, output):
    output.mkdir(exist_ok=True)
    rows, data = aggregate(seeds)
    env = environment()
    keys = ('gaussian_count','component_centers','component_sigmas','component_weights','component_center_proposals')
    for key in keys: data[key] = np.stack([mixture(r['phi_seed'])[key] for r in rows])
    data['obstacles'] = np.array([[o.xmin,o.ymin,o.xmax,o.ymax] for o in env.obstacles])
    data['collision_disks'] = env.collision_disks
    atomic_npz(output/'dataset.npz', data)
    pairs, per_phi = [], []
    for seed in seeds:
        ids = [i for i,r in enumerate(rows) if r['phi_seed'] == seed]
        count = rows[ids[0]]['gaussian_count']
        for i,j in itertools.combinations(ids,2):
            good = rows[i]['valid'] and rows[j]['valid']
            pair = dict(phi_seed=seed, gaussian_count=count, init_a=rows[i]['init_id'], init_b=rows[j]['init_id'], both_valid=good,
                initial_mean_node_distance=node_distance(data['initial_positions'][i],data['initial_positions'][j]),
                final_mean_node_distance=node_distance(data['positions'][i],data['positions'][j]) if good else None)
            for key, dest in (('tf','abs_tf_difference'),('detection_probability_tf','abs_pdet_difference'),('weighted_mean_t_find_tf','abs_tfind_difference')):
                a,b = rows[i][key],rows[j][key]
                pair[dest] = abs(a-b) if good and a is not None and b is not None else None
            pairs.append(pair)
        good = [rows[i] for i in ids if rows[i]['valid']]
        entry = dict(phi_seed=seed,gaussian_count=count,valid_count=len(good),split=rows[ids[0]]['split'])
        for key in ('tf','ergodicity','detection_probability_tf','weighted_mean_t_find_tf'):
            values = [r[key] for r in good if r[key] is not None]
            entry.update({key+'_'+k:v for k,v in distribution_summary(values).items()})
            entry[key+'_range'] = max(values)-min(values) if values else None
        per_phi.append(entry)
    csv_write(output/'within_phi_pairs.csv',pairs)
    csv_write(output/'per_phi.csv',per_phi)
    group_summary = []
    for count in (1,2,3):
        selected = [r for r in rows if r['gaussian_count'] == count]
        summary = scalar_summary(selected, f'K={count}')
        summary.update(gaussian_count=count,phi_count=len(selected)//N_INITIALIZATIONS)
        local_pairs = [p for p in pairs if p['gaussian_count'] == count]
        for key in ('abs_tf_difference','abs_pdet_difference','abs_tfind_difference','final_mean_node_distance'):
            summary[key] = stats([p[key] for p in local_pairs])
        group_summary.append(summary)
    write_json(output/'by_gaussian_count.json',group_summary)
    csv_write(output/'by_gaussian_count.csv',[flatten(s) for s in group_summary])
    extra = annotate(seeds,rows,data,output)
    # 标记最短tf/最高Pdet仅写汇总，不删除任何尝试或修改attempts。
    csv_write(output/'index.csv',rows)
    summary = scalar_summary(rows,'M10_rich')
    summary.update(phi_count=len(seeds), solver_success=sum(r['solver_success'] for r in rows),
        splits_phi={s:sum(r['split']==s for r in per_phi) for s in ('train','val','test')},
        by_gaussian_count=group_summary,
        by_initialization={str(i):scalar_summary([r for r in rows if r['init_id']==i],str(i)) for i in range(N_INITIALIZATIONS)},
        within_phi={key:stats([r[key] for r in pairs]) for key in ('abs_tf_difference','abs_pdet_difference','abs_tfind_difference','final_mean_node_distance')},
        summed_attempt_wall_seconds=sum(r.get('attempt_wall_seconds') or 0 for r in rows),
        failures=[dict(phi_seed=r['phi_seed'],init_id=r['init_id'],gaussian_count=r['gaussian_count'],status=r['status'],solver_message=r['solver_message'],error=r['error']) for r in rows if not r['valid']])
    seconds = [r['attempt_wall_seconds'] for r in rows if r.get('attempt_wall_seconds') is not None]
    summary['estimated_remaining_seconds'] = float(np.mean(seconds))*(TOTAL_PHI*N_INITIALIZATIONS-len(rows)) if seconds else None
    comparison_rows = comparison(seeds,rows,output)
    summary['plot_phi_seeds'] = plot(seeds,rows,data,output)
    write_json(output/'summary.json',summary)
    def fmt(value): return 'NA' if value is None else f'{value:.6f}'
    lines = ['# M10 混合高斯带障碍物数据集：'+('冒烟' if len(seeds)==5 else '全量'), '',
        f'{len(seeds)}个φ，{len(rows)}次求解，solver_success={summary["solver_success"]}，有效={summary["valid"]}/{len(rows)}（{summary["valid_rate"]:.1%}）。每次只解一次，全部保留，不择优、不重试。', '',
        'φ的K在1/2/3中等概率抽取，各组件中心在[.15,.85]²内均匀拒绝采样，排除layoutB的安全圆；σ独立均匀采样[.06,.18]，各向同性；权重Dirichlet(1,…,1)。'
        '所有随机量由default_rng(phi_seed)按K、中心、σ、权重的固定顺序产生。核为M8相同的单位峰值exp(-d²/(2σ²))，按权重相加后加背景.03，再乘自由掩码并整体归一化。'
        '权重是高斯核幅度权重，非截断后各组件实际概率质量；较宽组件积分质量更大。K=1时退化为M8原gaussian_density形式，但σ仍随机。', '',
        '环境、相机、起终点、50节点、γ=.05、maxiter=600及约束沿用M8/M3。安全圆比实际矩形大，按M8原scene_grid将圆内连同矩形内概率置零；遮挡仍按实际矩形。'
        '默认初猜及M5 seeds=2*phi、2*phi+1各一次，位置注入方式、初始tf/速度/控制与M8前3组完全一致。φ seeds=0…599；split seed沿用20261007，按φ随机划分480/60/60，同φ三个初猜不跨split。', '',
        '冒烟固定seed0…4，共15次；valid≥12自动继续剩余1785次，低于12停止并记录原因。全量包含冒烟15次，断点续跑不重跑已完成尝试；中断而无完成标记的尝试计为失败。'
        '冒烟K分组可能为空，写NA，不能用5个φ判断全600个φ的有效率。', '',
        '## 按高斯个数分组（有效解的指标；失败计入有效率分母）', '',
        '|K|φ数|有效/尝试|有效率|tf均值(s)|Pdet均值|条件Tfind均值(s)|解间绝对tf差均值|解间绝对Pdet差均值|轨迹节点距离均值|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in group_summary:
        lines.append(f'|{s["gaussian_count"]}|{s["phi_count"]}|{s["valid"]}/{s["attempts"]}|{fmt(s["valid_rate"])}|{fmt(s["tf"]["mean"])}|'
            f'{fmt(s["detection_probability_tf"]["mean"])}|{fmt(s["weighted_mean_t_find_tf"]["mean"])}|{fmt(s["abs_tf_difference"]["mean"])}|'
            f'{fmt(s["abs_pdet_difference"]["mean"])}|{fmt(s["final_mean_node_distance"]["mean"])}|')
    lines += ['', '每φ3对结果全部保留；仅双方均有效时计算最终解之间的指标。within_phi_pairs.csv、per_phi.csv和by_gaussian_count.csv/json保存范围、标准差、分位数、初猜/最终轨迹差及检测时间差；同φ的配对并不独立。', '',
        '## 与M6、M8已有数据的描述性比较', '',
        '|数据|有效/尝试|有效tf均值(s)|有效Pdet均值|条件Tfind均值(s)|', '|---|---:|---:|---:|---:|']
    for s in comparison_rows:
        lines.append(f'|{s["dataset"]}|{s["valid"]}/{s["attempts"]}|{fmt(s["tf"]["mean"])}|{fmt(s["detection_probability_tf"]["mean"])}|{fmt(s["weighted_mean_t_find_tf"]["mean"])}|')
    lines += ['', '冒烟只取M6/M8相同seed0…4的旧结果，全量比较M6/M8各自全部200个φ；M8另外列前3种初猜以与M10初猜类型一致。'
        'M10 φ数量、中心、σ和形状均不同，M6还没有障碍物；不作逐seed配对，不将总体差异解释为单一因素的因果效应。', '',
        '## 同φ时长、检测关系和绕行分类', '', extra.split('|φ seed|')[0].split('## 同一φ内的时间、检测指标和绕行方式',1)[-1].strip(), '',
        '完整逐φ表见RELATIONSHIPS.md、per_phi_relationships.csv；每条解侧别、最短tf和最高Pdet标记在index.csv/trajectory_annotations.csv中。只标记，不删除其他解。', '',
        '## 文件、失败和耗时', '',
        f'求解尝试墙钟时间合计{summary["summed_attempt_wall_seconds"]:.2f}s。按已记录尝试均值估计剩余耗时：{fmt(summary["estimated_remaining_seconds"])}s；复杂混合φ的求解时间可能不同，不是保证。', '',
        'dataset.npz和index.csv保持M8/M6原有字段，另存gaussian_count、component_centers(3×2)、component_sigmas(3)、component_weights(3)、component_center_proposals(3)。'
        '不足3组件用NaN填充，拒绝次数填0；center/center_x/center_y兼容字段改为组件中心的幅度权重平均，实际组件参数以新增字段为准。'
        '逐次arrays.npz还保存初始tf/速度/控制、起终点和first_seen_grid。各次求解后即落盘，不必等汇总NPZ。', '',
        '检测复用原first_seen_grid、weighted_detection_stats；只评测valid轨迹，用当前φ加权、各自tf为截止，条件平均只含已检测质量。'
        '无效解保留返回轨迹和诊断；没有轨迹填NaN。检测未评测记缺失，不记0。失败和中断始终计入有效率分母。', '',
        '固定PLOT_SEED随机抽最多12个φ，画出其全部三次返回，虚线为无效；不按效果挑图。采样和solver配置/源码哈希在config.json，后台进程和状态在full/，旧文件stat核查在full/integrity.json。', '',
        '失败明细：'+json.dumps(summary['failures'],ensure_ascii=False)]
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return summary
