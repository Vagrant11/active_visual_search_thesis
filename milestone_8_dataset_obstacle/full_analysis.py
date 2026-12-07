"""全量追加分析：只读逐次结果，不调用planner、不修改冒烟文件。"""
from runtime import HERE
import itertools
from collections import Counter
import numpy as np
from scipy.stats import rankdata
from common import csv_write, write_json, environment, route_side

# 只用于描述性比较，避免把求解器微小数值差异算作时长差异。
TF_TOL = 1e-4
PDET_TOL = 1e-12
TFIND_TOL = 1e-6


def correlation(x, y, ytol, ranked=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) < 3 or np.ptp(x) <= TF_TOL or np.ptp(y) <= ytol:
        return None
    if ranked:
        x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def annotate(seeds, rows, data, output):
    env = environment()
    annotations, crossings, per_phi, pairs = [], [], [], []
    centered = {key: ([], []) for key in ('detection_probability_tf', 'weighted_mean_t_find_tf')}
    for seed in seeds:
        ids = [i for i, r in enumerate(rows) if r['phi_seed'] == seed]
        good = [i for i in ids if rows[i]['valid']]
        finite_tf = [i for i in good if rows[i]['tf'] is not None and np.isfinite(rows[i]['tf'])]
        finite_pd = [i for i in good if rows[i]['detection_probability_tf'] is not None
                     and np.isfinite(rows[i]['detection_probability_tf'])]
        shortest = min(finite_tf, key=lambda i: (rows[i]['tf'], rows[i]['init_id'])) if finite_tf else None
        highest = min(finite_pd, key=lambda i: (-rows[i]['detection_probability_tf'], rows[i]['init_id'])) if finite_pd else None
        local = []
        for i in ids:
            r = rows[i]
            route = route_side(data['positions'][i], env) if r['has_trajectory'] else dict(side='missing', crossings=[])
            sequence = []
            for crossing in route['crossings']:
                if not sequence or sequence[-1] != crossing['side']:
                    sequence.append(crossing['side'])
            a = dict(phi_seed=seed, init_id=r['init_id'], valid=r['valid'],
                     final_route_side=route['side'], route_sequence='>'.join(sequence),
                     route_crossing_count=len(route['crossings']),
                     is_shortest_tf_valid=(i == shortest), is_highest_pdet_valid=(i == highest))
            annotations.append(a)
            local.append(a)
            # 只改内存中的汇总行；attempts和smoke始终不写。
            r.update({k: v for k, v in a.items() if k not in ('phi_seed', 'init_id', 'valid')})
            crossings.append(dict(phi_seed=seed, init_id=r['init_id'], valid=r['valid'], **route))
        entry = dict(phi_seed=seed, valid_count=len(good),
                     shortest_tf_init_id=rows[shortest]['init_id'] if shortest is not None else None,
                     highest_pdet_init_id=rows[highest]['init_id'] if highest is not None else None,
                     route_categories_valid=len({a['final_route_side'] for a in local if a['valid']}),
                     route_sequences_valid=len({a['route_sequence'] for a in local if a['valid']}),
                     route_categories_returned=len({a['final_route_side'] for a in local if a['final_route_side'] not in ('missing', 'nonfinite')}))
        for a in local:
            entry[f'init_{a["init_id"]}_side'] = a['final_route_side']
            entry[f'init_{a["init_id"]}_valid'] = a['valid']
        for key, tol in (('detection_probability_tf', PDET_TOL), ('weighted_mean_t_find_tf', TFIND_TOL)):
            available = [i for i in good if rows[i][key] is not None and np.isfinite(rows[i][key])]
            x = [rows[i]['tf'] for i in available]
            y = [rows[i][key] for i in available]
            entry['tf_vs_' + key + '_n'] = len(available)
            entry['tf_vs_' + key + '_pearson'] = correlation(x, y, tol)
            entry['tf_vs_' + key + '_spearman'] = correlation(x, y, tol, ranked=True)
            if len(x) >= 2:
                centered[key][0].extend(np.asarray(x) - np.mean(x))
                centered[key][1].extend(np.asarray(y) - np.mean(y))
        for i, j in itertools.combinations(ids, 2):
            p = dict(phi_seed=seed, init_a=rows[i]['init_id'], init_b=rows[j]['init_id'],
                     both_valid=bool(rows[i]['valid'] and rows[j]['valid']),
                     tf_distinguishable=False, longer_init_id=None, delta_tf_long_minus_short=None,
                     delta_pdet_long_minus_short=None, delta_conditional_t_find_long_minus_short=None,
                     longer_pdet_relation=None, longer_t_find_relation=None)
            if p['both_valid']:
                lo, hi = sorted((i, j), key=lambda k: rows[k]['tf'])
                delta = rows[hi]['tf'] - rows[lo]['tf']
                p['delta_tf_long_minus_short'] = delta
                if delta > TF_TOL:
                    p.update(tf_distinguishable=True, longer_init_id=rows[hi]['init_id'])
                    for key, dest, relation, tol in (
                        ('detection_probability_tf', 'delta_pdet_long_minus_short', 'longer_pdet_relation', PDET_TOL),
                        ('weighted_mean_t_find_tf', 'delta_conditional_t_find_long_minus_short', 'longer_t_find_relation', TFIND_TOL)):
                        a, b = rows[hi][key], rows[lo][key]
                        if a is not None and b is not None and np.isfinite([a, b]).all():
                            p[dest] = a - b
                            p[relation] = 'higher' if a - b > tol else ('lower' if a - b < -tol else 'tied')
            pairs.append(p)
        per_phi.append(entry)
    csv_write(output/'trajectory_annotations.csv', annotations)
    csv_write(output/'per_phi_relationships.csv', per_phi)
    csv_write(output/'tf_relationship_pairs.csv', pairs)
    write_json(output/'route_crossings.json', crossings)
    summary = dict(tf_pair_tolerance_seconds=TF_TOL, pdet_tie_tolerance=PDET_TOL,
                   conditional_t_find_tie_tolerance_seconds=TFIND_TOL,
                   pair_count=len(pairs), both_valid_pairs=sum(p['both_valid'] for p in pairs),
                   different_tf_pairs=sum(p['tf_distinguishable'] for p in pairs),
                   longer_pdet_counts=dict(Counter(p['longer_pdet_relation'] for p in pairs if p['longer_pdet_relation'])),
                   longer_t_find_counts=dict(Counter(p['longer_t_find_relation'] for p in pairs if p['longer_t_find_relation'])),
                   route_categories_per_phi=dict(Counter(p['route_categories_valid'] for p in per_phi)),
                   route_sequences_per_phi=dict(Counter(p['route_sequences_valid'] for p in per_phi)),
                   shortest_also_highest_count=sum(p['shortest_tf_init_id'] is not None and
                       p['shortest_tf_init_id'] == p['highest_pdet_init_id'] for p in per_phi),
                   within_phi_centered_correlations={key: correlation(*values,
                       PDET_TOL if key == 'detection_probability_tf' else TFIND_TOL) for key, values in centered.items()})
    write_json(output/'relationship_summary.json', summary)
    def fmt(value):
        return '不可计算' if value is None else f'{value:.4f}'
    lines = ['', '## 同一φ内的时间、检测指标和绕行方式', '',
        '以下只用有效解进行指标比较。每个φ单独计算Pearson和Spearman相关；有效样本不足3条或指标近似常量时记为空。'
        '另报告减去各φ均值后的合并相关，不混入不同φ的均值差异。相关和配对比例均为描述性统计，同一φ内的配对不独立。', '',
        f'共{summary["both_valid_pairs"]}对有效解，其中tf差异超过{TF_TOL:g}秒的有{summary["different_tf_pairs"]}对。']
    for key, name in (('longer_pdet_counts', '检测概率'), ('longer_t_find_counts', '条件平均检测时间')):
        c = summary[key]
        n = sum(c.values())
        rate = f'{c.get("higher", 0)/n:.2%}' if n else '不可计算'
        lines.append(f'tf较长的解中，{name}更高/更低/相同的配对数分别为{c.get("higher",0)}/{c.get("lower",0)}/{c.get("tied",0)}；更高比例为{rate}（可比较{n}对）。')
    lines.extend(['', 'φ内中心化相关：' + '；'.join(f'{k}={fmt(v)}' for k, v in summary['within_phi_centered_correlations'].items()), '',
        '检测采用各自tf，较长的解有更长的观测时间；条件平均检测时间只对已检测概率质量归一化，检测对象集合也会变化。'
        '这里比较的是不同轨迹，并非固定轨迹延长时间的因果实验。Pdet相同容差为1e-12，条件平均检测时间相同容差为1e-6秒。', '',
        '绕行分类逐条复用M5 route_side：检查轨迹与穿过障碍中心的x+y=cx+cy直线的全部交点。'
        'lower_right为右下侧，upper_left为左上侧，mixed表示两侧均有交点；through_center/no_crossing/nonfinite/missing照实保留。'
        '分类是几何描述，不能视为严格的同伦类别。route_crossings.json保存每个交点；route_sequence压缩连续重复侧别，另外统计侧别序列种数。', '',
        '每φ标记有效解中tf最短和Pdet最高的一条；比较保存的原始数值，完全相同时取init_id最小者。'
        '无有效解则不标记。全部五次都保留；标记写入index.csv和trajectory_annotations.csv。', '',
        '|φ seed|有效|init 0/1/2/3/4 的侧别|侧别种数/序列种数（有效）|最短tf init|最高Pdet init|tf–Pdet Pearson|tf–条件Tfind Pearson|',
        '|---|---:|---|---:|---:|---:|---:|---:|'])
    for p in per_phi:
        sides = ', '.join(p[f'init_{i}_side'] + ('' if p[f'init_{i}_valid'] else '(invalid)') for i in range(5))
        lines.append(f'|{p["phi_seed"]}|{p["valid_count"]}/5|{sides}|{p["route_categories_valid"]}/{p["route_sequences_valid"]}|'
            f'{p["shortest_tf_init_id"]}|{p["highest_pdet_init_id"]}|{fmt(p["tf_vs_detection_probability_tf_pearson"])}|'
            f'{fmt(p["tf_vs_weighted_mean_t_find_tf_pearson"])}|')
    report = '\n'.join(lines) + '\n'
    (output/'RELATIONSHIPS.md').write_text(report)
    return report
