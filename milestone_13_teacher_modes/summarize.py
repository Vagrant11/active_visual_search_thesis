"""CSV exports, figures and a descriptive Chinese report; never invokes a solver."""
from runtime import HERE
import argparse
from collections import Counter
from itertools import combinations
import numpy as np
from common import (K, SIGMA, RADII, SEEDS, attempt_dir, read_json, write_json, write_csv,
                    design, trajectory_distance, configuration)

DOUBLE_MODES = ['1→2', '2→1', '只到 1', '只到 2', '都没到']
SINGLE_MODES = ['到达', '未到达']
COLORS = {'1→2': '#0072B2', '2→1': '#D55E00', '只到 1': '#009E73',
          '只到 2': '#CC79A7', '都没到': '#777777', '到达': '#0072B2', '未到达': '#D55E00'}


def mean_or_none(values):
    return float(np.mean(values)) if values else None


def collect(scenes):
    rows, trajectories = [], {}
    for scene in scenes:
        for i in range(K):
            directory = attempt_dir(scene['phi_id'], i)
            row = read_json(directory / 'row.json')
            rows.append(row)
            if row['success']:
                with np.load(directory / 'trajectory.npz', allow_pickle=False) as data:
                    trajectories[(scene['phi_id'], i)] = data['states'][:, :2]
    return rows, trajectories


def aggregate(scenes, rows, trajectories):
    per_phi, per_mode, pairs = [], [], []
    for scene in scenes:
        phi_id = scene['phi_id']
        valid = [r for r in rows if r['phi_id'] == phi_id and r['success']]
        phi_pairs = []
        for a, b in combinations(valid, 2):
            distance = trajectory_distance(trajectories[(phi_id, a['init_id'])], a['tf'],
                                           trajectories[(phi_id, b['init_id'])], b['tf'])
            for multiplier in RADII:
                ma, mb = a[f'mode_r{multiplier:g}'], b[f'mode_r{multiplier:g}']
                pair = dict(group=scene['group'], phi_id=phi_id, radius_multiplier=multiplier,
                            init_a=a['init_id'], init_b=b['init_id'], mode_a=ma, mode_b=mb,
                            same_mode=ma == mb, trajectory_L2=distance)
                phi_pairs.append(pair)
        pairs.extend(phi_pairs)
        for multiplier in RADII:
            key = f'mode_r{multiplier:g}'
            counts = Counter(r[key] for r in valid)
            local_pairs = [p for p in phi_pairs if p['radius_multiplier'] == multiplier]
            same = [p['trajectory_L2'] for p in local_pairs if p['same_mode']]
            different = [p['trajectory_L2'] for p in local_pairs if not p['same_mode']]
            result = dict(group=scene['group'], phi_id=phi_id, radius_multiplier=multiplier,
                          valid_count=len(valid), mode_count=len(counts),
                          same_mode_pairs=len(same), different_mode_pairs=len(different),
                          same_mode_mean_L2=mean_or_none(same), different_mode_mean_L2=mean_or_none(different))
            for mode in (SINGLE_MODES if scene['group'] == 'A' else DOUBLE_MODES):
                members = [r for r in valid if r[key] == mode]
                result[f'count_{mode}'] = len(members)
                result[f'mean_tf_{mode}'] = mean_or_none([r['tf'] for r in members])
                result[f'mean_E_{mode}'] = mean_or_none([r['E'] for r in members])
                per_mode.append(dict(group=scene['group'], phi_id=phi_id, radius_multiplier=multiplier,
                                     mode=mode, count=len(members),
                                     mean_tf=mean_or_none([r['tf'] for r in members]),
                                     mean_E=mean_or_none([r['E'] for r in members])))
            per_phi.append(result)
    return per_phi, per_mode, pairs


def plots(scenes, rows, trajectories, per_phi, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    # English labels avoid platform-dependent Chinese fonts in publication files.
    labels = {'到达': 'reached', '未到达': 'not reached', '只到 1': 'only 1', '只到 2': 'only 2',
              '都没到': 'neither', '1→2': '1 then 2', '2→1': '2 then 1'}
    selected = ['A_00', 'B_00', 'B_01', 'C_00', 'C_01']
    selected = [next(s for s in scenes if s['phi_id'] == phi_id) for phi_id in selected
                if any(s['phi_id'] == phi_id for s in scenes)]
    with np.load(HERE / 'inputs' / 'initial_guesses.npz', allow_pickle=False) as data:
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        for i, xy in enumerate(data['initial_positions']):
            color = '#0072B2' if i < 4 else '#D55E00'
            ax.plot(xy[:, 0], xy[:, 1], color=color, label=f'init {i}')
            cp = data['control_points'][i]
            ax.scatter(cp[1:3, 0], cp[1:3, 1], color=color, s=16, alpha=.6)
        ax.plot([0, 1], [0, 1], '--', color='.6', lw=.8)
        ax.scatter([.1], [.1], marker='o', c='black', zorder=5)
        ax.scatter([.9], [.9], marker='*', c='black', s=90, zorder=5)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal', xlabel='x', ylabel='y', title='Shared Bezier initial positions')
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(figures / f'initial_guesses.{ext}', dpi=180)
        plt.close(fig)
    for scene in selected:
        phi_id = scene['phi_id']
        with np.load(HERE / 'inputs' / f'{phi_id}.npz', allow_pickle=False) as data:
            phi = data['phi_grid']
        fig, ax = plt.subplots(figsize=(6.3, 5.3))
        image = ax.imshow(phi, origin='lower', extent=(0, 1, 0, 1), cmap='Greys', alpha=.85)
        valid = [r for r in rows if r['phi_id'] == phi_id and r['success']]
        for row in valid:
            xy = trajectories[(phi_id, row['init_id'])]
            ax.plot(xy[:, 0], xy[:, 1], color=COLORS[row['mode']], lw=1.5, alpha=.85)
        for i, center in enumerate(scene['centers']):
            ax.add_patch(Circle(center, SIGMA, fill=False, color='black', linestyle='--', lw=1))
            ax.plot(*center, '+', c='black')
            ax.text(center[0]+.01, center[1]+.01, str(i+1), color='black')
        ax.scatter([.1], [.1], marker='o', c='#00BFC4', edgecolor='black', s=60, zorder=10)
        ax.scatter([.9], [.9], marker='*', c='#F0E442', edgecolor='black', s=140, zorder=10)
        present = [m for m in COLORS if any(r['mode'] == m for r in valid)]
        handles = [Line2D([0], [0], color=COLORS[m], label=f'{labels[m]} (n={sum(r["mode"] == m for r in valid)})') for m in present]
        handles.extend([Line2D([0], [0], marker='o', color='none', markerfacecolor='#00BFC4', markeredgecolor='black', label='start'),
                        Line2D([0], [0], marker='*', color='none', markerfacecolor='#F0E442', markeredgecolor='black', label='end')])
        ax.legend(handles=handles, loc='best', fontsize=8)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal', xlabel='x', ylabel='y', title=f'{phi_id}: {len(valid)}/8 valid; r = sigma')
        fig.colorbar(image, ax=ax, label='Grid probability mass')
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(figures / f'trajectories_{phi_id}.{ext}', dpi=200)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for ax, group in zip(axes, 'ABC'):
        for offset, multiplier in zip((-.23, 0, .23), RADII):
            counts = Counter(r['mode_count'] for r in per_phi if r['group'] == group and r['radius_multiplier'] == multiplier)
            xs = np.arange(0, 6)
            ax.bar(xs+offset, [counts[x] for x in xs], width=.22, label=f'r={multiplier:g} sigma')
        ax.set(title=f'Group {group}', xlabel='Modes per phi', xticks=range(6))
    axes[0].set_ylabel('Number of phi')
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(figures / f'mode_count_distribution.{ext}', dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, group in zip(axes, 'BC'):
        for i, mode in enumerate(DOUBLE_MODES):
            values = [r['tf'] for r in rows if r['group'] == group and r['success'] and r['mode'] == mode]
            if values:
                box = ax.boxplot([values], positions=[i], widths=.5, patch_artist=True, showfliers=False,
                                 medianprops=dict(color='black', linewidth=1.2))
                box['boxes'][0].set_facecolor(COLORS[mode])
                ax.scatter(i+np.linspace(-.14, .14, len(values)), values, color=COLORS[mode], s=11, alpha=.6, zorder=3)
            ax.text(i, 1.01, f'n={len(values)}', ha='center', fontsize=8, transform=ax.get_xaxis_transform())
        ax.set(title=f'Group {group}: r = sigma', xticks=range(5), xticklabels=[labels[m] for m in DOUBLE_MODES], xlim=(-.6, 4.6))
        ax.set_title(f'Group {group}: r = sigma', pad=24)
        ax.tick_params(axis='x', labelrotation=20)
    axes[0].set_ylabel('tf (s)')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(figures / f'tf_by_mode.{ext}', dpi=200)
    plt.close(fig)


def report(scenes, rows, per_phi, per_mode, pairs, output):
    groups = sorted(set(s['group'] for s in scenes))
    summary = dict(attempts=len(rows), valid=sum(r['success'] for r in rows), groups={})
    lines = ['# M13：ETO 解的访问模态', '',
             f'共 {len(scenes)} 个 φ、每个 8 条固定共享初猜，共 {len(rows)} 次单次求解；有效 {summary["valid"]} 次，失败 {len(rows)-summary["valid"]} 次。失败不重试。仅运行 ETO，无障碍物，无模型训练。', '',
             'σ=0.13，背景项=0.03，40×40 网格，γ=0.05，N=50，tf_init=10 s，速度/控制初值全零。控制逐分量上限 1，速度范数上限 1。沿用 M6 的 SLSQP（maxiter=600，ftol=1e-9）、64 个基函数和有效性标准。', '',
             f'固定 seed：A={SEEDS["A"]}，B={SEEDS["B"]}，C={SEEDS["C"]}，Bezier 初猜={SEEDS["initial"]}。中心、抽样记录和控制点见 manifest.json 与 inputs/initial_guesses.npz。B 组峰 1 位于 y>x，峰 2 位于 y<x；C 组峰编号为抽样顺序。', '',
             '双峰密度为 normalize(0.5×高斯1 + 0.5×高斯2 + 0.03)，单峰与 M6 的密度生成完全一致。', '',
             '节点时刻 k·tf/N，最后一段保持终点到 tf。按最大 0.001 s 步长线性插值，包含原节点与 tf；圆内首次到达时刻由细网格线段与闭圆盘的首次交点求得。主分类 r=σ；另报 0.5σ、1.5σ。未到达的 τ 留空。', '',
             '模态数只按指定的访问分类计数。轨迹距离在各自归一化时间 s∈[0,1] 上取 2001 点，以梯形积分计算 sqrt(∫‖p_i(s·tf_i)−p_j(s·tf_j)‖²ds)。无可用配对时均值留空。', '',
             '| 组 | φ 数 | 有效/求解 | r=σ 模态数分布（模态数:φ数） |', '|---|---:|---:|---|']
    for group in groups:
        members = [r for r in rows if r['group'] == group]
        counts = Counter(r['mode_count'] for r in per_phi if r['group'] == group and r['radius_multiplier'] == 1)
        summary['groups'][group] = dict(attempts=len(members), valid=sum(r['success'] for r in members),
                                        mode_count_distribution=dict(sorted(counts.items())))
        nphi = sum(s['group'] == group for s in scenes)
        lines.append(f'| {group} | {nphi} | {sum(r["success"] for r in members)}/{len(members)} | '+', '.join(f'{n}:{c}' for n, c in sorted(counts.items()))+' |')
    lines.extend(['', '主半径下各模态的求解数、tf 和 E（汇集同组全部有效解）：', '',
                  '| 组 | 模态 | 条数 | tf 均值 (s) | E 均值 |', '|---|---|---:|---:|---:|'])
    group_modes = []
    for group in groups:
        for mode in SINGLE_MODES if group == 'A' else DOUBLE_MODES:
            members = [r for r in rows if r['group'] == group and r['success'] and r['mode'] == mode]
            mt, me = mean_or_none([r['tf'] for r in members]), mean_or_none([r['E'] for r in members])
            group_modes.append(dict(group=group, mode=mode, count=len(members), mean_tf=mt, mean_E=me))
            lines.append(f'| {group} | {mode} | {len(members)} | {mt:.6f} | {me:.10f} |' if members else f'| {group} | {mode} | 0 | — | — |')
    lines.extend(['', '半径敏感性（相对 r=σ）：', '',
                  '| 组 | r/σ | 标签改变的有效解数/有效解数 | 模态数改变的 φ 数/φ数 | 模态数分布 |',
                  '|---|---:|---:|---:|---|'])
    sensitivity = []
    for group in groups:
        valid = [r for r in rows if r['group'] == group and r['success']]
        main = {r['phi_id']: r['mode_count'] for r in per_phi if r['group'] == group and r['radius_multiplier'] == 1}
        for multiplier in RADII:
            sub = [r for r in per_phi if r['group'] == group and r['radius_multiplier'] == multiplier]
            changed_labels = sum(r[f'mode_r{multiplier:g}'] != r['mode'] for r in valid)
            changed_counts = sum(r['mode_count'] != main[r['phi_id']] for r in sub)
            counts = Counter(r['mode_count'] for r in sub)
            sensitivity.append(dict(group=group, radius_multiplier=multiplier, valid_solutions=len(valid),
                                    changed_solution_labels=changed_labels, phi_count=len(sub),
                                    changed_phi_mode_counts=changed_counts, distribution=dict(sorted(counts.items()))))
            lines.append(f'| {group} | {multiplier:g} | {changed_labels}/{len(valid)} | {changed_counts}/{len(sub)} | '+', '.join(f'{n}:{c}' for n,c in sorted(counts.items()))+' |')
    lines.extend(['', '主半径下同一 φ 内轨迹距离（先求每个 φ 的配对均值，再在组内对有配对的 φ 等权平均）：', '',
                  '| 组 | 有同类配对的 φ 数 | 同类 L2 均值 | 有异类配对的 φ 数 | 异类 L2 均值 |',
                  '|---|---:|---:|---:|---:|'])
    for group in groups:
        sub = [r for r in per_phi if r['group'] == group and r['radius_multiplier'] == 1]
        same = [r['same_mode_mean_L2'] for r in sub if r['same_mode_mean_L2'] is not None]
        different = [r['different_mode_mean_L2'] for r in sub if r['different_mode_mean_L2'] is not None]
        same_text = f'{np.mean(same):.6f}' if same else '—'
        different_text = f'{np.mean(different):.6f}' if different else '—'
        lines.append(f'| {group} | {len(same)} | {same_text} | {len(different)} | {different_text} |')
    mirrors = [r for r in rows if r['group'] == 'B' and r['success']]
    lines.extend(['', f'B 组镜像检查：{sum(r.get("mirror_E_pass", False) for r in mirrors)}/{len(mirrors)} 条通过。容差 atol=1e-12、rtol=1e-10；使用 planner 的 get_ck 和 ErgodicMetric，在同一 φ 下对镜像位置重新计算 E。'])
    if mirrors:
        maximum = max(r['mirror_E_abs_error'] for r in mirrors)
        lines.append(f'最大 |E_mirror−E| = {maximum:.3e}。')
        summary['max_mirror_E_abs_error'] = maximum
    failures = Counter(r['failure_reason'] for r in rows if not r['success'])
    lines.extend(['', '失败原因：'])
    if failures:
        for reason, count in failures.items():
            lines.append(f'- {count} 次：{reason.replace(chr(10), " ")}')
    else:
        lines.append('无。')
    if (HERE / 'integrity.json').exists():
        integrity = read_json(HERE / 'integrity.json')
        if integrity['unchanged']:
            lines.extend(['', f'文件完整性检查：{integrity["protected_files"]} 个受保护文件的 SHA-256 前后相同；其中包括 external/ 下的全部文件。'])
    lines.extend(['', '文件：runs.csv 每次求解一行；per_phi.csv 为主半径逐 φ 汇总；per_phi_by_radius.csv、per_mode.csv 含三个半径；trajectory_pairs.csv 与 within_phi_distances.csv 为配对距离和同类/异类均值；symmetry_B.csv 为镜像检查；radius_sensitivity.csv 为半径变化统计。失败解不参与模态和距离统计，返回的原始轨迹及诊断仍保留。', '',
                  '图：figures/ 中 A_00、B_00、B_01、C_00、C_01 的热力图与全部有效解（预先固定 φ 编号），各组模态数分布、B/C 各模态 tf，以及 8 条共享初猜。图同时提供 PNG 与 PDF。'])
    (output / 'REPORT.md').write_text('\n'.join(lines)+'\n')
    summary.update(radius_sensitivity=sensitivity, failure_counts=dict(failures))
    write_json(output / 'summary.json', summary)
    write_csv(output / 'group_modes.csv', group_modes)
    write_csv(output / 'radius_sensitivity.csv', [{k:v for k,v in r.items() if k != 'distribution'} for r in sensitivity])


def summarize(scenes, output):
    output.mkdir(exist_ok=True)
    rows, trajectories = collect(scenes)
    per_phi, per_mode, pairs = aggregate(scenes, rows, trajectories)
    write_csv(output / 'runs.csv', rows)
    write_csv(output / 'per_phi.csv', [r for r in per_phi if r['radius_multiplier'] == 1])
    write_csv(output / 'per_phi_by_radius.csv', per_phi)
    write_csv(output / 'per_mode.csv', per_mode)
    write_csv(output / 'trajectory_pairs.csv', pairs, ['group', 'phi_id', 'radius_multiplier', 'init_a', 'init_b', 'mode_a', 'mode_b', 'same_mode', 'trajectory_L2'])
    fields = ['group', 'phi_id', 'radius_multiplier', 'valid_count', 'mode_count', 'same_mode_pairs',
              'different_mode_pairs', 'same_mode_mean_L2', 'different_mode_mean_L2']
    write_csv(output / 'within_phi_distances.csv', [{k:r[k] for k in fields} for r in per_phi], fields)
    fields = ['group', 'phi_id', 'init_id', 'E', 'mirror_E', 'mirror_E_abs_error', 'mirror_E_pass']
    write_csv(output / 'symmetry_B.csv', [{k:r.get(k) for k in fields} for r in rows if r['group'] == 'B' and r['success']], fields)
    plots(scenes, rows, trajectories, per_phi, output)
    report(scenes, rows, per_phi, per_mode, pairs, output)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    scenes = [s for s in design() if not args.smoke or s['phi_id'] in ('A_00', 'B_00')]
    summarize(scenes, HERE / 'smoke' if args.smoke else HERE)
