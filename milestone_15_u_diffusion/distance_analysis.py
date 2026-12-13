"""M15 零计算距离分析：检验"val φ 离训练数据越远，u-diffusion + 投影的 E 越差"。

只读 results/ 中已存的数据与结果；不加载模型、不跑 ETO、不读 test。erg 环境（numpy/scipy/matplotlib）。

主指标：z(φ_k) = (φ_k − c_mean)/c_std（train z-score，即模型条件输入的缩放），val φ 到 240 个 train φ 的最小欧氏距离。
次要（事先登记，并列报告）：Λ 加权距离 sqrt(Σ Λ_k (φ_k − φ_k')²)（M14 最近邻的度量，开方不改变排序）；
峰中心距离 min_{两种配对} ‖(c1,c2) − (c1',c2')‖（双峰 φ 只由两个中心决定，σ、权重、背景固定）。
相关：每个 φ 的 E 均值（u-diffusion + 投影 16 条；最近邻 1 条作对照）与距离的 Spearman ρ；
一般（30）、对称（10）分开，全部（40）一并列出；双侧置换 p（100000 次，seed 20261215），附 scipy 渐近 p。
最差 5 个：全部 40 个 val φ 按 u-diffusion + 投影的 E 均值降序（并列按编号）。

  /opt/miniconda3/envs/erg/bin/python -B milestone_15_u_diffusion/distance_analysis.py
"""
from runtime import HERE, ROOT
import numpy as np
from scipy import stats
from common import load_npz, read_json, write_json, write_csv, integrate, sha256
from pipeline import m13_functions, draw_scene, MODE_STYLE, MODE_ENGLISH, INK

RESULTS = HERE / 'results'
OUT = HERE / 'distance_analysis'
PERM = 100000
PERM_SEED = 20261215
GROUPS = dict(general=('general_1', 'general_2'), symmetric=('symmetric',), all=('general_1', 'general_2', 'symmetric'))
DISTANCES = ('z', 'lambda', 'centers')
METHODS = ('u_proj', 'nn')
INPUTS = ('train_val_u.npz', 'scaling.npz', 'val_results.json', 'projection.npz')


def phi_table(data, split):
    ids = sorted(set(data['phi_id'][data['split'] == split]))
    first = [int(np.flatnonzero((data['phi_id'] == p) & (data['split'] == split))[0]) for p in ids]
    return ids, np.array(first)


def center_distance(a, b):
    # a: (2,2)，b: (m,2,2)；两种峰配对取较小者（φ 对峰的编号不变）。
    same = np.linalg.norm((b - a[None]).reshape(len(b), 4), axis=1)
    swap = np.linalg.norm((b - a[::-1][None]).reshape(len(b), 4), axis=1)
    return np.minimum(same, swap)


def geometry(centers):
    c1, c2 = centers
    side = np.sign(c1[1] - c1[0]) * np.sign(c2[1] - c2[0])
    return dict(peak_distance=float(np.linalg.norm(c1 - c2)),
                boundary_distance=float(min(min(c[0], 1 - c[0], c[1], 1 - c[1]) for c in centers)),
                diagonal_sides='same' if side > 0 else 'opposite' if side < 0 else 'on diagonal')


def spearman(x, y, rng):
    rho, p_asym = stats.spearmanr(x, y)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rx = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean())
    ry = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
    perms = np.argsort(rng.random((PERM, len(x))), axis=1)
    # einsum 而非 @：macOS Accelerate 上 numpy 的 matmul 会发出虚假的浮点警告（结果相同，已核对）。
    null = np.einsum('ij,j->i', ry[perms], rx)
    p_perm = (1 + np.sum(np.abs(null) >= abs(rho) - 1e-12)) / (1 + PERM)
    return dict(n=len(x), rho=float(rho), p_permutation=float(p_perm), p_asymptotic=float(p_asym))


def main():
    OUT.mkdir(exist_ok=False)
    write_json(OUT / 'protocol.json', dict(
        hypothesis='val phi farther from the training priors have worse (higher) E for u-diffusion + projection',
        primary='Euclidean distance in train z-scored phi_k (results/scaling.npz) to the nearest of 240 train phi; Spearman with per-phi mean E of u_proj (16 samples)',
        secondary=['Lambda-weighted phi_k distance (M14 nearest-neighbour metric)', 'peak-center distance, min over the two peak pairings',
                   'nearest-neighbour (M14) E as a control method'],
        groups='general (30), symmetric (10) separately; all (40) also listed', test=f'two-sided permutation, {PERM} resamples, seed {PERM_SEED}; scipy asymptotic p also reported',
        worst='5 val phi with highest u_proj per-phi mean E (ties by id); features vs train distribution as percentiles',
        inputs={name: sha256(RESULTS / name) for name in INPUTS}, model_loaded=False, eto_solved=False, test_used=False))
    data = load_npz(RESULTS / 'train_val_u.npz')
    scaling = load_npz(RESULTS / 'scaling.npz')
    rows = read_json(RESULTS / 'val_results.json')
    train_ids, train_first = phi_table(data, 'train')
    val_ids, val_first = phi_table(data, 'val')
    assert len(train_ids) == 240 and len(val_ids) == 40
    kt, kv = data['phi_k'][train_first], data['phi_k'][val_first]
    zt, zv = (kt - scaling['c_mean']) / scaling['c_std'], (kv - scaling['c_mean']) / scaling['c_std']
    ct, cv = data['centers'][train_first], data['centers'][val_first]
    lamk = data['lamk']
    group = {p: str(data['eval_group'][r]) for p, r in zip(val_ids, val_first)}
    per_phi = []
    for i, p in enumerate(val_ids):
        dz = np.linalg.norm(zt - zv[i], axis=1)
        dl = np.sqrt(np.sum(lamk * (kt - kv[i])**2, axis=1))
        dc = center_distance(cv[i], ct)
        e = {m: [r['E'] for r in rows if r['phi_id'] == p and r['method'] == m] for m in ('u_proj', 'u_raw', 'nn', 'm14_pos')}
        per_phi.append(dict(phi_id=p, group=group[p], d_z=float(dz.min()), nearest_z=train_ids[int(dz.argmin())],
                            d_lambda=float(dl.min()), nearest_lambda=train_ids[int(dl.argmin())],
                            d_centers=float(dc.min()), nearest_centers=train_ids[int(dc.argmin())],
                            E_u_proj=float(np.mean(e['u_proj'])), E_u_raw=float(np.mean(e['u_raw'])), E_nn=float(e['nn'][0]),
                            E_m14_pos=float(np.mean(e['m14_pos'])), n_u_proj=len(e['u_proj']),
                            centers=cv[i].tolist(), **geometry(cv[i])))
    rng = np.random.default_rng(PERM_SEED)
    correlations = []
    for gname, members in GROUPS.items():
        sel = [r for r in per_phi if r['group'] in members]
        for dist in DISTANCES:
            for method in METHODS:
                x = np.array([r[f'd_{dist}'] for r in sel])
                y = np.array([r[f'E_{method}'] for r in sel])
                correlations.append(dict(group=gname, distance=dist, method=method, primary=(dist == 'z' and method == 'u_proj'),
                                         **spearman(x, y, rng)))
    # 最差 5 个与 train 几何分布对比（百分位 = train 中 ≤ 该值的比例）。
    train_geo = [geometry(c) for c in ct]
    worst = sorted(per_phi, key=lambda r: (-r['E_u_proj'], r['phi_id']))[:5]
    d_all = np.array([r['d_z'] for r in per_phi])
    for r in worst:
        r['peak_distance_train_percentile'] = 100 * np.mean([g['peak_distance'] <= r['peak_distance'] for g in train_geo])
        r['boundary_distance_train_percentile'] = 100 * np.mean([g['boundary_distance'] <= r['boundary_distance'] for g in train_geo])
        r['d_z_val_percentile'] = 100 * np.mean(d_all <= r['d_z'])
        r['rank_E'] = 1 + sorted(per_phi, key=lambda q: (-q['E_u_proj'], q['phi_id'])).index(r)
    train_summary = dict(
        peak_distance=np.percentile([g['peak_distance'] for g in train_geo], [0, 10, 50, 90, 100]).tolist(),
        boundary_distance=np.percentile([g['boundary_distance'] for g in train_geo], [0, 10, 50, 90, 100]).tolist(),
        diagonal_sides={s: sum(g['diagonal_sides'] == s for g in train_geo) for s in ('same', 'opposite', 'on diagonal')})
    distance_by_group = {g: np.percentile([r['d_z'] for r in per_phi if r['group'] == g], [0, 50, 100]).tolist()
                         for g in ('general_1', 'general_2', 'symmetric')}
    write_csv(OUT / 'per_phi.csv', [{k: v for k, v in r.items() if k != 'centers'} for r in per_phi])
    write_csv(OUT / 'correlations.csv', correlations)
    write_json(OUT / 'results.json', dict(per_phi=per_phi, correlations=correlations, worst=worst, train_geometry=train_summary,
                                          d_z_by_group=distance_by_group))
    figures(data, per_phi, worst, ct, rows)
    tables(correlations, worst, train_summary, distance_by_group)
    print('distance analysis written to', OUT.relative_to(ROOT))


def figures(data, per_phi, worst, ct, rows):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    m13 = m13_functions()
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    (OUT / 'figures').mkdir()
    colors = dict(general_1='#2a78d6', general_2='#6250d6', symmetric='#eb6834')
    # 1. 距离 vs E（u-diffusion + 投影、最近邻）。
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, method, title in ((axes[0], 'E_u_proj', 'u-diffusion + projection (mean of 16)'), (axes[1], 'E_nn', 'nearest neighbour (M14)')):
        for g, col in colors.items():
            sel = [r for r in per_phi if r['group'] == g]
            ax.scatter([r['d_z'] for r in sel], [r[method] for r in sel], s=18, color=col, label=g)
        for r in worst:
            ax.annotate(r['phi_id'], (r['d_z'], r[method]), fontsize=7, xytext=(3, 2), textcoords='offset points')
        ax.axhline(0.05, color='#8a8a85', lw=0.6, ls=':')
        ax.set_xlabel('distance to nearest train φ (z-scored φ_k)')
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel('E')
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'figures/distance_vs_E.png', dpi=160)
    plt.close(fig)

    # 2. 最差 5 个：φ + u-diffusion + 投影 16 条 | 老师 | 最近 train φ 与其老师解。
    proj = load_npz(RESULTS / 'projection.npz')
    mode = {(r['method'], r['phi_id'], r['sample_id']): r['mode'] for r in rows}
    fig, axes = plt.subplots(len(worst), 3, figsize=(9.6, 3.1 * len(worst) + 0.5), squeeze=False)
    for i, r in enumerate(worst):
        p = r['phi_id']
        source = int(np.flatnonzero((data['phi_id'] == p) & (data['split'] == 'val'))[0])
        near = r['nearest_z']
        near_rows = np.flatnonzero((data['phi_id'] == near) & (data['split'] == 'train'))
        panels = ((source, 'u-diffusion + projection'), (source, 'ETO teacher'), (int(near_rows[0]), f'nearest train φ {near}'))
        for j, (row, title) in enumerate(panels):
            ax = axes[i, j]
            draw_scene(ax, m13, data['phi_grid'][row], data['centers'][row])
            if j == 0:
                for k in np.flatnonzero((proj['source'] == 'u') & (proj['phi_id'] == p)):
                    xy, _ = integrate(proj['u_proj'][k], proj['tf_proj'][k])
                    color, ls = MODE_STYLE.get(mode[('u_proj', p, int(proj['sample_id'][k]))], (INK, '-'))
                    ax.plot(xy[:, 0], xy[:, 1], color=color, ls=ls, lw=1.0, alpha=0.75)
                label = f"E={r['E_u_proj']:.4f} (rank {r['rank_E']})"
            else:
                teacher = np.flatnonzero(data['phi_id'] == data['phi_id'][row])
                for t in teacher:
                    color, ls = MODE_STYLE.get(str(data['mode'][t]), (INK, '-'))
                    ax.plot(data['positions'][t][:, 0], data['positions'][t][:, 1], color=color, ls=ls, lw=1.4, alpha=0.9)
                label = 'E=0.0500' if j == 1 else f"d_z={r['d_z']:.2f}"
            ax.text(0.02, 0.02, label, transform=ax.transAxes, fontsize=8, color=INK, va='bottom',
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85))
            if i == 0 or j == 2:
                ax.set_title(title, fontsize=9)
        axes[i, 0].set_ylabel(f"{p} ({r['group']})", fontsize=9)
    handles = [Line2D([], [], color=col, ls=ls, lw=1.6, label=MODE_ENGLISH[m]) for m, (col, ls) in MODE_STYLE.items()]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.4 / (3.1 * len(worst) + 0.5), 1, 1))
    fig.savefig(OUT / 'figures/worst5.png', dpi=150)
    plt.close(fig)

    # 3. train 几何分布与最差 5 个。
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    axes[0].scatter(ct[:, :, 0].ravel(), ct[:, :, 1].ravel(), s=6, color='#c3c2b7', label='train peak centers')
    for r in worst:
        c = np.array(r['centers'])
        axes[0].plot(c[:, 0], c[:, 1], '-o', ms=5, lw=1, color='#d03b3b')
        axes[0].annotate(r['phi_id'], c.mean(axis=0), fontsize=7, xytext=(3, 3), textcoords='offset points')
    axes[0].plot([0, 1], [0, 1], color='#8a8a85', lw=0.6, ls=':')
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_aspect('equal')
    axes[0].set_title('peak centers (worst 5 val φ in red)', fontsize=10)
    tg = [geometry(c) for c in ct]
    axes[1].scatter([g['peak_distance'] for g in tg], [g['boundary_distance'] for g in tg], s=8, color='#c3c2b7', label='train')
    for g, col in colors.items():
        sel = [r for r in per_phi if r['group'] == g]
        axes[1].scatter([r['peak_distance'] for r in sel], [r['boundary_distance'] for r in sel], s=16, color=col, label=f'val {g}')
    for r in worst:
        axes[1].scatter([r['peak_distance']], [r['boundary_distance']], s=60, facecolors='none', edgecolors='#d03b3b')
        axes[1].annotate(r['phi_id'], (r['peak_distance'], r['boundary_distance']), fontsize=7, xytext=(4, 2), textcoords='offset points')
    axes[1].set_xlabel('peak distance')
    axes[1].set_ylabel('min distance of a peak to the boundary')
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / 'figures/train_geometry.png', dpi=160)
    plt.close(fig)


def tables(correlations, worst, train_summary, distance_by_group):
    names = dict(z='z-score 欧氏（主）', **{'lambda': 'Λ 加权'}, centers='峰中心')
    methods = dict(u_proj='u-diffusion + 投影', nn='最近邻 Λ')
    groups = dict(general='一般', symmetric='对称', all='全部')
    lines = ['# M15 距离分析（自动生成）', '', '## Spearman：到最近 train φ 的距离 vs 每 φ 的 E 均值', '',
             '|组|距离|方法|n|ρ|置换 p（双侧）|渐近 p|', '|---|---|---|---:|---:|---:|---:|']
    for r in correlations:
        mark = '**' if r['primary'] else ''
        lines.append(f"|{groups[r['group']]}|{names[r['distance']]}|{methods[r['method']]}|{r['n']}|{mark}{r['rho']:+.3f}{mark}|"
                     f"{r['p_permutation']:.4f}|{r['p_asymptotic']:.4f}|")
    lines += ['', '各组到最近 train φ 的 z 距离（最小 / 中位数 / 最大）：' +
              '；'.join(f"{g} {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}" for g, v in distance_by_group.items()), '',
              '## E 最差的 5 个 val φ', '',
              '|名次|φ|组|E（u+投影）|E（最近邻）|峰中心|峰间距（train 百分位）|离边界最近（train 百分位）|两峰与 y=x|z 距离（val 百分位）|最近 train φ|',
              '|---:|---|---|---:|---:|---|---:|---:|---|---:|---|']
    for r in worst:
        c = np.round(np.array(r['centers']), 3).tolist()
        lines.append(f"|{r['rank_E']}|{r['phi_id']}|{r['group']}|{r['E_u_proj']:.4f}|{r['E_nn']:.4f}|{c}|"
                     f"{r['peak_distance']:.3f}（{r['peak_distance_train_percentile']:.0f}%）|"
                     f"{r['boundary_distance']:.3f}（{r['boundary_distance_train_percentile']:.0f}%）|{r['diagonal_sides']}|"
                     f"{r['d_z']:.2f}（{r['d_z_val_percentile']:.0f}%）|{r['nearest_z']}|")
    t = train_summary
    lines += ['', f"train 分布（最小 / p10 / 中位数 / p90 / 最大）：峰间距 {' / '.join(f'{v:.3f}' for v in t['peak_distance'])}；"
              f"离边界最近 {' / '.join(f'{v:.3f}' for v in t['boundary_distance'])}；两峰与 y=x：{t['diagonal_sides']}。", '']
    (OUT / 'tables.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
