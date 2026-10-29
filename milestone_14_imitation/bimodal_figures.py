"""只读第 5 步已有结果（bimodal_students/）画补充图；不训练、不求解、不读 test。
  S_02_row：S_02 单行高清版，与 val_examples 同样的四列、配色和图例。
  S_02_acceleration：老师 tf 最短的 ETO 解 vs diffusion 16 条中 E 最接近 val 上全部 diffusion 样本 E 均值的一条；
                     左为路径，右为由位置差分得到的 u_x、u_y。选择依据写入 S_02_acceleration.json。
  phi_example：S_02 的 φ 热力图（起终点、峰中心、r=σ 圆，无轨迹，带 colorbar）。
--figure 只画指定的图（默认全部）。
"""
from runtime import HERE
import argparse
import numpy as np
from common import N, read_json, write_json, load_npz, reconstruct
from bimodal_students import draw_rows, draw_scene, MODE_ENGLISH, INK

OUT = HERE / 'bimodal_students'
PHI = 'S_02'
DPI = 300
ETO_COLOR = INK          # 老师：墨色实线
DIFFUSION_COLOR = '#6250d6'   # diffusion：分类色第 7 槽（紫），不与模态色重复；虚线


def select(rows):
    eto = [r for r in rows if r['phi_id'] == PHI and r['method'] == 'ETO']
    diffusion = [r for r in rows if r['method'] == 'diffusion']
    # 老师：tf 最短，并列取 init 编号最小。
    teacher = min(eto, key=lambda r: (r['tf'], r['sample_id']))
    # diffusion：val 上全部 diffusion 样本（40 φ × 16）的 E 均值；S_02 的 16 条中取 |E−均值| 最小，并列取样本号最小。
    target = float(np.mean([r['E'] for r in diffusion]))
    own = [r for r in diffusion if r['phi_id'] == PHI]
    sample = min(own, key=lambda r: (abs(r['E'] - target), r['sample_id']))
    ranked = sorted(own, key=lambda r: (abs(r['E'] - target), r['sample_id']))
    record = dict(phi=PHI, teacher=dict(init_id=teacher['sample_id'], tf=teacher['tf'], E=teacher['E'], mode=teacher['mode'],
                                        all_tf={r['sample_id']: r['tf'] for r in eto}),
                  diffusion=dict(sample_id=sample['sample_id'], sample_seed=sample['sample_seed'], E=sample['E'], mode=sample['mode'],
                                 tf=sample['tf'], target='mean E of all val diffusion samples', target_E=target,
                                 abs_difference=abs(sample['E'] - target), runner_up=dict(sample_id=ranked[1]['sample_id'], E=ranked[1]['E']),
                                 phi_mean_E=float(np.mean([r['E'] for r in own]))))
    return teacher, sample, record


def acceleration(rows, values, data):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    teacher, sample, record = select(rows)
    source = teacher['source_row']
    lines = []
    limit = 1.1 * max(1.0, teacher['max_abs_u'], sample['max_abs_u'])   # 两个 u 面板用同一纵轴范围
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    fig = plt.figure(figsize=(11, 5.6))
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.45), left=0.03, right=0.98, top=0.93, bottom=0.2, wspace=0.12, hspace=0.12)
    ax = fig.add_subplot(grid[:, 0])
    ux = fig.add_subplot(grid[0, 1])
    uy = fig.add_subplot(grid[1, 1], sharex=ux)
    draw_scene(ax, data['phi_grid'][source], data['centers'][source])
    for r, color, ls, name in ((teacher, ETO_COLOR, '-', f"ETO (init {teacher['sample_id']})"),
                               (sample, DIFFUSION_COLOR, (0, (5, 2)), f"Diffusion (sample {sample['sample_id']})")):
        v = values[rows.index(r)]
        xy, tf = v[:100].reshape(N, 2), float(v[100])
        _, u = reconstruct(xy, tf)
        assert abs(np.abs(u).max() - r['max_abs_u']) <= 1e-12
        label = f"{name}: {MODE_ENGLISH[r['mode']]}, tf = {tf:.4f}, E = {r['E']:.6f}"
        ax.plot(xy[:, 0], xy[:, 1], color=color, ls=ls, lw=1.8, label=label)
        # u_k 在 [t_k, t_{k+1}) 上保持（前向 Euler），k = 0…48；s = t / tf，节点 k 在 s = k/N。
        s = np.arange(N) / N
        for axis, target in ((0, ux), (1, uy)):
            target.step(s, np.r_[u[:, axis], u[-1, axis]], where='post', color=color, ls=ls, lw=1.4)
        lines.append(f"{label}  —  max|u| = {r['max_abs_u']:.3f}, max‖v‖ = {r['max_speed']:.3f}, "
                     f"tf scale factor = max(1, max‖v‖, √max|u|) = {r['scale_factor']:.3f}")
        record['teacher' if r is teacher else 'diffusion'].update(max_abs_u=r['max_abs_u'], max_speed=r['max_speed'],
                                                                   scale_factor=r['scale_factor'])
    ax.set_title(f'{PHI}: paths on φ', fontsize=10)
    for target, name in ((ux, 'u_x'), (uy, 'u_y')):
        for bound in (-1, 1):
            target.axhline(bound, color='#8a8a85', ls='--', lw=0.9)
        target.axhline(0, color='#d6d6d1', lw=0.6, zorder=0)
        target.set_ylabel(f'${name[0]}_{name[2]}$')
        target.set_xlim(0, 1)
        target.set_ylim(-limit, limit)
        target.grid(axis='y', color='#ebebe6', lw=0.5)
        for side in ('top', 'right'):
            target.spines[side].set_visible(False)
    ux.set_title('Control from position differences (u_0 … u_48); dashed grey: |u| = 1', fontsize=10)
    plt.setp(ux.get_xticklabels(), visible=False)
    uy.set_xlabel('normalized time s = t / tf')
    handles = [Line2D([], [], color=ETO_COLOR, ls='-', lw=1.8, label='ETO teacher (shortest tf)'),
               Line2D([], [], color=DIFFUSION_COLOR, ls=(0, (5, 2)), lw=1.8, label='Diffusion (E closest to val mean)')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=8)
    for i, text in enumerate(lines):
        fig.text(0.03, 0.105 - i * 0.045, text, fontsize=9, color=INK, ha='left')
    fig.text(0.03, 0.02, f"Diffusion sample chosen as the one of {PHI}'s 16 whose E is closest to the mean E of all val diffusion "
             f"samples ({record['diffusion']['target_E']:.6f}).", fontsize=8, color='#5f5f5a', ha='left')
    fig.savefig(OUT / f'figures/{PHI}_acceleration.png', dpi=DPI)
    fig.savefig(OUT / f'figures/{PHI}_acceleration.pdf')
    plt.close(fig)
    write_json(OUT / f'figures/{PHI}_acceleration.json', record)
    return record


def phi_example(data):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    from m13_functions import SIGMA, START, END
    source = int(np.flatnonzero(data['phi_id'] == PHI)[0])
    phi, centers = data['phi_grid'][source], data['centers'][source]
    # 单色顺序色阶（dataviz 参考调色板蓝色 ramp，浅→深）；0 映射为近白。
    ramp = LinearSegmentedColormap.from_list('blue', ['#f7fbff', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    image = ax.imshow(phi, origin='lower', extent=(0, 1, 0, 1), cmap=ramp, vmin=0, vmax=phi.max(), interpolation='bilinear')
    for k, c in enumerate(centers):
        ax.add_patch(Circle(c, SIGMA, fill=False, ls='--', lw=1.0, ec=INK))
        ax.plot(*c, '+', ms=7, mew=1.2, color='white', zorder=4)
        ax.annotate(str(k + 1), c, xytext=(6, 6), textcoords='offset points', fontsize=12, fontweight='bold', color='white', zorder=4)
    for point, marker, name, offset, ha in ((START, 'o', 'start', (8, -4), 'left'), (END, 's', 'end', (-8, -12), 'right')):
        ax.plot(*point, marker, ms=8, mfc=INK, mec='white', mew=1.2, zorder=5)
        ax.annotate(f'{name} ({point[0]:.1f}, {point[1]:.1f})', point, xytext=offset, textcoords='offset points',
                    fontsize=9, color=INK, ha=ha)
    ax.legend(handles=[Line2D([], [], ls='--', color=INK, lw=1.0, label='r = σ = 0.13'),
                       Line2D([], [], ls='', marker='+', color=INK, ms=7, mew=1.2, label='peak centre')],
              loc='lower right', frameon=True, facecolor='white', edgecolor='none', framealpha=0.9, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    ax.set_title('Example φ (symmetric)', fontsize=11)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label('φ (40×40 grid weights, sum = 1)')
    bar.outline.set_linewidth(0.6)
    bar.outline.set_edgecolor('#8a8a85')
    bar.formatter.set_powerlimits((-2, 2))
    bar.update_ticks()
    fig.tight_layout()
    fig.savefig(OUT / 'figures/phi_example.png', dpi=DPI)
    plt.close(fig)
    return dict(phi=PHI, phi_min=float(phi.min()), phi_max=float(phi.max()), centers=centers.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--figure', choices=('all', 'row', 'acceleration', 'phi'), default='all')
    figure = parser.parse_args().figure
    rows = read_json(OUT / 'val_results.json')
    values = np.load(OUT / 'val_values.npy')
    data = load_npz(OUT / 'train_val.npz')
    if figure in ('all', 'row'):
        draw_rows(OUT, rows, data, [PHI], f'{PHI}_row', DPI)
    if figure in ('all', 'acceleration'):
        print(acceleration(rows, values, data))
    if figure in ('all', 'phi'):
        print(phi_example(data))
