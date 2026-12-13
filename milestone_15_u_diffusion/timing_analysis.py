"""M15 零计算机制分析：u-diffusion + 投影的 E 误差来自路径形状，还是沿路径的时间分配？

E 只取决于 50 个节点的位置（planner get_ck 中 dt/tf = 1/N，各节点等权），与 tf 无关。
因此一条轨迹 = 路径 γ（节点折线，按归一化弧长 σ∈[0,1] 参数化）+ 时间分配 τ（第 k 个等时节点所在的归一化弧长 σ_k）。
E(γ, τ) 表示在路径 γ 上取 τ 对应的 50 个点所算的 E。

每条样本只与同一 φ、同一访问顺序（r=σ）的老师解配对，取路径形状最接近者
（两条路径各按归一化弧长等距取 200 点，平均欧氏距离最小；并列取 init 编号最小）。无同顺序老师的样本不参加分解，单独报告。
  E_student = E(γ_s, τ_s)   E_shape = E(γ_s, τ_t)   E_timing = E(γ_t, τ_s)   E_teacher = E(γ_t, τ_t)
双因素 Shapley 分解（两项之和恰为 E_student − E_teacher）：
  形状 = ½[(E_shape − E_teacher) + (E_student − E_timing)]，时间 = ½[(E_timing − E_teacher) + (E_student − E_shape)]
稳健性：改用 M13 归一化时间 L2 距离配对，重算各组占比。
交换后的轨迹不一定满足动力学约束；这里只分解 E 这个几何量。只读 results/，不加载模型、不跑 ETO、不读 test。

  /opt/miniconda3/envs/erg/bin/python -B milestone_15_u_diffusion/timing_analysis.py
"""
from runtime import HERE, ROOT
import numpy as np
from common import load_npz, read_json, write_json, write_csv, integrate, sha256, N
from pipeline import m13_functions, draw_scene, MODE_STYLE, MODE_ENGLISH, INK

RESULTS = HERE / 'results'
OUT = HERE / 'timing_analysis'
RESAMPLE = 200
INPUTS = ('results/projection.npz', 'results/val_results.json', 'results/train_val_u.npz', 'distance_analysis/results.json')
GROUPS = dict(all=('general_1', 'general_2', 'symmetric'), general_1=('general_1',), general_2=('general_2',), symmetric=('symmetric',))


def arclength(xy):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return s, s[-1]


def timing(xy):
    s, length = arclength(xy)
    return s / length


def path_at(xy, sigma):
    """节点折线在归一化弧长 sigma 处的点（零长度段取段首）。"""
    s, length = arclength(xy)
    target = np.asarray(sigma, dtype=float) * length
    idx = np.clip(np.searchsorted(s, target, side='right') - 1, 0, len(xy) - 2)
    seg = s[idx + 1] - s[idx]
    frac = np.where(seg > 0, (target - s[idx]) / np.where(seg > 0, seg, 1.0), 0.0)
    return xy[idx] + frac[:, None] * (xy[idx + 1] - xy[idx])


def shape_distance(a, b):
    grid = np.linspace(0, 1, RESAMPLE)
    return float(np.linalg.norm(path_at(a, grid) - path_at(b, grid), axis=1).mean())


def time_distance(m13, a, tf_a, b, tf_b):
    # M13 的轨迹距离：各自归一化时间 s∈[0,1] 上 2001 点，末节点保持到 tf，梯形积分 sqrt(∫‖·‖² ds)。
    s = np.linspace(0, 1, 2001)
    d2 = np.sum((m13.resample(a, tf_a, s * tf_a) - m13.resample(b, tf_b, s * tf_b))**2, axis=1)
    return float(np.sqrt(np.trapezoid(d2, s)))


def main():
    from milestone_3 import planner
    OUT.mkdir(exist_ok=False)
    write_json(OUT / 'protocol.json', dict(
        question='Is the E error of u-diffusion + projection due to path shape or to time allocation along the path?',
        fact='E depends only on the 50 node positions (get_ck uses dt/tf = 1/N); timing = normalized arc length of each node',
        pairing_primary=f'same phi, same visit order (r = sigma); nearest teacher by path shape ({RESAMPLE} equal normalized-arc-length points, mean distance); ties -> lowest init_id',
        pairing_robustness='nearest same-order teacher by M13 normalized-time L2 distance (2001 points)',
        unpaired='samples without a same-order teacher: excluded from the decomposition, counted and reported separately',
        decomposition='two-factor Shapley: shape = 1/2[(E_shape - E_teacher) + (E_student - E_timing)], timing = 1/2[(E_timing - E_teacher) + (E_student - E_shape)]',
        aggregation='per-phi means over paired samples, then mean over phi; shares = group mean contribution / group mean (E_student - E_teacher)',
        worst='the 5 val phi with the highest u_proj E (same as distance_analysis)',
        inputs={p: sha256(HERE / p) for p in INPUTS}, model_loaded=False, eto_solved=False, test_used=False))
    m13 = m13_functions()
    data = load_npz(RESULTS / 'train_val_u.npz')
    proj = load_npz(RESULTS / 'projection.npz')
    rows = read_json(RESULTS / 'val_results.json')
    worst = [w['phi_id'] for w in read_json(HERE / 'distance_analysis/results.json')['worst']]
    stored = {(r['phi_id'], r['sample_id']): r for r in rows if r['method'] == 'u_proj'}
    basis = planner.BasisFunc([8, 8])
    metric = planner.ErgodicMetric(basis)

    def ergodic(xy, phi_k):
        # tf 在 get_ck 中约去（dt/tf = 1/N）；用 tf = 1 计算。
        return float(metric(planner.get_ck(planner.jnp.array(xy), basis, 1.0, 1.0 / N), planner.jnp.array(phi_k)))

    val = np.flatnonzero(data['split'] == 'val')
    teachers = {}
    for row in val:
        p = str(data['phi_id'][row])
        xy = data['positions'][row]
        e = ergodic(path_at(xy, timing(xy)), data['phi_k'][row])
        assert abs(e - data['E'][row]) <= 1e-9, (p, e, data['E'][row])          # 用自身时间分配重取点须复现老师 E
        teachers.setdefault(p, []).append(dict(row=int(row), init_id=int(data['init_id'][row]), mode=str(data['mode'][row]),
                                               xy=xy, tf=float(data['tf'][row]), tau=timing(xy), E=e))
    samples = []
    for k in np.flatnonzero(proj['source'] == 'u'):
        p, sid = str(proj['phi_id'][k]), int(proj['sample_id'][k])
        record = stored[(p, sid)]
        xy, _ = integrate(proj['u_proj'][k], proj['tf_proj'][k])
        phi_k = data['phi_k'][teachers[p][0]['row']]
        e_student = ergodic(path_at(xy, timing(xy)), phi_k)
        assert abs(e_student - record['E']) <= 1e-9, (p, sid, e_student, record['E'])
        candidates = [t for t in teachers[p] if t['mode'] == record['mode']]
        sample = dict(phi_id=p, group=record['group'], sample_id=sid, mode=record['mode'], E_student=e_student,
                      paired=bool(candidates), same_order_teachers=len(candidates))
        if candidates:
            tau_s = timing(xy)
            for label, key in (('shape', lambda t: (shape_distance(xy, t['xy']), t['init_id'])),
                               ('time', lambda t: (time_distance(m13, xy, float(proj['tf_proj'][k]), t['xy'], t['tf']), t['init_id']))):
                t = min(candidates, key=key)
                e_shape = ergodic(path_at(xy, t['tau']), phi_k)
                e_timing = ergodic(path_at(t['xy'], tau_s), phi_k)
                e_teacher = t['E']
                shape = 0.5 * ((e_shape - e_teacher) + (e_student - e_timing))
                time_part = 0.5 * ((e_timing - e_teacher) + (e_student - e_shape))
                prefix = '' if label == 'shape' else 'robust_'
                sample.update({f'{prefix}teacher_init': t['init_id'], f'{prefix}E_teacher': e_teacher, f'{prefix}E_shape': e_shape,
                               f'{prefix}E_timing': e_timing, f'{prefix}shape_part': shape, f'{prefix}timing_part': time_part,
                               f'{prefix}interaction': e_student - e_shape - e_timing + e_teacher,
                               f'{prefix}pair_distance': key(t)[0]})
        samples.append(sample)
    write_csv(OUT / 'per_sample.csv', samples)
    summary, per_phi = summarize(samples, worst)
    write_csv(OUT / 'per_phi.csv', per_phi)
    write_json(OUT / 'summary.json', dict(groups=summary, worst=[r for r in per_phi if r['phi_id'] in worst]))
    figures(data, proj, samples, teachers, worst, summary)
    tables(summary, per_phi, worst, samples)
    print('timing analysis written to', OUT.relative_to(ROOT))


QUANTITIES = ('E_student', 'E_shape', 'E_timing', 'E_teacher', 'shape_part', 'timing_part', 'interaction')


def summarize(samples, worst):
    per_phi = []
    for p in sorted({s['phi_id'] for s in samples}):
        sel = [s for s in samples if s['phi_id'] == p]
        paired = [s for s in sel if s['paired']]
        entry = dict(phi_id=p, group=sel[0]['group'], samples=len(sel), paired=len(paired),
                     E_unpaired=float(np.mean([s['E_student'] for s in sel if not s['paired']])) if len(paired) < len(sel) else np.nan)
        for prefix in ('', 'robust_'):
            for q in QUANTITIES:
                key = q if q == 'E_student' else prefix + q
                entry[prefix + q] = float(np.mean([s[key] for s in paired])) if paired else np.nan
        per_phi.append(entry)
    summary = {}
    for g, members in GROUPS.items():
        sel = [r for r in per_phi if r['group'] in members and r['paired'] > 0]
        out = dict(phi=len(sel), samples=sum(r['samples'] for r in per_phi if r['group'] in members),
                   paired=sum(r['paired'] for r in sel))
        for prefix in ('', 'robust_'):
            means = {q: float(np.mean([r[prefix + q] for r in sel])) for q in QUANTITIES}
            total = means['E_student'] - means['E_teacher']
            out[prefix + 'means'] = means
            out[prefix + 'total'] = total
            out[prefix + 'shape_share'] = means['shape_part'] / total
            out[prefix + 'timing_share'] = means['timing_part'] / total
        summary[g] = out
    return summary, per_phi


def figures(data, proj, samples, teachers, worst, summary):
    import matplotlib
    import matplotlib.pyplot as plt
    m13 = m13_functions()
    matplotlib.rcParams.update({'font.size': 9, 'axes.edgecolor': '#8a8a85', 'axes.linewidth': 0.6})
    (OUT / 'figures').mkdir()
    fig, axes = plt.subplots(len(worst), 2, figsize=(10, 3.0 * len(worst) + 0.3), squeeze=False,
                             gridspec_kw=dict(width_ratios=(1, 1.9)))
    for i, p in enumerate(worst):
        ax, sp = axes[i]
        row = teachers[p][0]['row']
        draw_scene(ax, m13, data['phi_grid'][row], data['centers'][row])
        used = set()
        for k in np.flatnonzero((proj['source'] == 'u') & (proj['phi_id'] == p)):
            sid = int(proj['sample_id'][k])
            s = next(x for x in samples if x['phi_id'] == p and x['sample_id'] == sid)
            xy, _ = integrate(proj['u_proj'][k], proj['tf_proj'][k])
            color = MODE_STYLE.get(s['mode'], (INK, '-'))[0]
            ax.plot(xy[:, 0], xy[:, 1], color=color, lw=0.8, alpha=0.6)
            seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            mid = (timing(xy)[:-1] + timing(xy)[1:]) / 2
            sp.plot(mid, seg / seg.mean(), color=color, lw=0.7, alpha=0.5)
            if s['paired']:
                used.add(s['teacher_init'])
        for t in teachers[p]:
            if t['init_id'] in used:
                ax.plot(t['xy'][:, 0], t['xy'][:, 1], color=INK, lw=1.8)
                seg = np.linalg.norm(np.diff(t['xy'], axis=0), axis=1)
                mid = (t['tau'][:-1] + t['tau'][1:]) / 2
                sp.plot(mid, seg / seg.mean(), color=INK, lw=1.8)
        r = next(x for x in samples if x['phi_id'] == p)
        sel = [x for x in samples if x['phi_id'] == p and x['paired']]
        sp.text(0.01, 0.97, f"{p}: E_student {np.mean([x['E_student'] for x in sel]):.4f}, E_shape {np.mean([x['E_shape'] for x in sel]):.4f}, "
                f"E_timing {np.mean([x['E_timing'] for x in sel]):.4f}", transform=sp.transAxes, va='top', fontsize=8)
        sp.set_ylabel('speed / mean speed')
        sp.set_xlim(0, 1)
        sp.axhline(1, color='#8a8a85', lw=0.5, ls=':')
        ax.set_ylabel(f"{p} ({r['group']})", fontsize=9)
        if i == 0:
            ax.set_title('paths: students (thin) vs paired teachers (black)', fontsize=9)
            sp.set_title('speed along the path (normalized, independent of tf)', fontsize=9)
    axes[-1, 1].set_xlabel('normalized arc length')
    fig.tight_layout()
    fig.savefig(OUT / 'figures/speed_profiles.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    names = list(GROUPS)
    x = np.arange(len(names))
    shape = [summary[g]['means']['shape_part'] for g in names]
    timing_part = [summary[g]['means']['timing_part'] for g in names]
    ax.bar(x - 0.18, shape, 0.36, color='#6250d6', label='shape (Shapley)')
    ax.bar(x + 0.18, timing_part, 0.36, color='#eb6834', label='timing (Shapley)')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylabel('contribution to E_student − E_teacher')
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'figures/decomposition.png', dpi=160)
    plt.close(fig)


def tables(summary, per_phi, worst, samples):
    names = dict(all='全部 val', general_1='一般·1 种模态', general_2='一般·2 种模态', symmetric='对称')
    lines = ['# M15 机制分析：形状 vs 时间分配（自动生成）', '',
             '主配对：同访问顺序、路径形状最接近的老师解。先在每个 φ 内平均，再对 φ 平均。', '',
             '|组|φ|配对样本/全部|E_student|E_shape|E_timing|E_teacher|总误差|形状贡献（占比）|时间贡献（占比）|交互项|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g, s in summary.items():
        m = s['means']
        lines.append(f"|{names[g]}|{s['phi']}|{s['paired']}/{s['samples']}|{m['E_student']:.4f}|{m['E_shape']:.4f}|{m['E_timing']:.4f}|"
                     f"{m['E_teacher']:.4f}|{s['total']:.4f}|{m['shape_part']:.4f}（{100 * s['shape_share']:.0f}%）|"
                     f"{m['timing_part']:.4f}（{100 * s['timing_share']:.0f}%）|{m['interaction']:+.4f}|")
    lines += ['', '稳健性（M13 归一化时间距离配对）：', '', '|组|形状占比|时间占比|E_shape|E_timing|', '|---|---:|---:|---:|---:|']
    for g, s in summary.items():
        m = s['robust_means']
        lines.append(f"|{names[g]}|{100 * s['robust_shape_share']:.0f}%|{100 * s['robust_timing_share']:.0f}%|{m['E_shape']:.4f}|{m['E_timing']:.4f}|")
    lines += ['', '## 最差 5 个 φ', '', '|φ|组|配对/全部|E_student|E_shape|E_timing|E_teacher|形状贡献|时间贡献|交互项|',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for p in worst:
        r = next(x for x in per_phi if x['phi_id'] == p)
        lines.append(f"|{p}|{r['group']}|{r['paired']}/{r['samples']}|{r['E_student']:.4f}|{r['E_shape']:.4f}|{r['E_timing']:.4f}|"
                     f"{r['E_teacher']:.4f}|{r['shape_part']:+.4f}|{r['timing_part']:+.4f}|{r['interaction']:+.4f}|")
    unpaired = [s for s in samples if not s['paired']]
    lines += ['', f"无同顺序老师、未参加分解的样本：{len(unpaired)}/{len(samples)}" +
              (f"（{len({s['phi_id'] for s in unpaired})} 个 φ，E 均值 {np.mean([s['E_student'] for s in unpaired]):.4f}；"
               f"已配对样本 E 均值 {np.mean([s['E_student'] for s in samples if s['paired']]):.4f}）" if unpaired else '') + '。', '']
    (OUT / 'tables.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
