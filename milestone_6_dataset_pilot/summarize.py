"""Aggregate every attempt, including failures; analysis never calls the planner."""
from runtime import HERE
import argparse
import itertools
import json

import numpy as np
from common import (TOTAL_PHI, PLOT_SEED, SPLIT_SEED, configuration, csv_write, distribution_summary,
                    node_distance, run_directory, write_json)


def aggregate(seeds):
    rows, records = [], []
    for seed in seeds:
        for init_id in range(3):
            directory = run_directory(seed, init_id)
            row = json.loads((directory / 'row.json').read_text())
            row['npz_row'] = len(rows)
            row['artifact_directory'] = str(directory.relative_to(HERE))
            rows.append(row)
            with np.load(directory / 'arrays.npz', allow_pickle=False) as a:
                records.append({k: a[k].copy() for k in a.files})
    # Required arrays exist even for a process failure. Missing trajectory arrays are NaN.
    stacked = {k: np.stack([r[k] for r in records]) for k in (
        'phi_grid', 'phi_k', 'center', 'initial_positions', 'initial_waypoints',
        'positions', 'velocities', 'controls', 'node_times', 'first_seen_grid')}
    for key in ('grid_points', 'free_mask', 'basis_k', 'basis_hk'):
        assert all(np.array_equal(r[key], records[0][key]) for r in records)
        stacked[key] = records[0][key]
    bool_keys = ('solver_success', 'valid', 'has_trajectory', 'detection_evaluated')
    int_keys = ('phi_seed', 'init_id', 'init_seed', 'split_seed', 'attempt_count', 'npz_row')
    float_keys = ('gamma', 'tf', 'ergodicity', 'optimization_seconds', 'planning_seconds_including_compile',
                  'planner_call_seconds', 'worker_seconds', 'attempt_wall_seconds',
                  'detection_probability_tf', 'weighted_mean_t_find_tf')
    for key in bool_keys:
        stacked[key] = np.array([r[key] for r in rows], dtype=bool)
    for key in int_keys:
        stacked[key] = np.array([-1 if r[key] is None else r[key] for r in rows], dtype=np.int64)
    for key in float_keys:
        stacked[key] = np.array([np.nan if r[key] is None else r[key] for r in rows], dtype=float)
    for key in ('run_id', 'initial_group', 'split', 'status', 'solver_message', 'error'):
        stacked[key] = np.array([r[key] for r in rows], dtype=str)
    stacked['metadata_json'] = np.array(json.dumps(configuration(), sort_keys=True))
    return rows, stacked


def plot_trajectories(seeds, rows, data, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    selected = np.random.default_rng(PLOT_SEED).choice(seeds, size=min(12, len(seeds)), replace=False)
    columns = 3
    figure, axes = plt.subplots(int(np.ceil(len(selected) / columns)), columns,
                               figsize=(12, 4 * int(np.ceil(len(selected) / columns))), squeeze=False,
                               constrained_layout=True)
    colors = ['#00b8ff', '#ff9d00', '#eb42ff']
    labels = ['Original', 'Lower/right init', 'Upper/left init']
    maximum = float(np.max(data['phi_grid']))
    for ax, seed in zip(axes.flat, selected):
        indices = np.flatnonzero(data['phi_seed'] == seed)
        ax.imshow(data['phi_grid'][indices[0]], origin='lower', extent=(0, 1, 0, 1),
                  cmap='gray', vmin=0, vmax=maximum)
        for i in indices:
            xy, init_id = data['positions'][i], int(data['init_id'][i])
            if np.isfinite(xy).all():
                ax.plot(xy[:, 0], xy[:, 1], color=colors[init_id],
                        linestyle='-' if rows[i]['valid'] else '--', linewidth=1.6,
                        label=labels[init_id] + ('' if rows[i]['valid'] else ' (invalid)'))
        # States are copied from actual planner arguments, including on failed solves.
        directory = run_directory(int(seed), 0)
        with np.load(directory / 'arrays.npz', allow_pickle=False) as raw:
            if 'initial_state' in raw and 'terminal_state' in raw:
                x0, xf = raw['initial_state'], raw['terminal_state']
                ax.scatter([x0[0]], [x0[1]], marker='o', c='lime', s=30, zorder=5)
                ax.scatter([xf[0]], [xf[1]], marker='*', c='red', s=70, zorder=5)
        cx, cy = data['center'][indices[0]]
        valid_count = sum(rows[i]['valid'] for i in indices)
        ax.set(title=f'phi seed {seed} | c=({cx:.3f}, {cy:.3f}) | valid {valid_count}/3',
               xlim=(0, 1), ylim=(0, 1), aspect='equal', xlabel='x', ylabel='y')
    for ax in list(axes.flat)[len(selected):]:
        ax.set_visible(False)
    figure.suptitle('All three final trajectories per phi; dashed = invalid\n'
                    'Background: normalized phi; green start, red end; no obstacles')
    handles = [Line2D([], [], color=c, label=label) for c, label in zip(colors, labels)]
    figure.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.025), ncol=3)
    figure.savefig(output / 'trajectories.png', dpi=170, bbox_inches='tight')
    figure.savefig(output / 'trajectories.pdf', bbox_inches='tight')
    plt.close(figure)
    return selected.tolist()


def summarize(seeds, output):
    rows, data = aggregate(seeds)
    np.savez_compressed(output / 'dataset.npz', **data)
    csv_write(output / 'index.csv', rows)
    pairs = []
    per_phi = []
    for seed in seeds:
        indices = [i for i, r in enumerate(rows) if r['phi_seed'] == seed]
        for i, j in itertools.combinations(indices, 2):
            both_valid = rows[i]['valid'] and rows[j]['valid']
            pairs.append(dict(phi_seed=seed, init_a=rows[i]['init_id'], init_b=rows[j]['init_id'],
                              both_valid=both_valid,
                              initial_mean_node_distance=node_distance(data['initial_positions'][i], data['initial_positions'][j]),
                              final_mean_node_distance=node_distance(data['positions'][i], data['positions'][j]) if both_valid else None,
                              abs_tf_difference=abs(rows[i]['tf'] - rows[j]['tf']) if both_valid else None,
                              abs_pdet_difference=abs(rows[i]['detection_probability_tf'] - rows[j]['detection_probability_tf'])
                              if both_valid and rows[i]['detection_evaluated'] and rows[j]['detection_evaluated'] else None))
        valid_indices = [i for i in indices if rows[i]['valid']]
        entry = dict(phi_seed=seed, valid_count=len(valid_indices), split=rows[indices[0]]['split'])
        for key in ('tf', 'ergodicity', 'detection_probability_tf', 'weighted_mean_t_find_tf'):
            values = [rows[i][key] for i in valid_indices if rows[i][key] is not None]
            entry[key + '_range'] = max(values) - min(values) if values else None
        per_phi.append(entry)
    csv_write(output / 'within_phi_pairs.csv', pairs)
    csv_write(output / 'per_phi.csv', per_phi)
    summary = dict(phi_count=len(seeds), attempts=len(rows), valid_count=sum(r['valid'] for r in rows),
                   solver_success_count=sum(r['solver_success'] for r in rows),
                   validity_rate=float(np.mean(data['valid'])),
                   evaluated_count=sum(r['detection_evaluated'] for r in rows),
                   split_counts_phi={s: sum(p['split'] == s for p in per_phi) for s in ('train', 'val', 'test')},
                   distributions_valid={}, within_phi={}, by_initialization={},
                   summed_planner_seconds=float(np.nansum(data['planning_seconds_including_compile'])),
                   summed_attempt_wall_seconds=float(np.nansum(data['attempt_wall_seconds'])))
    for key in ('tf', 'ergodicity', 'detection_probability_tf', 'weighted_mean_t_find_tf'):
        values = [r[key] for r in rows if r['valid'] and r[key] is not None]
        summary['distributions_valid'][key] = distribution_summary(values)
        summary['distributions_valid'][key]['quantiles_p05_p25_p50_p75_p95'] = (
            np.quantile(values, [.05, .25, .5, .75, .95]).tolist() if values else [])
    for key in ('initial_mean_node_distance', 'final_mean_node_distance', 'abs_tf_difference', 'abs_pdet_difference'):
        summary['within_phi'][key] = distribution_summary([p[key] for p in pairs])
    for init_id in range(3):
        subset = [r for r in rows if r['init_id'] == init_id]
        summary['by_initialization'][str(init_id)] = dict(n=len(subset), valid=sum(r['valid'] for r in subset),
            tf=distribution_summary([r['tf'] for r in subset if r['valid']]),
            pdet=distribution_summary([r['detection_probability_tf'] for r in subset if r['valid']]))
    mean_wall = summary['summed_attempt_wall_seconds'] / len(rows)
    summary['projected_total_600_attempt_seconds'] = mean_wall * TOTAL_PHI * 3
    summary['projected_remaining_attempt_seconds'] = mean_wall * (TOTAL_PHI - len(seeds)) * 3
    summary['plot_phi_seeds'] = plot_trajectories(seeds, rows, data, output)
    write_json(output / 'summary.json', summary)
    d = summary['distributions_valid']
    lines = ['# Dataset pilot: ' + ('smoke' if len(seeds) == 5 else 'full'), '',
             f"{len(seeds)} phi, {len(rows)} one-shot attempts; solver success {summary['solver_success_count']}/{len(rows)}, "
             f"valid {summary['valid_count']}/{len(rows)} ({summary['validity_rate']:.1%}). All three attempts are retained.", '',
             'No obstacles. gamma=0.05, 50 nodes; inherited start/end and planner constraints. '
             '40x40 cell-center grid, sigma=0.13, additive background=0.03 before normalization. '
             'phi is both planner prior and detection weight; no sampled targets are needed.', '',
             '## Valid-run distributions', '',
             '| Metric | n | min | max | mean | population std | median |',
             '|---|---:|---:|---:|---:|---:|---:|']
    def fmt(v):
        return 'NA' if v is None else f'{v:.8g}'
    for key, stats in d.items():
        median = stats['quantiles_p05_p25_p50_p75_p95'][2] if stats['n'] else None
        lines.append('| ' + key + ' | ' + str(stats['n']) + ' | ' + ' | '.join(fmt(stats[k]) for k in
                     ('min', 'max', 'mean', 'std_population_ddof0')) + ' | ' + fmt(median) + ' |')
    lines += ['', '## Differences between the three solutions for each phi', '',
              'All three pairs are recorded in `within_phi_pairs.csv`; `per_phi.csv` records within-phi ranges. '
              'Position distance is mean Euclidean distance at matching node indices, i.e. matching normalized times k/N. '
              'It compares shape at normalized time, not simultaneous physical time or arc length. '
              'Final-solution differences include only pairs for which both runs are valid.', '']
    for key, stats in summary['within_phi'].items():
        lines.append(f"- {key}: n={stats['n']}, mean={fmt(stats['mean'])}, min={fmt(stats['min'])}, max={fmt(stats['max'])}.")
    lines += ['', '## Detection, failures, split and timing', '',
              'Detection reuses M4 first_seen_grid and weighted_detection_stats with Environment budget=tf. '
              'The original dt=0.05 s, rotating 90-degree FoV, range=0.25, scan rate=pi/2 rad/s and exact tf endpoint are retained. '
              'Pdet=sum(phi[i] for finite first_seen[i]); conditional time=sum(phi[i]*first_seen[i])/Pdet. '
              'No detection gives conditional time=NaN. Invalid/exception runs retain their returned arrays and diagnostics, '
              'but detection is unevaluated (NaN), not zero. Missing trajectories are NaN with has_trajectory=False.', '',
              f'Split is fixed across all 200 phi using seed {SPLIT_SEED}: 160 train / 20 val / 20 test. '
              f"This subset contains {summary['split_counts_phi']}; all three initializations share their phi's split.", '',
              f"Sum of planner time including compilation: {summary['summed_planner_seconds']:.2f} s. "
              f"Sum of attempt wall time including process startup/evaluation: {summary['summed_attempt_wall_seconds']:.2f} s. "
              'Full command wall time including aggregation and integrity checks is in execution.json.', '',
              f"Linear estimate for 600 attempts: {summary['projected_total_600_attempt_seconds']/3600:.2f} h; "
              f"remaining attempts: {summary['projected_remaining_attempt_seconds']/3600:.2f} h. "
              'This is an estimate from this subset, not a runtime guarantee; all runs are serial.', '',
              f"Plot seed {PLOT_SEED}; displayed phi seeds {summary['plot_phi_seeds']}. " +
              ('Only five phi exist in smoke: all five are shown; full output will randomly select 12.' if len(seeds) < 12 else
               'Twelve phi are selected at random independently of solver outcomes.'), '',
              'Smoke attempts are reused if the full run is later approved. No best-of-three selection; no model training.', '',
              'Code provenance and the NPZ schema are documented in ../README.md. Protected-file checks: integrity.json.', '']
    (output / 'REPORT.md').write_text('\n'.join(lines))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['smoke', 'full'], default='smoke')
    args = parser.parse_args()
    output = HERE / args.phase
    assert output.exists()
    summarize(list(range(5 if args.phase == 'smoke' else TOTAL_PHI)), output)
