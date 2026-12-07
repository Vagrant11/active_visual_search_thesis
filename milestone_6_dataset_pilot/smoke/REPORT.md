# Dataset pilot: smoke

5 phi, 15 one-shot attempts; solver success 15/15, valid 15/15 (100.0%). All three attempts are retained.

No obstacles. gamma=0.05, 50 nodes; inherited start/end and planner constraints. 40x40 cell-center grid, sigma=0.13, additive background=0.03 before normalization. phi is both planner prior and detection weight; no sampled targets are needed.

## Valid-run distributions

| Metric | n | min | max | mean | population std | median |
|---|---:|---:|---:|---:|---:|---:|
| tf | 15 | 4.1731998 | 4.8023186 | 4.5513594 | 0.2521405 | 4.7239185 |
| ergodicity | 15 | 0.05 | 0.05 | 0.05 | 1.0183796e-11 | 0.05 |
| detection_probability_tf | 15 | 0.7674205 | 0.85051748 | 0.81250038 | 0.023723172 | 0.81286931 |
| weighted_mean_t_find_tf | 15 | 0.89925591 | 2.0962226 | 1.4271432 | 0.43946175 | 1.419536 |

## Differences between the three solutions for each phi

All three pairs are recorded in `within_phi_pairs.csv`; `per_phi.csv` records within-phi ranges. Position distance is mean Euclidean distance at matching node indices, i.e. matching normalized times k/N. It compares shape at normalized time, not simultaneous physical time or arc length. Final-solution differences include only pairs for which both runs are valid.

- initial_mean_node_distance: n=15, mean=0.21729652, min=0.021398428, max=0.37042161.
- final_mean_node_distance: n=15, mean=0.050453136, min=2.1979326e-05, max=0.13811876.
- abs_tf_difference: n=15, mean=0.015070611, min=1.2758396e-07, max=0.050771983.
- abs_pdet_difference: n=15, mean=0.014444747, min=0, max=0.03764817.

## Detection, failures, split and timing

Detection reuses M4 first_seen_grid and weighted_detection_stats with Environment budget=tf. The original dt=0.05 s, rotating 90-degree FoV, range=0.25, scan rate=pi/2 rad/s and exact tf endpoint are retained. Pdet=sum(phi[i] for finite first_seen[i]); conditional time=sum(phi[i]*first_seen[i])/Pdet. No detection gives conditional time=NaN. Invalid/exception runs retain their returned arrays and diagnostics, but detection is unevaluated (NaN), not zero. Missing trajectories are NaN with has_trajectory=False.

Split is fixed across all 200 phi using seed 20261007: 160 train / 20 val / 20 test. This subset contains {'train': 4, 'val': 0, 'test': 1}; all three initializations share their phi's split.

Sum of planner time including compilation: 139.40 s. Sum of attempt wall time including process startup/evaluation: 149.68 s. Full command wall time including aggregation and integrity checks is in execution.json.

Linear estimate for 600 attempts: 1.66 h; remaining attempts: 1.62 h. This is an estimate from this subset, not a runtime guarantee; all runs are serial.

Plot seed 20261008; displayed phi seeds [1, 4, 2, 3, 0]. Only five phi exist in smoke: all five are shown; full output will randomly select 12.

Smoke attempts are reused if the full run is later approved. No best-of-three selection; no model training.

Code provenance and the NPZ schema are documented in ../README.md. Protected-file checks: integrity.json.
