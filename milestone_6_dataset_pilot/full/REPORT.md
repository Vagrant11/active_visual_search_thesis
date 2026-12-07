# Dataset pilot: full

200 phi, 600 one-shot attempts; solver success 600/600, valid 600/600 (100.0%). All three attempts are retained.

No obstacles. gamma=0.05, 50 nodes; inherited start/end and planner constraints. 40x40 cell-center grid, sigma=0.13, additive background=0.03 before normalization. phi is both planner prior and detection weight; no sampled targets are needed.

## Valid-run distributions

| Metric | n | min | max | mean | population std | median |
|---|---:|---:|---:|---:|---:|---:|
| tf | 600 | 4.110437 | 5.6615597 | 4.7412494 | 0.33178926 | 4.7054615 |
| ergodicity | 600 | 0.05 | 0.050000001 | 0.05 | 1.0084365e-10 | 0.05 |
| detection_probability_tf | 600 | 0.59519936 | 0.88547984 | 0.77274498 | 0.065471164 | 0.78409751 |
| weighted_mean_t_find_tf | 600 | 0.70766737 | 2.4360932 | 1.5532438 | 0.38998484 | 1.4995884 |

## Differences between the three solutions for each phi

All three pairs are recorded in `within_phi_pairs.csv`; `per_phi.csv` records within-phi ranges. Position distance is mean Euclidean distance at matching node indices, i.e. matching normalized times k/N. It compares shape at normalized time, not simultaneous physical time or arc length. Final-solution differences include only pairs for which both runs are valid.

- initial_mean_node_distance: n=600, mean=0.21216589, min=0.014386393, max=0.37385066.
- final_mean_node_distance: n=600, mean=0.058920891, min=1.189076e-08, max=0.15299669.
- abs_tf_difference: n=600, mean=0.013663138, min=1.7763568e-15, max=0.083904374.
- abs_pdet_difference: n=600, mean=0.034975839, min=0, max=0.19506112.

## Detection, failures, split and timing

Detection reuses M4 first_seen_grid and weighted_detection_stats with Environment budget=tf. The original dt=0.05 s, rotating 90-degree FoV, range=0.25, scan rate=pi/2 rad/s and exact tf endpoint are retained. Pdet=sum(phi[i] for finite first_seen[i]); conditional time=sum(phi[i]*first_seen[i])/Pdet. No detection gives conditional time=NaN. Invalid/exception runs retain their returned arrays and diagnostics, but detection is unevaluated (NaN), not zero. Missing trajectories are NaN with has_trajectory=False.

Split is fixed across all 200 phi using seed 20261007: 160 train / 20 val / 20 test. This subset contains {'train': 160, 'val': 20, 'test': 20}; all three initializations share their phi's split.

Sum of planner time including compilation: 5778.01 s. Sum of attempt wall time including process startup/evaluation: 6219.55 s. Full command wall time including aggregation and integrity checks is in execution.json.

Linear estimate for 600 attempts: 1.73 h; remaining attempts: 0.00 h. This is an estimate from this subset, not a runtime guarantee; all runs are serial.

Plot seed 20261008; displayed phi seeds [168, 13, 192, 21, 143, 27, 77, 171, 23, 150, 186, 40]. Twelve phi are selected at random independently of solver outcomes.

Smoke attempts are reused if the full run is later approved. No best-of-three selection; no model training.

Code provenance and the NPZ schema are documented in ../README.md. Protected-file checks: integrity.json.
