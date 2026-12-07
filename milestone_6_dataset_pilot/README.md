# φ-conditioned trajectory dataset pilot

Data generation only; no model training. The current authorized phase is **five φ (seeds 0–4), 15 one-shot solves**. The full 200-φ phase awaits user confirmation of the smoke results. All code, caches, inputs and results live in this directory. Existing files in `milestone_3`, `milestone_4`, `milestone_5_init_sensitivity` and `external` are protected by a complete before/after SHA-256 inventory.

## Reused code and fixed design

| Item | Definition / reused implementation |
|---|---|
| No obstacles | `Environment(obstacles=())`; `milestone_3/experiment.py:14,23`; existing empty layout A in `milestone_4/scene_manifest.py:33`. The planner's obstacle loop (`milestone_3/planner.py:62`) is empty. |
| Grid | 40×40 cell centers in [0,1]², `scene_grid`, `milestone_4/scene_manifest.py:65`. Flatten order is y-major, x-minor; `phi_grid[row_y,column_x]`. |
| Centers | For each independent φ seed s=0…199, `np.random.default_rng(s).uniform(0.15,0.85,size=2)`. No rejection or filtering. |
| Density | `gaussian_density`, `milestone_4/scene_manifest.py:75`: `w_i=exp(-||point_i-center||²/(2σ²))+background`, then `φ_i=w_i/sum(w)`. Constants σ=0.13 and background=0.03 are imported from lines 20–21. The background is additive before normalization, not a 3% mixture weight. |
| Planner | Call unchanged `milestone_3.planner.plan`, `milestone_3/planner.py:37`, γ=0.05, N=50; leave maxiter at its existing default (600). SLSQP tolerance 1e-9 at line 81. |
| Fourier input | Original `BasisFunc` and `get_phik` imported by `milestone_3/planner.py:32`; read basis dimensions [8,8] from its AST at line 41. The 64 stored coefficients are checked for exact equality with the actual override at line 52. The upstream builder's temporary uniform prior is superseded by this override. |
| Fourier conventions | `external/time_optimal_ergodic_search/time_opt_erg_lib/fourier_utils.py:18`: dot product of φ with cosine basis, divided by the zero-mode coefficient and `hk_list`. Store actual basis frequencies and normalizers. |
| Initial guesses | Reuse `make_guess`, `milestone_5_init_sensitivity/common.py:59`. Init 0: `seed=None`, original waypoints. Init 1: seed `2*s`, lower/right. Init 2: seed `2*s+1`, upper/left. M5 jitter is ±0.10 on the two interior waypoints, interpolated to 50 nodes. No clipping or repair. These names describe initial shapes; there is no obstacle to go around here. |
| Injection | Same builder wrapper as `milestone_5_init_sensitivity/run_experiment.py:115–132`, calling its `common.py:72` helper `replace_positions`. Only initial positions change. Assert velocities, controls and initial tf remain identical; init 0 also matches original positions exactly. No planner/optimizer reimplementation. |
| Start/end | Actual planner arguments captured per attempt: x0=(0.1,0.1,0,0), xf=(0.9,0.9,0,0), `milestone_3/planner.py:48`. Initial velocities and controls zero, initial tf=10 s at lines 46–47. |
| Validity | Copy planner diagnostics unchanged, `milestone_3/planner.py:85–98`: solver success, all finite, tf≥0.1, equality residual≤1e-5, inequality violation≤1e-6, collision-free. No relaxed validity criterion. |
| Ergodic metric | Save the planner's final `ergodicity`, `milestone_3/planner.py:87`, including returned invalid solutions. This is the metric, not the optimizer's time objective. |
| Detection | Reuse `first_seen_grid`, `milestone_4/analyze_pilot.py:177` and `weighted_detection_stats`, same file `:43`; use `dataclasses.replace(environment,budget=tf)`. Weights are this φ; no sampled targets. |
| Camera | Inherited `milestone_3/experiment.py:16–19`: range=0.25, FoV=90°, observation_dt=0.05 s, pan=π/2 rad/s. Replay uses `camera_trajectory`, same file `:58`, including t=0 and exact tf. |
| Detection formulas | Pdet=sum of φ over cells with finite first_seen; conditional mean=sum(φ·first_seen)/Pdet on those cells. Non-detected cells have first_seen=+inf. Pdet=0 gives conditional mean NaN. |
| Node time convention | Node k is at k·tf/N, not k·tf/(N−1). The final node occurs at tf−tf/N and the original detection harness holds it to tf. Save `node_times`. Controls are the unchanged N×2 returned controls. |
| Split | `default_rng(20261007).permutation(200)`: first 160 φ train, next 20 val, last 20 test. Fixed across smoke/full; every attempt of a φ shares its split. The smoke subset need not have an 80/10/10 ratio. |

## Running and inspecting

Use the existing `erg` environment, bytecode disabled. No installs needed:

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_6_dataset_pilot/test_dataset.py
/opt/miniconda3/envs/erg/bin/python -B milestone_6_dataset_pilot/run_dataset.py --phase smoke
/opt/miniconda3/envs/erg/bin/python -B milestone_6_dataset_pilot/verify_results.py --phase smoke
```

Only after approval of the smoke results:

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_6_dataset_pilot/run_dataset.py --phase full --confirm-full-200
/opt/miniconda3/envs/erg/bin/python -B milestone_6_dataset_pilot/verify_results.py --phase full
```

Both phases are serial, using one fresh Python process per solve. Full generation reuses the 15 smoke attempts and solves only the remaining 585. A previously started attempt is never rerun, even if it failed or was interrupted; it is recorded as such. Each worker calls `plan()` exactly once. No best-of-three selection. There is no timeout that silently discards slower solves.

To regenerate only exports/report/figures without any solve:

```sh
/opt/miniconda3/envs/erg/bin/python -B milestone_6_dataset_pilot/summarize.py --phase smoke
```

## Outputs and NPZ schema

`smoke/` (later `full/`) contains:

- `dataset.npz`: single array-based data file, readable with `np.load(..., allow_pickle=False)`.
- `index.csv`: one row per attempt, including failed attempts; `npz_row` indexes the arrays. CSV blank numeric fields correspond to NPZ NaN; `init_seed` is blank / -1 for the original guess.
- `REPORT.md`, `summary.json`: valid-run distributions, validity, timings, differences. Distribution standard deviations use ddof=0; quantiles also saved.
- `within_phi_pairs.csv`: all three initialization pairs for every φ. Initial distances always included; final distances only when both plans are valid. Distance is mean Euclidean distance of corresponding node positions at the same **normalized time k/N**, not synchronized physical time or arc length. No spatial alignment or rescaling.
- `per_phi.csv`: valid count and within-φ ranges of tf, ergodic metric and detection metrics.
- `trajectories.png` / `.pdf`: random 12 φ, selection seed 20261008 independent of validity. Smoke shows its five available φ. All three returned finite trajectories are plotted, invalid ones dashed; backgrounds show φ with a shared color scale.
- `runtime.json`, `execution.json`, `integrity.json`: package versions, command wall time, unchanged protected-file checks. Solver-call time, optimization-only time, and per-process wall time are separate CSV columns.

For R attempts (15 in smoke, 600 in full):

| NPZ fields | Shape / meaning |
|---|---|
| `phi_grid`, `phi_k`, `center` | (R,40,40), (R,64), (R,2). Repeated across the three rows for each φ to keep each record self-contained. |
| `positions`, `velocities`, `controls`, `initial_positions` | (R,50,2), float64. Raw final values retained even for an invalid solution; unavailable trajectories are NaN. |
| `initial_waypoints`, `node_times` | (R,4,2), (R,50). |
| `first_seen_grid` | (R,40,40); +inf means never detected, NaN means evaluation not performed. |
| `phi_seed`, `init_id`, `init_seed`, `split`, `split_seed`, `run_id`, `npz_row` | (R,). Init ID is 0,1,2; split is a Unicode string array. |
| `solver_success`, `valid`, `has_trajectory`, `detection_evaluated` | (R,) Boolean arrays; separate flags distinguish solver failure, invalid feasibility and unavailable evaluation. |
| `tf`, `ergodicity`, `detection_probability_tf`, `weighted_mean_t_find_tf` | (R,), seconds for tf/time; unitless metric/probability. |
| `optimization_seconds`, `planning_seconds_including_compile`, `planner_call_seconds`, `worker_seconds`, `attempt_wall_seconds` | (R,). The last includes process startup and evaluation; compiler time is included in planner time. |
| `gamma`, `attempt_count`, `initial_group`, `status`, `solver_message`, `error` | (R,). Errors are retained as Unicode strings. |
| `grid_points`, `free_mask`, `basis_k`, `basis_hk` | Shared (1600,2), (1600,), (64,2), (64,); frequency list includes π scaling. |
| `metadata_json` | Scalar Unicode JSON containing the complete 200-φ design and split assignments. |

The input archives under `inputs/` and per-attempt artifacts under `attempts/phi_NNN/init_I/` allow auditing. Each attempt retains the actual captured initial state/terminal state, initial velocities/controls/tf, solver diagnostics and worker log. Exception tracebacks are saved when relevant. Failed plans remain in the dataset and denominator for validity; their raw tf/ergodicity are retained if returned, but detection metrics are unevaluated (NaN) and they are excluded from valid-solution distribution summaries. Unavailable durations or metrics are never filled with fabricated zeros.

## Checks

`test_dataset.py` checks empty obstacle support, exact equivalence to the old oracle construction at its original center, all 200 φ split assignments, exact M5 guesses and preservation of failed rows. It does not run the planner.

`verify_results.py` checks shape/dtype safety, CSV/NPZ row alignment, all three attempts per φ, frozen inputs, exact initial guesses, endpoint constraints, tf time-grid convention and detection statistics reconstructed from saved first_seen grids. Every actual solve separately asserts exact equality between stored Fourier coefficients and the planner's Fourier input. Full SHA-256 inventories include every existing file in all four protected directories, including caches/bytecode.
