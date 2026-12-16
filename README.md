# Active Visual Search with Time-Optimal Ergodic Planning

Leo Fang's honours thesis experiments. A camera-carrying robot must find a
static target in a 2D workspace with occluders. A spatial prior φ over target
locations is given to the **time-optimal ergodic (ETO) planner** of Dong,
Berger and Abraham. The planner returns the shortest-duration trajectory whose
ergodic metric against φ stays below a bound γ. Each trajectory is then replayed
through a visibility simulator (sensing range, field of view, line-of-sight
occlusion, fixed-rate camera pan) to measure detection probability and
first-detection time.

The work has two threads:

1. **Prior error → search performance (M1–M5).** How do structurally different
   errors in φ, matched in Jensen–Shannon divergence, change first-detection
   time under the ETO planner?
2. **Learning how to search (M6–M23).** Can a model learn the search behaviour
   itself (where to look, in what order, and for how long, given a prior φ)
   from ETO "teacher" solutions? The milestones compare nearest-neighbour
   lookup, MSE regression and conditional diffusion with each other, with ETO,
   and with classical search baselines. A central question is whether a learner
   can capture the several distinct search strategies the teacher uses for the
   same prior.

![ETO teacher vs. three students on a symmetric bimodal prior](milestone_14_imitation/bimodal_students/figures/S_02_row.png)

*M14, symmetric bimodal prior. ETO finds both visit orders (1→2 and 2→1). MSE
regression averages them into a path that visits neither peak. Diffusion
reproduces both modes.*

## Current status (December 2026)

Learned-model results below are on validation splits. Apart from M7's one-time
pilot test evaluation, test splits have not been opened.

- **Controlled prior errors (M4).** The frozen formal suite contains 552 plans
  across 12 scenes and 2 γ values, of which 546 are valid. At γ = 0.1, a uniform
  prior loses 28.9 pp of detection probability against the oracle. Spatial
  shift, blur, false-hotspot and false-negative priors at JS = 0.05 nats lose
  about 2–5 pp. The protocol was frozen in advance and makes no ranking between
  error families.
- **Datasets (M6, M8, M10).** 3,400 single-shot ETO solves are recorded with
  no retries and no cherry-picking, and failures stay in the denominators:
  600/600 valid without obstacles, 996/1000 in an obstacle scene, and 1794/1800
  on 1–3 component Gaussian-mixture priors.
- **Learned generators (M7, M9, M12).** On M12's rich priors, diffusion and
  nearest-neighbour lookup show no detectable difference in ergodic metric (the
  bootstrap 95% CI of the difference spans 0). However, raw diffusion samples
  violate the acceleration bound in 100% of cases, whereas nearest-neighbour
  trajectories are always physically feasible.
- **Classical baselines (M11).** At a common time budget, ETO reaches
  P<sub>det</sub> = 0.79. The best classical policy, greedy-on-posterior, reaches
  0.75, and a fast lawnmower sweep reaches 0.56.
- **Multimodal teachers (M13, M14).** On bimodal priors, ETO converges to
  different visit orders depending on initialisation. MSE regression collapses
  these modes: its ergodic metric is 0.24–0.30 against the 0.05 target, which
  matches the node-wise average of the teacher solutions. Diffusion keeps both
  visit orders with mean ergodic metric ≈ 0.052. It still needs about 1.5–1.8×
  time scaling to satisfy the control bounds.
- **Executable diffusion samples (M15).** Diffusion now generates controls
  (u, tf) instead of positions. Each sample is then projected onto the
  planner's full constraint set, which at fixed tf is a convex SOCP. This makes
  640/640 val samples dynamically feasible, against 0/640 for M14's position
  outputs, and every symmetric prior still gets both visit orders. Applying the
  same projection to M14's position outputs more than doubles their ergodic
  metric (0.052 → 0.114), so the control representation is what matters.
  Coverage still trails nearest-neighbour lookup: mean ergodic metric 0.057 vs
  0.053.
- **Where the remaining error comes from (M15 analyses).** With 240 training
  priors, three findings locate the error:
  - About three quarters of the excess over 0.05 appears only on priors the
    model has not seen.
  - Validation priors farther from the training set score worse (Spearman
    ρ ≈ 0.4).
  - The error lies in path shape, not in how time is spent along the path:
    loops around the peaks are tighter or missing.
- **Data scaling (M16, M17).** 960 new teacher solves, all valid, double the
  training set to 480 priors. With 8000 updates:
  - Validation error improves from 60 to 240 priors (0.067 → 0.057), then
    stays flat at 480.
  - Nearest-neighbour lookup keeps improving (0.058 → 0.052).
  - The model fits its own training priors less well as data grows
    (0.051 → 0.053), so the limit shifts from generalisation towards the model
    itself.
- **Capacity check (M18).** At 480 priors, training 4× longer changes nothing.
  Only widening the network to 1024 (11.6× the parameters) *and* training 4×
  longer improves the fit to the training priors (0.0526 → 0.0518). Validation
  error moves by about 0.001 (0.0571 → 0.0562), still behind
  nearest-neighbour lookup (0.0521). By the rule fixed before the run, this
  counts as partial improvement: scaling this MLP and its MSE objective is
  unlikely to close the gap on its own.
- **Ergodic-metric refinement (M19).** Two ways of using the gradient of E were
  tried, without retraining:
  - Projected gradient descent on finished samples lowers diffusion's
    validation error from 0.0580 to 0.0526, statistically indistinguishable
    from nearest-neighbour lookup (0.0521). All samples stay feasible, and
    every symmetric prior keeps both visit orders.
  - Guiding each sampling step does not help.
  - The same refinement applied to nearest-neighbour lookup does better
    (0.0507). So on E alone, the gain comes from the optimiser; diffusion's
    remaining advantage is offering several distinct feasible strategies per
    prior.
- **Best of 16 (M20).** Each prior gets 16 candidates, either 16 diffusion
  samples or the teacher solutions of its 16 nearest training priors. All are
  refined, and the lowest-E candidate is kept.
  - Nearest neighbours win: 0.0470 vs 0.0509, with a paired 95% interval
    that excludes 0. Under the rule fixed before the run, lookup plus
    optimisation is enough in this setting.
  - The diffusion samples for one prior are too similar for more of them to
    help. The 16 neighbours also cover both visit orders on every symmetric
    prior.
  - Caveat: the selected neighbour trajectories are 3.4% longer than the
    teacher's, so part of their edge may come from using more time.
- **Fixed-duration comparison (M21).** Every candidate is rescaled to the same
  duration T, then projected and refined. T is each prior's shortest teacher
  time, the duration at which ETO reaches E = 0.05. Three sources are
  compared: three diffusion seeds, prior-space nearest neighbours, and
  trajectory retrieval by E.
  - Retrieval still wins under the rule fixed before the run, consistently
    across seeds. But the gap shrinks from 0.0039 in M20 to 0.0005, about 1%
    of E, so most of M20's gap came from duration.
  - At this duration no method clearly beats the teacher: E ≤ 0.05 for 0–2.5%
    of priors.
  - Diffusion wins on 7/40 priors, mostly ones with widely separated peaks
    that are far from the training set.
  - With the longest training duration instead (6.97 s), the order reverses
    and diffusion is best. That run was a reference only.
- **Complexity-graded priors (M22).** A new prior family is a Gaussian
  mixture with K = 1–4 peaks of random width and weight. Each K has its own
  train/val/test split; its test split is reserved.
  - The teacher dataset has 2240 priors and 8960 ETO solves, all valid. The
    solver was first checked to reproduce M14 bitwise.
  - As K grows, priors sit farther from their nearest training prior relative
    to the overall spread. The share of priors whose 4 initial guesses give
    more than one visit order rises: 0%, 29%, 50%, 66% for K = 1–4.
  - Peaks often overlap. With a fixed rule (overlapping peaks merged), only
    12% of K = 4 priors have 4 resolvable peaks. Later analyses therefore also
    group results by resolvable peaks.
- **Learning vs retrieval vs pure optimisation across complexity (M23).** On
  the M22 family, each K trains and evaluates separately (40 val priors per K,
  duration = shortest teacher tf, every candidate projected and refined by
  PGD). Decision rules were fixed in advance; none of the verdicts is
  seed-sensitive. The pipeline first reproduced M17 and M21 bitwise.
  - Learning never beats retrieval. Diffusion ties prior-space nearest
    neighbours at K = 1 and is significantly worse at K = 2–4 (by 0.003–0.005
    in E). The gap grows with K, the opposite of "learning helps where
    retrieval fails".
  - Retrieval does not degrade with complexity: nearest neighbours stay at
    E ≈ 0.052–0.054 for every K, even though val priors sit farther from the
    training set as K grows.
  - Diffusion's 16 samples cover fewer visit orders than 16 neighbours (1.6 vs
    3.8 at K = 4), so best-of-16 helps retrieval more.
  - Learning a distribution does matter more as K grows: the gap between MSE
    regression and diffusion doubles from 0.008 (K = 1) to 0.016 (K = 4).
  - Starting from default Bézier guesses, 50 PGD steps are far from enough
    (E = 0.10–0.18) at every K.
  - Grouping by resolvable peaks gives the same picture.

### Next steps

The next direction is to be decided with the supervisor. Candidates:

- More complex priors, to test whether learning is more useful where
  retrieval fails. M23 tested this on K = 1–4 peaks and found the opposite.
- Training directly with the ergodic metric as the objective, instead of the
  MSE on controls.
- Behaviour when the prior itself is wrong (the first thread's error
  families).

The held-out test splits stay untouched until the final method is fixed, and
will then be evaluated once.

## Milestones

| # | Directory | What it does |
|---|---|---|
| 1 | [`milestone_1`](milestone_1/README.md) | Reproduces the γ-vs-optimal-time behaviour of the reference ETO planner |
| 2 | [`milestone_2`](milestone_2/README.md) | 2D visibility simulator and first-detection time, with unit tests |
| 3 | [`milestone_3`](milestone_3/README.md) | Planner → target-blind camera execution → paired oracle vs. biased-prior evaluation |
| 4 | [`milestone_4`](milestone_4/README.md) | Four prior-error families calibrated to equal JS divergence; frozen Protocol v2 formal suite and mechanism diagnostics |
| 5 | [`milestone_5_init_sensitivity`](milestone_5_init_sensitivity/README.md) | Sensitivity of ETO solutions to the initial guess, behind an exact-reproduction gate |
| 6 | [`milestone_6_dataset_pilot`](milestone_6_dataset_pilot/README.md) | φ-conditioned ETO trajectory dataset: 200 priors, no obstacles |
| 7 | [`milestone_7_diffusion_pilot`](milestone_7_diffusion_pilot/README.md) | First conditional diffusion / regression / nearest-neighbour students, plus debug ablations that fixed the diffusion recipe |
| 8 | `milestone_8_dataset_obstacle` ([report](milestone_8_dataset_obstacle/full/REPORT.md)) | ETO dataset in an obstacle scene, 5 initial guesses per prior |
| 9 | [`milestone_9_diffusion_obstacle`](milestone_9_diffusion_obstacle/README.md) | Students in the obstacle scene, with guidance and strict collision accounting |
| 10 | [`milestone_10_dataset_rich`](milestone_10_dataset_rich/README.md) | Gaussian-mixture priors (K = 1–3, random widths and weights) |
| 11 | [`milestone_11_classical_baselines`](milestone_11_classical_baselines/README.md) | Lawnmower and greedy posterior search against ETO and learned students at a common budget |
| 12 | [`milestone_12_diffusion_rich`](milestone_12_diffusion_rich/README.md) | Students on rich priors, with bootstrap comparisons grouped by number of mixture components |
| 13 | [`milestone_13_teacher_modes`](milestone_13_teacher_modes/README.md) | Which peak ETO visits first on bimodal priors, and how that depends on initialisation |
| 14 | [`milestone_14_imitation`](milestone_14_imitation/README.md) | Imitation learning from multimodal ETO teachers: nearest neighbour vs. MSE regression vs. diffusion |
| 15 | [`milestone_15_u_diffusion`](milestone_15_u_diffusion/README.md) | Diffusion over controls (u, tf) plus convex projection onto the planner's constraints, compared in a 2×2 design with M14 position outputs; follow-up analyses of where the error comes from |
| 16 | [`milestone_16_scaling_data`](milestone_16_scaling_data/README.md) | 240 new training priors and 960 ETO teacher solves, after checking bitwise reproduction of M14 |
| 17 | [`milestone_17_data_scaling`](milestone_17_data_scaling/README.md) | Data scaling: 60 to 480 training priors × 3 seeds against nearest-neighbour lookup and each model's own training priors |
| 18 | [`milestone_18_capacity`](milestone_18_capacity/README.md) | Capacity check at 480 priors: width {256, 1024} × updates {8000, 32000} × 3 seeds, with a decision rule fixed in advance |
| 19 | [`milestone_19_ergodic_guidance`](milestone_19_ergodic_guidance/README.md) | Using the gradient of E, either inside diffusion sampling or as projected gradient descent afterwards, compared with nearest neighbour; step sizes tuned on 40 new priors |
| 20 | [`milestone_20_best_of_n`](milestone_20_best_of_n/README.md) | Best of N refined candidates per prior: 16 diffusion samples vs the 16 nearest neighbours' teacher solutions |
| 21 | [`milestone_21_fixed_T`](milestone_21_fixed_T/README.md) | Fixed-duration comparison of diffusion (3 seeds), prior-space nearest neighbours and trajectory retrieval, closing M15–M20 |
| 22 | [`milestone_22_complex_phi`](milestone_22_complex_phi/README.md) | Complexity-graded prior family (K = 1–4 peaks) with its own train/val/test split: zero-compute sparsity check, pilot, and 8960 ETO teacher solves |
| 23 | [`milestone_23_complexity_comparison`](milestone_23_complexity_comparison/README.md) | Learning (diffusion, MSE regression) vs retrieval (prior-space nearest neighbours, trajectory retrieval) vs default guesses + PGD, per K on the M22 family, with decision rules fixed in advance |

Every milestone has a `REPORT.md` and machine-readable results (CSV/JSON/NPZ)
next to its code. From M7 onwards, milestone READMEs and reports are written in
Chinese; this page summarises them.

## Experimental conventions

- **Frozen protocols.** Seeds, splits, solver settings and metrics are fixed
  before running (`PROTOCOL*.md/json`, `config.json`, `manifest.json`).
- **One shot, failures kept.** Each ETO solve runs once, with no retries and no
  best-of-N selection. Invalid plans are reported as failures; they are never
  turned into timeouts or zeros.
- **Reuse, don't rewrite.** New milestones import the planner, visibility
  harness and metrics from earlier milestones unchanged. They also record a
  before/after integrity inventory of earlier files (`protected_before.json`,
  `integrity.json`, `verification.json`).
- **Held-out test sets.** Test splits are fixed when each dataset is created
  and not used for model or checkpoint selection.

## Setup

```bash
git clone --recursive https://github.com/Vagrant11/active_visual_search_thesis.git
cd active_visual_search_thesis
# if you cloned without --recursive:
git submodule update --init --recursive

conda env create -f environment.yml      # "erg": JAX planner + evaluation (all milestones)
conda env create -f environment-ai.yml   # "ai":  PyTorch students + cvxpy (M7, M9, M12, M14, M15)
```

Without conda, install the same pinned versions into two virtual environments:
`pip install -r requirements.txt` (Python 3.9) and
`pip install -r requirements-ai.txt` (Python 3.10).

The upstream planner lives in the
[`external/time_optimal_ergodic_search`](https://github.com/ialab-yale/time_optimal_ergodic_search)
submodule and is not modified.

## Running

Run commands from the repository root with the `erg` environment active:

```bash
conda activate erg

# Milestone 1: γ sweep with the reference planner
python milestone_1/run_gamma_sweep.py

# Milestone 2–4 unit tests
python -m unittest discover milestone_2/tests -v
python -m unittest discover milestone_3/tests -v
python -m unittest discover milestone_4/tests -v

# Milestone 3: oracle vs. biased-prior paired experiment (~1 min)
python -m milestone_3.run_experiment

# Milestone 4: calibrate JS-matched priors (no planning)
python -m milestone_4.calibrate_priors
```

Most later pipelines can rebuild their reports from saved results without
re-solving or re-training, for example
`python -B milestone_12_diffusion_rich/experiment.py --phase report`. Each
milestone README lists its own commands.

**Note on interpreter paths.** The M7–M14 orchestration scripts switch between
the two environments by absolute interpreter path
(`/opt/miniconda3/envs/{erg,ai}/bin/python`), and some milestone READMEs show
those paths. These files are left unedited because later milestones' integrity
inventories record them. On another machine, either install Miniconda at
`/opt/miniconda3`, symlink your conda base there, or edit the `ERG`/`AI`
constants at the top of the script you want to run. From M15 onwards, the
paths can be overridden with environment variables (`M15_AI_PYTHON`,
`M15_ERG_PYTHON`).

## Acknowledgements

The ETO planner is the public implementation accompanying Dong, Berger and
Abraham's time-optimal ergodic search work
([ialab-yale/time_optimal_ergodic_search](https://github.com/ialab-yale/time_optimal_ergodic_search)).
