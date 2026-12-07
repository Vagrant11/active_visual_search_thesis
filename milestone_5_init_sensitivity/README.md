# ETO initialization sensitivity

This directory contains all new code and outputs. Existing files under
`milestone_3/`, `milestone_4/`, and `external/` must not change.

The experiment reuses `milestone_3.planner.plan` and the original `first_seen_grid`,
`weighted_detection_stats`, and sampled `evaluate` helpers. A scoped in-memory
wrapper replaces only the initial position nodes at the reference builder call;
the original function then flattens that same dictionary and runs SLSQP. The
optimizer, objective, constraints, derivatives and validity rules are unchanged.

The first and only baseline attempt uses the original unperturbed waypoints
through this same injection path. It must exactly match the archived oracle
states, controls, tf, deterministic diagnostics, grid first detections, exact
metrics, sampled summaries and all sampled episode fields. Comparisons use no
tolerance. Wall-clock durations are recorded side by side but excluded from this
numerical equality gate; timestamps are provenance, not reproducible outcomes.
Any mismatch stops the experiment before all ten randomized attempts.

If the gate passes, seeds 0–9 each get one attempt. Even seeds perturb the original
lower/right route; odd seeds swap x/y on the two interior waypoints before
perturbing them. Independent coordinate perturbations are uniform in [-0.10,0.10].
The initializer records obstacle intersections and workspace violations without
clipping, repairing or resampling. Initial velocities and controls remain zero;
the original initial tf is retained. The original guess is not dynamically
feasible either: moving position nodes have zero velocity/control guesses.

Both detection cutoffs reuse the evaluator's 0.05 s grid plus exact budget
endpoint: one environment has budget=tf, the other retains the frozen 15 s.
Conditional timing is true-prior weighted. Invalid plans have empty search
metrics, never zero success or a manufactured timeout.

Distances average xy Euclidean distances at matching node indices k, corresponding
to normalized planning times k/N. Initial-group labels define within/between
comparisons for both initial guesses and final solutions. Final-distance pairs
require two valid plans. Final route labels come from all crossings of the line
through the obstacle center perpendicular to the start/end diagonal (x+y=1 here):
right/below or left/above; crossings on both sides are explicitly `mixed`.

Valid-run descriptive summaries exclude baseline, use population standard
deviation (`ddof=0`), and report a separate available count for every metric.

Use the same Python environment recorded in the archived formal config:

```sh
/opt/miniconda3/envs/erg/bin/python -B -m unittest discover -s milestone_5_init_sensitivity -p 'test_*.py'
/opt/miniconda3/envs/erg/bin/python -B milestone_5_init_sensitivity/run_experiment.py
```

The output directory must be new. A run directory cannot be reused for a retry.
The baseline gate and each attempt run in separate processes. Before/after SHA256
inventories cover all existing files in the three protected trees. Bytecode and
Matplotlib caches are confined to this new directory or disabled.
