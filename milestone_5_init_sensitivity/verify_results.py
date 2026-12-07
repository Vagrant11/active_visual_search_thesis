"""Read-only result checks; no planner import or solve."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
import numpy as np


def verify():
    output=HERE/'results'
    with (output/'runs.csv').open(newline='') as handle:
        rows=list(csv.DictReader(handle))
    assert len(rows)==11 and rows[0]['role']=='baseline'
    random=rows[1:]
    assert [int(r['seed']) for r in random]==list(range(10))
    assert all(r['attempt_count']=='1' for r in rows)
    gate=json.loads((output/'baseline/baseline_comparison.json').read_text())
    assert gate['passed'] and all(c['equal'] for c in gate['comparisons'])
    config=json.loads((ROOT/'milestone_4/results/formal/config.json').read_text())
    scene=rows[0]['scene_id']
    with np.load(ROOT/'milestone_4/results/formal/inputs'/f'{scene}.npz') as saved:
        weights=saved['oracle'].copy()
    with np.load(output/'baseline/injected_initial.npz') as saved:
        baseline={k:saved[k].copy() for k in saved.files}
    initial,final={},{}
    valid=[]
    for row in random:
        rid=row['run_id'];directory=output/rid
        with np.load(directory/'initial_guess.npz') as saved:
            initial[rid]=saved['xy'].copy()
        with np.load(directory/'injected_initial.npz') as saved:
            np.testing.assert_array_equal(saved['x'][:,:2],initial[rid])
            np.testing.assert_array_equal(saved['x'][:,2:],baseline['x'][:,2:])
            np.testing.assert_array_equal(saved['x'][[0,-1]],baseline['x'][[0,-1]])
            for k in ('u','tf'):
                np.testing.assert_array_equal(saved[k],baseline[k])
        with np.load(directory/'trajectory.npz') as saved:
            final[rid]=saved['states'][:,:2].copy()
        if row['valid']!='True':
            assert row['detection_probability_tf']==row['detection_probability_15s']==''
            continue
        valid.append(row)
        for cutoff in ('tf','15s'):
            with np.load(directory/f'first_seen_{cutoff}.npz') as saved:
                first=saved['first_seen']
                seen=np.isfinite(first)
                budget=float(row['cutoff_'+cutoff])
                assert (first[seen]>=0).all() and (first[seen]<=budget).all()
                # Independent scalar summation instead of the vectorized harness.
                mass=math.fsum(float(w) for w in weights[seen])
                assert math.isclose(mass,float(row['detection_probability_'+cutoff]),rel_tol=0,abs_tol=1e-14)
                mean=math.fsum(float(w)*float(t) for w,t in zip(weights[seen],first[seen]))/mass
                assert math.isclose(mean,float(row['weighted_mean_t_find_'+cutoff]),rel_tol=0,abs_tol=1e-13)
    with (output/'pairwise_distances.csv').open(newline='') as handle:
        pairs=list(csv.DictReader(handle))
    assert len(pairs)==45
    assert sum(p['grouping']=='between' for p in pairs)==25
    assert sum(p['grouping']=='within_lower_right' for p in pairs)==10
    assert sum(p['grouping']=='within_upper_left' for p in pairs)==10
    for pair in pairs:
        for phase,data in [('initial',initial),('final',final)]:
            if pair[phase+'_distance']=='':
                continue
            a,b=data[pair['run_i']],data[pair['run_j']]
            distance=math.fsum(math.hypot(*(x-y)) for x,y in zip(a,b))/len(a)
            assert math.isclose(distance,float(pair[phase+'_distance']),rel_tol=0,abs_tol=1e-14)
    with (output/'valid_run_summary.csv').open(newline='') as handle:
        summaries=list(csv.DictReader(handle))
    for row in summaries:
        selected=[r for r in valid if row['group']=='all' or r['initial_group']==row['group']]
        values=[float(r[row['metric']]) for r in selected if r[row['metric']]!='']
        assert len(values)==int(row['n'])
        mean=math.fsum(values)/len(values)
        std=math.sqrt(math.fsum((v-mean)**2 for v in values)/len(values))
        assert min(values)==float(row['min']) and max(values)==float(row['max'])
        assert math.isclose(std,float(row['std_population_ddof0']),rel_tol=1e-10,abs_tol=1e-15)
    before=json.loads((output/'protected_files_before.json').read_text())
    after={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
           for name in ('milestone_3','milestone_4','external')
           for p in sorted((ROOT/name).rglob('*')) if p.is_file()}
    assert before==after
    report=dict(passed=True,baseline_exact_checks=len(gate['comparisons']),total_solver_attempts=len(rows),
        randomized_attempts=len(random),valid_randomized_runs=len(valid),pair_count=len(pairs),
        protected_files_unchanged=len(before),
        verified=['initializer injection preserves velocities, controls, tf, endpoints',
                  'both cutoff metrics independently summed from saved grid detections',
                  'all pair distances independently recomputed',
                  'group counts and valid-only min/max/population std',
                  'all protected paths, including added/deleted files'],
        implementation_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))})
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    verify()
