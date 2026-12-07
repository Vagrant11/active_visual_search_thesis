"""One baseline gate, then one solver attempt per initialization. No retries."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLCONFIGDIR']=str(HERE/'.cache/matplotlib')
os.environ['XDG_CACHE_HOME']=str(HERE/'.cache')
os.environ['MPLBACKEND']='Agg'
sys.path.insert(0,str(HERE))

import numpy as np
from common import (ROOT,FORMAL,REFERENCE,SCENE,GAMMA,SEEDS,JITTER,TIMING_FIELDS,
                    write_json,protected_inventory,load_inputs,make_guess,replace_positions,
                    geometry_audit,bounds_from_grid,route_side,evaluate_cutoffs,
                    baseline_evaluation,distribution_summary,node_distance)


def csv_write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def scalar_compare(name,actual,expected):
    return dict(field=name,equal=bool(actual==expected),actual=actual,expected=expected)


def array_compare(name,actual,expected):
    actual,expected=np.asarray(actual),np.asarray(expected)
    same_shape=actual.shape==expected.shape
    equal=bool(same_shape and actual.dtype==expected.dtype and actual.tobytes()==expected.tobytes())
    differences=None;maximum=None
    if same_shape:
        differences=int(np.count_nonzero(actual!=expected))
        finite=np.isfinite(actual)&np.isfinite(expected)
        maximum=float(np.max(np.abs(actual[finite]-expected[finite]))) if finite.any() else 0.
    return dict(field=name,equal=equal,actual_shape=list(actual.shape),expected_shape=list(expected.shape),
                actual_dtype=str(actual.dtype),expected_dtype=str(expected.dtype),
                unequal_elements=differences,max_abs_finite_difference=maximum)


def check_baseline(directory,policy,environment,inputs,manifest):
    comparisons=[]
    with np.load(REFERENCE/'trajectory.npz',allow_pickle=False) as saved:
        for key in ('states','controls','tf'):
            comparisons.append(array_compare(key,policy[key],saved[key]))
    diagnostics=json.loads((REFERENCE/'diagnostics.json').read_text())
    for key,value in diagnostics.items():
        if key not in TIMING_FIELDS:
            comparisons.append(scalar_compare('diagnostics.'+key,policy['diagnostics'][key],value))
    with np.load(directory/'first_seen_15s.npz') as new,np.load(REFERENCE/'first_seen_grid.npz') as old:
        first=new['first_seen'].copy()
        comparisons.append(array_compare('first_seen_15s',first,old['first_seen']))
    exact,episodes,sampled=baseline_evaluation(policy,environment,inputs,manifest,first)
    write_json(directory/'exact_metrics_15s.json',exact)
    write_json(directory/'sampled_metrics_15s.json',sampled)
    csv_write(directory/'episodes_15s.csv',episodes)
    for key,value in json.loads((REFERENCE/'exact_metrics.json').read_text()).items():
        comparisons.append(scalar_compare('exact_metrics.'+key,exact[key],value))
    saved_sampled=json.loads((REFERENCE/'sampled_metrics.json').read_text())
    for current,saved in zip(sampled,saved_sampled):
        for key,value in saved.items():
            comparisons.append(scalar_compare(f'sampled.seed_{saved["seed"]}.{key}',current[key],value))
    with (REFERENCE/'episodes.csv').open(newline='') as handle:
        saved_rows=list(csv.DictReader(handle))
    mismatches=[]
    for i,(actual,saved) in enumerate(zip(episodes,saved_rows)):
        for key,text in saved.items():
            value=(None if text=='' else (text=='True' if text in ('True','False') else
                   int(text) if key in ('seed','episode') else float(text)))
            if actual[key]!=value:
                mismatches.append(dict(row=i,field=key,actual=actual[key],expected=value))
    comparisons.append(dict(field='episodes_15s',equal=len(episodes)==len(saved_rows) and not mismatches,
                            actual_rows=len(episodes),expected_rows=len(saved_rows),mismatch_count=len(mismatches)))
    write_json(directory/'episode_mismatches.json',mismatches)
    report=dict(passed=all(r['equal'] for r in comparisons),comparison='Exact values; array bytes must match; no tolerance',
                excluded_nondeterministic_metadata={'reason':'Wall-clock duration and timestamps are not numerical solver results',
                    'timing_fields':{k:{'actual':policy['diagnostics'][k],'expected':diagnostics[k]} for k in TIMING_FIELDS}},
                comparisons=comparisons)
    write_json(directory/'baseline_comparison.json',report)
    return report


def worker(output,run_id):
    directory=output/run_id
    directory.mkdir(exist_ok=False)  # A second attempt can never overwrite the first.
    write_json(directory/'started.json',dict(run_id=run_id,attempt_count=1))
    baseline=run_id=='baseline'
    seed=None if baseline else int(run_id.split('_')[-1])
    row=dict(run_id=run_id,role='baseline' if baseline else 'randomized',seed=seed,
             scene_id=SCENE,prior_id='oracle',gamma=GAMMA,attempt_count=1,status='exception',
             solver_success=False,valid=False,tf=None,ergodicity=None,
             detection_probability_tf=None,weighted_mean_t_find_tf=None,
             detection_probability_15s=None,weighted_mean_t_find_15s=None)
    try:
        config,manifest,environment,inputs=load_inputs()
        settings=manifest['planner_and_evaluation_invariants']['planner']
        waypoints,xy,group=make_guess(settings['nodes'],seed)
        row['initial_group']=group
        initial_audit=geometry_audit(xy,environment,bounds_from_grid(inputs['points']))
        row.update({'initial_'+k:v for k,v in initial_audit.items()})
        row['initial_route_side']=route_side(xy,environment)['side']
        np.savez_compressed(directory/'initial_guess.npz',waypoints=waypoints,xy=xy)
        from milestone_3 import planner
        original_builder=planner.reference.build_erg_time_opt_solver
        injected=[]
        def builder(initial,args,*positional,**keywords):
            old={key:np.asarray(value).copy() for key,value in initial.items()}
            if baseline:
                assert np.array_equal(old['x'][:,:2],xy), 'Baseline regeneration differs from original initializer'
            replace_positions(initial,xy,planner.jnp.array)
            assert np.array_equal(old['x'][:,2:],np.asarray(initial['x'])[:,2:])
            assert np.array_equal(old['u'],np.asarray(initial['u']))
            assert np.array_equal(old['tf'],np.asarray(initial['tf']))
            np.savez_compressed(directory/'injected_initial.npz',**{k:np.asarray(v) for k,v in initial.items()})
            injected.append(True)
            return original_builder(initial,args,*positional,**keywords)
        with patch.object(planner.reference,'build_erg_time_opt_solver',builder):
            policy=planner.plan(inputs['points'],inputs['oracle'],GAMMA,environment,
                                settings['nodes'],settings['maxiter'])
        assert len(injected)==1
        np.savez_compressed(directory/'trajectory.npz',states=policy['states'],controls=policy['controls'],tf=policy['tf'])
        write_json(directory/'diagnostics.json',policy['diagnostics'])
        diagnostics=policy['diagnostics']
        row.update(status='valid' if diagnostics['valid'] else 'invalid',solver_success=diagnostics['solver_success'],
                   valid=diagnostics['valid'],tf=policy['tf'] if np.isfinite(policy['tf']) else None,
                   ergodicity=diagnostics['ergodicity'] if np.isfinite(diagnostics['ergodicity']) else None,
                   iterations=diagnostics['iterations'],solver_message=diagnostics['solver_message'])
        side=route_side(policy['states'][:,:2],environment)
        write_json(directory/'route_side.json',side)
        row['final_route_side']=side['side']
        if diagnostics['valid']:
            row.update(evaluate_cutoffs(policy,environment,inputs,directory))
        if baseline:
            if diagnostics['valid']:
                gate=check_baseline(directory,policy,environment,inputs,manifest)
            else:
                gate=dict(passed=False,reason='Baseline plan invalid',diagnostics=diagnostics)
                write_json(directory/'baseline_comparison.json',gate)
            row['baseline_gate_passed']=gate['passed']
    except Exception as error:
        row.update(status='exception',exception_type=type(error).__name__,exception_message=str(error))
        write_json(directory/'exception.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        if baseline:
            write_json(directory/'baseline_comparison.json',dict(passed=False,reason='Baseline worker exception',message=str(error)))
    write_json(directory/'result.json',row)
    print(json.dumps(row),flush=True)


def invoke(output,run_id):
    log=output/f'{run_id}.log'
    with log.open('x') as handle:
        process=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',run_id,'--output',str(output)],
                               cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
    result_path=output/run_id/'result.json'
    if not result_path.exists():
        directory=output/run_id;directory.mkdir(exist_ok=True)
        write_json(result_path,dict(run_id=run_id,role='baseline' if run_id=='baseline' else 'randomized',
            seed=None if run_id=='baseline' else int(run_id.split('_')[-1]),attempt_count=1,status='process_failure',
            valid=False,solver_success=False,returncode=process.returncode))
    return json.loads(result_path.read_text())


def run(output):
    output=output.resolve()
    if HERE not in output.parents:
        raise ValueError('All output must be inside milestone_5_init_sensitivity')
    output.mkdir(parents=True,exist_ok=False)
    before=protected_inventory()
    write_json(output/'protected_files_before.json',before)
    rows=[]
    try:
        config,manifest,environment,inputs=load_inputs()
        versions={k:importlib.metadata.version(k) for k in config['versions']}
        assert versions==config['versions'], (versions,config['versions'])
        write_json(output/'design.json',dict(scene_id=SCENE,prior='oracle',gamma=GAMMA,seeds=list(SEEDS),
            jitter_uniform_halfwidth=JITTER,baseline_attempts=1,randomized_attempts=10,no_retries=True,
            planner_settings=manifest['planner_and_evaluation_invariants']['planner'],versions=versions,
            python=sys.version,executable=sys.executable,
            baseline_gate='Exact arrays and all deterministic saved results; stop on any mismatch',
            cutoffs={'tf':'Original evaluator with budget=tf; includes exact tf endpoint',
                     '15s':'Original frozen environment budget and observation grid'},
            distances='Mean Euclidean xy distance at matching node index k (normalized time k/N)',
            distance_groups='Assigned initialization group; within lower_right, within upper_left, pooled within, between',
            valid_summary='Randomized runs only, excluding baseline; population std ddof=0; per-metric counts',
            route_side='All segment intersections with x+y=cx+cy: x>cx lower_right, x<cx upper_left; mixed retained'))
        print('Running baseline once; randomized seeds remain gated.',flush=True)
        rows.append(invoke(output,'baseline'))
        csv_write(output/'runs.csv',rows)
        comparison_path=output/'baseline/baseline_comparison.json'
        gate=json.loads(comparison_path.read_text()) if comparison_path.exists() else {'passed':False,'reason':'Baseline process failure'}
        if not gate['passed']:
            write_json(output/'status.json',dict(status='stopped_baseline_mismatch',baseline_passed=False,
                       randomized_attempts=0,no_retry=True))
            (output/'REPORT.md').write_text('# Initialization sensitivity: stopped at baseline\n\n'
                'The single baseline attempt did not reproduce every deterministic saved result exactly.\n'
                'No randomized seed was run. No retry or tolerance relaxation was performed.\n'
                'See `baseline/baseline_comparison.json`, `baseline.log` and `runs.csv`.\n')
            print('STOP: baseline exact comparison failed. No randomized runs.',flush=True)
            return 2
        print('Baseline exactly reproduced saved results.',flush=True)
        # Imported only after the baseline gate passes.
        from summarize import summarize
        for seed in SEEDS:
            run_id=f'seed_{seed:02d}'
            print(f'Running {run_id} once.',flush=True)
            rows.append(invoke(output,run_id))
            csv_write(output/'runs.csv',rows)
        summarize(output,rows,environment,inputs)
        write_json(output/'status.json',dict(status='complete',baseline_passed=True,randomized_attempts=len(SEEDS),
                   valid_randomized_runs=sum(r.get('valid',False) for r in rows[1:]),no_retry=True))
        return 0
    finally:
        after=protected_inventory()
        changed=[p for p in sorted(set(before)|set(after)) if before.get(p)!=after.get(p)]
        write_json(output/'source_integrity.json',dict(passed=not changed,files_checked=len(before),changed_paths=changed,
                   bytecode_writes_disabled=sys.dont_write_bytecode))
        if changed:
            raise RuntimeError('Protected files changed: '+repr(changed))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=HERE/'results')
    parser.add_argument('--worker')
    args=parser.parse_args()
    if args.worker:
        worker(args.output,args.worker)
    else:
        sys.exit(run(args.output))
