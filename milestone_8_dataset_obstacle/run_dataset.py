"""默认只运行5个φ的冒烟测试；全量必须另行确认。"""
from runtime import HERE,ROOT
import argparse
from dataclasses import replace
import importlib.metadata
import inspect
import json
import subprocess
import sys
from time import perf_counter,time
import traceback
from unittest.mock import patch
import numpy as np
from common import (M6,GAMMA,NODES,TOTAL_PHI,N_INITIALIZATIONS,configuration,inventory,write_json,
    prepare_inputs,run_directory,new_row,empty_arrays,guess,prior,replace_positions,geometry_audit,
    bounds_from_grid,reuse,route_side,draw_center)
from milestone_4.analyze_pilot import first_seen_grid,weighted_detection_stats

# planner调用、初猜注入、有效性和检测评测逐字复用原worker，不改其算法。
_m6_worker=reuse(M6/'run_dataset.py','worker',globals())


def worker(seed,init_id):
    row=_m6_worker(seed,init_id)
    directory=run_directory(seed,init_id)
    env=prior(seed)[0]
    row['center_proposals']=draw_center(seed,env)[1]
    if row['has_trajectory']:
        with np.load(directory/'arrays.npz',allow_pickle=False) as a:
            row['final_route_side']=route_side(a['positions'],env)['side']
    else: row['final_route_side']='missing'
    write_json(directory/'row.json',row)
    return row


def run(phase):
    import fcntl
    lock=(HERE/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=perf_counter(); protected=inventory()
    before=HERE/'protected_before.json'
    if before.exists(): assert json.loads(before.read_text())==protected,'Old files changed since protocol freeze'
    else: write_json(before,protected)
    config=configuration(); config_path=HERE/'config.json'
    if config_path.exists(): assert json.loads(config_path.read_text())==json.loads(json.dumps(config))
    else: write_json(config_path,config)
    seeds=list(range(5 if phase=='smoke' else TOTAL_PHI))
    output=HERE/phase;output.mkdir(exist_ok=True)
    assert not (output/'COMPLETE.json').exists(),'Completed phase is immutable; do not rerun'
    write_json(output/'runtime.json',dict(python=sys.version,executable=sys.executable,phase=phase,parallel=False,
        versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','jax','jaxlib','matplotlib')}))
    new_attempts=0;completed=0;valid=0
    try:
        prepare_inputs(seeds)
        for seed in seeds:
            for init_id in range(N_INITIALIZATIONS):
                directory=run_directory(seed,init_id)
                if directory.exists():
                    if not (directory/'row.json').exists():
                        row=new_row(seed,init_id)
                        row.update(status='interrupted',error='Existing attempt has no result; not retried')
                        if not (directory/'arrays.npz').exists(): np.savez_compressed(directory/'arrays.npz',**empty_arrays(seed,init_id))
                        write_json(directory/'row.json',row)
                else:
                    directory.mkdir(parents=True)
                    write_json(directory/'started.json',dict(phi_seed=seed,init_id=init_id,attempt_count=1,unix_time=time()))
                    attempt_started=perf_counter()
                    with (directory/'worker.log').open('w') as log:
                        process=subprocess.run([sys.executable,'-B',str(HERE/'run_dataset.py'),'--worker',str(seed),str(init_id)],
                            cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT)
                    if (directory/'row.json').exists(): row=json.loads((directory/'row.json').read_text())
                    else:
                        row=new_row(seed,init_id);row.update(status='process_failed',error=f'Worker exited {process.returncode}; no retry')
                        if not (directory/'arrays.npz').exists(): np.savez_compressed(directory/'arrays.npz',**empty_arrays(seed,init_id))
                    row.update(attempt_wall_seconds=perf_counter()-attempt_started,process_returncode=process.returncode)
                    write_json(directory/'row.json',row);new_attempts+=1
                row=json.loads((directory/'row.json').read_text())
                completed+=1;valid+=int(row['valid'])
                write_json(output/'progress.json',dict(completed=completed,total=len(seeds)*N_INITIALIZATIONS,valid=valid,
                    completed_phi=(completed//N_INITIALIZATIONS),elapsed_seconds=perf_counter()-started,last_phi=seed,last_init=init_id))
                print(f"{completed}/{len(seeds)*N_INITIALIZATIONS} phi={seed} init={init_id} {row['status']} tf={row['tf']} Pdet={row['detection_probability_tf']}",flush=True)
        from summarize import summarize
        summarize(seeds,output)
    finally:
        after=inventory()
        changed=[k for k in set(protected)|set(after) if protected.get(k)!=after.get(k)]
        write_json(output/'integrity.json',dict(unchanged=not changed,changed_paths=sorted(changed)))
        write_json(output/'execution.json',dict(phase=phase,new_attempts=new_attempts,wall_seconds=perf_counter()-started,protected_unchanged=not changed))
        assert not changed
    write_json(output/'COMPLETE.json',dict(phase=phase,phi_count=len(seeds),attempts=completed,valid=valid,old_files_unchanged=True,
        full_run_requires_user_confirmation=phase=='smoke'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['smoke','full'],default='smoke')
    p.add_argument('--confirm-full-200',action='store_true')
    p.add_argument('--worker',nargs=2,type=int)
    a=p.parse_args()
    if a.worker is not None:
        seed,init_id=a.worker;assert 0<=seed<TOTAL_PHI and 0<=init_id<N_INITIALIZATIONS
        worker(seed,init_id)
    else:
        if a.phase=='full' and not a.confirm_full_200: p.error('Run full only after the user confirms smoke results; explicit flag required')
        run(a.phase)
