"""val轨迹时间缩放与60次SLSQP逐迭代记录；不修改旧文件。"""
import os
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
REFINE=HERE.parent
ROOT=REFINE.parent.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
import importlib.util
spec=importlib.util.spec_from_file_location('refine_readonly_helpers',REFINE/'experiment.py')
helper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
# 旧模块只导入numpy/标准库；任何JAX或绘图导入之前将缓存改到新目录。
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLCONFIGDIR']=str(HERE/'.cache/matplotlib')
os.environ['XDG_CACHE_HOME']=str(HERE/'.cache')
os.environ['MPLBACKEND']='Agg'
import argparse
import csv
import hashlib
import json
import subprocess
import time
import traceback
from unittest.mock import patch
import numpy as np

load=helper.load
write_json=helper.write_json
write_csv=helper.write_csv
GROUPS={1:'default',3:'diffusion_full_sample0',8:'nearest_full_saved'}
ERG='/opt/miniconda3/envs/erg/bin/python'


def inventory():
    # 保护旧refine在内的所有旧实验；不读取test文件内容。
    return {str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns]
        for name in ('milestone_3','milestone_4','milestone_5_init_sensitivity','milestone_6_dataset_pilot','milestone_7_diffusion_pilot','external')
        for p in sorted((ROOT/name).rglob('*')) if p.is_file() and HERE not in p.parents}


def prepare():
    assert not (HERE/'PROTOCOL.json').exists()
    write_json(HERE/'protected_before.json',inventory())
    old=json.loads((REFINE/'PROTOCOL.json').read_text())
    # 只抽出val的φ；最近邻初猜直接用旧val实验已保存的initial，不再查询train。
    with np.load(REFINE/'train_val.npz',allow_pickle=False) as d:
        keep=d['split']=='val'
        data={k:d[k][keep].copy() for k in ('phi_seed','phi_grid','phi_k','init_id','split')}
        data.update({k:d[k].copy() for k in ('grid_points','free_mask','basis_k','basis_hk')})
    assert len(data['phi_seed'])==60 and set(data['split'])=={'val'}
    np.savez_compressed(HERE/'val_inputs.npz',**data)
    jobs=[dict(phi_seed=r['phi_seed'],group=r['group'],name=GROUPS[r['group']]) for r in old['jobs'] if r['group'] in GROUPS]
    for i,job in enumerate(jobs): job['order']=i
    assert len(jobs)==60
    sources=[REFINE/'A_samples.npz',REFINE/'A_results.json',REFINE/'experiment.py',ROOT/'milestone_3/planner.py',
             ROOT/'external/time_optimal_ergodic_search/time_opt_erg_lib/fourier_utils.py']
    write_json(HERE/'PROTOCOL.json',dict(nodes=old['nodes'],gamma=old['gamma'],maxiter=old['maxiter'],
        val_phi=old['val_phi'],jobs=jobs,parallel=False,attempts_per_job=1,test_used=False,train_used=False,
        order='preserve relative order of old seed-20261011 frozen jobs, restricted to groups 1/3/8',
        smoothing=dict(passes=1,kernel=[.25,.5,.25],updated_nodes=list(range(2,49)),preserved_nodes=[0,1,49],tuning=False),
        scaling='s=max(1, max_speed/1, sqrt(max_abs_acceleration_component/1)); strict physical limits, no shortening',
        ETO_reference='mean of all 3 saved valid ETO tf for same phi; all 3 pairwise ratios and minimum also saved',
        convergence=dict(max_equality_residual=.001,max_inequality_violation=.001,relative_tf_error=.01,
            reference='own final returned tf',includes_initial_iteration_zero=True,first_hit_not_required_to_persist=True),
        timing='callback entry wall time since optimizer start; logging-excluded time subtracts measured previous callbacks; compile-inclusive time separate',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))


def smooth(xy):
    # 单次低通平滑；不修改首两节点及终点，避免破坏已有起点零速度。
    result=xy.copy()
    result[2:-1]=.25*xy[1:-2]+.5*xy[2:-1]+.25*xy[3:]
    return result


def scaling():
    from milestone_3 import planner
    assert not (HERE/'scaling_results.csv').exists()
    data=load(HERE/'val_inputs.npz'); samples=load(REFINE/'A_samples.npz')
    a_rows=json.loads((REFINE/'A_results.json').read_text())
    assert set(samples['phi_seed'])==set(data['phi_seed'])
    basis=planner.BasisFunc([len(np.unique(data['basis_k'][:,i])) for i in (0,1)])
    np.testing.assert_array_equal(basis.k_list,data['basis_k'])
    metric=planner.ErgodicMetric(basis)
    def E(xy,tf,phik):
        return float(metric(planner.get_ck(planner.jnp.array(xy),basis,tf,tf/len(xy)),planner.jnp.array(phik)))
    rows=[]; pairs=[]; saved=[]
    for i,y in enumerate(samples['values']):
        if samples['method'][i] not in ('diffusion','regression'): continue
        phi=int(samples['phi_seed'][i]); source=int(np.flatnonzero(data['phi_seed']==phi)[0])
        xy=y[:100].reshape(50,2); tf=float(y[100])
        assert np.isfinite(y).all() and tf>0
        ids=np.flatnonzero((samples['phi_seed']==phi)&(samples['method']=='ETO'))
        assert len(ids)==3 and all(a_rows[j]['eto_valid'] for j in ids)
        eto_tf=samples['values'][ids,100]
        original_E=E(xy,tf,data['phi_k'][source])
        np.testing.assert_allclose(original_E,a_rows[i]['ergodic_metric'],rtol=0,atol=1e-12)
        for variant,positions in (('raw',xy),('smoothed',smooth(xy))):
            v,u=helper.reconstruct(positions,tf)
            speed=float(np.linalg.norm(v,axis=1).max())
            acceleration=float(abs(u[:-1]).max())
            factor=max(1.,speed,np.sqrt(acceleration))
            scaled_tf=tf*factor
            after_v,after_u=helper.reconstruct(positions,scaled_tf)
            speed_after=float(np.linalg.norm(after_v,axis=1).max())
            accel_after=float(abs(after_u[:-1]).max())
            assert speed_after<=1+1e-12 and accel_after<=1+1e-12
            e=E(positions,tf,data['phi_k'][source]); scaled_e=E(positions,scaled_tf,data['phi_k'][source])
            assert abs(e-scaled_e)<1e-12
            row=dict(phi_seed=phi,method=str(samples['method'][i]),sample_id=int(samples['sample_id'][i]),variant=variant,
                original_tf=tf,max_speed_before_scaling=speed,max_acceleration_before_scaling=acceleration,
                speed_required_factor=speed,acceleration_required_factor=float(np.sqrt(acceleration)),scale_factor=factor,
                scaled_tf=scaled_tf,max_speed_after_scaling=speed_after,max_acceleration_after_scaling=accel_after,
                E_original=original_E,E_variant=e,E_scaled=scaled_e,E_change=e-original_E,
                ETO_tf_mean=float(eto_tf.mean()),ETO_tf_min=float(eto_tf.min()),
                ratio_to_ETO_mean=float(scaled_tf/eto_tf.mean()),ratio_to_ETO_min=float(scaled_tf/eto_tf.min()),
                original_ratio_to_ETO_mean=float(tf/eto_tf.mean()),
                max_position_change=float(np.linalg.norm(positions-xy,axis=1).max()),
                initial_speed_after_scaling=float(np.linalg.norm(after_v[0])),
                E_le_050=bool(e<=.05),E_le_055=bool(e<=.055),E_le_060=bool(e<=.06))
            rows.append(row); saved.append(np.r_[positions.ravel(),scaled_tf])
            for j,reference in zip(ids,eto_tf):
                pairs.append(dict(phi_seed=phi,method=row['method'],sample_id=row['sample_id'],variant=variant,
                    ETO_init_id=int(samples['sample_id'][j]),ETO_tf=float(reference),ratio=scaled_tf/float(reference)))
    assert len(rows)==360
    write_csv(HERE/'scaling_results.csv',rows); write_json(HERE/'scaling_results.json',rows)
    write_csv(HERE/'scaling_ratios_each_ETO.csv',pairs)
    np.savez_compressed(HERE/'scaled_trajectories.npz',values=np.asarray(saved),**{k:np.asarray([r[k] for r in rows]) for k in ('phi_seed','method','sample_id','variant')})
    write_json(HERE/'scaling_complete.json',dict(original_trajectories=180,variants=360,solver_calls=0,only_val=True,
        physical_speed_acceleration_checks_passed=True,E_time_scaling_invariance_verified=True))
    print('Scaling complete: 180 trajectories x 2 variants; no optimization.',flush=True)


def worker(phi,group):
    directory=HERE/'runs'/f'phi_{phi:03d}'/f'group_{group}'
    assert (directory/'started.json').exists() and not (directory/'result.json').exists()
    row=dict(phi_seed=phi,group=group,name=GROUPS[group],attempt_count=1,valid=False,solver_success=False,status='setup',error='')
    wall=time.perf_counter(); traces=[]; log_handle=None
    try:
        from milestone_3 import planner
        from milestone_3.experiment import Environment
        from jax.flatten_util import ravel_pytree
        protocol=json.loads((HERE/'PROTOCOL.json').read_text())
        data=load(HERE/'val_inputs.npz')
        source=int(np.flatnonzero(data['phi_seed']==phi)[0])
        old_dir=REFINE/'B_runs'/f'phi_{phi:03d}'/f'group_{group}'
        old_initial=load(old_dir/'initial.npz')
        old_final=load(old_dir/'trajectory.npz')
        original_builder=planner.reference.build_erg_time_opt_solver
        original_minimize=planner.minimize
        captured={}; builder_calls=[]; optimizer_calls=[]
        log_handle=(directory/'iterations.csv').open('x',newline='')
        writer=None
        def builder(initial,args,*positional,**keywords):
            if group==1:
                for k in old_initial: np.testing.assert_array_equal(initial[k],old_initial[k])
            else:
                # 复用旧val实验的完整初猜，不重新生成或查询train轨迹。
                initial.update({k:planner.jnp.array(v) for k,v in old_initial.items()})
            captured['initial']={k:np.asarray(v).copy() for k,v in initial.items()}
            captured['flat'],captured['unravel']=ravel_pytree(initial)
            builder_calls.append(True)
            return original_builder(initial,args,*positional,**keywords)
        def traced_minimize(*args,**kwargs):
            nonlocal writer
            optimizer_calls.append(True)
            np.testing.assert_array_equal(args[1],captured['flat'])
            constraints=kwargs['constraints']
            eq_func=constraints[0]['fun']; ineq_func=constraints[1]['fun']
            logging_seconds=0.; callback_count=0
            def record(z,iteration,event,raw_seconds,net_seconds):
                nonlocal writer
                state=captured['unravel'](z)
                eq=np.asarray(eq_func(z)); ineq=np.asarray(ineq_func(z))
                assert eq.shape==(204,) and ineq.shape==(353,)
                # planner的scipy首个不等式正是gamma-E；复用实际计算结果。
                entry=dict(iteration=iteration,event=event,tf=float(state['tf']),ergodic_metric=float(protocol['gamma']-ineq[0]),
                    max_equality_residual=float(abs(eq).max()),max_inequality_violation=float(np.maximum(0,-ineq.min())),
                    elapsed_optimizer_wall_seconds=raw_seconds,elapsed_optimizer_excluding_logging_seconds=net_seconds)
                traces.append(entry)
                if writer is None:
                    writer=csv.DictWriter(log_handle,fieldnames=list(entry)); writer.writeheader()
                writer.writerow(entry); log_handle.flush()
            initial_started=time.perf_counter()
            record(args[1],0,'initial',0.,0.)
            row['initial_logging_seconds']=time.perf_counter()-initial_started
            started=time.perf_counter()
            def callback(z):
                nonlocal logging_seconds,callback_count
                entry_time=time.perf_counter(); callback_count+=1
                record(z,callback_count,'callback',entry_time-started,entry_time-started-logging_seconds)
                logging_seconds+=time.perf_counter()-entry_time
            assert kwargs.get('callback') is None
            kwargs['callback']=callback
            try:
                result=original_minimize(*args,**kwargs)
            finally:
                row.update(optimizer_wall_seconds=time.perf_counter()-started,callback_logging_seconds=logging_seconds,
                    callback_count=callback_count)
                row['optimizer_excluding_logging_seconds']=row['optimizer_wall_seconds']-logging_seconds
            row['scipy_iterations']=int(result.nit)
            # final单列；不将优化结束后的额外测量误算成新迭代。
            record(result.x,int(result.nit),'final',row['optimizer_wall_seconds'],row['optimizer_excluding_logging_seconds'])
            return result
        row['status']='planner'
        with patch.object(planner.reference,'build_erg_time_opt_solver',builder),patch.object(planner,'minimize',traced_minimize):
            policy=planner.plan(data['grid_points'],data['phi_grid'][source].ravel(),protocol['gamma'],Environment(obstacles=()),
                                nodes=protocol['nodes'],maxiter=protocol['maxiter'])
        assert len(builder_calls)==len(optimizer_calls)==1
        row.update(policy['diagnostics'])
        row.update(tf=float(policy['tf']),status='valid' if policy['diagnostics']['valid'] else 'invalid')
        np.savez_compressed(directory/'initial.npz',**captured['initial'])
        np.savez_compressed(directory/'trajectory.npz',states=policy['states'],controls=policy['controls'],tf=policy['tf'])
        row.update(tf_difference_from_previous=float(policy['tf']-old_final['tf']),
            max_state_difference_from_previous=float(abs(policy['states']-old_final['states']).max()),
            max_control_difference_from_previous=float(abs(policy['controls']-old_final['controls']).max()))
        np.testing.assert_allclose(traces[-1]['ergodic_metric'],policy['diagnostics']['ergodicity'],rtol=0,atol=1e-12)
        for r in traces:
            r['relative_tf_error_to_final']=abs(r['tf']-row['tf'])/abs(row['tf'])
            r['criterion_met']=bool(np.isfinite([r['tf'],r['max_equality_residual'],r['max_inequality_violation']]).all()
                and r['max_equality_residual']<=.001 and r['max_inequality_violation']<=.001 and r['relative_tf_error_to_final']<=.01)
        # 只取初始状态及实际callback的首次命中；final仅用于终点核对。
        measured=[r for r in traces if r['event']!='final']
        hits=[(i,r) for i,r in enumerate(measured) if r['criterion_met']]
        row['criterion_reached']=bool(hits)
        if hits:
            i,first=hits[0]
            row.update(first_hit_iteration=first['iteration'],first_hit_wall_seconds=first['elapsed_optimizer_wall_seconds'],
                first_hit_excluding_logging_seconds=first['elapsed_optimizer_excluding_logging_seconds'],
                stayed_within_after_first_hit=all(r['criterion_met'] for r in measured[i:]),
                first_hit_tf=first['tf'],first_hit_E=first['ergodic_metric'])
        write_csv(directory/'convergence.csv',traces)
    except Exception:
        row.update(valid=False,status=row['status']+'_exception',error=traceback.format_exc())
    finally:
        if log_handle is not None: log_handle.close()
        row['worker_seconds']=time.perf_counter()-wall
        write_json(directory/'result.json',row)
    print(json.dumps({k:row.get(k) for k in ('phi_seed','group','status','iterations','first_hit_iteration','first_hit_excluding_logging_seconds')}),flush=True)


def run():
    import fcntl
    lock=(HERE/'runner.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=json.loads((HERE/'PROTOCOL.json').read_text()); rows=[]
    started=time.perf_counter()
    for job in protocol['jobs']:
        directory=HERE/'runs'/f'phi_{job["phi_seed"]:03d}'/f'group_{job["group"]}'
        result=directory/'result.json'
        if directory.exists():
            if not result.exists():
                write_json(result,dict(**job,attempt_count=1,valid=False,solver_success=False,criterion_reached=False,status='interrupted',error='Started but not completed; no retry'))
        else:
            directory.mkdir(parents=True)
            write_json(directory/'started.json',dict(**job,attempt_count=1,unix_time=time.time()))
            with (directory/'worker.log').open('w') as log:
                process=subprocess.run([ERG,'-B',str(Path(__file__).resolve()),'worker',str(job['phi_seed']),str(job['group'])],
                    cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT)
            if not result.exists():
                write_json(result,dict(**job,attempt_count=1,valid=False,solver_success=False,criterion_reached=False,status='process_failed',error=f'exit {process.returncode}; no retry'))
        row=json.loads(result.read_text()); row['order']=job['order']; rows.append(row)
        write_csv(HERE/'convergence_progress.csv',rows)
        write_json(HERE/'progress.json',dict(completed=len(rows),total=60,valid=sum(r['valid'] for r in rows),
            criterion_reached=sum(bool(r.get('criterion_reached')) for r in rows),last_job=job,elapsed_seconds=time.perf_counter()-started))
        print(f"{len(rows)}/60 phi={job['phi_seed']} group={job['group']} {row['status']} first_hit={row.get('first_hit_iteration')} final_iter={row.get('iterations')}",flush=True)
    write_json(HERE/'convergence_results.json',rows); write_csv(HERE/'convergence_results.csv',rows)
    assert inventory()==json.loads((HERE/'protected_before.json').read_text())
    write_json(HERE/'convergence_complete.json',dict(n=len(rows),valid=sum(r['valid'] for r in rows),elapsed_seconds=time.perf_counter()-started,
        old_files_unchanged=True,test_used=False,train_used=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','scaling','run','worker'])
    parser.add_argument('worker_args',nargs='*',type=int)
    args=parser.parse_args()
    if args.command=='prepare': prepare()
    elif args.command=='scaling': scaling()
    elif args.command=='run': run()
    else: worker(*args.worker_args)
