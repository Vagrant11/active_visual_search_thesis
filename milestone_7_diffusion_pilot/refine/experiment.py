"""M7补全评测与八组热启动；仅train/val，每个求解最多一次。"""
import os
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLCONFIGDIR']=str(HERE/'.cache/matplotlib')
os.environ['XDG_CACHE_HOME']=str(HERE/'.cache')
os.environ['MPLBACKEND']='Agg'
import argparse
import ast
import copy
import csv
from dataclasses import replace
import hashlib
import json
import subprocess
import time
import traceback
from unittest.mock import patch
import numpy as np

M7=HERE.parent
FULL=ROOT/'milestone_6_dataset_pilot/full'
MODEL=M7/'debug/ablations/4_exclude_constants/train_480'
AI='/opt/miniconda3/envs/ai/bin/python'
ERG='/opt/miniconda3/envs/erg/bin/python'
GROUPS={1:'default',2:'diffusion_0_position',3:'diffusion_0_full',4:'diffusion_min_E_full',
        5:'regression_position',6:'regression_full',7:'nearest_position',8:'nearest_full_saved'}


def write_json(path,value):
    # 原子写入；不可计算的指标保留null，失败不会被零值掩盖。
    def clean(x):
        if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [clean(v) for v in x]
        if isinstance(x,np.ndarray): return clean(x.tolist())
        if isinstance(x,np.generic): return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x): return None
        return x
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(clean(value),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temporary.replace(path)


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def extract(path,name,scope,parent=None):
    # 执行旧函数的原AST，避免导入旧模块时把缓存写到旧目录。
    tree=ast.parse(Path(path).read_text())
    nodes=tree.body if parent is None else next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==parent).body
    node=copy.deepcopy(next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==name))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),scope)
    return scope[name]


def inventory():
    # 包括旧实验输出；仅检查文件元信息，不读取test内容。
    return {str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns]
        for name in ('milestone_3','milestone_4','milestone_5_init_sensitivity','milestone_6_dataset_pilot','milestone_7_diffusion_pilot','external')
        for p in sorted((ROOT/name).rglob('*')) if p.is_file() and HERE not in p.parents}


def prepare():
    # 在看新结果前冻结数据、种子、模型、分组及运行顺序。
    assert not (HERE/'PROTOCOL.json').exists()
    write_json(HERE/'protected_before.json',inventory())
    fields=('phi_grid','phi_k','center','positions','velocities','controls','initial_positions','tf','phi_seed','init_id','split','valid',
            'solver_success','ergodicity','optimization_seconds','planning_seconds_including_compile','detection_probability_tf','weighted_mean_t_find_tf','gamma')
    static=('grid_points','free_mask','basis_k','basis_hk')
    with np.load(FULL/'dataset.npz',allow_pickle=False) as original:
        keep=np.isin(original['split'],['train','val'])
        data={k:original[k][keep].copy() for k in fields}
        data.update({k:original[k].copy() for k in static})
        data['source_row']=np.flatnonzero(keep)
    assert set(data['split'])=={'train','val'}
    train=np.flatnonzero((data['split']=='train')&data['valid'])
    val=np.flatnonzero(data['split']=='val')
    seeds=np.unique(data['phi_seed'][val])
    assert len(train)==480 and len(val)==60 and len(seeds)==20
    np.savez_compressed(HERE/'train_val.npz',**data)
    config=json.loads((M7/'formal/training_config.json').read_text())
    plan_tree=ast.parse((ROOT/'milestone_3/planner.py').read_text())
    plan_node=next(n for n in plan_tree.body if isinstance(n,ast.FunctionDef) and n.name=='plan')
    defaults={p.arg:ast.literal_eval(v) for p,v in zip(plan_node.args.args[-len(plan_node.args.defaults):],plan_node.args.defaults)}
    jobs=[dict(phi_seed=int(s),group=g,name=name) for s in seeds for g,name in GROUPS.items()]
    order=np.random.default_rng(20261011).permutation(len(jobs))
    jobs=[dict(order=i,**jobs[j]) for i,j in enumerate(order)]
    sources=[MODEL/'model.pt',MODEL/'scaling.npz',M7/'formal/regression.pt',M7/'formal/normalization.npz',
             M7/'formal/schedule.npz',M7/'debug/ablate.py',M7/'pilot.py',ROOT/'milestone_3/planner.py',ROOT/'milestone_5_init_sensitivity/common.py']
    protocol=dict(val_phi=seeds,train_rows=len(train),nodes=defaults['nodes'],gamma=float(np.unique(data['gamma']).item()),maxiter=defaults['maxiter'],
        diffusion_checkpoint=str(MODEL/'model.pt'),diffusion_training_updates=8000,ema=False,
        sampling_seed_formula='20261009 + 10000 + phi_seed*8 + sample_id',samples_per_phi=8,
        master_seed=config['seed'],order_seed=20261011,jobs=jobs,parallel=False,attempts_per_job=1,
        minimum_E_selection='all 8 samples; exact raw E; tie by sample_id; no tf/feasibility/outcome filtering',
        full_reconstruction='dt=tf/50; v0..48=diff(xy)/dt; v49=0; u0..48=diff(v)/dt; u49=0',
        nearest_full='saved train trajectory positions, tf, velocities and ALL controls exactly',
        position_only='preserve planner default initial velocities, controls, tf; no position/end-point projection',
        timing='inference excludes model loading, condition preparation and IO; optimizer and compile-inclusive times separate; audits timed separately',
        detection='own tf cutoff; weights=current val phi; invalid finite positive-tf trajectories evaluated and labeled',
        thresholds=[.05,.055,.06],test_used=False,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    write_json(HERE/'PROTOCOL.json',protocol)
    import torch
    from torch import nn
    torch.set_num_threads(config['threads'])
    torch.use_deterministic_algorithms(True)
    norm=load(M7/'formal/normalization.npz')
    scaled=load(MODEL/'scaling.npz')
    schedule=load(M7/'formal/schedule.npz')
    scope=dict(np=np,torch=torch,nn=nn,TIME_DIM=config['time_embedding_dim'],LAYERS=config['hidden_layers'])
    for name in ('mlp','time_embedding'):
        extract(M7/'pilot.py',name,scope,parent='train_models')
    scope.update(beta=torch.tensor(schedule['beta']),alpha=1-torch.tensor(schedule['beta']),
        alpha_bar=torch.tensor(schedule['alpha_bar']),posterior_variance=torch.tensor(schedule['posterior_variance']))
    diffusion=scope['mlp'](101+config['time_embedding_dim']+64,config['diffusion_width'])
    regression=scope['mlp'](64,config['regression_width'])
    diffusion.load_state_dict(torch.load(MODEL/'model.pt',weights_only=True))
    regression.load_state_dict(torch.load(M7/'formal/regression.pt',weights_only=True))
    diffusion.eval(); regression.eval()
    targets=np.column_stack((data['positions'].reshape(len(data['tf']),100),data['tf']))
    constant=np.flatnonzero(np.ptp(targets[train],axis=0)==0)
    sampler=extract(M7/'debug/ablate.py','sampler',dict(np=np))(
        torch,scope,diffusion,dict(prediction='clean',fixed=True),scaled,
        scaled['lower_physical'],scaled['upper_physical'],constant,targets[train[0],constant])
    old_diffusion=load(MODEL/'val_samples.npz')
    old_baselines=load(M7/'formal/val_generated.npz')
    records=[]; values=[]
    with torch.inference_mode():
        for phi in seeds:
            source=int(val[np.flatnonzero(data['phi_seed'][val]==phi)[0]])
            c=torch.tensor((data['phi_k'][source:source+1]-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
            for method in ('diffusion','regression','nearest_neighbor'):
                for sample_id in range(8 if method=='diffusion' else 1):
                    seed=config['seed']+10000+int(phi)*8+sample_id
                    nearest=-1
                    started=time.perf_counter()
                    if method=='diffusion':
                        y=sampler(c,seed)
                    elif method=='regression':
                        y=regression(c)[0].numpy()*norm['y_std']+norm['y_mean']
                    else:
                        distance=np.sum((data['phi_k'][train]-data['phi_k'][source])**2,axis=1)
                        nearest=int(train[np.argmin(distance)])
                        y=targets[nearest].copy()
                    seconds=time.perf_counter()-started
                    old=old_diffusion if method=='diffusion' else old_baselines
                    matches=(old['phi_seed']==phi)&(old['sample_id']==sample_id)
                    if method!='diffusion': matches &= old['method']==method
                    match=int(np.flatnonzero(matches).item())
                    np.testing.assert_allclose(y,old['values'][match],rtol=0,atol=1e-7)
                    records.append(dict(phi_seed=int(phi),source=source,source_row=int(data['source_row'][source]),method=method,
                        sample_id=sample_id,sample_seed=seed,generation_seconds=seconds,nearest_local_row=nearest,
                        nearest_source_row=int(data['source_row'][nearest]) if nearest>=0 else -1,
                        replay_max_abs_difference=float(np.max(abs(y-old['values'][match])))))
                    values.append(y)
            for source in val[data['phi_seed'][val]==phi]:
                records.append(dict(phi_seed=int(phi),source=int(source),source_row=int(data['source_row'][source]),method='ETO',
                    sample_id=int(data['init_id'][source]),sample_seed=-1,
                    generation_seconds=float(data['planning_seconds_including_compile'][source]),nearest_local_row=-1,
                    nearest_source_row=-1,replay_max_abs_difference=0.))
                values.append(targets[source])
    np.savez_compressed(HERE/'A_samples.npz',values=np.asarray(values),**{k:np.asarray([r[k] for r in records]) for k in records[0]})
    write_csv(HERE/'A_generation.csv',records)
    write_json(HERE/'prepare_complete.json',dict(rows=len(records),replayed_outputs_match=True,test_used=False))
    print('Prepared 260 rows; existing outputs matched; 160 one-shot jobs frozen.',flush=True)


def evaluator(data):
    # 使用原评测函数以及planner实际的Fourier度量。
    from milestone_3 import planner
    from milestone_3.experiment import Environment
    from milestone_4.analyze_pilot import first_seen_grid,weighted_detection_stats
    from milestone_4.scene_manifest import INITIAL_STATE,TERMINAL_STATE
    geometry=extract(M7/'pilot.py','geometry_metrics',dict(np=np))
    basis=planner.BasisFunc([len(np.unique(data['basis_k'][:,i])) for i in (0,1)])
    np.testing.assert_array_equal(basis.k_list,data['basis_k'])
    np.testing.assert_array_equal(basis.hk_list,data['basis_hk'])
    metric=planner.ErgodicMetric(basis)
    environment=Environment(obstacles=())
    def evaluate(y,source):
        xy=y[:100].reshape(50,2); tf=float(y[100])
        row=geometry(xy,tf,np.asarray(INITIAL_STATE),np.asarray(TERMINAL_STATE))
        row.update(ergodic_metric=None,detection_probability=None,conditional_mean_t_find=None,detection_evaluated=False,evaluation_error='')
        first=np.full(len(data['grid_points']),np.inf)
        if row['finite'] and tf>0:
            try:
                e_started=time.perf_counter()
                ck=planner.get_ck(planner.jnp.array(xy),basis,tf,tf/len(xy))
                row['ergodic_metric']=float(metric(ck,planner.jnp.array(data['phi_k'][source])))
                row['ergodic_evaluation_seconds']=time.perf_counter()-e_started
                policy=dict(states=np.column_stack((xy,np.zeros_like(xy))),tf=tf)
                first=first_seen_grid(policy,replace(environment,budget=tf),data['grid_points'],data['free_mask'])
                stats=weighted_detection_stats(first,data['phi_grid'][source].ravel())
                row.update(detection_probability=stats['detection_probability'],conditional_mean_t_find=stats['weighted_mean_t_find'],detection_evaluated=True)
            except Exception:
                row['evaluation_error']=traceback.format_exc()
        for threshold,label in ((.05,'050'),(.055,'055'),(.06,'060')):
            e=row['ergodic_metric']
            row['E_le_'+label]=bool(e is not None and np.isfinite(e) and e<=threshold)
        return row,first
    return evaluate


def evaluate_A():
    assert not (HERE/'A_results.csv').exists()
    data=load(HERE/'train_val.npz'); samples=load(HERE/'A_samples.npz')
    evaluate=evaluator(data)
    rows=[]; firsts=[]
    for i,y in enumerate(samples['values']):
        row={k:samples[k][i].item() for k in samples if k!='values'}
        metrics,first=evaluate(y,int(row['source']))
        row.update(metrics)
        source=row['source']
        row['eto_valid']=bool(data['valid'][source]) if row['method']=='ETO' else None
        if row['method']=='ETO':
            for key,saved in (('ergodic_metric','ergodicity'),('detection_probability','detection_probability_tf'),('conditional_mean_t_find','weighted_mean_t_find_tf')):
                np.testing.assert_allclose(row[key],data[saved][source],rtol=0,atol=1e-12)
        rows.append(row); firsts.append(first)
    write_csv(HERE/'A_results.csv',rows)
    write_json(HERE/'A_results.json',rows)
    np.savez_compressed(HERE/'A_first_seen.npz',first_seen=np.asarray(firsts))
    # 在启动B之前冻结每个φ的最小E选择，平局按sample_id，绝不看热启动结果。
    selections=[]
    for phi in np.unique(samples['phi_seed']):
        candidates=[(i,r) for i,r in enumerate(rows) if r['phi_seed']==phi and r['method']=='diffusion']
        assert len(candidates)==8 and all(r['ergodic_metric'] is not None and np.isfinite(r['ergodic_metric']) for _,r in candidates)
        selection_started=time.perf_counter()
        index,best=min(candidates,key=lambda pair:(pair[1]['ergodic_metric'],pair[1]['sample_id']))
        selection_seconds=time.perf_counter()-selection_started
        selections.append(dict(phi_seed=int(phi),sample_index=index,sample_id=best['sample_id'],sample_seed=best['sample_seed'],ergodic_metric=best['ergodic_metric'],
            candidate_E=[r['ergodic_metric'] for _,r in candidates],selection_generation_seconds=sum(r['generation_seconds'] for _,r in candidates),
            selection_metric_seconds=sum(r['ergodic_evaluation_seconds'] for _,r in candidates)+selection_seconds))
    write_json(HERE/'B_selection.json',selections)
    write_json(HERE/'A_complete.json',dict(n=len(rows),eto_checks_passed=True,test_used=False))
    print('A evaluated; ETO metrics reproduced; B selections frozen.',flush=True)


def reconstruct(xy,tf):
    # 与旧评测相同的离散方式；最后一个控制量不可识别，明确设为零。
    if not np.isfinite(xy).all() or not np.isfinite(tf) or tf<=0:
        raise ValueError('Cannot reconstruct nonfinite or nonpositive-tf initial guess; no fallback')
    dt=tf/len(xy)
    v=np.vstack((np.diff(xy,axis=0)/dt,np.zeros(2)))
    u=np.vstack((np.diff(v,axis=0)/dt,np.zeros(2)))
    return v,u


def worker(phi,group):
    directory=HERE/'B_runs'/f'phi_{phi:03d}'/f'group_{group}'
    assert (directory/'started.json').exists() and not (directory/'result.json').exists()
    row=dict(phi_seed=phi,group=group,name=GROUPS[group],valid=False,solver_success=False,status='setup',attempt_count=1,error='')
    wall=time.perf_counter()
    try:
        from milestone_3 import planner
        from milestone_3.experiment import Environment
        from milestone_5_init_sensitivity.common import replace_positions,node_distance
        data=load(HERE/'train_val.npz'); samples=load(HERE/'A_samples.npz')
        protocol=json.loads((HERE/'PROTOCOL.json').read_text())
        source=int(np.flatnonzero((data['phi_seed']==phi)&(data['split']=='val'))[0])
        selection=next(r for r in json.loads((HERE/'B_selection.json').read_text()) if r['phi_seed']==phi)
        selected=None
        if group!=1:
            method='diffusion' if group in (2,3,4) else ('regression' if group in (5,6) else 'nearest_neighbor')
            sid=selection['sample_id'] if group==4 else 0
            selected=int(np.flatnonzero((samples['phi_seed']==phi)&(samples['method']==method)&(samples['sample_id']==sid)).item())
            value=samples['values'][selected]
            row.update(sample_id=sid,sample_seed=int(samples['sample_seed'][selected]),
                initial_source_row=int(samples['nearest_source_row'][selected]),
                initial_selection_seconds=float(selection['selection_metric_seconds'] if group==4 else 0.),
                initial_generation_seconds=float(selection['selection_generation_seconds'] if group==4 else samples['generation_seconds'][selected]))
        else:
            row.update(sample_id=None,sample_seed=None,initial_source_row=None,initial_generation_seconds=0.,initial_selection_seconds=0.)
        original_builder=planner.reference.build_erg_time_opt_solver
        original_minimize=planner.minimize
        captured={}; injections=[]; solve_calls=[]
        def builder(initial,args,*positional,**keywords):
            old={k:np.asarray(v).copy() for k,v in initial.items()}
            if selected is not None:
                xy=value[:100].reshape(protocol['nodes'],2)
                # M5原位置替换函数；完整注入新增部分只存在本文件。
                replace_positions(initial,xy,planner.jnp.array)
                if group in (3,4,6,8):
                    tf=float(value[100])
                    if group==8:
                        nearest=int(samples['nearest_local_row'][selected])
                        assert data['split'][nearest]=='train' and data['valid'][nearest]
                        v=data['velocities'][nearest].copy(); u=data['controls'][nearest].copy()
                        np.testing.assert_array_equal(xy,data['positions'][nearest])
                        assert tf==data['tf'][nearest]
                    else:
                        v,u=reconstruct(xy,tf)
                    initial.update(x=planner.jnp.array(np.column_stack((xy,v))),u=planner.jnp.array(u),tf=planner.jnp.array(tf))
                else:
                    for key in ('u','tf'): np.testing.assert_array_equal(initial[key],old[key])
                    np.testing.assert_array_equal(initial['x'][:,2:],old['x'][:,2:])
            else:
                # 默认组保持planner原始对象数值完全不变。
                for key in old: np.testing.assert_array_equal(initial[key],old[key])
            captured.update({k:np.asarray(v).copy() for k,v in initial.items()})
            np.savez_compressed(directory/'initial.npz',**captured)
            injections.append(True)
            return original_builder(initial,args,*positional,**keywords)
        def audited_minimize(*args,**kwargs):
            # 直接读取SLSQP收到的实际函数，包含phik覆盖后的全部额外约束。
            started=time.perf_counter()
            z=args[1]
            eq=np.asarray(kwargs['constraints'][0]['fun'](z))
            ineq=np.asarray(kwargs['constraints'][1]['fun'](z))
            np.savez_compressed(directory/'initial_constraints.npz',equality=eq,inequality_scipy_ge_zero=ineq)
            row.update(initial_max_equality_residual=float(np.max(abs(eq))),initial_max_inequality_violation=float(max(0,-np.min(ineq))),
                initial_audit_seconds=time.perf_counter()-started,initial_tf=float(captured['tf']))
            solve_calls.append(True)
            started=time.perf_counter()
            try:
                return original_minimize(*args,**kwargs)
            finally:
                row['optimizer_seconds_excluding_audit']=time.perf_counter()-started
        row['status']='planner'
        started=time.perf_counter()
        with patch.object(planner.reference,'build_erg_time_opt_solver',builder),patch.object(planner,'minimize',audited_minimize):
            policy=planner.plan(data['grid_points'],data['phi_grid'][source].ravel(),protocol['gamma'],Environment(obstacles=()),
                                nodes=protocol['nodes'],maxiter=protocol['maxiter'])
        row['planner_call_seconds']=time.perf_counter()-started
        assert len(injections)==len(solve_calls)==1
        row.update(policy['diagnostics'])
        row.update(status='valid' if row['valid'] else 'invalid',tf=float(policy['tf']),
            initial_to_final_mean_node_distance=node_distance(captured['x'][:,:2],policy['states'][:,:2]),
            initial_to_final_max_node_distance=float(np.linalg.norm(captured['x'][:,:2]-policy['states'][:,:2],axis=1).max()),
            initial_to_final_abs_tf_difference=abs(float(captured['tf'])-policy['tf']))
        row['planning_seconds_excluding_audit']=row['planning_seconds_including_compile']-row['initial_audit_seconds']
        row['generation_plus_planning_seconds']=row['initial_generation_seconds']+row['initial_selection_seconds']+row['planning_seconds_excluding_audit']
        np.savez_compressed(directory/'trajectory.npz',states=policy['states'],controls=policy['controls'],tf=policy['tf'])
        # 无效但可回放的轨迹也评测，后续统计保留valid标签。
        metrics,first=evaluator(data)(np.r_[policy['states'][:,:2].ravel(),policy['tf']],source)
        row.update(detection_probability=metrics['detection_probability'],conditional_mean_t_find=metrics['conditional_mean_t_find'],
                   detection_evaluated=metrics['detection_evaluated'],evaluation_error=metrics['evaluation_error'])
        np.savez_compressed(directory/'first_seen.npz',first_seen=first)
        row['status']='valid' if row['valid'] else 'invalid'
    except Exception:
        row.update(valid=False,status=row['status']+'_exception',error=traceback.format_exc())
    finally:
        row['worker_seconds']=time.perf_counter()-wall
        write_json(directory/'result.json',row)
    print(json.dumps({k:row.get(k) for k in ('phi_seed','group','status','iterations','tf','worker_seconds')},ensure_ascii=False),flush=True)


def run_B():
    # 独立进程串行求解；已开始未完成的尝试记为中断，绝不重跑。
    import fcntl
    lock=(HERE/'B.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=json.loads((HERE/'PROTOCOL.json').read_text())
    assert (HERE/'A_complete.json').exists()
    started=time.perf_counter()
    rows=[]
    for job in protocol['jobs']:
        directory=HERE/'B_runs'/f'phi_{job["phi_seed"]:03d}'/f'group_{job["group"]}'
        result=directory/'result.json'
        if directory.exists():
            if not result.exists():
                write_json(result,dict(**job,valid=False,solver_success=False,status='interrupted',attempt_count=1,error='Started without result; not retried'))
        else:
            directory.mkdir(parents=True)
            write_json(directory/'started.json',dict(**job,pid=os.getpid(),unix_time=time.time(),attempt_count=1))
            with (directory/'worker.log').open('w') as log:
                process=subprocess.run([ERG,'-B',str(Path(__file__).resolve()),'worker',str(job['phi_seed']),str(job['group'])],
                    cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT)
            if not result.exists():
                write_json(result,dict(**job,valid=False,solver_success=False,status='process_failed',attempt_count=1,error=f'Worker exit {process.returncode}; no retry'))
        row=json.loads(result.read_text()); row['order']=job['order']; rows.append(row)
        write_csv(HERE/'B_progress.csv',rows)
        write_json(HERE/'progress.json',dict(completed=len(rows),total=160,valid=sum(r['valid'] for r in rows),last_job=job,elapsed_seconds=time.perf_counter()-started))
        print(f"{len(rows)}/160 phi={job['phi_seed']} group={job['group']} status={row['status']} iterations={row.get('iterations')} tf={row.get('tf')}",flush=True)
    write_csv(HERE/'B_results.csv',rows)
    write_json(HERE/'B_results.json',rows)
    write_json(HERE/'B_complete.json',dict(n=len(rows),valid=sum(r['valid'] for r in rows),elapsed_seconds=time.perf_counter()-started,test_used=False))
    assert inventory()==json.loads((HERE/'protected_before.json').read_text())
    write_json(HERE/'integrity.json',dict(protected_unchanged=True,test_used=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','evaluate','run','worker'])
    parser.add_argument('worker_args',nargs='*',type=int)
    args=parser.parse_args()
    if args.command=='prepare': prepare()
    elif args.command=='evaluate': evaluate_A()
    elif args.command=='run': run_B()
    else: worker(*args.worker_args)
