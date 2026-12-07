"""回归常量维消融：仅重新训练一个95维回归模型，复用M9及guidance评测。"""
import os
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
M9=HERE.parent
ROOT=M9.parent
M7=ROOT/'milestone_7_diffusion_pilot'
GUIDE=M9/'guidance'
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
from dataclasses import asdict,replace
import hashlib
import json
import subprocess
import time
import traceback
import numpy as np

AI='/opt/miniconda3/envs/ai/bin/python'
ERG='/opt/miniconda3/envs/erg/bin/python'


def extract(path,name,scope,parent=None):
    # 函数按原AST复用，旧模块不执行初始化，不向旧目录写缓存。
    tree=ast.parse(path.read_text())
    body=tree.body if parent is None else next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==parent).body
    node=copy.deepcopy(next(n for n in body if isinstance(n,ast.FunctionDef) and n.name==name))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),scope)
    return scope[name]


write_json=extract(M7/'refine/experiment.py','write_json',dict(np=np,Path=Path,json=json))
write_csv=extract(M7/'refine/experiment.py','write_csv',dict(csv=csv,Path=Path))
stats=extract(M9/'pilot.py','stats',dict(np=np))
summarize_rows=extract(M9/'pilot.py','summarize_rows',dict(np=np,stats=stats))
smooth=extract(M7/'refine/analysis/run_analysis.py','smooth',{})
reconstruct=extract(M7/'refine/experiment.py','reconstruct',dict(np=np))
for name in ('penalty_gradient','gradient_step','project','save_samples','evaluate_folder','evaluate_post'):
    extract(GUIDE/'experiment.py',name,globals())
PROJECTION_MARGIN=json.loads((GUIDE/'PROTOCOL.json').read_text())['projection']['radius_margin']


def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def inventory():
    return {str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns]
        for directory in list(ROOT.glob('milestone_*'))+[ROOT/'external'] if directory.is_dir()
        for p in sorted(directory.rglob('*')) if p.is_file() and HERE not in p.parents}


def prepare():
    assert not (HERE/'PROTOCOL.json').exists()
    write_json(HERE/'protected_before.json',inventory())
    data=load(M9/'train_val.npz');val=load(GUIDE/'val_inputs.npz')
    assert set(data['split'])=={'train','val'} and set(val['split'])=={'val'}
    train=np.flatnonzero(data['split']=='train')
    assert len(train)==796 and data['valid'][train].all()
    constant=np.flatnonzero(np.ptp(data['targets'][train],axis=0)==0)
    old=json.loads((M9/'PROTOCOL.json').read_text())
    assert constant.tolist()==old['constant_dimensions']==[0,1,2,3,98,99]
    active=np.setdiff1d(np.arange(101),constant)
    norm=load(M9/'regression_scaling.npz')
    # 新旧使用同一份train拟合尺度，不重新选择尺度或裁剪规则。
    np.testing.assert_allclose(norm['c_mean'],data['phi_k'][train].mean(axis=0),rtol=0,atol=1e-12)
    np.testing.assert_allclose(norm['y_mean'],data['targets'][train].mean(axis=0),rtol=0,atol=1e-12)
    np.savez_compressed(HERE/'scaling.npz',**norm,constant_dimensions=constant,active_dimensions=active,
        known_physical=data['targets'][train[0],constant])
    np.savez_compressed(HERE/'val_inputs.npz',**val)
    guide=json.loads((GUIDE/'PROTOCOL.json').read_text())
    paths=[M9/'pilot.py',M9/'train_val.npz',M9/'regression_scaling.npz',M9/'regression.pt',M9/'PROTOCOL.json',
        M9/'val_samples.npz',M9/'val_results.json',GUIDE/'experiment.py',GUIDE/'PROTOCOL.json',
        GUIDE/'base/val_samples.npz',GUIDE/'base/val_results.json',GUIDE/'post/val_samples.npz',GUIDE/'post/val_results.json',
        M7/'pilot.py',M7/'refine/analysis/run_analysis.py',ROOT/'milestone_5_init_sensitivity/common.py']
    protocol=dict(environment=old['environment'],collision_disks=old['collision_disks'],
        constant_dimensions=constant,active_dimensions=active,known_physical=data['targets'][train[0],constant],
        config=old['original_M7_config'],updates=old['diffusion_spec']['updates'],
        regression_rng_seed=old['regression_rng_seed'],validation_every_updates=80,
        initialization='reconstruct M9 initial random stream (construct original diffusion then original regression, no training); retain hidden parameters and only 95 active output rows',
        change='remove 6 constant outputs from model and train/val loss; reconstruct constants exactly in physical units',
        model_output_dimensions=95,final_trajectory_dimensions=101,hidden_width=283,hidden_layers=3,
        train_rows=len(train),val_phi=20,test_used=False,selection='minimum active-coordinate val MSE, every 80 updates, earliest exact tie',
        other_training_settings='original M9 regression normalization, Adam lr=.001, batch64 replacement, 8000 updates, CPU two threads',
        regression_GD=guide['regression_GD'],projection=guide['projection'],smoothing=guide['smoothing'],
        time_scaling=guide['time_scaling'],no_projection_after_smoothing=True,
        evaluation='original M9 evaluator and guidance evaluate_folder/evaluate_post; no planner solve',
        comparisons='old/new raw, projection, GD100+projection, and each after original M7 smooth+time-scale; 20 paired val phi',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    write_json(HERE/'PROTOCOL.json',protocol)
    for name in ('base','post'):
        (HERE/name).mkdir()
        write_json(HERE/name/'PROTOCOL.json',protocol)
    print('Prepared 796 valid train trajectories, 20 val phi; fixed coordinates identified from train only.',flush=True)


def train_generate():
    import torch
    from torch import nn
    with (HERE/'training_started.json').open('x') as f:json.dump(dict(unix_time=time.time()),f)
    protocol=json.loads((HERE/'PROTOCOL.json').read_text());config=protocol['config']
    torch.set_num_threads(config['threads']);torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed'])
    data=load(M9/'train_val.npz');norm=load(HERE/'scaling.npz')
    train=np.flatnonzero(data['split']=='train');val=np.flatnonzero(data['split']=='val')
    active=norm['active_dimensions'];constant=norm['constant_dimensions']
    scope=dict(np=np,torch=torch,nn=nn,LAYERS=config['hidden_layers'])
    mlp=extract(M7/'pilot.py','mlp',scope,parent='train_models')
    # 复现旧回归初始化前的随机数消耗；这个临时diffusion仅构造，不训练、不采样。
    unused=mlp(101+config['time_embedding_dim']+64,config['diffusion_width'])
    del unused
    model=mlp(64,config['regression_width'])
    old_initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    old_head=model[-1]
    # 输出头确实只有95个神经元；常量坐标没有参数、预测或损失项。
    new_head=nn.Linear(old_head.in_features,len(active))
    with torch.no_grad():
        new_head.weight.copy_(old_head.weight[active]);new_head.bias.copy_(old_head.bias[active])
    model[-1]=new_head
    for key,value in model.state_dict().items():
        expected=old_initial[key][active] if key in ('6.weight','6.bias') else old_initial[key]
        assert torch.equal(value,expected)
    write_json(HERE/'initialization.json',dict(shared_initial_weights_exact=True,
        old_parameters=sum(x.numel() for x in old_initial.values()),new_parameters=sum(p.numel() for p in model.parameters()),
        hidden_architecture_unchanged=True,output_dimensions=len(active)))
    c=torch.tensor((data['phi_k']-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
    target=torch.tensor(((data['targets']-norm['y_mean'])/norm['y_std'])[:,active],dtype=torch.float32)
    train_ids=torch.tensor(train);val_ids=torch.tensor(val)
    rng=torch.Generator().manual_seed(protocol['regression_rng_seed'])
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    curves=[];losses=[];best=float('inf');selected_update=None
    started=time.perf_counter()
    for update in range(1,protocol['updates']+1):
        # 使用与原M9回归相同的batch随机流；全部有效train等权、有放回抽样。
        ids=train_ids[torch.randint(len(train),(config['batch_size'],),generator=rng)]
        model.train()
        loss=(model(c[ids])-target[ids]).square().mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        losses.append(float(loss.detach()))
        if update%protocol['validation_every_updates']==0:
            model.eval()
            with torch.inference_mode():val_loss=float((model(c[val_ids])-target[val_ids]).square().mean())
            if val_loss<best:
                best=val_loss;selected_update=update;torch.save(model.state_dict(),HERE/'regression.pt')
            curves.append(dict(update=update,train_loss=float(np.mean(losses)),val_loss=val_loss));losses=[]
        if update%1000==0:print(f'Fixed-constant regression: {update}/{protocol["updates"]}',flush=True)
    elapsed=time.perf_counter()-started
    torch.save(model.state_dict(),HERE/'regression_last.pt')
    write_csv(HERE/'training_curve.csv',curves)
    write_json(HERE/'training_runtime.json',dict(seconds=elapsed,selected_update=selected_update,updates=protocol['updates'],
        train_rows=len(train),val_rows=len(val),train_runs=1,torch_version=torch.__version__,device='cpu',threads=config['threads']))
    model.load_state_dict(torch.load(HERE/'regression.pt',weights_only=True));model.eval()
    val_inputs=load(HERE/'val_inputs.npz')
    center=np.asarray(protocol['collision_disks'][0][:2]);radius=protocol['collision_disks'][0][2]
    records=[];values=[];traces=[]
    def record(y,phi,source,setting,seconds,postseconds=0.,moved=0,zeros=0,method='regression',sid=0):
        records.append(dict(phi_seed=int(phi),source=source,method=method,sample_id=sid,
            sample_seed=int(config['seed']+10000+int(phi)*8+sid) if method!='ETO' else -1,
            setting=setting,generation_seconds=seconds,postprocessing_seconds=postseconds,
            projection_moved_nodes=moved,center_cases=zeros))
        values.append(y)
    for phi in np.unique(data['phi_seed'][val]):
        i=int(val[np.flatnonzero(data['phi_seed'][val]==phi)[0]])
        source=int(np.flatnonzero(val_inputs['phi_seed']==phi)[0])
        condition=c[i:i+1]
        started=time.perf_counter()
        with torch.inference_mode():output=model(condition)[0].numpy().astype(float)
        y=np.empty(101);y[active]=output*norm['y_std'][active]+norm['y_mean'][active];y[constant]=norm['known_physical']
        generation_seconds=time.perf_counter()-started
        record(y,phi,source,'reg_raw',generation_seconds)
        started=time.perf_counter();p,moved,zeros=project(y,center,radius);seconds=time.perf_counter()-started
        record(p,phi,source,'reg_project',generation_seconds+seconds,seconds,moved,zeros)
        # 完全复用guidance的GD及投影；步数、步长没有重新调参。
        started=time.perf_counter();xy=torch.tensor(y[:100].reshape(50,2),dtype=torch.float64);zeros=0
        obstacle_center=torch.tensor(center,dtype=xy.dtype)
        for step in range(protocol['regression_GD']['steps']):
            xy,penalty,z=gradient_step(xy,protocol['regression_GD']['step_size'],obstacle_center,radius,constant[constant<100]);zeros+=z
            traces.append(dict(phi_seed=int(phi),step=step,loss_before=penalty,center_cases=z))
        corrected=y.copy();corrected[:100]=xy.numpy().reshape(-1)
        p,moved,z=project(corrected,center,radius);seconds=time.perf_counter()-started
        record(p,phi,source,'reg_gd100_project',generation_seconds+seconds,seconds,moved,zeros+z)
        for j in np.flatnonzero(val_inputs['phi_seed']==phi):
            v=np.r_[val_inputs['positions'][j].reshape(-1),val_inputs['tf'][j]]
            record(v,phi,int(j),'ETO',float(val_inputs['planning_seconds_including_compile'][j]),method='ETO',sid=int(val_inputs['init_id'][j]))
    assert len(records)==160
    save_samples(HERE/'base/val_samples.npz',records,values)
    write_csv(HERE/'generation.csv',records);write_csv(HERE/'GD_trace.csv',traces)
    write_json(HERE/'training_complete.json',dict(train_runs=1,new_predictions=20,base_rows=len(records),test_used=False))


def evaluate_base():evaluate_folder(HERE/'base')


def postprocess():
    # 与原guidance相同的三个回归设置，全部做平滑与缩放，不挑选较好设置。
    samples=load(HERE/'base/val_samples.npz')
    records=[];values=[];ratios=[]
    for i,y in enumerate(samples['values']):
        if samples['method'][i]!='regression':continue
        started=time.perf_counter();xy=smooth(y[:100].reshape(50,2));tf=float(y[100])
        v,u=reconstruct(xy,tf)
        factor=max(1.,float(np.linalg.norm(v,axis=1).max()),float(np.sqrt(abs(u[:-1]).max())))
        tf_new=tf*factor;v,u=reconstruct(xy,tf_new)
        assert np.linalg.norm(v,axis=1).max()<=1+1e-12 and abs(u[:-1]).max()<=1+1e-12
        seconds=time.perf_counter()-started
        phi=int(samples['phi_seed'][i]);refs=np.flatnonzero((samples['phi_seed']==phi)&(samples['method']=='ETO'))
        assert len(refs)==5
        eto=samples['values'][refs,100]
        r={k:samples[k][i].item() for k in samples if k!='values'}
        r.update(setting=r['setting']+'_smooth_scale',base_setting=str(samples['setting'][i]),base_row=i,
            scale_factor=factor,original_tf=tf,ETO_tf_mean=float(eto.mean()),ETO_tf_min=float(eto.min()),
            ratio_to_ETO_mean=float(tf_new/eto.mean()),ratio_to_ETO_min=float(tf_new/eto.min()),
            generation_seconds=r['generation_seconds']+seconds,postprocessing_seconds=r['postprocessing_seconds']+seconds,
            smoothing_scaling_seconds=seconds,max_position_change=float(np.linalg.norm(xy-y[:100].reshape(50,2),axis=1).max()))
        records.append(r);values.append(np.r_[xy.reshape(-1),tf_new])
        for j,t in zip(refs,eto):ratios.append(dict(setting=r['setting'],phi_seed=phi,ETO_init_id=int(samples['sample_id'][j]),ratio=float(tf_new/t)))
    assert len(records)==60
    save_samples(HERE/'post/val_samples.npz',records,values)
    write_csv(HERE/'post/ratios_each_ETO.csv',ratios)
    write_json(HERE/'postprocess_complete.json',dict(rows=len(records),projection_after_smoothing=False))


def verify():
    norm=load(HERE/'scaling.npz');constant=norm['constant_dimensions']
    data=load(HERE/'val_inputs.npz')
    assert set(data['split'])=={'val'} and len(data['phi_seed'])==100
    for phase,count in (('base',160),('post',60)):
        samples=load(HERE/phase/'val_samples.npz');rows=json.loads((HERE/phase/'val_results.json').read_text())
        assert len(rows)==len(samples['values'])==count
        for i,r in enumerate(rows):
            assert not r['evaluation_error']
            if r['method']=='regression':
                np.testing.assert_array_equal(samples['values'][i,constant],norm['known_physical'])
                assert r['start_error']==r['end_error']==r['initial_velocity_max_error']==0.
                assert not r['endpoint_fail'] and not r['initial_velocity_fail']
            if phase=='post':assert r['speed_acceleration_pass']
            if r['method']=='ETO':assert r['physical_pass'] and r['qualified_tolerance']
    # 比较所用的旧raw确实是M9原回归，旧guidance原样引用而非另一个checkpoint。
    oldM9=json.loads((M9/'val_results.json').read_text());oldguide=json.loads((GUIDE/'base/val_results.json').read_text())
    for r in oldguide:
        if r['setting']!='reg_raw':continue
        old=next(a for a in oldM9 if a['method']=='regression' and a['phi_seed']==r['phi_seed'])
        for key in ('ergodic_metric','detection_probability','conditional_mean_t_find'):
            assert old[key]==r[key]
    before=json.loads((HERE/'protected_before.json').read_text());after=inventory()
    changed=[k for k in set(before)|set(after) if before.get(k)!=after.get(k)]
    protocol=json.loads((HERE/'PROTOCOL.json').read_text())
    for path,expected in protocol['source_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
    write_json(HERE/'verification.json',dict(train_runs=1,test_used=False,old_files_unchanged=not changed,changed_paths=changed,
        model_outputs=95,constant_dimensions_exact_all_variants=True,endpoints_and_initial_velocity_exact=True,
        ETO_reference_metrics_reproduced=True,post_speed_acceleration_pass=True,old_M9_guidance_baselines_match=True))
    assert not changed
    print('Verified 95 model outputs; fixed coordinates and initial velocity exact in all variants; old files unchanged.',flush=True)


def run():
    started=time.perf_counter()
    with (HERE/'run_started.json').open('x') as f:json.dump(dict(unix_time=time.time(),pid=os.getpid()),f)
    for phase,python in (('prepare',ERG),('train_generate',AI),('evaluate_base',ERG),('postprocess',ERG),('evaluate_post',ERG),('report',ERG),('verify',ERG)):
        print('PHASE '+phase,flush=True)
        subprocess.run([python,'-B',str(Path(__file__).resolve()),'--phase',phase],cwd=ROOT,check=True)
    write_json(HERE/'COMPLETE.json',dict(wall_seconds=time.perf_counter()-started,train_runs=1,train_rows=796,val_phi=20,test_used=False,
        old_files_unchanged=True,new_regression_evaluation_rows=120,ETO_reference_rows=100))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',required=True,
        choices=['run','prepare','train_generate','evaluate_base','postprocess','evaluate_post','report','verify'])
    phase=parser.parse_args().phase
    if phase=='report':
        from report import report
        report()
    else:globals()[phase]()
