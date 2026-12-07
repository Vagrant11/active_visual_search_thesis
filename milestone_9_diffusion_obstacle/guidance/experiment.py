"""M9固定权重的采样引导与回归事后修正；只读旧文件，仅使用val。"""
import os
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
M9=HERE.parent
ROOT=M9.parent
M7=ROOT/'milestone_7_diffusion_pilot'
M8=ROOT/'milestone_8_dataset_obstacle'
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
from dataclasses import replace, asdict
import hashlib
import itertools
import json
import subprocess
import time
import traceback
import numpy as np

AI='/opt/miniconda3/envs/ai/bin/python'
ERG='/opt/miniconda3/envs/erg/bin/python'
STRENGTHS=(0.,.05,.2,.5)
REG_STEPS=100
REG_STEP_SIZE=.2
PROJECTION_MARGIN=1e-6


def extract(path,name,scope,parent=None):
    # 提取旧函数原AST，避免导入时改变旧目录的缓存路径。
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


def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def inventory():
    # 对旧结果仅stat；guidance/之外的文件都不能改变。
    return {str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns]
        for directory in list(ROOT.glob('milestone_*'))+[ROOT/'external'] if directory.is_dir()
        for p in sorted(directory.rglob('*')) if p.is_file() and HERE not in p.parents}


def group_name(eta,projected):
    return f'diff_eta{eta:g}_'+('project' if projected else 'raw')


def prepare():
    assert not (HERE/'PROTOCOL.json').exists()
    write_json(HERE/'protected_before.json',inventory())
    old=json.loads((M9/'PROTOCOL.json').read_text())
    samples=load(M9/'val_samples.npz')
    seeds=np.unique(samples['phi_seed'])
    assert len(seeds)==20
    # 只打开20个val φ的M8逐次结果，不加载含train/test轨迹的全量数据文件。
    arrays=[];records=[]
    for seed in seeds:
        for init in range(5):
            directory=M8/'attempts'/f'phi_{seed:03d}'/f'init_{init}'
            row=json.loads((directory/'row.json').read_text())
            assert row['split']=='val'
            arrays.append(load(directory/'arrays.npz'));records.append(row)
    data={k:np.stack([a[k] for a in arrays]) for k in ('phi_grid','phi_k','positions','velocities','controls','first_seen_grid')}
    for k in ('grid_points','free_mask','basis_k','basis_hk','initial_state','terminal_state'):
        assert all(np.array_equal(a[k],arrays[0][k]) for a in arrays)
        data[k]=arrays[0][k]
    for k in ('phi_seed','init_id','split','valid','tf','ergodicity','detection_probability_tf',
              'weighted_mean_t_find_tf','planning_seconds_including_compile'):
        data[k]=np.asarray([r[k] for r in records])
    assert len(records)==100 and data['valid'].all()
    np.savez_compressed(HERE/'val_inputs.npz',**data)
    paths=[M9/'diffusion.pt',M9/'diffusion_scaling.npz',M9/'schedule.npz',M9/'val_samples.npz',M9/'val_results.json',
        M9/'pilot.py',M7/'debug/ablate.py',M7/'refine/analysis/run_analysis.py',M7/'refine/experiment.py',
        ROOT/'milestone_3/experiment.py',ROOT/'milestone_3/planner.py',ROOT/'milestone_5_init_sensitivity/common.py']
    protocol=dict(environment=old['environment'],collision_disks=old['collision_disks'],
        constant_dimensions=old['constant_dimensions'],M7_config=old['original_M7_config'],diffusion_spec=old['diffusion_spec'],
        val_phi=seeds,only_val=True,test_used=False,retraining=False,weights=str(M9/'diffusion.pt'),
        strengths=STRENGTHS,steps_per_denoising_step=1,loss='sum(relu(radius-distance)^2), all 50 nodes and 49 midpoints; physical units',
        regression_GD=dict(steps=REG_STEPS,step_size=REG_STEP_SIZE,projection_after=True,
            preserve_original_constant_coordinates=True,repair_endpoints=False),
        projection=dict(radius_margin=PROJECTION_MARGIN,only_nodes=True,iterations=1,center_direction=[1.,0.]),
        center_gradient='if distance exactly zero, use deterministic +x outward descent, counted explicitly',
        guidance='detach physical clean positions, torch.autograd.grad, no network gradient; constant coordinates frozen; tf unchanged by gradient step',
        clipping='retain existing DDPM clipping; after guidance clamp positions to [0,1] and restore constant coordinates',
        pairing='same M9 seed for each phi/sample; eta0 must reproduce all 160 M9 samples bitwise',
        selection='eight diffusion settings only: minimum safety-circle violation rate at planner tolerance, maximum E<=.055 rate, minimum mean E; exact ties smaller eta then no projection',
        selection_split='val; no independent confirmation set',
        safety_circle_tolerance='max(0,r^2-min_segment_distance^2)>1e-6; strict geometry retained too',
        smoothing=dict(kernel=[.25,.5,.25],passes=1,preserved_nodes=[0,1,49],source='M7 smooth'),
        time_scaling='M7 s=max(1,max_speed,sqrt(max_abs_control_component)); dt=tf/50; final velocity zero; u49 unidentifiable',
        post_groups='selected diffusion setting plus regression raw/projection/GD+projection; no projection again after smoothing',
        ETO_tf_reference='mean of all 5 valid same-phi ETO tf; also save ratios to minimum and each ETO',
        plot_rule='all 20 phi; detail first 6 phi by seed, sample_id=0; no attractive-case selection',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    write_json(HERE/'PROTOCOL.json',protocol)
    for name in ('base','post'):
        (HERE/name).mkdir()
        write_json(HERE/name/'PROTOCOL.json',protocol)
    print('Frozen: 8 paired diffusion settings, regression 3 variants, 20 val phi; no training.',flush=True)


def penalty_gradient(xy,center,radius):
    # 对原单位位置直接自动微分；中点依赖相邻节点，链式法则自动各分配一半。
    import torch
    with torch.enable_grad():
        points=xy.detach().clone().requires_grad_(True)
        q=torch.cat((points,(points[:-1]+points[1:])/2),dim=0)
        distance=torch.linalg.vector_norm(q-center,dim=1)
        loss=torch.relu(radius-distance).square().sum()
        gradient=torch.autograd.grad(loss,points)[0]
        zeros=torch.nonzero(distance==0).flatten()
        # 欧氏距离在圆心不可微；autograd默认0，按已冻结规则补上+x向外的下降方向。
        for index in zeros.tolist():
            if index<len(points):gradient[index,0]-=2*radius
            else:
                j=index-len(points)
                gradient[j,0]-=radius;gradient[j+1,0]-=radius
        return gradient.detach(),float(loss.detach()),len(zeros)


def gradient_step(xy,eta,center,radius,frozen):
    gradient,loss,zero_count=penalty_gradient(xy,center,radius)
    gradient.reshape(-1)[frozen]=0
    new=(xy-eta*gradient).clamp(0,1)
    new.reshape(-1)[frozen]=xy.reshape(-1)[frozen]
    return new,loss,zero_count


def project(y,center,radius):
    # 单次径向投影只处理50个输出节点，不宣称相邻连接线段因此安全。
    value=y.copy();xy=value[:100].reshape(50,2)
    offsets=xy-center;dist=np.linalg.norm(offsets,axis=1)
    keep=dist<radius
    unit=np.zeros_like(offsets);unit[:,0]=1
    np.divide(offsets,dist[:,None],out=unit,where=dist[:,None]>0)
    xy[keep]=center+(radius+PROJECTION_MARGIN)*unit[keep]
    return value,int(keep.sum()),int(np.sum(keep&(dist==0)))


def gradient_checks(center,radius):
    import torch
    # 有限差分同时覆盖节点项和中点项，避开不可微点；这是数学实现核查，不采样模型。
    xy=np.array([[.32,.39],[.47,.46],[.55,.56],[.75,.71]],float)
    t=torch.tensor(xy,dtype=torch.float64);c=torch.tensor(center,dtype=torch.float64)
    grad,_,_=penalty_gradient(t,c,radius)
    def loss(a):
        q=np.vstack((a,(a[:-1]+a[1:])/2))
        return np.maximum(0,radius-np.linalg.norm(q-center,axis=1)).dot(np.maximum(0,radius-np.linalg.norm(q-center,axis=1)))
    fd=np.empty_like(xy);h=1e-6
    for i,j in np.ndindex(xy.shape):
        plus=xy.copy();minus=xy.copy();plus[i,j]+=h;minus[i,j]-=h
        fd[i,j]=(loss(plus)-loss(minus))/(2*h)
    error=float(abs(fd-grad.numpy()).max());assert error<1e-8
    singular=torch.tensor([center,center+[.3,.3]],dtype=torch.float64)
    after,_,zeros=gradient_step(singular,.2,c,radius,[])
    assert zeros==1 and after[0,0]>singular[0,0]
    write_json(HERE/'gradient_checks.json',dict(finite_difference_max_error=error,center_direction_checked=True))


def instrument_sampler(scope,model,spec,norm,constant,known,eta,trace):
    # 在旧sampler的后验均值计算前仅插入一处hook，其余DDPM系数、步数和随机调用不变。
    import torch
    center=torch.tensor(norm['y_mean'],dtype=torch.float32)
    scale=torch.tensor(norm['y_std'],dtype=torch.float32)
    disk=json.loads((HERE/'PROTOCOL.json').read_text())['collision_disks'][0]
    obstacle_center=torch.tensor(disk[:2],dtype=torch.float32);radius=disk[2]
    frozen=np.asarray(constant)[np.asarray(constant)<100]
    def correct(estimate,step):
        physical=estimate[0]*scale+center
        xy,loss,zeros=gradient_step(physical[:100].reshape(50,2),eta,obstacle_center,radius,frozen)
        updated=estimate.clone()
        updated[0,:100]=(xy.reshape(-1)-center[:100])/scale[:100]
        updated[:,constant]=estimate[:,constant]
        assert torch.equal(updated[:,100],estimate[:,100])
        trace.append(dict(step=int(step),loss_before=loss,center_cases=zeros))
        return updated
    path=M7/'debug/ablate.py'
    tree=ast.parse(path.read_text())
    node=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='sampler'))
    class Insert(ast.NodeTransformer):
        count=0
        def visit_Assign(self,n):
            if any(isinstance(t,ast.Name) and t.id=='mean' for t in n.targets):
                self.count+=1
                return ast.parse('if strength > 0:\n    estimate = correct(estimate, step)').body+[n]
            return n
    transform=Insert();node=transform.visit(node);assert transform.count==1
    namespace=dict(np=np,strength=eta,correct=correct)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),namespace)
    return namespace['sampler'](torch,scope,model,spec,norm,norm['lower_physical'],norm['upper_physical'],constant,known)


def save_samples(path,records,values):
    np.savez_compressed(path,values=np.asarray(values),**{k:np.asarray([r[k] for r in records]) for k in records[0]})


def generate():
    import torch
    from torch import nn
    protocol=json.loads((HERE/'PROTOCOL.json').read_text());config=protocol['M7_config']
    disk=protocol['collision_disks'][0];center=np.asarray(disk[:2]);radius=disk[2]
    gradient_checks(center,radius)
    with (HERE/'generation_started.json').open('x') as f:json.dump(dict(unix_time=time.time()),f)
    torch.set_num_threads(config['threads']);torch.use_deterministic_algorithms(True)
    data=load(HERE/'val_inputs.npz');old=load(M9/'val_samples.npz')
    norm=load(M9/'diffusion_scaling.npz');schedule=load(M9/'schedule.npz')
    constant=norm['constant_dimensions'];frozen=constant[constant<100]
    scope=dict(np=np,torch=torch,nn=nn,TIME_DIM=config['time_embedding_dim'],LAYERS=config['hidden_layers'])
    for name in ('mlp','time_embedding'):extract(M7/'pilot.py',name,scope,parent='train_models')
    scope.update(beta=torch.tensor(schedule['beta']),alpha=1-torch.tensor(schedule['beta']),
        alpha_bar=torch.tensor(schedule['alpha_bar']),posterior_variance=torch.tensor(schedule['posterior_variance']))
    model=scope['mlp'](101+config['time_embedding_dim']+64,config['diffusion_width'])
    model.load_state_dict(torch.load(M9/'diffusion.pt',weights_only=True));model.eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    records=[];values=[];trace_records=[];replay_errors=[]
    def record(y,phi,source,method,sid,seed,setting,eta,projected,seconds,post_seconds=0.,moved=0,zeros=0):
        records.append(dict(phi_seed=int(phi),source=source,method=method,sample_id=sid,sample_seed=seed,
            setting=setting,eta=eta,projected=projected,generation_seconds=seconds,postprocessing_seconds=post_seconds,
            projection_moved_nodes=moved,center_cases=zeros))
        values.append(y)
    for phi in np.unique(data['phi_seed']):
        source=int(np.flatnonzero(data['phi_seed']==phi)[0])
        condition=torch.tensor((data['phi_k'][source:source+1]-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
        for eta in STRENGTHS:
            for sid in range(8):
                old_i=int(np.flatnonzero((old['phi_seed']==phi)&(old['method']=='diffusion')&(old['sample_id']==sid)).item())
                seed=int(old['sample_seed'][old_i]);trace=[]
                sampler=instrument_sampler(scope,model,protocol['diffusion_spec'],norm,constant,norm['known_physical'],eta,trace)
                started=time.perf_counter()
                with torch.no_grad():y=sampler(condition,seed)
                elapsed=time.perf_counter()-started
                if eta==0:
                    np.testing.assert_array_equal(y,old['values'][old_i]);replay_errors.append(float(abs(y-old['values'][old_i]).max()))
                zeros=sum(t['center_cases'] for t in trace)
                record(y,phi,source,'diffusion',sid,seed,group_name(eta,False),eta,False,elapsed,zeros=zeros)
                started=time.perf_counter();projected,moved,pzero=project(y,center,radius);pseconds=time.perf_counter()-started
                record(projected,phi,source,'diffusion',sid,seed,group_name(eta,True),eta,True,elapsed+pseconds,pseconds,moved,zeros+pzero)
                trace_records.extend(dict(phi_seed=int(phi),sample_id=sid,eta=eta,**t) for t in trace)
        old_i=int(np.flatnonzero((old['phi_seed']==phi)&(old['method']=='regression')).item())
        original=old['values'][old_i].copy();original_seconds=float(old['generation_seconds'][old_i])
        seed=int(old['sample_seed'][old_i])
        record(original,phi,source,'regression',0,seed,'reg_raw',0.,False,original_seconds)
        started=time.perf_counter();p,moved,zeros=project(original,center,radius);elapsed=time.perf_counter()-started
        record(p,phi,source,'regression',0,seed,'reg_project',0.,True,original_seconds+elapsed,elapsed,moved,zeros)
        started=time.perf_counter();xy=torch.tensor(original[:100].reshape(50,2),dtype=torch.float64)
        c=torch.tensor(center,dtype=xy.dtype);zeros=0
        for step in range(REG_STEPS):
            xy,loss,z=gradient_step(xy,REG_STEP_SIZE,c,radius,frozen);zeros+=z
            trace_records.append(dict(phi_seed=int(phi),sample_id=0,eta=REG_STEP_SIZE,step=step,loss_before=loss,center_cases=z,method='regression'))
        y=original.copy();y[:100]=xy.numpy().reshape(-1)
        p,moved,z=project(y,center,radius);elapsed=time.perf_counter()-started
        assert p[100]==original[100]
        np.testing.assert_array_equal(p[frozen],original[frozen])
        record(p,phi,source,'regression',0,seed,'reg_gd100_project',REG_STEP_SIZE,True,original_seconds+elapsed,elapsed,moved,zeros+z)
        for i in np.flatnonzero(data['phi_seed']==phi):
            y=np.r_[data['positions'][i].reshape(-1),data['tf'][i]]
            record(y,phi,int(i),'ETO',int(data['init_id'][i]),-1,'ETO',0.,False,float(data['planning_seconds_including_compile'][i]))
        print(f'Generated phi {phi}: all settings retained.',flush=True)
    assert len(records)==1440 and len(replay_errors)==160
    assert all(p.grad is None for p in model.parameters())
    save_samples(HERE/'base/val_samples.npz',records,values)
    write_csv(HERE/'generation.csv',records);write_csv(HERE/'gradient_traces.csv',trace_records)
    write_json(HERE/'generation_complete.json',dict(rows=len(records),M9_control_bitwise_identical=True,
        control_samples=len(replay_errors),model_gradients_absent=True,test_used=False))


def evaluate_folder(folder):
    # 原样复用M9评测入口，唯一适配是输入位置与输出目录；其中调用原planner的E和原检测harness。
    scope=dict(HERE=folder,M7=M7,np=np,json=json,time=time,replace=replace,asdict=asdict,traceback=traceback,
        extract=extract,write_json=write_json,write_csv=write_csv,
        load=lambda path:load(HERE/'val_inputs.npz' if path.name=='train_val.npz' else path))
    extract(M9/'pilot.py','evaluate',scope)()
    rows=json.loads((folder/'val_results.json').read_text())
    radius=json.loads((HERE/'PROTOCOL.json').read_text())['collision_disks'][0][2]
    for r in rows:
        clearance=r['min_safety_circle_clearance']
        violation=max(0.,radius**2-(radius+clearance)**2) if clearance is not None else None
        r['safety_circle_violation_squared']=violation
        r['safety_circle_fail_planner_tolerance']=bool(violation is None or violation>1e-6)
        r['speed_acceleration_pass']=bool(r['finite'] and not(r['speed_fail'] or r['acceleration_fail']))
        r['physical_pass']=bool(r['finite'] and not(r['out_of_bounds_tolerance'] or r['endpoint_fail'] or r['dynamics_fail']
            or r['rectangle_collision'] or r['safety_circle_fail_planner_tolerance'] or r['evaluation_error']))
        r['physical_and_E055']=bool(r['physical_pass'] and r['E_le_055'])
        r['qualified_tolerance']=bool(r['physical_pass'] and r['E_le_050_tolerance'])
    write_json(folder/'val_results.json',rows);write_csv(folder/'val_results.csv',rows)
    assert not any(r['evaluation_error'] for r in rows)
    summaries=[]
    for setting in dict.fromkeys(r['setting'] for r in rows):
        chosen=[r for r in rows if r['setting']==setting]
        s=dict(setting=setting,**summarize_rows(chosen))
        for key in ('physical_pass','physical_and_E055','speed_acceleration_pass'):
            s[key+'_count']=sum(r[key] for r in chosen);s[key+'_rate']=s[key+'_count']/len(chosen)
        passed=[r for r in chosen if r['physical_pass']]
        s['E055_given_physical_pass_rate']=sum(r['E_le_055'] for r in passed)/len(passed) if passed else None
        summaries.append(s)
    write_json(folder/'summary.json',summaries);write_csv(folder/'summary.csv',summaries)
    return rows,summaries


def evaluate_base():
    rows,summaries=evaluate_folder(HERE/'base')
    candidates=[]
    for eta in STRENGTHS:
        for projected in (False,True):
            s=next(r for r in summaries if r['setting']==group_name(eta,projected))
            candidates.append(dict(eta=eta,projected=projected,setting=s['setting'],
                selection_key=[s['safety_circle_fail_planner_tolerance_rate'],-s['E_le_055_rate'],s['ergodic_metric_mean'],eta,int(projected)]))
    best=min(candidates,key=lambda r:r['selection_key'])
    write_json(HERE/'selection.json',dict(selected=best,candidates=candidates,selected_on='val',test_used=False,
        warning='descriptive val selection; these are not independent generalization results'))
    print('Selected on val: '+best['setting'],flush=True)


def postprocess():
    selected=json.loads((HERE/'selection.json').read_text())['selected']['setting']
    samples=load(HERE/'base/val_samples.npz')
    rows=json.loads((HERE/'base/val_results.json').read_text())
    groups=[selected,'reg_raw','reg_project','reg_gd100_project']
    records=[];values=[];ratios=[]
    for i,y in enumerate(samples['values']):
        if rows[i]['setting'] not in groups:continue
        started=time.perf_counter()
        xy=smooth(y[:100].reshape(50,2));tf=float(y[100])
        velocity,control=reconstruct(xy,tf)
        speed=float(np.linalg.norm(velocity,axis=1).max());accel=float(np.abs(control[:-1]).max())
        factor=max(1.,speed,np.sqrt(accel));tf_new=tf*factor
        v,u=reconstruct(xy,tf_new)
        assert np.linalg.norm(v,axis=1).max()<=1+1e-12 and abs(u[:-1]).max()<=1+1e-12
        post_seconds=time.perf_counter()-started
        reference=np.flatnonzero((samples['method']=='ETO')&(samples['phi_seed']==rows[i]['phi_seed']))
        assert len(reference)==5
        eto=samples['values'][reference,100]
        rec={k:samples[k][i].item() for k in samples if k!='values'}
        rec.update(setting=rows[i]['setting']+'_smooth_scale',base_setting=rows[i]['setting'],base_row=i,
            scale_factor=factor,original_tf=tf,ETO_tf_mean=float(eto.mean()),ETO_tf_min=float(eto.min()),
            ratio_to_ETO_mean=float(tf_new/eto.mean()),ratio_to_ETO_min=float(tf_new/eto.min()),
            generation_seconds=rows[i]['generation_seconds']+post_seconds,
            smoothing_scaling_seconds=post_seconds,postprocessing_seconds=rows[i]['postprocessing_seconds']+post_seconds,
            max_position_change=float(np.linalg.norm(xy-y[:100].reshape(50,2),axis=1).max()))
        records.append(rec);values.append(np.r_[xy.reshape(-1),tf_new])
        for j,t in zip(reference,eto):
            ratios.append(dict(setting=rec['setting'],phi_seed=rec['phi_seed'],sample_id=rec['sample_id'],
                ETO_init_id=int(samples['sample_id'][j]),ratio=float(tf_new/t)))
    assert len(records)==220
    save_samples(HERE/'post/val_samples.npz',records,values)
    write_csv(HERE/'post/ratios_each_ETO.csv',ratios)
    write_json(HERE/'postprocess_complete.json',dict(rows=len(records),groups=groups,smoothing='original M7 smooth',
        no_projection_after_smoothing=True,solver_calls=0))


def evaluate_post():
    rows,summaries=evaluate_folder(HERE/'post')
    # 比值同时报告全部轨迹、物理通过子集、物理通过且E<=.055子集；分母明确，空集写null。
    base=json.loads((HERE/'base/val_results.json').read_text())
    for s in summaries:
        chosen=[r for r in rows if r['setting']==s['setting']]
        for label,subset in (('all',chosen),('physical_pass',[r for r in chosen if r['physical_pass']]),
                             ('physical_E055',[r for r in chosen if r['physical_and_E055']])):
            for key in ('tf','ratio_to_ETO_mean','ratio_to_ETO_min'):
                s.update({label+'_'+key+'_'+k:v for k,v in stats([r[key] for r in subset]).items()})
        s['new_circle_violations_after_smoothing']=sum(r['safety_circle_fail_planner_tolerance'] and
            not base[r['base_row']]['safety_circle_fail_planner_tolerance'] for r in chosen)
    write_json(HERE/'post/summary.json',summaries);write_csv(HERE/'post/summary.csv',summaries)


def verify():
    protocol=json.loads((HERE/'PROTOCOL.json').read_text())
    data=load(HERE/'val_inputs.npz');samples=load(HERE/'base/val_samples.npz');post=load(HERE/'post/val_samples.npz')
    assert set(data['split'])=={'val'} and len(np.unique(data['phi_seed']))==20
    assert samples['values'].shape==(1440,101) and post['values'].shape==(220,101)
    old=load(M9/'val_samples.npz');norm=load(M9/'diffusion_scaling.npz')
    for i,y in enumerate(samples['values']):
        assert samples['phi_seed'][i] in data['phi_seed']
        if samples['method'][i]=='diffusion':
            np.testing.assert_array_equal(y[norm['constant_dimensions']],norm['known_physical'])
            if samples['setting'][i]=='diff_eta0_raw':
                j=int(np.flatnonzero((old['phi_seed']==samples['phi_seed'][i])&(old['sample_id']==samples['sample_id'][i])&(old['method']=='diffusion')).item())
                np.testing.assert_array_equal(y,old['values'][j]);assert samples['sample_seed'][i]==old['sample_seed'][j]
        if samples['projected'][i]:
            cx,cy,radius=protocol['collision_disks'][0]
            assert np.linalg.norm(y[:100].reshape(50,2)-[cx,cy],axis=1).min()>=radius-1e-12
    rows=json.loads((HERE/'base/val_results.json').read_text());postrows=json.loads((HERE/'post/val_results.json').read_text())
    oldrows=json.loads((M9/'val_results.json').read_text())
    for r in rows:
        if r['setting'] in ('diff_eta0_raw','reg_raw','ETO'):
            original=next(a for a in oldrows if a['phi_seed']==r['phi_seed'] and a['sample_id']==r['sample_id'] and a['method']==r['method'])
            for k in ('ergodic_metric','detection_probability','conditional_mean_t_find'):
                np.testing.assert_allclose(r[k],original[k],rtol=0,atol=1e-12)
    assert all(r['speed_acceleration_pass'] for r in postrows)
    assert all(not r['evaluation_error'] for r in rows+postrows)
    # 时间缩放不改变位置或Fourier度量；核对E的变化只能来自平滑，不来自tf变长。
    from milestone_3 import planner
    basis=planner.BasisFunc([len(np.unique(data['basis_k'][:,d])) for d in (0,1)])
    metric=planner.ErgodicMetric(basis)
    maximum_time_scaling_error=0.
    for i,r in enumerate(postrows):
        xy=post['values'][i,:100].reshape(50,2)
        original_tf=float(post['original_tf'][i])
        before=float(metric(planner.get_ck(planner.jnp.array(xy),basis,original_tf,original_tf/50),
            planner.jnp.array(data['phi_k'][r['source']])))
        maximum_time_scaling_error=max(maximum_time_scaling_error,abs(before-r['ergodic_metric']))
    assert maximum_time_scaling_error<1e-12
    for path,expected in protocol['source_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
    before=json.loads((HERE/'protected_before.json').read_text());after=inventory()
    changed=[k for k in set(before)|set(after) if before.get(k)!=after.get(k)]
    write_json(HERE/'verification.json',dict(only_val=True,test_used=False,model_unchanged=True,no_training=True,
        old_files_unchanged=not changed,changed_paths=changed,baseline_samples_bitwise_match=True,baseline_metrics_match=True,
        all_projected_nodes_outside=True,post_speed_acceleration_pass=True,E_time_scaling_max_error=maximum_time_scaling_error,
        base_rows=len(rows),post_rows=len(postrows)))
    assert not changed
    print('Verified all variants, exact baseline replay, post scaling, old-file integrity.',flush=True)


def run():
    started=time.perf_counter()
    assert not (HERE/'COMPLETE.json').exists(), 'Completed experiment is immutable'
    if not (HERE/'run_started.json').exists():
        with (HERE/'run_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),unix_time=time.time()),f)
    markers=dict(prepare='PROTOCOL.json',generate='generation_complete.json',evaluate_base='selection.json',
        postprocess='postprocess_complete.json',evaluate_post='post/summary.json',report='report_complete.json',verify='verification.json')
    for phase,python in (('prepare',ERG),('generate',AI),('evaluate_base',ERG),('postprocess',ERG),('evaluate_post',ERG),('report',ERG),('verify',ERG)):
        if (HERE/markers[phase]).exists():
            print('SKIP completed phase '+phase,flush=True)
            continue
        print('PHASE '+phase,flush=True)
        subprocess.run([python,'-B',str(Path(__file__).resolve()),'--phase',phase],check=True,cwd=ROOT)
    write_json(HERE/'COMPLETE.json',dict(wall_seconds=time.perf_counter()-started,training_runs=0,
        total_wall_seconds_including_setup_correction=time.time()-json.loads((HERE/'run_started.json').read_text())['unix_time'],
        val_phi=20,base_rows=1440,post_rows=220,test_used=False,old_files_unchanged=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',required=True,
        choices=['run','prepare','generate','evaluate_base','postprocess','evaluate_post','report','verify'])
    phase=parser.parse_args().phase
    if phase=='report':
        from report import report
        report()
    else:globals()[phase]()
