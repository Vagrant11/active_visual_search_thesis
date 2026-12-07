"""M12：M10 train/val 上复用 M9 修复版训练和评测，禁止读取 test 轨迹。"""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M7 = ROOT/'milestone_7_diffusion_pilot'
M9 = ROOT/'milestone_9_diffusion_obstacle'
M10 = ROOT/'milestone_10_dataset_rich'
GUIDE = M9/'guidance'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE/'.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(HERE/'.cache')
os.environ['MPLBACKEND'] = 'Agg'
import argparse
import ast
import copy
import csv
from dataclasses import asdict, replace
import hashlib
import json
import subprocess
import time
import traceback
import numpy as np

AI = '/opt/miniconda3/envs/ai/bin/python'
ERG = '/opt/miniconda3/envs/erg/bin/python'
METHODS = ('diffusion','diffusion_guided','regression','nearest_neighbor','ETO')


def extract(path, name, scope, parent=None):
    tree = ast.parse(path.read_text())
    body = tree.body if parent is None else next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == parent).body
    node = copy.deepcopy(next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),scope)
    return scope[name]


write_json = extract(M7/'refine/experiment.py','write_json',dict(np=np,Path=Path,json=json))
write_csv = extract(M7/'refine/experiment.py','write_csv',dict(csv=csv,Path=Path))
stats = extract(M9/'pilot.py','stats',dict(np=np))
summarize_rows = extract(M9/'pilot.py','summarize_rows',dict(np=np,stats=stats))
for name in ('penalty_gradient','gradient_step','instrument_sampler'):
    extract(GUIDE/'experiment.py',name,globals())


def load(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}


def inventory():
    return {str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns]
        for directory in list(ROOT.glob('milestone_*'))+[ROOT/'external'] if directory.is_dir() and directory != HERE
        for p in directory.rglob('*') if p.is_file()}


def prepare():
    assert not (HERE/'PROTOCOL.json').exists()
    write_json(HERE/'protected_before.json',inventory())
    assert json.loads((M10/'full/COMPLETE.json').read_text())['completed'] == 1800
    config = json.loads((M10/'config.json').read_text())
    arrays, rows, paths = [], [], []
    # 只通过冻结split枚举train/val目录；不打开全量dataset.npz或任何test轨迹。
    for seed, split in enumerate(config['split_by_phi']):
        if split not in ('train','val'): continue
        for init in range(config['n_initializations']):
            directory = M10/'attempts'/f'phi_{seed:03d}'/f'init_{init}'
            row = json.loads((directory/'row.json').read_text())
            assert row['split'] == split
            if split == 'train' and not row['valid']: continue
            arrays.append(load(directory/'arrays.npz')); rows.append(row)
            paths.append(str(directory.relative_to(ROOT)))
    data = {k:np.stack([a[k] for a in arrays]) for k in ('positions','velocities','controls','phi_k','phi_grid','center',
        'first_seen_grid','gaussian_count','component_centers','component_sigmas','component_weights')}
    for k in ('grid_points','free_mask','basis_k','basis_hk','initial_state','terminal_state'):
        assert all(np.array_equal(a[k],arrays[0][k]) for a in arrays)
        data[k] = arrays[0][k]
    for k in ('phi_seed','init_id','split','valid','tf','ergodicity','gamma','detection_probability_tf',
              'weighted_mean_t_find_tf','planning_seconds_including_compile'):
        data[k] = np.asarray([r[k] for r in rows])
    data['artifact_directory'] = np.asarray(paths)
    data['targets'] = np.column_stack((data['positions'].reshape(len(rows),100),data['tf']))
    train, val = data['split']=='train', data['split']=='val'
    assert train.sum()==1434 and val.sum()==180 and data['valid'].all()
    assert len(np.unique(data['phi_seed'][train]))==480 and len(np.unique(data['phi_seed'][val]))==60
    constant = np.flatnonzero(np.ptp(data['targets'][train],axis=0)==0)
    assert constant.tolist()==[0,1,2,3,98,99]
    np.savez_compressed(HERE/'train_val.npz',**data)
    write_csv(HERE/'data_manifest.csv',[dict(local_row=i,phi_seed=r['phi_seed'],init_id=r['init_id'],
        split=r['split'],gaussian_count=r['gaussian_count'],valid=r['valid'],artifact_directory=paths[i]) for i,r in enumerate(rows)])
    old = json.loads((M9/'PROTOCOL.json').read_text())
    plot_seeds = {str(k):np.unique(data['phi_seed'][val & (data['gaussian_count']==k)])[:2].tolist() for k in (1,2,3)}
    sources = [M9/'pilot.py',GUIDE/'experiment.py',M9/'regression_fixed_constants/experiment.py',
        M7/'pilot.py',M7/'debug/ablate.py',M7/'formal/schedule.npz',M10/'config.json',
        ROOT/'milestone_3/planner.py',ROOT/'milestone_4/analyze_pilot.py',ROOT/'milestone_5_init_sensitivity/common.py']
    protocol = dict(train_rows=int(train.sum()),train_phi=480,val_rows=int(val.sum()),val_phi=60,
        val_phi_by_gaussian_count={str(k):len(np.unique(data['phi_seed'][val & (data['gaussian_count']==k)])) for k in (1,2,3)},
        test_used=False,no_test_artifact_opened=True,original_M7_config=old['original_M7_config'],diffusion_spec=old['diffusion_spec'],
        diffusion_rng_seed=old['diffusion_rng_seed'],regression_rng_seed=old['regression_rng_seed'],
        constant_dimensions=constant,regression_output_dimensions=101-len(constant),
        regression_scaling='M9 fixed-constant regression: train-only per-dimension zscore, floor 1e-3; 95 active outputs',
        checkpoint_rule='both final update 8000; no val checkpoint selection, no EMA, no retries',
        checkpoint_difference_vs_M9_regression='M9 selected minimum val MSE; M12 final update per no-selection instruction',
        guidance=dict(eta=.5,projection=False,implementation='original M9 instrument_sampler, one gradient step per reverse step'),
        paired_sampling='seed=20261009+10000+phi_seed*8+sample_id; same seed for guided/unguided; all 8 retained',
        nearest='raw 64-dimensional Fourier Euclidean distance among all valid train rows; first row breaks ties',
        distance_comparison='M10 60 val /480 train phi vs M8-M9 20 val /160 train phi; same raw coefficient basis',
        bootstrap=dict(seed=20261012,replicates=10000,unit='phi',NN_gap_comparison='unpaired between datasets',diffusion_vs_NN='paired within M10 val'),
        primary_gap_metrics=['ergodic_metric','detection_probability'],
        interpretation='95% descriptive bootstrap interval; no universal equivalence/causality claim; engineering feasibility reported separately',
        environment=config['environment'],collision_disks=config['collision_disks'],
        thresholds=[.05,.055,.06],dynamics='same M9 dt=tf/50; last velocity zero; last control unidentifiable',
        plot_phi_seeds_by_K=plot_seeds,plot_selection='first 2 val seeds per K, chosen before training; all samples shown',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    write_json(HERE/'PROTOCOL.json',protocol)
    nearest_distances(data)
    print(f'Prepared {train.sum()} valid train + {val.sum()} val ETO; K val counts {protocol["val_phi_by_gaussian_count"]}.',flush=True)


def nearest_distances(data):
    old = load(M9/'train_val.npz')
    assert set(old['split'])=={'train','val'}
    for k in ('basis_k','basis_hk'): np.testing.assert_array_equal(old[k],data[k])
    records = []
    for dataset, archive in (('M9_single_gaussian',old),('M12_rich',data)):
        train = np.flatnonzero(archive['split']=='train')
        for phi in np.unique(archive['phi_seed'][archive['split']=='val']):
            i = int(np.flatnonzero((archive['split']=='val') & (archive['phi_seed']==phi))[0])
            distance = np.linalg.norm(archive['phi_k'][train]-archive['phi_k'][i],axis=1)
            j = int(train[np.argmin(distance)])
            records.append(dict(dataset=dataset,phi_seed=int(phi),gaussian_count=int(archive['gaussian_count'][i]) if 'gaussian_count' in archive else 1,
                nearest_phi_seed=int(archive['phi_seed'][j]),nearest_init_id=int(archive['init_id'][j]),nearest_train_row=j,
                raw_fourier_l2=float(distance.min()),train_phi_count=len(np.unique(archive['phi_seed'][train]))))
    write_csv(HERE/'nearest_distances.csv',records);write_json(HERE/'nearest_distances.json',records)


def train():
    # 复用M9完整训练函数的训练部分；只删去旧生成尾部、改95维回归头和固定末次权重。
    text = (M9/'pilot.py').read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='train_and_generate')
    source = ast.get_source_segment(text,node).split('    # 原样复用第4项修复的DDPM')[0]
    def change(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source = source.replace(old,new)
    change("    c = torch.tensor((data['phi_k']-c_mean)/c_std, dtype=torch.float32)",
        """    # 与M9固定常量回归相同：删除常量输出头，复制其余初始权重。
    old_head = models['regression'][-1]
    new_head = nn.Linear(old_head.in_features, len(active))
    with torch.no_grad():
        new_head.weight.copy_(old_head.weight[active]); new_head.bias.copy_(old_head.bias[active])
    models['regression'][-1] = new_head
    c = torch.tensor((data['phi_k']-c_mean)/c_std, dtype=torch.float32)""")
    change('(model(c[ids])-reg_clean[ids])','(model(c[ids])-reg_clean[ids][:, active])')
    change('(model(c[val_ids])-reg_clean[val_ids])','(model(c[val_ids])-reg_clean[val_ids][:, active])')
    change("                        if val_loss < best:\n                            best, selected_update = val_loss, update\n                            torch.save(model.state_dict(), HERE/'regression.pt')", "                        # val仅记录学习曲线，不选择checkpoint。")
    change("        if name == 'diffusion':\n            torch.save(model.state_dict(), HERE/'diffusion.pt')",
           "        torch.save(model.state_dict(), HERE/(name+'.pt'))")
    # 保存实际执行的复用源码，便于逐行审计；不会向旧目录写入。
    (HERE/'training_reused.py.txt').write_text(source+'\n')
    exec(compile(source,str(HERE/'training_reused.py.txt'),'exec'),globals())
    globals()['train_and_generate']()
    write_json(HERE/'models_complete.json',dict(train_runs_per_model=1,updates=8000,checkpoint='final',test_used=False))


def generate():
    import torch
    from torch import nn
    with (HERE/'generation_started.json').open('x') as f: json.dump(dict(unix_time=time.time()),f)
    protocol = json.loads((HERE/'PROTOCOL.json').read_text());config=protocol['original_M7_config']
    torch.set_num_threads(config['threads']);torch.use_deterministic_algorithms(True)
    data=load(HERE/'train_val.npz');norm=load(HERE/'diffusion_scaling.npz');reg_norm=load(HERE/'regression_scaling.npz')
    schedule=load(HERE/'schedule.npz');constant=norm['constant_dimensions'];active=np.setdiff1d(np.arange(101),constant)
    scope=dict(np=np,torch=torch,nn=nn,TIME_DIM=config['time_embedding_dim'],LAYERS=config['hidden_layers'])
    for name in ('mlp','time_embedding'): extract(M7/'pilot.py',name,scope,parent='train_models')
    scope.update(beta=torch.tensor(schedule['beta']),alpha=1-torch.tensor(schedule['beta']),
        alpha_bar=torch.tensor(schedule['alpha_bar']),posterior_variance=torch.tensor(schedule['posterior_variance']))
    diffusion=scope['mlp'](101+config['time_embedding_dim']+64,config['diffusion_width'])
    diffusion.load_state_dict(torch.load(HERE/'diffusion.pt',weights_only=True));diffusion.eval()
    for parameter in diffusion.parameters(): parameter.requires_grad_(False)
    regression=scope['mlp'](64,config['regression_width']);regression[-1]=nn.Linear(regression[-1].in_features,len(active))
    regression.load_state_dict(torch.load(HERE/'regression.pt',weights_only=True));regression.eval()
    raw_sampler=extract(M7/'debug/ablate.py','sampler',dict(np=np))(
        torch,scope,diffusion,protocol['diffusion_spec'],norm,norm['lower_physical'],norm['upper_physical'],constant,norm['known_physical'])
    traces=[]
    guided=instrument_sampler(scope,diffusion,protocol['diffusion_spec'],norm,constant,norm['known_physical'],.5,traces)
    train=np.flatnonzero(data['split']=='train');val=np.flatnonzero(data['split']=='val')
    records,values,trace_records=[],[],[]
    def record(y,phi,source,method,sid,seed,seconds,nearest=-1):
        records.append(dict(phi_seed=int(phi),gaussian_count=int(data['gaussian_count'][source]),source=int(source),method=method,
            sample_id=sid,sample_seed=seed,generation_seconds=seconds,nearest_train_row=nearest))
        values.append(y)
    for phi in np.unique(data['phi_seed'][val]):
        source=int(val[np.flatnonzero(data['phi_seed'][val]==phi)[0]])
        condition=torch.tensor((data['phi_k'][source:source+1]-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
        for sid in range(8):
            seed=config['seed']+10000+int(phi)*8+sid
            for method,sampler in (('diffusion',raw_sampler),('diffusion_guided',guided)):
                traces.clear();started=time.perf_counter()
                with torch.no_grad(): y=sampler(condition,seed)
                seconds=time.perf_counter()-started
                np.testing.assert_array_equal(y[constant],norm['known_physical'])
                record(y,phi,source,method,sid,seed,seconds)
                if method=='diffusion_guided':
                    assert len(traces)==config['steps']
                    trace_records.extend(dict(phi_seed=int(phi),sample_id=sid,**t) for t in traces)
        started=time.perf_counter()
        with torch.no_grad(): prediction=regression(condition)[0].numpy().astype(float)
        y=np.empty(101);y[active]=prediction*reg_norm['y_std'][active]+reg_norm['y_mean'][active];y[constant]=norm['known_physical']
        record(y,phi,source,'regression',0,-1,time.perf_counter()-started)
        started=time.perf_counter()
        distance=np.sum((data['phi_k'][train]-data['phi_k'][source])**2,axis=1)
        nearest=int(train[np.argmin(distance)])
        y=data['targets'][nearest].copy()
        record(y,phi,source,'nearest_neighbor',0,-1,time.perf_counter()-started,nearest)
        for j in val[data['phi_seed'][val]==phi]:
            record(data['targets'][j].copy(),phi,int(j),'ETO',int(data['init_id'][j]),-1,float(data['planning_seconds_including_compile'][j]))
        print(f'Generated all paired samples for val phi {phi}.',flush=True)
    assert len(records)==1260
    np.savez_compressed(HERE/'val_samples.npz',values=np.asarray(values),**{k:np.asarray([r[k] for r in records]) for k in records[0]})
    write_csv(HERE/'generation.csv',records);write_csv(HERE/'guidance_trace.csv',trace_records)
    write_json(HERE/'generation_complete.json',dict(rows=len(records),guided_rows=480,unguided_rows=480,test_used=False))


def evaluate():
    extract(M9/'pilot.py','evaluate',globals())()


def run():
    started=time.perf_counter();prepare()
    for phase,python in (('train',AI),('generate',AI),('evaluate',ERG),('report',ERG)):
        subprocess.run([python,'-u','-B',str(HERE/'experiment.py'),'--phase',phase],cwd=ROOT,check=True)
    before=json.loads((HERE/'protected_before.json').read_text());after=inventory()
    changed=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
    assert not changed,changed
    write_json(HERE/'verification.json',dict(old_files_unchanged=True,protected_file_count=len(before),test_used=False,
        total_seconds=time.perf_counter()-started,train_runs_per_model=1))
    write_json(HERE/'COMPLETE.json',dict(seconds=time.perf_counter()-started,test_used=False))


def verify():
    # 只审计已保存模型/结果；也可在报告入口恢复后完成收尾，禁止重新训练或采样。
    for name in ('models_complete.json','generation_complete.json','evaluation_complete.json','evaluation_checks.json','REPORT.md'):
        assert (HERE/name).exists(), name
    checks=json.loads((HERE/'evaluation_checks.json').read_text())
    assert checks['rows']==1260 and checks['test_used'] is False
    runtime=json.loads((HERE/'training_runtime.json').read_text())
    assert all(r['updates']==r['selected_update']==8000 for r in runtime['methods'].values())
    data=load(HERE/'train_val.npz');train=data['split']=='train'
    assert set(data['split'])=={'train','val'}
    norm=load(HERE/'diffusion_scaling.npz');reg=load(HERE/'regression_scaling.npz')
    np.testing.assert_allclose(norm['c_mean'],data['phi_k'][train].mean(axis=0),rtol=0,atol=1e-12)
    np.testing.assert_allclose(norm['c_std'],np.maximum(data['phi_k'][train].std(axis=0),1e-3),rtol=0,atol=1e-12)
    assert norm['lower_physical'][-1]==data['tf'][train].min() and norm['upper_physical'][-1]==data['tf'][train].max()
    np.testing.assert_allclose(reg['y_mean'],data['targets'][train].mean(axis=0),rtol=0,atol=1e-12)
    before=json.loads((HERE/'protected_before.json').read_text());after=inventory()
    changed=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
    assert not changed,changed
    write_json(HERE/'verification.json',dict(old_files_unchanged=True,protected_file_count=len(before),test_used=False,
        train_runs_per_model=1,train_only_scaling_verified=True,final_update=8000,
        report_entry_recovered_without_training_or_sampling_retry=True,**{k:v for k,v in checks.items() if k!='test_used'}))
    write_json(HERE/'COMPLETE.json',dict(test_used=False,rows=1260,unix_time=time.time(),old_files_unchanged=True))
    print('COMPLETE: 1260 rows, no test, old files unchanged, no training/sampling retries.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','train','generate','evaluate','report','verify'],default='all')
    args=parser.parse_args()
    if args.phase=='all': run()
    elif args.phase=='train': train()
    elif args.phase=='generate': generate()
    elif args.phase=='evaluate': evaluate()
    elif args.phase=='verify': verify()
    else:
        from report import report
        report()
