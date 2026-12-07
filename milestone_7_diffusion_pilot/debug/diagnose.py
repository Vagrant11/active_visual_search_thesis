"""只用 train/val 的顺序诊断；不修改 formal，不运行 test，不实施修复。"""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
M7 = HERE.parent
ROOT = M7.parent
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = str(HERE/'.cache/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(HERE/'.cache')
os.environ['MPLBACKEND'] = 'Agg'
import argparse
import ast
import copy
import csv
import hashlib
import json
import time
import numpy as np

FORMAL = M7/'formal'
DATA = ROOT/'milestone_6_dataset_pilot/full/dataset.npz'
SEED = 20261010


def write_json(path, value):
    def clean(x):
        if isinstance(x, dict):
            return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):
            return [clean(v) for v in x]
        if isinstance(x,np.ndarray):
            return clean(x.tolist())
        if isinstance(x,np.generic):
            return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x):
            return None
        return x
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def write_csv(path, rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def allowed_data(split='train'):
    # 只提取 train 或 val；不构造 test 数组，不读取任何 formal/test_* 结果。
    assert split in ('train','val')
    with np.load(DATA,allow_pickle=False) as d:
        keep=(d['split']==split)&d['valid']
        data={k:d[k][keep].copy() for k in ('positions','tf','phi_k','phi_seed','init_id')}
        data['source_rows']=np.flatnonzero(keep)
    data['targets']=np.column_stack((data['positions'].reshape(len(data['tf']),100),data['tf']))
    return data


def normalization():
    with np.load(FORMAL/'normalization.npz',allow_pickle=False) as d:
        return {k:d[k].copy() for k in d.files}


def formal_metadata():
    # 仅 stat 检查整个 formal 不变；不读取 test 文件内容做诊断。
    return {str(p.relative_to(FORMAL)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
            for p in sorted(FORMAL.rglob('*')) if p.is_file()}


def original_function(name, namespace):
    # 从旧单文件 AST 提取原函数，避免诊断时换成另一个网络或采样实现。
    tree=ast.parse((M7/'pilot.py').read_text())
    parent=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_models')
    node=copy.deepcopy(next(n for n in parent.body if isinstance(n,ast.FunctionDef) and n.name==name))
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    exec(compile(module,str(M7/'pilot.py'),'exec'),namespace)
    return namespace[name]


def torch_environment():
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    config=json.loads((FORMAL/'training_config.json').read_text())
    with np.load(FORMAL/'schedule.npz',allow_pickle=False) as d:
        beta=torch.tensor(d['beta'])
        alpha_bar=torch.tensor(d['alpha_bar'])
        posterior_variance=torch.tensor(d['posterior_variance'])
    scope=dict(np=np,torch=torch,nn=nn,TIME_DIM=config['time_embedding_dim'],LAYERS=config['hidden_layers'],
               STEPS=config['steps'],beta=beta,alpha=1-beta,alpha_bar=alpha_bar,
               posterior_variance=posterior_variance,norm=normalization())
    original_function('time_embedding',scope)
    original_function('mlp',scope)
    original_function('sample_diffusion',scope)
    return torch,config,scope


def step1():
    out=HERE/'step1_normalization'
    out.mkdir(exist_ok=False)
    data=allowed_data('train')
    norm=normalization()
    rows=[]
    near=[]
    exact=True
    for kind,array,prefix in [('target',data['targets'],'y'),('condition',data['phi_k'],'c')]:
        raw_mean=array.mean(axis=0)
        raw_std=array.std(axis=0)
        mean=norm[prefix+'_mean']
        scale=norm[prefix+'_std']
        expected=np.maximum(raw_std,1e-3)
        exact=exact and np.array_equal(mean,raw_mean) and np.array_equal(scale,expected)
        standardized=(array-mean)/scale
        for j in range(array.shape[1]):
            label=('tf' if j==100 else f'node_{j//2:02d}_{"xy"[j%2]}') if kind=='target' else f'phi_k_{j:02d}'
            row=dict(kind=kind,dimension=j,label=label,mean=raw_mean[j],raw_std=raw_std[j],
                     saved_mean=mean[j],saved_scale=scale[j],scale_floored=bool(raw_std[j]<1e-3),
                     near_zero=bool(raw_std[j]<1e-8),normalized_mean=standardized[:,j].mean(),
                     normalized_std=standardized[:,j].std(),raw_min=array[:,j].min(),raw_max=array[:,j].max(),
                     normalized_min=standardized[:,j].min(),normalized_max=standardized[:,j].max())
            rows.append(row)
            if row['near_zero']:
                near.append(row)
    write_csv(out/'all_dimensions.csv',rows)
    write_csv(out/'target_101_dimensions.csv',[r for r in rows if r['kind']=='target'])
    write_csv(out/'condition_64_dimensions.csv',[r for r in rows if r['kind']=='condition'])
    report=dict(train_rows=len(data['tf']),train_phi=len(np.unique(data['phi_seed'])),saved_parameters_match_train_exactly=exact,
                near_zero_definition='raw std < 1e-8',scale_floor=1e-3,near_zero_dimensions=near,
                floored_dimensions=[dict(kind=r['kind'],dimension=r['dimension'],label=r['label'],raw_std=r['raw_std'])
                                    for r in rows if r['scale_floored']],
                target_normalized_abs_max=max(max(abs(r['normalized_min']),abs(r['normalized_max'])) for r in rows if r['kind']=='target'))
    write_json(out/'summary.json',report)
    assert exact
    print(json.dumps(report,ensure_ascii=False,indent=2,default=lambda x:x.item()),flush=True)


def step2():
    # 用保存的日程和正式 train 归一化，保持原前向公式不变。
    import torch
    from scipy import stats
    out=HERE/'step2_forward'
    out.mkdir(exist_ok=False)
    data=allowed_data('train')
    norm=normalization()
    z=torch.tensor((data['targets']-norm['y_mean'])/norm['y_std'],dtype=torch.float32)
    with np.load(FORMAL/'schedule.npz',allow_pickle=False) as d:
        ab=torch.tensor(d['alpha_bar'][-1])
        beta_last=float(d['beta'][-1])
    generator=torch.Generator().manual_seed(SEED)
    # 固定 32 组噪声，每组对全部 480 条训练轨迹加噪；没有选择有利的噪声组。
    noise=torch.randn((32,len(z),z.shape[1]),generator=generator)
    noisy=ab.sqrt()*z[None,:,:]+(1-ab).sqrt()*noise
    values=noisy.numpy().reshape(-1,z.shape[1])
    eps=noise.numpy().reshape(-1,z.shape[1])
    rows=[dict(dimension=i,mean=float(values[:,i].mean()),std=float(values[:,i].std()),
               noise_control_mean=float(eps[:,i].mean()),noise_control_std=float(eps[:,i].std())) for i in range(z.shape[1])]
    write_csv(out/'per_dimension.csv',rows)
    def moments(a):
        flat=a.astype(np.float64).ravel()
        ks=stats.kstest(flat,'norm')
        return dict(n=len(flat),mean=float(flat.mean()),std=float(flat.std()),
                    skew=float(stats.skew(flat)),excess_kurtosis=float(stats.kurtosis(flat)),
                    abs_gt_3_fraction=float(np.mean(abs(flat)>3)),ks_statistic=float(ks.statistic),
                    ks_pvalue=float(ks.pvalue))
    covariance=np.cov(values,rowvar=False)
    off=covariance-np.diag(np.diag(covariance))
    z64=z.numpy().astype(np.float64)
    signal=float(ab)**.5*z64
    report=dict(train_rows=len(z),noise_replicates=32,seed=SEED,zero_based_last_step=99,
        alpha_bar_last=float(ab),beta_last=beta_last,
        conditional_noise_std=float((1-float(ab))**.5),
        residual_signal_max_abs=float(np.abs(signal).max()),residual_signal_rms=float(np.sqrt(np.mean(signal**2))),
        theoretical_marginal_variance_min=float((float(ab)*z64.var(axis=0)+1-float(ab)).min()),
        theoretical_marginal_variance_max=float((float(ab)*z64.var(axis=0)+1-float(ab)).max()),
        last_step=moments(values),pure_noise_control=moments(eps),
        largest_abs_dimension_mean=max(abs(r['mean']) for r in rows),
        dimension_std_range=[min(r['std'] for r in rows),max(r['std'] for r in rows)],
        empirical_off_diagonal_covariance_max_abs=float(np.abs(off).max()),
        interpretation='Monte Carlo moments plus exact residual-signal/variance bounds; KS is descriptive, not proof of joint normality.')
    write_json(out/'summary.json',report)
    # 输出分布图仅用于 train 前向过程的诊断。
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    flat=values.ravel()
    axes[0].hist(flat,bins=100,density=True,alpha=.6,label='q(x_T), train')
    x=np.linspace(-5,5,300)
    axes[0].plot(x,stats.norm.pdf(x),label='N(0,1)')
    axes[0].legend()
    axes[0].set(xlabel='normalized value',ylabel='density')
    probabilities=np.linspace(.001,.999,999)
    axes[1].plot(stats.norm.ppf(probabilities),np.quantile(flat,probabilities),'.',ms=2)
    axes[1].plot([-3.2,3.2],[-3.2,3.2],'k--')
    axes[1].set(xlabel='N(0,1) quantile',ylabel='q(x_T) quantile')
    fig.savefig(out/'forward_distribution.png',dpi=160)
    plt.close(fig)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def selected_overfit_rows(data):
    # 8 条来自 8 个不同 train φ，消除同条件多标签对“复现”的歧义。
    seeds=np.random.default_rng(SEED).choice(np.unique(data['phi_seed']),8,replace=False)
    return [int(np.flatnonzero(data['phi_seed']==seed)[0]) for seed in seeds]


def overfit(count):
    out=HERE/f'step3_overfit_{count}'
    out.mkdir(exist_ok=False)
    torch,config,scope=torch_environment()
    data=allowed_data('train')
    ids=selected_overfit_rows(data)[:count]
    norm=scope['norm']
    clean=torch.tensor((data['targets'][ids]-norm['y_mean'])/norm['y_std'],dtype=torch.float32)
    condition=torch.tensor((data['phi_k'][ids]-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
    # 从原始相同初始化重新开始，仅改变诊断训练集；不沿用正式 checkpoint。
    torch.manual_seed(config['seed'])
    model=scope['mlp'](101+config['time_embedding_dim']+64,config['diffusion_width'])
    scope['models']={'diffusion':model}
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    generator=torch.Generator().manual_seed(SEED+100)
    updates=config['epochs']*int(np.ceil(config['train_rows']/config['batch_size']))
    schedule=scope['alpha_bar']
    metadata=dict(count=count,selection_seed=SEED,source_rows=data['source_rows'][ids],
        phi_seeds=data['phi_seed'][ids],init_ids=data['init_id'][ids],updates=updates,batch=config['batch_size'],
        sampler='exact original sample_diffusion extracted from AST',
        normalization='unchanged formal train normalization, NOT refit on subset',
        small_dataset_batch='replacement sampling to retain batch size 64; independent noise per item',
        samples_per_condition=8,selection='last update; no checkpoint selection or retry',
        diagnostic_reproduction_thresholds=dict(max_node_distance=.01,abs_tf_error_seconds=.01))
    write_json(out/'config.json',metadata)
    curves=[]
    block=[]
    started=time.perf_counter()
    for update in range(1,updates+1):
        # 小数据有放回抽样，不改变 batch64；每个副本都使用独立噪声。
        idx=torch.randint(count,(config['batch_size'],),generator=generator)
        t=torch.randint(config['steps'],(len(idx),),generator=generator)
        noise=torch.randn((len(idx),101),generator=generator)
        ab=schedule[t,None]
        x=ab.sqrt()*clean[idx]+(1-ab).sqrt()*noise
        prediction=model(torch.cat((x,scope['time_embedding'](t),condition[idx]),dim=1))
        loss=(prediction-noise).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        block.append(float(loss.detach()))
        if update%100==0:
            curves.append(dict(update=update,mean_noise_mse=float(np.mean(block))))
            block=[]
    elapsed=time.perf_counter()-started
    model.eval()
    torch.save(model.state_dict(),out/'last_model.pt')
    write_csv(out/'training_curve.csv',curves)
    generated=[]
    records=[]
    with torch.inference_mode():
        for target_id,i in enumerate(ids):
            for sample_id in range(8):
                seed=SEED+1000+target_id*8+sample_id
                value=scope['sample_diffusion'](condition[target_id:target_id+1],torch.Generator().manual_seed(seed))
                target=data['targets'][i]
                distances=np.linalg.norm((value[:100]-target[:100]).reshape(50,2),axis=1)
                tf_error=abs(value[100]-target[100])
                records.append(dict(target_id=target_id,phi_seed=int(data['phi_seed'][i]),sample_id=sample_id,sample_seed=seed,
                    position_rmse=float(np.sqrt(np.mean((value[:100]-target[:100])**2))),mean_node_distance=float(distances.mean()),
                    max_node_distance=float(distances.max()),abs_tf_error=float(tf_error),tf=float(value[100]),
                    reproduced=bool(distances.max()<=.01 and tf_error<=.01),
                    out_of_bounds=bool(((value[:100]<0)|(value[:100]>1)).any()),
                    normalized_rmse=float(np.sqrt(np.mean(((value-target)/norm['y_std'])**2)))))
                generated.append(value)
    np.savez_compressed(out/'samples.npz',values=np.asarray(generated),targets=data['targets'][ids],
                        source_rows=data['source_rows'][ids],phi_seed=data['phi_seed'][ids],conditions=data['phi_k'][ids])
    write_csv(out/'samples.csv',records)
    # 原噪声目标的独立训练分布验证：固定新噪声，不用 val/test 标签。
    errors=[]
    vg=torch.Generator().manual_seed(SEED+200)
    with torch.inference_mode():
        for step in range(config['steps']):
            repeated=torch.arange(count).repeat_interleave(32)
            t=torch.full((len(repeated),),step)
            eps=torch.randn((len(repeated),101),generator=vg)
            ab=schedule[step]
            x=ab.sqrt()*clean[repeated]+(1-ab).sqrt()*eps
            predicted=model(torch.cat((x,scope['time_embedding'](t),condition[repeated]),dim=1))
            errors.append(dict(step=step,epsilon_mse=float((predicted-eps).square().mean())))
    write_csv(out/'noise_error_by_step.csv',errors)
    report=dict(count=count,training_seconds=elapsed,updates=updates,samples=len(records),
        reproduced=sum(r['reproduced'] for r in records),
        out_of_bounds=sum(r['out_of_bounds'] for r in records),
        mean_node_distance_mean=float(np.mean([r['mean_node_distance'] for r in records])),
        max_node_distance_max=max(r['max_node_distance'] for r in records),
        abs_tf_error_mean=float(np.mean([r['abs_tf_error'] for r in records])),
        tf_range=[min(r['tf'] for r in records),max(r['tf'] for r in records)],
        independent_noise_mse_mean=float(np.mean([e['epsilon_mse'] for e in errors])),
        last_step_noise_mse=errors[-1]['epsilon_mse'],initial_loss=curves[0]['mean_noise_mse'],final_loss=curves[-1]['mean_noise_mse'])
    write_json(out/'summary.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def traced_original_sampler(scope):
    # 只在原函数 AST 中插入复制和日志回调，原数学表达式及随机数调用保持不变。
    tree=ast.parse((M7/'pilot.py').read_text())
    parent=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train_models')
    node=copy.deepcopy(next(n for n in parent.body if isinstance(n,ast.FunctionDef) and n.name=='sample_diffusion'))
    node.name='sample_with_trace'
    loop=next(n for n in node.body if isinstance(n,ast.For))
    loop.body.insert(0,ast.parse('before = x.clone()').body[0])
    loop.body.append(ast.parse('record_step(step, before, predicted_noise, mean, x)').body[0])
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    (HERE/'step4_sampling'/'instrumented_original_sampler.py').write_text(ast.unparse(module)+'\n')
    exec(compile(module,str(M7/'pilot.py'),'exec'),scope)
    return scope['sample_with_trace']


def step4():
    out=HERE/'step4_sampling'
    out.mkdir(exist_ok=False)
    torch,config,scope=torch_environment()
    model=scope['mlp'](101+config['time_embedding_dim']+64,config['diffusion_width'])
    model.load_state_dict(torch.load(FORMAL/'diffusion.pt',weights_only=True))
    model.eval()
    scope['models']={'diffusion':model}
    val=allowed_data('val')
    train=allowed_data('train')
    norm=scope['norm']
    beta=scope['beta'].numpy().astype(np.float64)
    alpha=1-beta
    bar=np.cumprod(alpha)
    prev=np.r_[1.,bar[:-1]]
    # 独立用双精度推导标准 q(x_{t-1}|x_t,x0) 的系数，逐步与实现核对。
    coef_clean=beta*np.sqrt(prev)/(1-bar)
    coef_noisy=np.sqrt(alpha)*(1-prev)/(1-bar)
    variance=beta*(1-prev)/(1-bar)
    gains=beta/np.sqrt(alpha*(1-bar))
    stored_bar=scope['alpha_bar'].numpy().astype(np.float64)
    stored_variance=scope['posterior_variance'].numpy().astype(np.float64)
    coefficients=[dict(step=i,beta=beta[i],alpha=alpha[i],alpha_bar_reference=bar[i],alpha_bar_saved=stored_bar[i],
        posterior_clean_coefficient=coef_clean[i],posterior_noisy_coefficient=coef_noisy[i],
        variance_reference=variance[i],variance_saved=stored_variance[i],epsilon_error_to_mean_gain=gains[i],
        epsilon_error_to_clean_gain=np.sqrt((1-bar[i])/bar[i])) for i in range(config['steps'])]
    write_csv(out/'coefficient_audit.csv',coefficients)
    traces=[]
    state_vectors=[]
    current={}
    mean_errors=[]

    def record_step(step,before,predicted,mean,after):
        # 记录 x_t、预测噪声、预测干净样本、后验均值以及更新后状态。
        x=before.numpy()[0].astype(np.float64)
        eps=predicted.numpy()[0].astype(np.float64)
        mu=mean.numpy()[0].astype(np.float64)
        result=after.numpy()[0].astype(np.float64)
        clean=(x-np.sqrt(1-stored_bar[step])*eps)/np.sqrt(stored_bar[step])
        physical=clean*norm['y_std']+norm['y_mean']
        clean_ref=(x-np.sqrt(1-bar[step])*eps)/np.sqrt(bar[step])
        independent_mu=coef_clean[step]*clean_ref+coef_noisy[step]*x
        error=float(np.max(abs(mu-independent_mu)))
        relative_error=error/max(1.,float(np.max(abs(independent_mu))))
        mean_errors.append(relative_error)
        row=dict(**current,step=step,reverse_update=100-step,
            xt_min=float(x.min()),xt_max=float(x.max()),xt_rms=float(np.sqrt(np.mean(x*x))),
            epsilon_min=float(eps.min()),epsilon_max=float(eps.max()),
            predicted_clean_min=float(clean.min()),predicted_clean_max=float(clean.max()),
            predicted_clean_xy_min=float(physical[:100].min()),predicted_clean_xy_max=float(physical[:100].max()),
            predicted_clean_tf=float(physical[100]),posterior_mean_min=float(mu.min()),posterior_mean_max=float(mu.max()),
            posterior_std=float(np.sqrt(stored_variance[step])),
            next_min=float(result.min()),next_max=float(result.max()),next_rms=float(np.sqrt(np.mean(result*result))),
            normalized_state_abs_gt_10=bool(np.abs(result).max()>10),
            predicted_clean_xy_outside_minus1_to2=bool((physical[:100]<-1).any() or (physical[:100]>2).any()),
            independent_mean_max_abs_difference=error,independent_mean_relative_difference=relative_error)
        traces.append(row)
        state_vectors.append(result)
    scope['record_step']=record_step
    trace_sample=traced_original_sampler(scope)
    outputs=[]
    keys=[]
    # 只重放 val 的既有种子；不打开 test 输出，也不调用最终评测器。
    with np.load(FORMAL/'val_generated.npz',allow_pickle=False) as old:
        mask=old['method']=='diffusion'
        old_keys=list(zip(old['phi_seed'][mask].tolist(),old['sample_id'][mask].tolist()))
        old_values=old['values'][mask].copy()
    with torch.inference_mode():
        for phi_seed in np.unique(val['phi_seed']):
            i=int(np.flatnonzero(val['phi_seed']==phi_seed)[0])
            condition=torch.tensor((val['phi_k'][i:i+1]-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
            for sample_id in range(config['samples_per_phi']):
                seed=config['seed']+10000+int(phi_seed)*8+sample_id
                current.clear()
                current.update(phi_seed=int(phi_seed),sample_id=sample_id,sample_seed=seed)
                value=trace_sample(condition,torch.Generator().manual_seed(seed))
                outputs.append(value)
                keys.append((int(phi_seed),sample_id))
                # 代表样本逐步打印全部100步；全部160条的每步日志都写入CSV。
                if len(outputs)==1:
                    for r in traces[-100:]:
                        print(f"t={r['step']:02d} xt=[{r['xt_min']:.5g},{r['xt_max']:.5g}] "
                              f"x0hat=[{r['predicted_clean_min']:.5g},{r['predicted_clean_max']:.5g}] "
                              f"mean=[{r['posterior_mean_min']:.5g},{r['posterior_mean_max']:.5g}] "
                              f"sd={r['posterior_std']:.5g} next=[{r['next_min']:.5g},{r['next_max']:.5g}]",flush=True)
    outputs=np.asarray(outputs)
    assert keys==old_keys
    identical=bool(np.array_equal(outputs,old_values))
    assert identical,'Instrumented sampler differs from saved val samples'
    write_csv(out/'all_val_steps.csv',traces)
    write_csv(out/'representative_100_steps.csv',traces[:100])
    np.savez_compressed(out/'val_trace_arrays.npz',states=np.asarray(state_vectors,dtype=np.float32).reshape(len(outputs),100,101),
                        values=outputs,phi_seed=np.array([p[0] for p in keys]),sample_id=np.array([p[1] for p in keys]))
    first_events=[]
    for index,key in enumerate(keys):
        path=traces[index*100:(index+1)*100]
        assert [r['step'] for r in path]==list(reversed(range(100)))
        state_events=[r for r in path if r['normalized_state_abs_gt_10']]
        clean_events=[r for r in path if r['predicted_clean_xy_outside_minus1_to2']]
        first_events.append(dict(phi_seed=key[0],sample_id=key[1],
            first_state_abs_gt_10_step=state_events[0]['step'] if state_events else None,
            first_predicted_clean_gross_violation_step=clean_events[0]['step'] if clean_events else None))
    write_csv(out/'first_events.csv',first_events)
    # 精确噪声对照：给原采样器已知的单条 train 干净轨迹，检验系数/索引能否恢复它。
    chosen=selected_overfit_rows(train)[0]
    target=train['targets'][chosen]
    target_z=torch.tensor((target-norm['y_mean'])/norm['y_std'],dtype=torch.float32)[None,:]
    condition=torch.tensor((train['phi_k'][chosen:chosen+1]-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
    original_embedding=scope['time_embedding']
    time_holder={}
    def tracked_embedding(t):
        time_holder['step']=int(t.item())
        return original_embedding(t)
    def exact_epsilon(inputs):
        ab=scope['alpha_bar'][time_holder['step']]
        return (inputs[:,:101]-ab.sqrt()*target_z)/(1-ab).sqrt()
    scope['time_embedding']=tracked_embedding
    scope['models']={'diffusion':exact_epsilon}
    oracle=[]
    with torch.inference_mode():
        for sample_id in range(8):
            value=scope['sample_diffusion'](condition,torch.Generator().manual_seed(SEED+1000+sample_id))
            oracle.append(dict(sample_id=sample_id,max_coordinate_error=float(np.max(abs(value[:100]-target[:100]))),
                               abs_tf_error=float(abs(value[100]-target[100]))))
    write_csv(out/'exact_noise_control.csv',oracle)
    # 原模型在真实前向分布上各扩散步的噪声预测误差，只使用 val 标签。
    scope['time_embedding']=original_embedding
    scope['models']={'diffusion':model}
    val_clean=torch.tensor((val['targets']-norm['y_mean'])/norm['y_std'],dtype=torch.float32)
    val_condition=torch.tensor((val['phi_k']-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
    vg=torch.Generator().manual_seed(SEED+400)
    noise_errors=[]
    with torch.inference_mode():
        for step in range(100):
            ids=torch.arange(len(val_clean)).repeat_interleave(8)
            eps=torch.randn((len(ids),101),generator=vg)
            ab=scope['alpha_bar'][step]
            x=ab.sqrt()*val_clean[ids]+(1-ab).sqrt()*eps
            t=torch.full((len(ids),),step)
            predicted=model(torch.cat((x,original_embedding(t),val_condition[ids]),dim=1))
            mse=float((predicted-eps).square().mean())
            noise_errors.append(dict(step=step,epsilon_mse=mse,epsilon_rmse=mse**.5,
                implied_clean_rmse=mse**.5*np.sqrt((1-stored_bar[step])/stored_bar[step]),
                mean_error_gain=gains[step]))
    write_csv(out/'val_noise_error_by_step.csv',noise_errors)
    from collections import Counter
    report=dict(val_samples=len(outputs),all_saved_val_samples_reproduced_exactly=identical,
        indices_exactly_99_to_0=True,last_step_adds_noise=False,step0_posterior_variance=float(stored_variance[0]),
        alpha_bar_max_relative_difference=float(np.max(abs(stored_bar-bar)/bar)),
        variance_max_absolute_difference=float(np.max(abs(stored_variance-variance))),
        posterior_mean_max_relative_difference=max(mean_errors),
        first_state_threshold_histogram=dict(Counter(str(e['first_state_abs_gt_10_step']) for e in first_events)),
        first_predicted_clean_violation_histogram=dict(Counter(str(e['first_predicted_clean_gross_violation_step']) for e in first_events)),
        first_reverse_update=coefficients[-1],val_noise_at_first_reverse_step=noise_errors[-1],
        exact_noise_control_max_coordinate_error=max(r['max_coordinate_error'] for r in oracle),
        exact_noise_control_max_tf_error=max(r['abs_tf_error'] for r in oracle),
        representative_first_step=traces[0],representative_last_step=traces[99])
    write_json(out/'summary.json',report)
    print('SUMMARY\n'+json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def report():
    # 仅整理已完成的诊断；此函数没有训练、采样或修改模型的操作。
    s1=json.loads((HERE/'step1_normalization/summary.json').read_text())
    s2=json.loads((HERE/'step2_forward/summary.json').read_text())
    a=json.loads((HERE/'step3_overfit_1/summary.json').read_text())
    b=json.loads((HERE/'step3_overfit_8/summary.json').read_text())
    s4=json.loads((HERE/'step4_sampling/summary.json').read_text())
    data=allowed_data('train')
    tf_bounds=[float(data['tf'].min()),float(data['tf'].max())]
    proposal=dict(status='proposed_only_waiting_for_user_confirmation',test_allowed=False,
        stage_a=dict(train=False,change='compute predicted clean sample, clip in ORIGINAL units, use equivalent posterior mean',
            xy_bounds=[0,1],tf_bounds_from_train=tf_bounds,
            tf_bounds_caveat='empirical train envelope, not an original planner upper bound; restricts extrapolation',
            models=['original formal diffusion checkpoint','diagnostic overfit-1 checkpoint','diagnostic overfit-8 checkpoint'],
            keep=['noise schedule','100 steps','posterior variance','all original sampling seeds','all samples','normalization','network weights'],
            checks=['repeat 1/8 memorization checks without retraining','log first-step stability','val constraint and detection checks'],
            caution='numerical stability alone does not establish trajectory feasibility'),
        later_separate_ablation_candidates=[
            'retrain with physically bounded [-1,1] clean coordinates; separately encode tf from train-only bounds',
            'predict clean x0 directly instead of epsilon, keeping explicit posterior coefficients',
            'exclude constant coordinates 0,1,2,3,98,99 and restore exact values (initial zero velocity fixes node1 too)',
            'EMA only after sampler/parameterization stability is demonstrated'],
        no_hyperparameter_search_or_repair_executed=True)
    write_json(HERE/'PROPOSED_REPAIR.json',proposal)
    # 每维均值/标准差另存易读 Markdown，CSV 保留完整精度。
    rows=list(csv.DictReader((HERE/'step1_normalization/all_dimensions.csv').open()))
    lines=['# 全部维度的训练集归一化统计','','std为ddof=0；近零阈值1e-8，实际scale下限0.001。', '',
           '| 类型 | 维度 | 标签 | 均值 | 原始std | 使用scale | 触发下限 |','|---|---:|---|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['kind']} | {r['dimension']} | {r['label']} | {float(r['mean']):.10g} | "
                     f"{float(r['raw_std']):.10g} | {float(r['saved_scale']):.10g} | {r['scale_floored']} |")
    (HERE/'step1_normalization/ALL_DIMENSIONS.md').write_text('\n'.join(lines)+'\n')
    # 只用 val 日志画范围图；这不是再次采样或评测。
    import matplotlib.pyplot as plt
    trace=list(csv.DictReader((HERE/'step4_sampling/all_val_steps.csv').open()))
    ranges=np.asarray([max(abs(float(r['next_min'])),abs(float(r['next_max']))) for r in trace]).reshape(160,100)
    clean=np.asarray([max(abs(float(r['predicted_clean_min'])),abs(float(r['predicted_clean_max']))) for r in trace]).reshape(160,100)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,values,title in zip(axes,[ranges,clean],['State after reverse update','Predicted clean sample']):
        for path in values:
            ax.plot(np.arange(1,101),path,color='#0072B2',alpha=.07,lw=.6)
        ax.plot(np.arange(1,101),np.median(values,axis=0),color='#D55E00',label='val median; all 160 shown')
        ax.axhline(s1['target_normalized_abs_max'],color='k',ls='--',label='train clean max abs')
        ax.set(xlabel='reverse update (1 is index 99)',ylabel='maximum absolute normalized value',yscale='log',title=title)
        ax.legend(fontsize=7)
    fig.savefig(HERE/'step4_sampling/ranges.png',dpi=160)
    plt.close(fig)
    text=f'''# M7 diffusion 顺序诊断（未修复）

仅使用 valid train 和 val；未读取 formal/test_* 内容，未调用 test 采样/评测。formal 文件的大小及修改时间逐步核对未变。新代码、缓存、模型和结果全部位于 debug/。

## 1. 归一化

480条train、160个φ重新计算的参数与formal保存值完全一致。目标101维和条件64维的所有均值/std/实际尺度见 `step1_normalization/ALL_DIMENSIONS.md` 及CSV。没有数据划分或归一化参数不匹配的证据。

位置维0–3（节点0和1的x/y）均为0.1，维98–99（节点49的x/y）均为0.9，是严格常量；约1e-15的原始std来自浮点计算。节点1与节点0重合由原前向Euler及起始零速度决定。条件零频项为1，std为0。原代码使用 `max(std,0.001)`，避免除零，但六个常量位置仍参与扩散，输出没有被固定。

条件维63的std约0.000550也触发尺度下限，但它不是常量。标准化后的clean目标最大绝对值为{s1['target_normalized_abs_max']:.6g}；因此不能直接把现有z-score变量裁剪到[-1,1]，那会截断真实训练数据。

出处：`../pilot.py` 的 `normalization`、`train_models`。诊断读取实际保存的normalization.npz。

## 2. 前向终点

最后一步alpha_bar={s2['alpha_bar_last']:.12g}，条件噪声标准差={s2['conditional_noise_std']:.12g}。用480条训练轨迹和32组固定噪声（seed={SEED}）得到均值{s2['last_step']['mean']:.8g}、std={s2['last_step']['std']:.8g}；纯噪声对照std={s2['pure_noise_control']['std']:.8g}。各维std范围{s2['dimension_std_range']}。

残留clean信号最大绝对值{s2['residual_signal_max_abs']:.8g}；理论边际方差范围[{s2['theoretical_marginal_variance_min']:.12g},{s2['theoretical_marginal_variance_max']:.12g}]。这些结果支持终点近似标准正态；KS仅作为描述性检查，不能单凭p值证明联合正态。没有发现噪声起点与前向终点严重失配。

## 3. 单条及8条过拟合测试

固定seed抽8个不同train φ，每个取最早有效初始化；单条测试使用其中第一条（φ59）。沿用formal归一化，避免单条重算归一化后101维全变成零。复用原MLP、时间编码和原采样函数（AST提取），同样Adam/lr=0.001/100步日程。各训练一次、8000个更新（与正式训练步数相同）、batch64；小数据有放回抽样，噪声独立。保存最后模型，不挑checkpoint，不追加训练。

复现阈值预先设为所有节点欧氏误差≤0.01且tf误差≤0.01秒；每个条件保留8条采样。

| 子集 | 采样数 | 复现数 | 越界数 | 独立噪声MSE | t99噪声MSE |
|---|---:|---:|---:|---:|---:|
| 1条 | {a['samples']} | {a['reproduced']} | {a['out_of_bounds']} | {a['independent_noise_mse_mean']:.6g} | {a['last_step_noise_mse']:.6g} |
| 8条 | {b['samples']} | {b['reproduced']} | {b['out_of_bounds']} | {b['independent_noise_mse_mean']:.6g} | {b['last_step_noise_mse']:.6g} |

全部采样、误差和训练曲线见step3_overfit_1、step3_overfit_8。单条也失败，因此同条件多模态标签不是唯一解释。但损失仍不接近零，这个固定预算实验不证明模型完全没有记忆能力，也不能证明无限训练后仍失败。

## 4. 原采样循环

只插入日志回调，保留原采样公式和随机数调用。重放160条val既有种子，最终输出与formal保存的val输出逐元素完全一致。日志没有改变模型行为。每条100步全部保存在 `step4_sampling/all_val_steps.csv`；代表样本逐步打印到 `step4_console.log`。

标准公式（b_t=beta，a_t=1-beta，A_t=alpha_bar）：

```
x0_hat = (x_t - sqrt(1-A_t) * epsilon_theta) / sqrt(A_t)
mu = beta_t*sqrt(A_prev)/(1-A_t) * x0_hat
     + sqrt(a_t)*(1-A_prev)/(1-A_t) * x_t
variance = beta_t*(1-A_prev)/(1-A_t)
```

它与旧代码 `(x_t-beta_t/sqrt(1-A_t)*epsilon_theta)/sqrt(a_t)` 等价。独立float64核对的后验均值最大相对差为{s4['posterior_mean_max_relative_difference']:.6g}，方差最大绝对差{s4['variance_max_absolute_difference']:.6g}，符合float32舍入。索引严格99→0；最后的index0不加噪，后验方差为0。没有发现系数/索引错误。

所有160条val在**第一次反向更新（index99，对应从第100个扩散步开始）**就出现 `max(abs(x_next))>10`，且预测干净位置超出[-1,2]。这是预先定义的偏离尺度标志，不是声称发生了浮点溢出。代表φ5、sample0：

| 量 | 第一次更新 |
|---|---|
| 输入x_t范围 | [-2.2758,2.3634] |
| 预测干净样本（标准化） | [-1593.14,1404.05] |
| 预测干净位置（原坐标） | [-317.26,280.81] |
| 后验均值 | [-24.846,21.904] |
| 后验噪声std | 0.99938 |
| 更新后状态 | [-25.404,20.129] |

index99：beta≈0.999、alpha≈0.001。噪声预测误差到后验均值的放大倍数为31.591；到x0_hat为2029.211。原模型在val真实前向分布上该步噪声RMSE为{s4['val_noise_at_first_reverse_step']['epsilon_rmse']:.6g}，对应clean估计RMSE约{s4['val_noise_at_first_reverse_step']['implied_clean_rmse']:.6g}（标准化单位）。输入还是合理高斯时，均值已经偏离，后续再把偏离状态输入网络，形成不稳定反馈。

精确噪声对照：用已知单条train轨迹计算精确epsilon，仍调用原采样器、同样8个种子，最大坐标误差{s4['exact_noise_control_max_coordinate_error']:.6g}、最大tf误差{s4['exact_noise_control_max_tf_error']:.6g}秒。说明正确的噪声估计可通过这套系数/索引恢复轨迹；错误不是单纯的随机数顺序或后验公式写错。

**诊断结论：当前模型在高噪声端的epsilon误差，经无界反向更新显著放大。** 标准化常量维并未除零，但让本应固定的位置变成随机输出。现有证据不支持把失败仅归因为数据量或多模态性，也不支持宣称所有可能原因都已排除。

## 5. 提案，等待确认，尚未实施

### A：先只改采样器，不重训（建议第一项）

保持现有权重、归一化、100步日程、后验方差和全部种子不变。显式计算x0_hat，转回原单位；位置裁剪到已知地图[0,1]，tf裁剪到仅由train确定的[{tf_bounds[0]:.9g},{tf_bounds[1]:.9g}]秒，再变回原归一化空间，用上面的x0形式后验均值更新。这直接限制已定位的误差放大出口，便于进行配对因果检查。

tf范围是经验训练包络，**不是planner的物理上限**，会限制外推，必须单独报告。也不能把现有z-score变量直接裁剪到[-1,1]。先对本次1/8条诊断模型和原模型的val做固定种子对照，不追加训练；稳定性改善不等于覆盖/动力学可行性改善。

### 后续分别做消融，不一次混改

1. 若需要重训，将位置按物理[0,1]缩放到[-1,1]，tf单独用train拟合尺度；不要再次用近零std决定常量维尺度。
2. 单独测试直接预测干净x0：在高噪声端，后验乘预测误差的系数约0.01557，避免先除sqrt(alpha_bar)；训练目标会改变，不能与epsilon损失直接比较。
3. 单独移除常量位置维0–3、98–99，采样后精确恢复；不仅固定起终点，还要固定node1以满足原Euler起始零速度。其余加速度/速度仍需检查。
4. EMA作为后续权重平滑选项。它可能降低估计方差，但没有证据表明EMA单独能消除当前的31.6倍放大问题，故不作为第一修复。

所有修复仍只允许train/val，全部放debug/，不更改formal，不再使用test。`PROPOSED_REPAIR.json` 记录方案状态为 awaiting confirmation；此阶段只完成诊断，没有修复或调参重跑。
'''
    (HERE/'REPORT.md').write_text(text)
    print(json.dumps(dict(report=str(HERE/'REPORT.md'),proposal_status=proposal['status'],tf_train_bounds=tf_bounds),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['1','2','3a','3b','4','report'])
    args=parser.parse_args()
    before=formal_metadata()
    if not (HERE/'formal_metadata_before.json').exists():
        write_json(HERE/'formal_metadata_before.json',before)
    assert before==json.loads((HERE/'formal_metadata_before.json').read_text())
    if args.step=='1':
        step1()
    if args.step=='2':
        step2()
    if args.step=='3a':
        overfit(1)
    if args.step=='3b':
        overfit(8)
    if args.step=='4':
        step4()
    if args.step=='report':
        report()
    assert formal_metadata()==before,'formal changed'
    write_json(HERE/f'step{args.step}_integrity.json',dict(formal_unchanged=True,files=len(before),test_used=False))


if __name__=='__main__':
    main()
