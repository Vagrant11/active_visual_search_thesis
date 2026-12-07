"""累计单因素消融；严格 train/val，复现门槛通过后才训练480条。"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import json
import subprocess
import time
import numpy as np
import diagnose as d

OUT=d.HERE/'ablations'
ERG='/opt/miniconda3/envs/erg/bin/python'
STAGES={
    '1':dict(name='clip_only',scale='zscore',prediction='epsilon',fixed=False,updates=8000,ema=False),
    '2':dict(name='global_linear',scale='linear',prediction='epsilon',fixed=False,updates=8000,ema=False),
    '3':dict(name='predict_clean',scale='linear',prediction='clean',fixed=False,updates=8000,ema=False),
    '4':dict(name='exclude_constants',scale='linear',prediction='clean',fixed=True,updates=8000,ema=False),
    '5a':dict(name='long_training',scale='linear',prediction='clean',fixed=True,updates=40000,ema=False),
    '5b':dict(name='ema_weights',scale='linear',prediction='clean',fixed=True,updates=40000,ema=True),
}
EMA_DECAY=.999


def path_for(stage):
    return OUT/(stage+'_'+STAGES[stage]['name'])


def scaling(stage,train):
    # 条件归一化始终不变；只有第2项改变101维目标的映射。
    norm=d.normalization()
    low=np.r_[np.zeros(100),train['tf'].min()]
    high=np.r_[np.ones(100),train['tf'].max()]
    if STAGES[stage]['scale']=='linear':
        norm['y_mean']=(low+high)/2
        norm['y_std']=(high-low)/2
    return norm,low,high


def checkpoint_path(stage,count):
    if stage=='1':
        return d.FORMAL/'diffusion.pt' if count==480 else d.HERE/f'step3_overfit_{count}/last_model.pt'
    return path_for(stage)/f'train_{count}'/'model.pt'


def make_model(torch,config,scope):
    # 每个独立训练从同一初始权重开始，网络大小及初始化不变。
    torch.manual_seed(config['seed'])
    return scope['mlp'](101+config['time_embedding_dim']+64,config['diffusion_width'])


def fit(stage,count,folder,train,norm,constant):
    torch,config,scope=d.torch_environment()
    model=make_model(torch,config,scope)
    spec=STAGES[stage]
    ids=list(range(len(train['tf']))) if count==480 else d.selected_overfit_rows(train)[:count]
    clean=torch.tensor((train['targets'][ids]-norm['y_mean'])/norm['y_std'],dtype=torch.float32)
    condition=torch.tensor((train['phi_k'][ids]-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    generator=torch.Generator().manual_seed(d.SEED+100)
    active=np.setdiff1d(np.arange(101),constant) if spec['fixed'] else np.arange(101)
    known=clean[0,constant]
    start_step=0
    curves=[]
    # 从第4项开始记录EMA影子权重，但第4项和5a采样仍只使用原始权重。
    shadow=copy.deepcopy(model.state_dict())
    continuation=None
    if stage=='5a':
        candidate=path_for('4')/f'train_{count}'/'training_state.pt'
        if candidate.exists():
            continuation=candidate
    if continuation is not None:
        saved=torch.load(continuation,weights_only=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['generator'])
        shadow=saved['shadow']
        start_step=saved['updates']
        curves=saved['curves']
    # 第5b项只切换同一训练历史的EMA权重，不再跑一次随机训练。
    if stage=='5b':
        candidate=path_for('5a')/f'train_{count}'/'training_state.pt'
        if candidate.exists():
            saved=torch.load(candidate,weights_only=True)
            model.load_state_dict(saved['shadow'])
            torch.save(model.state_dict(),folder/'model.pt')
            d.write_json(folder/'training.json',dict(training_executed=False,source=str(candidate),
                weight_choice='EMA',decay=EMA_DECAY,updates=saved['updates'],train_rows=count))
            return
    started=time.perf_counter()
    block=[]
    for update in range(start_step+1,spec['updates']+1):
        # 所有新消融统一batch64有放回抽样；改变的数据规模单独记录。
        idx=torch.randint(count,(config['batch_size'],),generator=generator)
        t=torch.randint(config['steps'],(len(idx),),generator=generator)
        noise=torch.randn((len(idx),101),generator=generator)
        ab=scope['alpha_bar'][t,None]
        noisy=ab.sqrt()*clean[idx]+(1-ab).sqrt()*noise
        if spec['fixed']:
            # 常量不加噪，不进入损失；模型形状不变，避免同时改网络容量。
            noisy[:,constant]=known
        predicted=model(torch.cat((noisy,scope['time_embedding'](t),condition[idx]),dim=1))
        target=noise if spec['prediction']=='epsilon' else clean[idx]
        loss=(predicted[:,active]-target[:,active]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if spec['fixed']:
            # 影子更新不影响梯度、优化器或随机数流；EMA只在5b用于推理。
            with torch.no_grad():
                for key,value in model.state_dict().items():
                    shadow[key].mul_(EMA_DECAY).add_(value,alpha=1-EMA_DECAY)
        block.append(float(loss.detach()))
        if update%100==0:
            curves.append(dict(update=update,loss=float(np.mean(block))))
            block=[]
    seconds=time.perf_counter()-started
    state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),generator=generator.get_state(),
               shadow=shadow,updates=spec['updates'],curves=curves)
    torch.save(state,folder/'training_state.pt')
    torch.save(shadow if spec['ema'] else model.state_dict(),folder/'model.pt')
    d.write_csv(folder/'training_curve.csv',curves)
    d.write_json(folder/'training.json',dict(training_executed=True,train_rows=count,
        updates_start=start_step,updates_end=spec['updates'],additional_training_seconds=seconds,
        continued_from=str(continuation) if continuation else None,
        selection='final checkpoint; no best sample/checkpoint selection',prediction=spec['prediction'],
        ema_for_inference=spec['ema'],ema_decay=EMA_DECAY if spec['fixed'] else None))


def sampler(torch,scope,model,spec,norm,low,high,constant,known):
    # 后验系数与原实现相同；第1项仅把预测干净样本限制在明确的原单位范围。
    beta=scope['beta']
    bar=scope['alpha_bar']
    prev=torch.cat((torch.ones(1),bar[:-1]))
    coef0=beta*prev.sqrt()/(1-bar)
    coefx=scope['alpha'].sqrt()*(1-prev)/(1-bar)
    center=torch.tensor(norm['y_mean'],dtype=torch.float32)
    scale=torch.tensor(norm['y_std'],dtype=torch.float32)
    lower=torch.tensor((low-norm['y_mean'])/norm['y_std'],dtype=torch.float32)
    upper=torch.tensor((high-norm['y_mean'])/norm['y_std'],dtype=torch.float32)
    fixed_value=torch.tensor((known-norm['y_mean'][constant])/norm['y_std'][constant],dtype=torch.float32)
    def sample(condition,seed):
        generator=torch.Generator().manual_seed(seed)
        x=torch.randn((1,101),generator=generator)
        if spec['fixed']:
            x[:,constant]=fixed_value
        for step in reversed(range(100)):
            prediction=model(torch.cat((x,scope['time_embedding'](torch.tensor([step])),condition),dim=1))
            estimate=(x-(1-bar[step]).sqrt()*prediction)/bar[step].sqrt() if spec['prediction']=='epsilon' else prediction
            # 不改变条件尺度。线性映射阶段的lower/upper恰好是-1和1。
            estimate=torch.maximum(torch.minimum(estimate,upper),lower)
            if spec['fixed']:
                estimate[:,constant]=fixed_value
            # 最后一项的精确后验系数是1和0，显式使用以避免舍入造成边界越界。
            mean=coef0[step]*estimate+coefx[step]*x if step else estimate
            x=mean+scope['posterior_variance'][step].sqrt()*torch.randn(x.shape,generator=generator) if step else mean
            if spec['fixed']:
                x[:,constant]=fixed_value
        value=x[0].numpy().astype(np.float64)*norm['y_std']+norm['y_mean']
        if spec['fixed']:
            # 原单位常量精确写回，不把float32的线性映射舍入误差当端点偏差。
            value[constant]=known
        return value
    return sample


def run_model(stage,count,train,val,constant):
    folder=path_for(stage)/f'train_{count}'
    folder.mkdir(exist_ok=False)
    spec=STAGES[stage]
    norm,low,high=scaling(stage,train)
    np.savez_compressed(folder/'scaling.npz',**norm,lower_physical=low,upper_physical=high)
    if stage!='1':
        fit(stage,count,folder,train,norm,constant)
    else:
        d.write_json(folder/'training.json',dict(training_executed=False,source=str(checkpoint_path(stage,count))))
    torch,config,scope=d.torch_environment()
    model=make_model(torch,config,scope)
    model.load_state_dict(torch.load(checkpoint_path(stage,count),weights_only=True))
    model.eval()
    sample=sampler(torch,scope,model,spec,norm,low,high,constant,train['targets'][0,constant])
    records=[]
    values=[]
    ids=d.selected_overfit_rows(train)[:count] if count<480 else []
    with torch.inference_mode():
        for target_id,i in enumerate(ids):
            c=torch.tensor((train['phi_k'][i:i+1]-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
            for sample_id in range(8):
                seed=d.SEED+1000+target_id*8+sample_id
                value=sample(c,seed)
                target=train['targets'][i]
                distance=np.linalg.norm((value[:100]-target[:100]).reshape(50,2),axis=1)
                dt=abs(value[100]-target[100])
                records.append(dict(phi_seed=int(train['phi_seed'][i]),target_id=target_id,sample_id=sample_id,
                    sample_seed=seed,max_node_distance=float(distance.max()),mean_node_distance=float(distance.mean()),
                    abs_tf_error=float(dt),reproduced=bool(distance.max()<=.01 and dt<=.01)))
                values.append(value)
    if records:
        d.write_csv(folder/'reproduction.csv',records)
        np.savez_compressed(folder/'reproduction_samples.npz',values=np.asarray(values),targets=train['targets'][ids])
    # 小模型也在全部val条件评测，但明确标记训练仅1/8条，不能冒充480条泛化结果。
    val_records=[]
    val_values=[]
    with torch.inference_mode():
        for seed_phi in np.unique(val['phi_seed']):
            i=int(np.flatnonzero(val['phi_seed']==seed_phi)[0])
            c=torch.tensor((val['phi_k'][i:i+1]-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
            for sample_id in range(8):
                seed=config['seed']+10000+int(seed_phi)*8+sample_id
                started=time.perf_counter()
                value=sample(c,seed)
                val_records.append(dict(phi_seed=int(seed_phi),sample_id=sample_id,sample_seed=seed,
                    generation_seconds=time.perf_counter()-started,train_rows=count))
                val_values.append(value)
    archive={k:np.asarray([r[k] for r in val_records]) for k in val_records[0]}
    np.savez_compressed(folder/'val_samples.npz',values=np.asarray(val_values),**archive)
    subprocess.run([ERG,'-B',str(Path(__file__).resolve()),'--evaluate',str(folder)],check=True)
    evaluation=json.loads((folder/'val_summary.json').read_text())
    summary=dict(stage=stage,train_rows=count,reproduced=sum(r['reproduced'] for r in records),
        reproduction_samples=len(records),gate_passed=bool(records and all(r['reproduced'] for r in records)),
        max_node_error=max((r['max_node_distance'] for r in records),default=None),
        max_tf_error=max((r['abs_tf_error'] for r in records),default=None),val=evaluation)
    d.write_json(folder/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def evaluate(folder):
    # 只计算val保存样本，调用原planner实际使用的度量，不进行求解或test访问。
    sys.path.insert(0,str(d.ROOT))
    from milestone_3 import planner
    val=d.allowed_data('val')
    basis=planner.BasisFunc([8,8])
    metric=planner.ErgodicMetric(basis)
    rows=[]
    with np.load(folder/'val_samples.npz',allow_pickle=False) as samples:
        for i,y in enumerate(samples['values']):
            xy=y[:100].reshape(50,2)
            tf=float(y[100])
            phi_seed=int(samples['phi_seed'][i])
            reference=int(np.flatnonzero(val['phi_seed']==phi_seed)[0])
            finite=bool(np.isfinite(y).all())
            erg=None
            if finite and tf>0:
                ck=planner.get_ck(planner.jnp.array(xy),basis,tf,tf/50)
                erg=float(metric(ck,planner.jnp.array(val['phi_k'][reference])))
            rows.append(dict(phi_seed=phi_seed,sample_id=int(samples['sample_id'][i]),
                train_rows=int(samples['train_rows'][i]),tf=tf,finite=finite,
                out_of_bounds=bool(not finite or ((xy<0)|(xy>1)).any()),
                out_of_bounds_tolerance=bool(not finite or ((xy< -1e-6)|(xy>1+1e-6)).any()),
                ergodic_metric=erg,ergodic_pass_strict=bool(erg is not None and erg<=.05),
                ergodic_pass_tolerance=bool(erg is not None and erg<=.050001)))
    d.write_csv(folder/'val_results.csv',rows)
    metrics=[r['ergodic_metric'] for r in rows if r['ergodic_metric'] is not None]
    summary=dict(n=len(rows),phi_count=len({r['phi_seed'] for r in rows}),metric_n=len(metrics),
        out_of_bounds_rate=float(np.mean([r['out_of_bounds'] for r in rows])),
        out_of_bounds_tolerance_rate=float(np.mean([r['out_of_bounds_tolerance'] for r in rows])),
        ergodic_mean=float(np.mean(metrics)) if metrics else None,
        ergodic_median=float(np.median(metrics)) if metrics else None,
        ergodic_min=min(metrics) if metrics else None,ergodic_max=max(metrics) if metrics else None,
        ergodic_pass_rate=float(np.mean([r['ergodic_pass_strict'] for r in rows])),
        ergodic_pass_tolerance_rate=float(np.mean([r['ergodic_pass_tolerance'] for r in rows])))
    d.write_json(folder/'val_summary.json',summary)


def run(stage):
    OUT.mkdir(exist_ok=True)
    folder=path_for(stage)
    folder.mkdir(exist_ok=False)
    before=d.formal_metadata()
    assert before==json.loads((d.HERE/'formal_metadata_before.json').read_text())
    train=d.allowed_data('train')
    val=d.allowed_data('val')
    constant=np.flatnonzero(np.ptp(train['targets'],axis=0)==0)
    assert constant.tolist()==[0,1,2,3,98,99]
    d.write_json(folder/'protocol.json',dict(stage=stage,spec=STAGES[stage],constant_dimensions=constant,
        selection_seed=d.SEED,initialization_seed=20261009,training_rng_seed=d.SEED+100,
        reproduction_threshold=dict(max_node_distance=.01,abs_tf_seconds=.01),
        gate='both 8/8 and 64/64; only then a new 480-row training is allowed',
        val_small_model_warning='val for 1/8-row models is diagnostic extrapolation, not full-data generalization',
        full_model_training='batch64 replacement, fixed final weights; no validation checkpoint selection',
        test_used=False))
    results=[run_model(stage,n,train,val,constant) for n in (1,8)]
    gate=all(r['gate_passed'] for r in results)
    # 第1项可以配对评测已有480条模型，但失败门槛阻止任何新的480条训练。
    if stage=='1' or gate:
        results.append(run_model(stage,480,train,val,constant))
    d.write_json(folder/'summary.json',dict(stage=stage,gate_passed=gate,
        new_full_training_executed=bool(stage!='1' and gate),results=results))
    assert d.formal_metadata()==before
    d.write_json(folder/'integrity.json',dict(formal_unchanged=True,test_used=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=list(STAGES))
    parser.add_argument('--evaluate',type=Path)
    args=parser.parse_args()
    if args.evaluate:
        evaluate(args.evaluate)
    else:
        run(args.stage)
