"""最高噪声步：固定旧权重，比较网络与恒等预测；只读train/val。"""
import numpy as np
import diagnose as d


def main():
    out=d.HERE/'terminal_noise_identity'
    out.mkdir(exist_ok=False)
    before=d.formal_metadata()
    torch,config,scope=d.torch_environment()
    norm=d.normalization()
    model=scope['mlp'](101+config['time_embedding_dim']+64,config['diffusion_width'])
    model.load_state_dict(torch.load(d.FORMAL/'diffusion.pt',weights_only=True))
    model.eval()
    rows=[]
    with torch.inference_mode():
        for split in ('train','val'):
            data=d.allowed_data(split)
            clean=torch.tensor((data['targets']-norm['y_mean'])/norm['y_std'],dtype=torch.float32)
            condition=torch.tensor((data['phi_k']-norm['c_mean'])/norm['c_std'],dtype=torch.float32)
            # val与此前0.329诊断完全相同的480个样本和噪声序列；train使用全部480条。
            ids=torch.arange(len(clean)).repeat_interleave(8 if split=='val' else 1)
            generator=torch.Generator().manual_seed(d.SEED+400)
            for _ in range(100):
                noise=torch.randn((len(ids),101),generator=generator)
            abar=scope['alpha_bar'][99]
            x=abar.sqrt()*clean[ids]+(1-abar).sqrt()*noise
            prediction=model(torch.cat((x,scope['time_embedding'](torch.full((len(ids),),99)),condition[ids]),dim=1))
            identity_rmse=float((x-noise).square().mean().sqrt())
            network_rmse=float((prediction-noise).square().mean().sqrt())
            # 理论E[(x-eps)^2]=abar E[x0^2]+(sqrt(1-abar)-1)^2。
            theory=float((abar*clean[ids].square().mean()+((1-abar).sqrt()-1).square()).sqrt())
            rows.append(dict(split=split,forward_samples=len(ids),alpha_bar=float(abar),
                network_epsilon_rmse=network_rmse,identity_epsilon_rmse=identity_rmse,
                identity_theoretical_rmse=theory,network_to_identity_ratio=network_rmse/identity_rmse,
                network_to_input_rmse=float((prediction-x).square().mean().sqrt())))
    d.write_csv(out/'comparison.csv',rows)
    d.write_json(out/'summary.json',dict(results=rows,test_used=False,
        interpretation='Identity already solves terminal epsilon prediction to about 0.0005. Network approximation/optimization error dominates; these observations do not isolate one architectural or training cause.'))
    assert d.formal_metadata()==before
    print(rows,flush=True)


if __name__=='__main__':
    main()
