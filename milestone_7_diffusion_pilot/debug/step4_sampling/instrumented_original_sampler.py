def sample_with_trace(condition, generator):
    x = torch.randn((1, 101), generator=generator)
    for step in reversed(range(STEPS)):
        before = x.clone()
        t = torch.tensor([step])
        predicted_noise = models['diffusion'](torch.cat((x, time_embedding(t), condition), dim=1))
        mean = (x - beta[step] / (1 - alpha_bar[step]).sqrt() * predicted_noise) / alpha[step].sqrt()
        if step:
            x = mean + posterior_variance[step].sqrt() * torch.randn(x.shape, generator=generator)
        else:
            x = mean
        record_step(step, before, predicted_noise, mean, x)
    return x[0].numpy() * norm['y_std'] + norm['y_mean']
