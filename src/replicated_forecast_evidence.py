"""Estimate reliability by replaying two forecasts of the same observed prefix."""
import torch

from audit_observed_innovation_transfer import moments


def replay_evidence(model, x, raw, origin, ctx):
    h = ctx.horizon
    if ctx.observation_mask is not None:
        x = x * ctx.observation_mask
    lag = max(2, h // 6)
    leads = (lag, min(h, max(lag + 1, h // 3)))
    target = raw[:, -lag:].sum(0, dtype=torch.float64) / ctx.level
    features = []
    for lead in leads:
        earlier = torch.nn.functional.pad(x[..., :-lead], (lead, 0))
        pos = torch.tensor([origin - lead], device=x.device)
        src = getattr(model, "evidence_source", model.source)
        a, p = src(earlier, pos, ctx)
        a = a[:, :, lead-lag:lead].sum(0, dtype=torch.float64) / ctx.level
        m, s = moments(a, p)
        u = (p[:, None] * ((target - a) / (.3 * s)).sigmoid()).sum(0)
        z = torch.special.ndtri(u.clamp(.02, .98))
        time = torch.linspace(-1., 1., lag, device=x.device, dtype=z.dtype)
        features.append(torch.stack((z.mean(), (time * z).mean(),
                                     (z.square().mean() + 1.e-8).sqrt())))
    early, late = features
    center = .5 * (early + late)
    # Use disagreement as a noise proxy. The two replay errors may be correlated.
    noise = .25 * (early - late).square()
    return torch.cat((center, noise))


def likelihood_distance(observation, archive, mode):
    query, query_noise = observation.chunk(2)
    states, noise = archive.chunk(2, dim=1)
    signal = states.var(0, unbiased=False).clamp_min(.22**2)
    if mode == "replica_mismatch":
        states, noise = states.roll(len(states) // 2, 0), noise.roll(len(noise) // 2, 0)
    if mode == "replica_constant":
        query_noise = noise.mean(0)
        noise = query_noise.expand_as(noise)
    uncertainty = signal + noise + query_noise
    distance = (states - query).square() / uncertainty + (uncertainty / signal).log()
    return distance.mean(1)
