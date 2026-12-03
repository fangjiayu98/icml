"""Regularize a forecast law by conditioning its own earlier scenario measure."""

from copy import copy
from functools import lru_cache

import torch


def path_coordinates(aggregate):
    """Log mass and square-root temporal composition on the same path."""
    total = aggregate.sum(-1, keepdim=True)
    length = aggregate.shape[-1]
    composition = (aggregate + .01) / (total + .01 * length)
    location = (total / length + .05).log()
    return torch.cat((location, composition.sqrt()), dim=-1)


def update_weights(paths, prior, observed):
    """Soft likelihood for the newly observed prefix with robust local bandwidth."""
    prefix = (paths + .05).log()
    realized = (observed + .05).log()
    mean = (prefix * prior[..., None]).sum(1, keepdim=True)
    variance = ((prefix - mean).square() * prior[..., None]).sum(1, keepdim=True)
    scale = (.16 + variance).sqrt()
    distance = (prefix - realized[:, None]) / scale
    likelihood = -(1 + distance.square()).sqrt().mean(-1)
    posterior = ((prior + 1e-9).log() + 2.0 * likelihood).softmax(-1)
    # Retain prior support when coarse scenario coverage makes updating noisy.
    return .88 * posterior + .12 * prior


def energy_distance(current, weights, earlier, posterior, confidence=None):
    """Nonnegative energy distance between two weighted path measures."""
    options = {"compute_mode": "donot_use_mm_for_euclid_dist"}
    cross = torch.cdist(current, earlier, **options)
    within = torch.cdist(current, current, **options)
    previous = torch.cdist(earlier, earlier, **options)
    cross_value = torch.einsum("bij,bi,bj->b", cross, weights, posterior)
    within_value = torch.einsum("bij,bi,bj->b", within, weights, weights)
    previous_value = torch.einsum("bij,bi,bj->b", previous, posterior, posterior)
    discrepancy = cross_value-.5*(within_value+previous_value)
    if confidence is not None:
        discrepancy = discrepancy*confidence
    return discrepancy.mean()


@lru_cache(maxsize=20)
def nested_history(entry, delta):
    """Restrict earlier history to samples still visible at the later origin."""
    current = entry.observation_mask
    if current is None:
        current = torch.ones(entry.context,device=entry.device,dtype=torch.bool)
    retained = torch.zeros_like(current)
    retained[delta:] = current[delta:] & current[:-delta]
    return masked_history(entry, retained)


def masked_history(entry, retained):
    restricted = copy(entry)
    restricted.observation_mask = retained
    missing = (~retained).nonzero().flatten()
    restricted.contiguous_observed = entry.context
    if len(missing):
        restricted.contiguous_observed -= int(missing[-1])+1
    restricted.observable_taps = retained[entry.reference_times+entry.context]
    restricted.archive_panel = entry.archive_panel*restricted.observable_taps
    return restricted


@lru_cache(maxsize=20)
def rolling_views(entry, delta):
    """Construct nested forecast information without unrelated hidden samples."""
    initial = nested_history(entry, delta)
    visible = torch.zeros_like(initial.observation_mask)
    visible[:-delta] = initial.observation_mask[delta:]
    visible[-delta:] = True
    later = masked_history(entry, visible)
    # At a simulated later origin the observed archive remains frozen.
    later.archive_delay = delta
    return initial, later


def tower_loss(model, context, x, origins, paths, weights, delta):
    """Match a direct later marginal to the law obtained by advancing time."""
    h, batch = paths.shape[-1], len(paths)
    branches = 2
    with torch.no_grad():
        locations = (torch.arange(branches,device=paths.device)+torch.rand(
            (batch,1),device=paths.device))/branches
        indices = torch.searchsorted(weights.cumsum(-1),locations).clamp_max(weights.shape[-1]-1)
        gathered = indices[:,None,:,None].expand(-1,paths.shape[1],-1,delta)
        pseudo = paths[...,:delta].gather(2,gathered).transpose(1,2)
        new_values = (pseudo-context.center[None,None,:,None])/context.scale[None,None,:,None]
        retained = x[...,delta:][:,None].expand(-1,branches,-1,-1)
        history = torch.cat((retained,new_values),-1).flatten(0,1)
        shifted = (origins[:,None]+delta).expand(-1,branches).reshape(-1)
        curves, probability = model(history,shifted,context)
        aggregate = curves[...,:h-delta].sum(1)/context.level
        target = path_coordinates(aggregate).reshape(batch,-1,h-delta+1)
        probability = probability.reshape(batch,-1)/branches
    direct = path_coordinates(paths[...,delta:].sum(1)/context.level)
    return energy_distance(direct,weights,target,probability)


def consistency_loss(model,entry,points,paths,weights,nested=False,credible=False):
    """Recondition the earlier measure on now available history and align overlaps."""
    h, c = entry.horizon, entry.context
    delta = int(torch.randint(max(2, h // 4), max(3, h // 2 + 1), ()))
    with torch.no_grad():
        earlier, _ = entry.batch(points - delta)
        earlier_entry = nested_history(entry,delta) if nested else entry
        paths_before, prior = model(earlier, points - delta + c, earlier_entry)
        prior_paths = paths_before.sum(1) / entry.level
        times = points[:, None] + c - delta + torch.arange(delta, device=entry.device)
        observed = entry.aggregate[times]
        confidence = None
        if credible:
            steps = torch.arange(-min(h,earlier_entry.contiguous_observed),0,device=entry.device)
            past_times = points[:,None]+c-delta+steps
            posterior,confidence = credible_update(prior_paths[...,:delta],prior,
                                                  observed,entry.aggregate[past_times])
        else:
            posterior = update_weights(prior_paths[..., :delta], prior, observed)
        past = path_coordinates(prior_paths[..., delta:])
    present = path_coordinates(paths[..., : h - delta].sum(1) / entry.level)
    return energy_distance(present,weights,past,posterior,confidence)


def condition_curves(prefix, suffix, weights, observed):
    """Update curve atoms in a scalar observed tangent direction."""
    # Whiten the prefix by its empirical marginal variances, then retain the
    # direction of the realized innovation as a single linear observation.
    chart = (prefix + .05).log()
    target = (observed + .05).log()
    mean = (chart * weights[..., None]).sum(1, keepdim=True)
    centered = chart - mean
    variance = (centered.square() * weights[..., None]).sum(1)
    scale = (.04 + variance).sqrt()
    innovation = (target - mean[:, 0]) / scale
    direction = innovation / innovation.norm(dim=-1, keepdim=True).clamp_min(.01)
    predictor = ((centered / scale[:, None]) * direction[:, None]).sum(-1)
    event = (innovation * direction).sum(-1)
    prior_variance = (predictor.square() * weights).sum(-1)
    observation_variance = torch.full_like(prior_variance, 1.25)
    response = (suffix + .05).log()
    response_mean = (response * weights[..., None]).sum(1, keepdim=True)
    covariance = ((response - response_mean) * (weights * predictor)[..., None]).sum(1)
    predictability = prior_variance / (prior_variance + observation_variance)
    regression = covariance / (prior_variance[:, None] + .01)
    shift = (predictability * event.clamp(max=3.5))[:, None, None]
    shrink = (1. - (1. - predictability).sqrt())[:, None]
    action = regression[:, None] * (shift - (shrink * predictor)[..., None])
    # Work with a translated positive chart and map back to ordinary levels.
    return ((response + action.clamp(-.7, .7)).exp() - .05).clamp_min(0.)


def conditional_path_score(paths, weights, outcomes, level):
    """Train the scenario law with a proper score after revealing a prefix."""
    h = paths.shape[-1]
    split = int(torch.randint(max(2,h//4),max(3,h//2+1),()))
    scenario = paths.sum(1) / level
    actual = (outcomes.sum(1) / level).clamp_min(0.)
    future = condition_curves(scenario[...,:split],scenario[...,split:],
                              weights,actual[:,:split])
    reported = path_coordinates(future)
    realized = path_coordinates(actual[:,None,split:])
    return energy_distance(reported,weights,realized,torch.ones_like(weights[:,:1]))


def credible_update(paths,prior,observed,history):
    """Infer weights and evidence from robust, locally scaled prefix innovations."""
    coordinates = (paths+.05).log()
    target = (observed+.05).log()
    history = (history+.05).log()
    noise = history.diff(dim=-1).abs().median(-1).values
    center = (coordinates*prior[...,None]).sum(1,keepdim=True)
    variance = ((coordinates-center).square()*prior[...,None]).sum(1,keepdim=True)
    unit = (variance+(.004+1.5*noise).square()[:,None,None]).sqrt()
    normalized = (coordinates-target[:,None])/unit
    discrepancy = torch.log1p(normalized.square()).mean(-1)
    log_weight = (prior+1.e-9).log()-1.6*discrepancy
    evidence = log_weight.logsumexp(-1).exp().clamp(0.,1.)
    posterior = log_weight.softmax(-1)
    concentration = (prior.square().sum(-1)/posterior.square().sum(-1)).clamp(.04,1.)
    confidence = evidence.sqrt()*concentration.sqrt()
    return torch.lerp(prior,posterior,(.2+.7*confidence)[:,None]),confidence
