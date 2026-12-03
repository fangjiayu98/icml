"""Construct both forecast anchors from the same available recurrence taps."""

import torch

from archive_time_flux import coordinate_order


def observed_phase_views(query, context, nearest, local, scrambled=False):
    h = context.horizon
    lag = torch.arange(h,device=query.device).remainder(context.period)-context.period
    if scrambled:
        lag = lag[coordinate_order(h,query.device)]
    recent = query[...,lag]
    donor_origins = context.archive[nearest]
    donor = context.normalized.T[donor_origins[...,None]+lag].transpose(-2,-1)
    curves = torch.cat((donor,local[:,nearest.shape[1]:]),1)
    available = (torch.ones_like(lag,dtype=torch.bool) if context.observation_mask is None else
                 context.observation_mask[lag+context.context])
    return recent,curves,available


def anchor_weights(weights, observed):
    if observed is None:
        return weights[...,None]
    mask = torch.stack((torch.ones_like(observed),torch.ones_like(observed),observed))
    conditional = weights[...,None]*mask
    return conditional/conditional.sum(-2,keepdim=True).clamp_min(1.e-8)
