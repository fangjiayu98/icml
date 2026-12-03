"""Move archival observations between monotone level charts."""

import torch


def quantile_chart(history):
    values=history.sort(dim=-1).values
    n=history.shape[-1]
    low=values[...,round(.10*(n-1))]
    median=values[...,round(.50*(n-1))]
    high=values[...,round(.90*(n-1))]
    return median[...,None], (median-low).clamp_min(.08)[...,None], (high-median).clamp_min(.08)[...,None]


def transport_level(path, reference, observed, nonlinear):
    center, lower, upper = quantile_chart(reference)
    target, target_lower, target_upper = quantile_chart(observed)
    difference = path-center
    if nonlinear:
        left = target_lower/lower
        right = target_upper/upper
        scale = torch.where(difference<0.,left,right)
    else:
        scale = (target_lower+target_upper)/(lower+upper)
    return target + difference*scale.clamp(.33,3.)
