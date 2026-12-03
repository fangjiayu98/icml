"""Estimate separate transfer confidence for level and temporal shape."""

import torch


def shrink_update(shift, query, donor, weights, visible, scalar_only=False):
    query = (query*weights[:,None]).sum(1)
    donor = (donor*weights[:,None]).sum(2)
    early = (query[:,None,1]-donor[...,1,:])*visible
    recent = (query[:,None,0]-donor[...,0,:])*visible
    n = visible.sum().clamp_min(1)
    mean_early,mean_recent = early.sum(-1,keepdim=True)/n,recent.sum(-1,keepdim=True)/n
    e = (early-mean_early)*visible
    r = (recent-mean_recent)*visible
    # Shrink against additive discrepancies at two observed ages, with
    # stronger reliability shrinkage when only a few common taps were seen.
    noise = .015+(e-r).square().sum(-1,keepdim=True)/n.sqrt()
    level = (mean_early*mean_recent+noise)/(mean_early.square()+noise)
    curve = ((e*r).sum(-1,keepdim=True)/n+noise)/(e.square().sum(-1,keepdim=True)/n+noise)
    level = .45+.55*level.clamp(0.,1.25)
    curve = .45+.55*curve.clamp(0.,1.25)
    midpoint = shift.mean(-1,keepdim=True)
    departure = shift-midpoint
    if scalar_only:
        flat = midpoint.square()
        local = departure.square().mean(-1,keepdim=True)
        energy = flat+local
        amplitude = ((flat*level[:,:,None].square()+local*curve[:,:,None].square())/
                     energy.clamp_min(1.e-12)).sqrt()
        return shift*torch.where(energy>0.,amplitude,1.)
    return level[:,:,None]*midpoint+curve[:,:,None]*departure
