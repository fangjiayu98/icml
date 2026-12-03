"""Mass redistribution along time from observed cumulative profile differences."""

import torch
from torch.nn.functional import pad


def coordinate_order(horizon, device):
    generator = torch.Generator(device="cpu").manual_seed(917)
    return torch.randperm(horizon,generator=generator).to(device)


def time_flux(paths, query, donor, strength, order=None, visible=None):
    """Move each path's mass locally while preserving its channel totals."""
    if order is not None:
        paths, query, donor = paths[...,order], query[...,order], donor[...,order]

        if visible is not None:
            visible = visible[order]

    query_mass = query.sum(-1,keepdim=True)
    donor_mass = donor.sum(-1,keepdim=True)
    query_cdf = query.cumsum(-1)[...,:-1]/query_mass.clamp_min(1.e-9)
    donor_cdf = donor.cumsum(-1)[...,:-1]/donor_mass.clamp_min(1.e-9)
    supported = (query_mass > 1.e-9) & (donor_mass > 1.e-9)
    speed = strength*((donor_cdf-query_cdf)*paths.shape[-1]).tanh()*supported
    if visible is not None:
        speed = speed * (visible[:-1] & visible[1:])
    flux = speed.clamp_min(0)[:,:,None,:]*paths[...,:-1]
    flux = flux + speed.clamp_max(0)[:,:,None,:]*paths[...,1:]
    moved = paths + pad(flux,(1,0)) - pad(flux,(0,1))
    return moved if order is None else moved[...,order.argsort()]


def replay_alignment(current, donor, previous, donor_previous, strength, order=None, visible=None):
    """Estimate how much of an observed historical update improved alignment."""
    # The preceding pair supplies the correction. The more recent pair
    # supplies an observed replay target, strictly before the forecast origin.
    if visible is not None:
        current,donor = current*visible,donor*visible
        previous,donor_previous = previous*visible,donor_previous*visible
    current_total = current.sum(-1,keepdim=True)
    donor_total = donor.sum(-1,keepdim=True)
    current = current/current_total.clamp_min(1.e-9)
    donor = donor/donor_total.clamp_min(1.e-9)
    corrected = time_flux(donor[:,:,None,:],previous,donor_previous,strength,order,visible).squeeze(2)
    if order is not None:
        current,donor,corrected = current[...,order],donor[...,order],corrected[...,order]
    target_cdf = current.cumsum(-1)[...,:-1]
    donor_cdf = donor.cumsum(-1)[...,:-1]
    corrected_cdf = corrected.cumsum(-1)[...,:-1]
    motion = (corrected_cdf-donor_cdf).abs()
    gain = (target_cdf-donor_cdf).abs()-(target_cdf-corrected_cdf).abs()
    score = gain.sum(-1,keepdim=True)/motion.sum(-1,keepdim=True).clamp_min(1.e-6)
    supported = (current_total > 1.e-9) & (donor_total > 1.e-9)
    return score.clamp(0.,1.)*supported
