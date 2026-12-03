"""Score the distribution of future distance from a causal trajectory anchor."""

import torch

from stratified_transport import weighted_crps


def radial_score(paths, target, probability, recent, mask, center, scale, unit, scrambled=False):
    observed_mean = (recent*mask).sum(-1,keepdim=True)/mask.sum().clamp_min(1)
    anchor = torch.where(mask,recent,observed_mean)
    if scrambled:
        anchor = anchor.roll(anchor.shape[-1]//2,dims=-1)
    anchor = anchor*scale[:,None]+center[:,None]
    path_distance = ((paths-anchor[:,:,None])/unit[None,:,None,None]).square().mean((1,3))
    true_distance = ((target-anchor)/unit[None,:,None]).square().mean((1,2))
    return weighted_crps(
        (path_distance+1.e-8).sqrt()[:,None,:,None],
        (true_distance+1.e-8).sqrt()[:,None,None],probability)
