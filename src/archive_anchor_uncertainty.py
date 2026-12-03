"""Propagate uncertainty in the anchor choice through the trajectory law."""

import torch
from torch import nn

from archive_time_flux import coordinate_order


def expand_anchor_law(paths, probability, motion, anchor_mass, strength):
    magnitude = paths[...,None,:]+strength[:,None,None,None,None]*motion
    positive = magnitude.clamp_min(0.)
    mean = (positive*anchor_mass[:,None,None,:,None]).sum(-2)
    # Remove the mean change introduced by clipping, including exact zero paths.
    positive = positive*(paths/mean.clamp_min(torch.finfo(mean.dtype).tiny))[...,None,:]
    curves = positive.transpose(2,3).flatten(1,2)
    mass = (probability[...,None]*anchor_mass[:,None]).flatten(1,2)
    return curves,mass


class ArchiveAnchorUncertainty(nn.Module):
    def __init__(self, shuffled=False):
        super().__init__()
        self.shuffled = shuffled
        self.gain = nn.Sequential(nn.Linear(4,14),nn.SiLU(),nn.Linear(14,1))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.constant_(self.gain[-1].bias,-1.1)

    def forward(self, paths, mass, query, donor, selector, base_probability,
                channel_weights, path_scale, lower):
        anchor_mass = (selector*channel_weights[None,:,None]).sum(1)
        anchor_mass = anchor_mass/anchor_mass.sum(-1,keepdim=True)
        shift = query[:,None]-donor
        center = (shift*anchor_mass[:,None,None,:,None]).sum(-2,keepdim=True)
        residual = shift-center
        radius = (residual.square().mean((-1,-2,-3))*base_probability).sum(-1)
        residual = residual*path_scale[None,None,:,None,None]
        substitute = .5*(residual+residual.roll(1,dims=1))
        latest = (query[...,1,:]*channel_weights[None,:,None]).sum(1)
        features = torch.stack((latest.mean(-1),latest.std(-1,unbiased=False),
                                latest[...,-1]-latest[...,0],(radius+1.e-8).sqrt()),-1)
        strength = .6*self.gain(features.clamp(-8.,8.)).sigmoid().squeeze(-1)
        motion = torch.cat((residual,substitute,residual*lower[:,:,None,None,None],
                            residual*(2.-lower[:,:,None,None,None])),1)
        if self.shuffled:
            motion = motion[...,coordinate_order(motion.shape[-1],motion.device)]
        return expand_anchor_law(paths,mass,motion,anchor_mass,strength)
