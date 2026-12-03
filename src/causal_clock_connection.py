"""Parallel transport between observed positive curve shapes."""

import torch
from torch import nn


def clock_distribution(levels):
    """Normalize observed aggregate levels into a temporal probability measure."""
    supported = levels.clamp_min(0.) + .025
    return supported/supported.sum(-1,keepdim=True), supported.mean(-1,keepdim=True)


def monotone_kernel(source, target):
    """Return the increasing transport kernel from source to target."""
    source_end = source.cumsum(-1)
    target_end = target.cumsum(-1)
    left = torch.maximum((target_end-target)[...,None], (source_end-source)[...,None,:])
    right = torch.minimum(target_end[...,None],source_end[...,None,:])
    amount = (right-left).clamp_min(0.)
    column_mass = amount.sum(-2,keepdim=True)
    normalizer = torch.where(column_mass>0.,column_mass,1.)
    identity = torch.eye(source.shape[-1],dtype=source.dtype,device=source.device)
    return torch.where(column_mass>0.,amount/normalizer,identity)


class CausalClockConnection(nn.Module):
    """Estimate the observed time correspondence and lift it to each scenario."""

    def __init__(self):
        super().__init__()
        self.control = nn.Sequential(nn.Linear(5,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.control[-1].bias)

    def forward(self, current, previous, future, context):
        center = context.center[None,None,:,None]
        scale = context.scale[None,None,:,None]
        old = (previous*scale+center).clamp_min(0.)
        now = (current[:,None]*scale+center).clamp_min(0.)
        values = (future*scale+center).clamp_min(0.)
        source, source_level = clock_distribution(old.sum(-2)/context.level)
        target, target_level = clock_distribution(now.sum(-2)/context.level)
        kernel = monotone_kernel(source,target)
        clock = torch.linspace(0.,1.,source.shape[-1],device=source.device,dtype=source.dtype)
        distance = (clock[:,None]-clock[None,:]).abs()
        movement = (kernel*source[...,None,:]*distance).sum((-1,-2))
        deformation = (kernel*source[...,None,:]*distance.square()).sum((-1,-2))
        level = (target_level/source_level).log().squeeze(-1)
        variation = (target.diff(dim=-1).square().mean(-1)*source.shape[-1]**2+.0001).sqrt()
        support = context.period_strength.expand_as(movement)
        features = torch.stack((movement,deformation,level,variation.expand_as(movement),support),-1)
        strength, metric = self.control(features.clamp(-5.,5.)).sigmoid().unbind(-1)
        aligned = values@kernel.transpose(-1,-2)
        # A shared time action moves each channel without changing its total.
        action = .72*strength*support
        relocated = torch.lerp(values,aligned,action[...,None,None])
        revised = (relocated-center)/scale
        revised = torch.where((action>0.)[...,None,None],revised,future)
        return revised, (2.*metric*support*movement)


def phase_displacement(innovation, current, previous, weight, strength, point_values=False):
    """Move signed forecast displacement between precursor activity clocks."""
    def activity(curves):
        variation = curves.diff(dim=-1).abs()
        variation = torch.cat((variation[..., :1], variation), dim=-1)
        pooled = (variation * weight[..., None]).sum(-2)
        # Add uniform mass so flat segments have a well-defined clock.
        return clock_distribution(pooled / (.12 + pooled.mean(-1, keepdim=True)))[0]

    source = activity(previous)
    target = activity(current)[:, None]
    kernel = monotone_kernel(source, target)
    if point_values:
        # A residual ordinate is averaged over the target phase cell.
        # This pulls back constant curves exactly under any clock change.
        coupling = kernel * source[..., None, :]
        kernel = coupling / coupling.sum(dim=-1, keepdim=True).clamp_min(1.e-8)
    moved = innovation @ kernel.transpose(-1, -2)
    return torch.lerp(innovation, moved, strength[:, None, None, None])
