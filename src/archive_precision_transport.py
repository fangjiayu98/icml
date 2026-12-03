"""Shrink a proposed trajectory shift using agreement among reference views."""

import torch
from torch import nn


class ArchivePrecisionTransport(nn.Module):
    def __init__(self, horizon, diagonal=False):
        super().__init__()
        self.diagonal = diagonal
        t = torch.linspace(-1.,1.,horizon)
        polynomial = torch.stack((torch.ones_like(t),t,.5*(3.*t.square()-1.),
                                  .5*(5.*t.pow(3)-3.*t)),-1)
        self.register_buffer("basis",torch.linalg.qr(polynomial).Q)
        self.head = nn.Sequential(nn.Linear(4,14),nn.SiLU(),nn.Linear(14,2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, delta, query, donor, probability, channel_weights):
        differences = ((query[:,None]-donor)*channel_weights[None,None,:,None,None]).sum(2)
        chart = differences@self.basis
        common = chart.mean(-2)
        remainder = chart-common[...,None,:]
        co_weight = probability[...,None,None]
        signal = ((common[...,None]*common[...,None,:])*co_weight).sum(1)
        scatter = (remainder.transpose(-1,-2)@remainder/chart.shape[-2]*co_weight).sum(1)
        magnitude = signal.diagonal(dim1=-2,dim2=-1).mean(-1)
        uncertainty = scatter.diagonal(dim1=-2,dim2=-1).mean(-1)
        history = (query[...,1,:]*channel_weights[None,:,None]).sum(1)
        features = torch.stack(((magnitude+.001).log(),(uncertainty+.001).log(),
                                history.mean(-1),history.std(-1,unbiased=False)),-1)
        precision,blend = self.head(features.clamp(-8.,8.)).unbind(-1)
        penalty = .65*(2.*precision.sigmoid())
        strength = .55*blend.sigmoid()
        eye = torch.eye(self.basis.shape[-1],device=delta.device,dtype=delta.dtype)
        stable = (.003+.05*(magnitude+uncertainty))[:,None,None]*eye
        signal = signal+stable
        scatter = scatter+.20*stable
        if self.diagonal:
            signal = torch.diag_embed(signal.diagonal(dim1=-2,dim2=-1))
            scatter = torch.diag_embed(scatter.diagonal(dim1=-2,dim2=-1))
        system = signal+penalty[:,None,None]*scatter
        posterior = signal@torch.linalg.solve(system,eye.expand_as(system))
        coordinates = delta@self.basis
        repair = torch.einsum("bij,bkcj->bkci",posterior-eye,coordinates)@self.basis.T
        return delta+strength[:,None,None,None]*repair
