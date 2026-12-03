"""Query-dependent mixtures of periodic distances on archive dates."""

import torch
from torch import nn


class AdaptivePeriodMetric(nn.Module):
    def __init__(self, scale_only=False):
        super().__init__()
        self.scale_only = scale_only
        self.conditions = nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,8))
        nn.init.zeros_(self.conditions[-1].weight)
        nn.init.zeros_(self.conditions[-1].bias)

    def forward(self, observed, context):
        current,previous = observed[:,0],observed[:,1]
        velocity = current.diff(dim=-1)
        daily = (current-previous).square().mean(-1)
        weekly = (current-observed[:,7]).square().mean(-1)
        features = torch.stack((current.mean(-1),current.std(-1,unbiased=False),
                                (daily+.001).log(),(weekly+.001).log(),
                                current[...,-1]-current[...,0],
                                velocity.abs().mean(-1),
                                context.period_strength.expand(len(current)),
                                context.endpoint_reliability.expand(len(current))),-1)
        raw = self.conditions(features.clamp(-8.,8.))
        nominal = raw.new_tensor([7*context.horizon,5*context.horizon,3*context.horizon])
        periods = torch.cat((nominal,context.periods[:4].to(raw.dtype)))
        priors = torch.cat((raw.new_tensor([.6,.0,-.5]),context.period_prior[:4].clamp(-5.,0.)))
        weight = (raw[...,:7]+priors).softmax(-1)
        amount = .65*(raw[...,7]-1.5).sigmoid()
        return periods,weight,amount,self.scale_only


def periodic_distance(origins, archive, nominal, available, specification):
    periods,weights,amount,scale_only = specification
    lag = (origins[:,None]-archive[None])[...,None]/periods
    wrapped = lag.remainder(1.)
    alternate = (7.*torch.minimum(wrapped,1.-wrapped)*weights[:,None]).sum(-1)
    if scale_only:
        # Match mean phase cost at every origin. The baseline circle retains
        # its fixed shape, so only its strength can change.
        normal = (nominal*available).sum(-1,keepdim=True)
        intensity = (alternate*available).sum(-1,keepdim=True)
        count = available.sum(-1,keepdim=True)
        decrease = nominal*(intensity/normal.clamp_min(1.e-8)).clamp(0.,1.)
        ratio = ((intensity-normal)/(3.5*count-normal).clamp_min(1.e-8)).clamp(0.,1.)
        increase = torch.lerp(nominal,torch.full_like(nominal,3.5),ratio)
        alternate = torch.where(count==0,nominal,torch.where(intensity<normal,decrease,increase))
    return torch.lerp(nominal,alternate,amount[:,None])
