"""A monotone radial action on one nonnegative scenario measure."""

import torch
from torch import nn


class RadialQuantileField(nn.Module):
    """Learn new peak-to-tail separations without changing each path's shape."""

    def __init__(self):
        super().__init__()
        self.control = nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,4))
        nn.init.zeros_(self.control[-1].weight)
        with torch.no_grad():
            self.control[-1].bias.copy_(torch.tensor([0.,0.,-3.,-3.]))

    def forward(self, paths, weights, history, context):
        h = paths.shape[-1]
        horizon_scale = context.level*h
        total = paths.sum((1,3))/horizon_scale
        physical = history*context.scale[None,:,None]+context.center[None,:,None]
        panel = physical.sum(1).clamp_min(0.)/context.level
        split = min(h,panel.shape[-1]//2)
        recent, previous = panel[:,-split:], panel[:,-2*split:-split]
        profile = recent.mean(-1)
        activity = (recent<.08*recent.amax(-1,keepdim=True)).float().mean(-1)
        move = ((profile+.04)/(previous.mean(-1)+.04)).log()
        volatility = (.0001+recent.diff().square().mean(-1)).sqrt()
        roughness = (.0001+recent.var(-1,unbiased=False)).sqrt()
        logged = (total+.006).log()
        location = (logged*weights).sum(-1)
        scale = (.0001+((logged-location[:,None]).square()*weights).sum(-1)).sqrt()
        features = torch.stack((profile,activity,move,volatility,roughness,
                                location,scale,context.period_strength.expand_as(profile),
                                context.endpoint_reliability.expand_as(profile)),-1)
        movement,temperature,lower,upper = self.control(features.clamp(-5.,5.)).unbind(-1)
        sorted_mass, order = total.sort(-1)
        probability = weights.gather(-1,order)
        rank = probability.cumsum(-1)-.5*probability
        lower_basis = (rank+.025).log()
        upper_basis = -(1.-rank+.025).log()
        lower_basis = lower_basis-(lower_basis*probability).sum(-1,keepdim=True)
        upper_basis = upper_basis-(upper_basis*probability).sum(-1,keepdim=True)
        shape = (sorted_mass+.006).log()-location[:,None]
        slope = (.55+.90*temperature.sigmoid())[:,None]
        position = location+.46*movement.tanh()
        new = position[:,None]+slope*shape
        new = new+(.52*lower.sigmoid())[:,None]*lower_basis
        new = new+(.52*upper.sigmoid())[:,None]*upper_basis
        updated = (new.clamp(-12.,8.).exp()-.006).clamp_min(0.)
        adjusted = torch.zeros_like(total).scatter(-1,order,updated)
        epsilon = torch.finfo(total.dtype).tiny
        amount = torch.minimum(adjusted,6.*total)
        ratio = torch.where(total>0.,amount/total.clamp_min(epsilon),1.)
        return paths*ratio[:,None,:,None]
