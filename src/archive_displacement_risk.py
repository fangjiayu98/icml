"""Learn conditional level and shape gains from proper-score counterfactuals."""

import torch
from torch import nn

from stratified_transport import weighted_crps


class ArchiveDisplacementRisk(nn.Module):
    def __init__(self, shared=False):
        super().__init__()
        self.shared = shared
        self.head = nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,10))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("grid",torch.linspace(0.,2.,5))
        self.training_evidence = None
        self.training_strength = None

    def forward(self, outcome, shift, weights, query, context):
        level_shift = shift.mean(-1,keepdim=True)
        shape_shift = shift-level_shift
        physical_scale = context.scale/context.level
        level = (level_shift*physical_scale[None,None,:,None]).sum(2)
        shape = (shape_shift*physical_scale[None,None,:,None]).sum(2)
        observed = (query*physical_scale[None,:,None]).sum(1)
        level_radius = (weights*level.squeeze(-1).square()).sum(-1)
        shape_radius = (weights*shape.square().mean(-1)).sum(-1)
        total_variation = observed.diff(dim=-1).abs().mean(-1)
        features = torch.stack((observed.mean(-1),observed.std(-1,unbiased=False),
                               observed[..., -1]-observed[..., 0],total_variation,
                               (level_radius+1.e-8).sqrt(),(shape_radius+1.e-8).sqrt()),-1)
        logits = self.head(features.clamp(-8.,8.)).view(len(query),2,-1)
        if self.shared:
            logits = logits.mean(1,keepdim=True)
        strength = (logits.softmax(-1)*self.grid).sum(-1)
        if self.shared:
            strength = strength.expand(-1,2)
        if self.training and self.training_strength is not None:
            strength = 1.+self.training_strength*(strength-1.)
        alpha,beta = strength.unbind(-1)
        if self.training:
            anchor = (outcome*physical_scale[None,None,:,None]).sum(2)+context.center.sum()/context.level
            self.training_evidence = (anchor.detach(),level.detach(),shape.detach(),weights.detach(),logits)
        return outcome+alpha[:,None,None,None]*level_shift+beta[:,None,None,None]*shape_shift

    def auxiliary_loss(self, target):
        center,level,shape,weights,logits = self.training_evidence
        self.training_evidence = None
        n,k,h = center.shape
        with torch.no_grad():
            if self.shared:
                a,b = self.grid,self.grid
            else:
                a,b = [value.flatten() for value in torch.meshgrid(self.grid,self.grid,indexing="ij")]
            curve = (center[:,None]+a[None,:,None,None]*level[:,None]
                     +b[None,:,None,None]*shape[:,None]).clamp_min(0.)
            risk = weighted_crps(curve.reshape(-1,1,k,h),
                                 target[:,None,None].expand(-1,len(a),-1,-1).reshape(-1,1,h),
                                 weights[:,None].expand(-1,len(a),-1).reshape(-1,k),
                                 per_origin=True).view(n,-1)
            middle = len(a)//2
            temperature = .006+.20*risk[:,middle:middle+1]
            prior = -.5*((a-1.).square()+(b-1.).square())
            mass = (prior[None]-(risk-risk[:,middle:middle+1])/temperature).softmax(-1)
            if self.shared:
                truth = mass[:,None]
            else:
                matrix = mass.reshape(n,len(self.grid),len(self.grid))
                truth = torch.stack((matrix.sum(2),matrix.sum(1)),1)
        return (truth*(truth.clamp_min(1.e-12).log()-logits.log_softmax(-1))).sum(-1).mean()
