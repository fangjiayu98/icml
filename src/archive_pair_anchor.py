"""Learn a transport action in the convex hull of paired observable differences."""

import torch
from torch import nn


class ArchivePairAnchor(nn.Module):
    def __init__(self, pooled=False):
        super().__init__()
        self.pooled = pooled
        self.rule = nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,4))
        nn.init.zeros_(self.rule[-1].weight)
        nn.init.zeros_(self.rule[-1].bias)

    def forward(self, query, donor, selector, probability, center, scale):
        delta = query[:,None]-donor
        current = query[...,1,:]
        archived = donor[...,1,:]
        average_gap = delta[...,1,:].mean(-1)
        shape_gap = delta[...,1,:].std(-1,unbiased=False)
        disagreement = delta.mean(-1).std(-1,unbiased=False)
        level = center/scale
        quiet = ((current+level[:,None]).abs()<.1).to(current.dtype).mean(-1)
        def expand(values):
            return values[:,None].expand_as(archived[...,0])
        features = torch.stack((expand(current.mean(-1)),
                                expand(current.std(-1,unbiased=False)),
                                archived.mean(-1),archived.std(-1,unbiased=False),
                                average_gap,shape_gap,disagreement,expand(quiet)),-1)
        if self.pooled:
            mass = probability[...,None,None]
            features = (features*mass).sum(1,keepdim=True).expand_as(features)
        logits = self.rule(features.clamp(-8.,8.))
        prior = torch.cat((selector.clamp_min(1.e-10).log(),
                           selector.new_full(selector.shape[:-1]+(1,),-3.)),dim=-1)
        weight = (logits+prior[:,None]).softmax(-1)[...,:3]
        return (delta*weight[...,None]).sum(-2)
