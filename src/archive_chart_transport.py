"""Translate analogue trajectories in a learned monotone coordinate chart."""

import torch
from torch import nn


class ArchiveChartTransport(nn.Module):
    def __init__(self, tangent=False):
        super().__init__()
        self.tangent = tangent
        self.chart = nn.Sequential(nn.Linear(5,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.chart[-1].weight)
        nn.init.zeros_(self.chart[-1].bias)

    def forward(self, future, query_anchor, case_anchor, observed, center, scale):
        level = center/scale
        visible = observed+level[:,None]
        mean = visible.mean(-1)
        variability = visible.std(-1,unbiased=False)
        end = visible[...,-1]-visible[...,0]
        quiet = (visible.abs()<.10).to(visible.dtype).mean(-1)
        features = torch.stack((mean,variability,end,quiet,level[None].expand_as(mean)),-1)
        curvature = (.045+1.4*(self.chart(features.clamp(-8.,8.)).squeeze(-1)-2.).sigmoid())
        factor = curvature[:,None,:,None]
        origin = level[None,None,:,None]
        y,query,donor = future+origin,query_anchor[:,None]+origin,case_anchor+origin
        chart_shift = ((factor*query).asinh()-(factor*donor).asinh()).clamp(-3.,3.)
        radius = torch.hypot(factor*y,torch.ones_like(y))/factor
        if self.tangent:
            return future+radius*chart_shift
        return future+y*(chart_shift.cosh()-1.)+radius*chart_shift.sinh()
