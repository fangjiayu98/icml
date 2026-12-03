"""Calibrate an empirical path law by a bounded monotone probability map."""

import torch
from torch import nn

from archive_time_flux import coordinate_order


class ArchiveMassCalibration(nn.Module):
    def __init__(self, scrambled=False):
        super().__init__()
        self.scrambled = scrambled
        self.head = nn.Sequential(nn.Linear(8,20),nn.SiLU(),nn.Linear(20,2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, paths, probability, observed, level):
        total = paths.sum(1).mean(-1)/level
        history = observed/level
        mean = (total*probability).sum(-1)
        size = ((total-mean[:,None]).square()*probability).sum(-1)
        current = history.mean(-1)
        rms = history.var(-1,unbiased=False)
        quarter = max(1,history.shape[-1]//4)
        change = history[...,-quarter:].mean(-1)-history[...,:quarter].mean(-1)
        features = torch.stack((mean,current,mean-current,
                                (.01+size).log(),(.01+rms).log(),
                                (.01+size).log()-(.01+rms).log(),
                                change,history[...,-1]-current),-1)
        scale,offset = self.head(features.clamp(-8.,8.)).unbind(-1)
        scale = (.55*scale.tanh()).exp()
        offset = .9*offset.tanh()
        order = total.argsort(dim=-1,stable=True)
        if self.scrambled:
            order = order[:,coordinate_order(total.shape[-1],total.device)]
        weights = probability.gather(1,order).double()
        weights = weights/weights.sum(-1,keepdim=True)
        edges = weights.cumsum(-1)
        inner = edges[...,:-1].clamp(1.e-12,1.-1.e-12)
        mapped = (scale[:,None]*inner.logit()+offset[:,None]).sigmoid()
        mapped = torch.where(edges[...,:-1]<=0.,0.,mapped)
        mapped = torch.where(edges[...,:-1]>=1.,1.,mapped)
        zero,one = torch.zeros_like(edges[...,:1]),torch.ones_like(edges[...,:1])
        calibrated = torch.cat((zero,mapped,one),-1).diff(dim=-1)
        calibrated = calibrated.masked_fill(weights<=0.,0.)
        calibrated = calibrated/calibrated.sum(-1,keepdim=True)
        return torch.zeros_like(probability).scatter(1,order,calibrated.to(probability.dtype))
