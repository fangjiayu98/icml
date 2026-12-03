"""Separate mean motion and relative motion of the analogue trajectories."""

import torch
from torch import nn


class ArchiveBarycentricTransport(nn.Module):
    def __init__(self, common_scale=False):
        super().__init__()
        self.common_scale = common_scale
        self.gain = nn.Sequential(nn.Linear(5,16),nn.SiLU(),nn.Linear(16,2))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def forward(self, shift, probability, observed, channel_weights):
        probability = probability / probability.sum(-1,keepdim=True)
        center = (shift*probability[...,None,None]).sum(1,keepdim=True)
        relative = shift-center
        # The two components are orthogonal in the forecast-probability metric.
        center_energy = (center.square()*channel_weights[None,None,:,None]).sum(2).mean((1,2))
        relative_energy = (relative.square()*channel_weights[None,None,:,None]).sum(2).mean(-1)
        relative_energy = (relative_energy*probability).sum(-1)
        history = (observed*channel_weights[None,:,None]).sum(1)
        features = torch.stack((history.mean(-1),history.std(-1,unbiased=False),
                                history[...,-1]-history[...,0],
                                (center_energy+1.e-8).sqrt(),
                                (relative_energy+1.e-8).sqrt()),-1)
        location, shape = (2.*self.gain(features.clamp(-8.,8.)).sigmoid()).unbind(-1)
        if self.common_scale:
            motion_energy = location.square()*center_energy+shape.square()*relative_energy
            scale = ((motion_energy+1.e-8)/(center_energy+relative_energy+1.e-8)).sqrt()
            return shift*scale[:,None,None,None]
        return center*location[:,None,None,None]+relative*shape[:,None,None,None]
