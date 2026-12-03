"""Learn an endpoint potential for composing archive-trajectory corrections."""
import torch
from torch import nn


class ArchivePotentialTransport(nn.Module):
    def __init__(self, horizon, affine=False):
        super().__init__()
        self.affine = affine
        self.horizon = horizon
        width = 2*horizon if affine else horizon
        self.potential = nn.Sequential(nn.Linear(3*horizon,24),nn.SiLU(),nn.Linear(24,width))
        nn.init.zeros_(self.potential[-1].weight)
        nn.init.zeros_(self.potential[-1].bias)

    def forward(self, query, donors, use_potential):
        """Inputs have shape batch x candidate x channel x observed-lag x lead."""
        q = query.flatten(-2).clamp(-8.,8.)
        d = donors.flatten(-2).clamp(-8.,8.)
        if use_potential:
            return self.field(q)-self.field(d)
        delta = (q-d).clamp(-8.,8.)
        return self.field(delta)-self.field(torch.zeros_like(delta[:,:1,:1]))

    def field(self, value):
        return .65*self.potential(value).tanh()


    def transform(self, query, donors, paths, use_potential):
        """Apply a composition-consistent location and scale correction."""
        q = query.flatten(-2).clamp(-8.,8.)
        d = donors.flatten(-2).clamp(-8.,8.)
        if use_potential:
            m_q,s_q = self.affine_field(q)
            m_d,s_d = self.affine_field(d)
            return m_q+((paths-m_d)*(s_q-s_d).exp())
        difference = (q-d).clamp(-8.,8.)
        location,scale = self.affine_field(difference)
        m0,s0 = self.affine_field(torch.zeros_like(difference[:,:1,:1]))
        return (location-m0)+paths*(scale-s0).exp()

    def affine_field(self, value):
        location,scale = self.potential(value).tanh().chunk(2,dim=-1)
        return .65*location,.28*scale
