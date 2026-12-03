"""Transfer observed anchor residuals between matched temporal blocks."""

import torch
from torch import nn

from archive_time_flux import coordinate_order


class ArchiveBlockTransport(nn.Module):
    def __init__(self, horizon, scrambled=False, direct=False):
        super().__init__()
        self.direct = direct
        leads = coordinate_order(horizon,"cpu") if scrambled else torch.arange(horizon)
        block = torch.empty(horizon,dtype=torch.long)
        for index,group in enumerate(leads.tensor_split(4)):
            block[group] = index
        membership = torch.nn.functional.one_hot(block,4).float()
        self.register_buffer("membership",membership,persistent=False)
        values = membership / membership.sum(0)
        self.register_buffer("averages",values,persistent=False)
        self.gate = nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, paths, query_error, donor_error, weights, age, phase):
        # Remove the translation already supplied by the forecast anchors.
        difference = query_error[:,None]-donor_error
        query = query_error @ self.averages
        donor = donor_error @ self.averages
        axes = ((difference*weights).sum(2) @ self.averages)
        q = (query*weights).sum(1)[:,None].expand_as(axes)
        d = (donor*weights).sum(2)
        variation = (((difference*weights).sum(2).square() @ self.averages)+.01).sqrt()
        features = torch.stack((axes,q,d,variation,age[...,None].expand_as(axes),
                                phase[...,None].expand_as(axes)),dim=-1)
        strength = .45*self.gate(features.clamp(-8.,8.)).squeeze(-1).tanh()
        projected = (query[:,None]-donor)*strength[:,:,None]
        return paths + projected @ self.membership.T
