"""Transport local temporal increments using observed delay covariances."""

import torch
from torch import nn
from torch.nn.functional import pad


def delay_covariance(values, size=3):
    windows = values.diff(dim=-1).unfold(-1,size,1)
    windows = windows-windows.mean(-2,keepdim=True)
    return windows.transpose(-2,-1)@windows/windows.shape[-2]


def symmetric_power(matrix, exponent):
    matrix = .5*(matrix+matrix.transpose(-1,-2))
    values, vectors = torch.linalg.eigh(matrix)
    return (vectors*values.clamp_min(1.e-12).pow(exponent).unsqueeze(-2))@vectors.transpose(-1,-2)


def gaussian_map(source, target):
    root = symmetric_power(source,.5)
    inverse = symmetric_power(source,-.5)
    return inverse@symmetric_power(root@target@root,.5)@inverse


class ArchiveCovarianceTransport(nn.Module):
    def __init__(self, diagonal=False):
        super().__init__()
        self.diagonal = diagonal
        self.gain = nn.Sequential(nn.Linear(3,12),nn.SiLU(),nn.Linear(12,1))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.constant_(self.gain[-1].bias,-1.5)

    def forward(self, innovation, query, donor, weights):
        query = (query*weights[None,:,None]).sum(1)
        donor = (donor*weights[None,None,:,None]).sum(2)
        with torch.no_grad():
            target = delay_covariance(query)[:,None].double()
            source = delay_covariance(donor).double()
            identity = torch.eye(3,device=source.device,dtype=source.dtype)
            source_trace = source.diagonal(dim1=-2,dim2=-1).mean(-1)
            target_trace = target.diagonal(dim1=-2,dim2=-1).mean(-1)
            stabilizer = (.08*(target_trace+source_trace)+.0001)[...,None,None]*identity
            source = .8*source+.2*source_trace[...,None,None]*identity+stabilizer
            target = .8*target+.2*target_trace[...,None,None]*identity+stabilizer
            distance = (target-source).square().mean((-2,-1)).sqrt()
            if self.diagonal:
                source_var = source.diagonal(dim1=-2,dim2=-1)
                target_var = target.diagonal(dim1=-2,dim2=-1)
                transform = torch.diag_embed((target_var/source_var).sqrt().clamp(.5,2.))
            else:
                transform = gaussian_map(source,target)
                eigen, basis = torch.linalg.eigh(.5*(transform+transform.transpose(-1,-2)))
                transform = (basis*eigen.clamp(.5,2.).unsqueeze(-2))@basis.transpose(-1,-2)
            motion = (transform-identity).to(innovation.dtype)
            features = torch.stack((target_trace.expand_as(source_trace).sqrt(),
                                    source_trace.sqrt(),distance),-1).to(innovation.dtype)
        gain = self.gain(features.clamp(0.,8.)).sigmoid().squeeze(-1)
        increments = innovation.diff(dim=-1)
        windows = increments.unfold(-1,3,1)
        local = torch.einsum("bkij,bkctj->bkcti",motion,windows)
        increments_update = sum(pad(local[...,i],(i,2-i)) for i in range(3))
        count = sum(pad(torch.ones_like(windows[0,0,0,:,0]),(i,2-i)) for i in range(3))
        shift = pad((increments_update/count).cumsum(-1),(1,0))
        return innovation+gain[...,None,None]*(shift-shift.mean(-1,keepdim=True))
