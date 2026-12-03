"""Couple two population path laws while preserving their scenario marginals."""

import torch
from torch import nn

from coherent_population_score import balanced_groups
from conditional_segment_measure import coupled_cells


def fit_groups(context, scrambled):
    data = context.data[:,:context.end]
    increments = (data.diff(dim=-1)/context.scale[:,None]).clamp(-6.,6.)
    increments = increments-increments.mean(-1,keepdim=True)
    standardized = torch.nn.functional.normalize(increments,dim=-1,eps=1.e-6)
    parts = balanced_groups(standardized,scrambled=scrambled)
    first,second = torch.cat(parts[:2]),torch.cat(parts[2:])
    left,right = data[first].sum(0).diff(),data[second].sum(0).diff()
    co_motion = ((left-left.mean())*(right-right.mean())).mean()
    return first, second, bool(co_motion<0.)


def couple_group_paths(paths, ids, left, right, order):
    retained = torch.minimum(left,right)
    residual_left,residual_right = left-retained,right-retained
    residual_mass = residual_left.sum(-1,keepdim=True)
    norm_left = residual_left/residual_mass.clamp_min(1.e-12)
    norm_right = residual_right/residual_right.sum(-1,keepdim=True).clamp_min(1.e-12)
    i,j,probability = coupled_cells(norm_left,norm_right,*order)
    group_id = torch.zeros(paths.shape[1],dtype=torch.bool,device=paths.device)
    group_id[ids[1]] = True
    indexes = torch.where(group_id[None,:,None],j[:,None],i[:,None])
    joined = paths.gather(2,indexes[...,None].expand(-1,-1,-1,paths.shape[-1]))
    return torch.cat((paths,joined),2),torch.cat((retained,residual_mass*probability),-1)


class ArchiveGroupCoupling(nn.Module):
    def __init__(self, context, mode):
        super().__init__()
        self.mode = mode
        first,second,self.reverse = fit_groups(context,mode=="scrambled")
        self.register_buffer("left",first,persistent=False)
        self.register_buffer("right",second,persistent=False)
        self.gate = nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.normal_(self.gate[-1].weight,std=.005)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, paths, weights, visible, context):
        supported = (weights>0.).any(0)
        paths,weights = paths[:,:,supported],weights[:,supported]
        prior = weights.clamp_min(1.e-20).log().masked_fill(weights<=0.,-torch.inf)
        groups = (self.left,self.right)
        errors,order = [],[]
        for ids in groups:
            level = context.center[ids].abs().sum().clamp_min(.01*context.level)
            curve = paths[:,ids].sum(1)/level
            past = visible[:,ids].sum(1)/level
            change = curve[...,-1]-curve[...,0]
            current = past.mean(-1,keepdim=True).expand_as(change)
            location = curve.mean(-1)
            step = (past[...,-1:]-past[...,:1]).expand_as(change)
            features = torch.stack((location-current,location-(location*weights).sum(-1,keepdim=True),
                                    change,step,(curve.var(-1,unbiased=False)+.01).sqrt(),
                                    current),-1)
            errors.append(self.gate(features.clamp(-8.,8.)).squeeze(-1))
            order.append(location.argsort(dim=-1,stable=True))
        if self.mode=="global":
            return paths,(prior+.5*(errors[0]+errors[1])).softmax(-1)
        left,right = [(prior+error).softmax(-1) for error in errors]
        if self.reverse:
            order[1]=order[1].flip(-1)
        return couple_group_paths(paths,groups,left,right,order)
