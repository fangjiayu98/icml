"""An end-to-end forecast law with locally tilted segment marginals."""

import torch
from torch import nn

from archive_time_flux import coordinate_order


def coupled_cells(left, right, first_order, second_order):
    """Exact monotone coupling with at most 2K-1 probability cells."""
    ordered = [weights.gather(1,order) for weights,order in
               ((left,first_order),(right,second_order))]
    thresholds = [(w.cumsum(-1)[...,:-1]).clamp(0.,1.) for w in ordered]
    zero = left.new_zeros((len(left),1))
    one = left.new_ones((len(left),1))
    edges = torch.cat((zero,*thresholds,one),-1).sort(-1).values
    mid = (edges[...,1:]+edges[...,:-1])/2.
    ids = [order.gather(1,torch.searchsorted(cut.contiguous(),mid.contiguous(),right=True))
           for order,cut in zip((first_order,second_order),thresholds,strict=True)]
    return *ids,edges.diff(dim=-1)


def boundary_increment(values):
    middle = values.shape[-1]//2
    span = min(3,middle)
    before = values[...,middle-span:middle].mean(-1)
    after = values[...,middle:middle+span].mean(-1)
    return after-before


class ConditionalSegmentMeasure(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.gate = nn.Sequential(nn.Linear(6,20),nn.SiLU(),nn.Linear(20,1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, paths, base, observed, level):
        supported = (base>0.).any(0)
        paths,base = paths[:,:,supported],base[:,supported]
        panel = paths.sum(1)/level
        observed = observed/level
        k = paths.shape[-1]//2
        first,second = panel[...,:k],panel[...,k:]
        old_first,old_second = observed[...,:k],observed[...,k:]
        scores = []
        for segment,past in ((first,old_first),(second,old_second)):
            center = segment.mean(-1)
            estimate = (center*base).sum(-1,keepdim=True)
            current = past.mean(-1,keepdim=True).expand_as(center)
            step = segment[...,-1]-segment[...,0]
            recent_step = (past[...,-1:]-past[...,:1]).expand_as(center)
            width = (segment.var(-1,unbiased=False)+.01).sqrt()
            features = torch.stack((center-estimate,center-current,step,recent_step,
                                    width,current),-1)
            scores.append(self.gate(features.clamp(-8.,8.)).squeeze(-1))
        prior = base.clamp_min(1.e-20).log().masked_fill(base<=0.,-torch.inf)
        if self.mode=="global":
            return paths,(prior+.5*(scores[0]+scores[1])).softmax(-1)
        left,right = [(prior+score).softmax(-1) for score in scores]
        if self.training and getattr(self,"capture_teacher",False):
            self.teacher_payload = panel.detach(),base.detach(),left,right
        first_order = first[...,-min(2,k):].mean(-1).argsort(dim=-1,stable=True)
        second_order = second[...,:2].mean(-1).argsort(dim=-1,stable=True)
        if self.mode in ("reverse","minimal-reverse"):
            second_order = second_order.flip(-1)
        retained = None
        if self.mode in ("minimal","minimal-reverse"):
            # Keep the largest possible common mass on intact scenarios.
            # Couple only the remainder, preserving both original margins.
            retained = torch.minimum(left,right)
            left,right = left-retained,right-retained
            remaining = left.sum(-1,keepdim=True)
            left = left/remaining.clamp_min(1.e-12)
            right = right/right.sum(-1,keepdim=True).clamp_min(1.e-12)
        i,j,probability = coupled_cells(left,right,first_order,second_order)
        dims = (paths.shape[0],paths.shape[1],i.shape[1],paths.shape[-1])
        early = paths[...,:k].gather(2,i[:,None,:,None].expand(*dims[:-1],k))
        late = paths[...,k:].gather(2,j[:,None,:,None].expand(*dims[:-1],dims[-1]-k))
        joined = torch.cat((early,late),-1)
        if retained is not None:
            probability = torch.cat((retained,remaining*probability),-1)
            joined = torch.cat((paths,joined),2)
        return joined,probability


def specialization_loss(payload, truth, scrambled):
    """Supervise only the difference between lead-region probability updates."""
    panel,base,first,second = payload
    with torch.no_grad():
        distance = (panel-truth[:,None]).abs()
        separation = (panel[:,:,None]-panel[:,None,:]).abs()
        gradient = distance-(separation*base[:,None,:,None]).sum(2)
        if scrambled:
            gradient = gradient[...,coordinate_order(panel.shape[-1],panel.device)]
        split = panel.shape[-1]//2
        contrast = .5*(gradient[...,:split].mean(-1)-gradient[...,split:].mean(-1))
        mean = (base*contrast).sum(-1,keepdim=True)
        deviation = contrast-mean
        radius = (.0003+(base*deviation.square()).sum(-1,keepdim=True)).sqrt()
        tilt = .35*(deviation/radius).clamp(-2.,2.)
        log_base = base.clamp_min(1.e-20).log().masked_fill(base<=0.,-torch.inf)
        left_target,right_target = (log_base-tilt).softmax(-1),(log_base+tilt).softmax(-1)

    # Subtract the teacher's entropy so that this is an ordinary KL penalty.
    def divergence(target, probability):
        return (target*(target.clamp_min(1.e-15).log()-probability.clamp_min(1.e-15).log())).sum(-1)

    return .5*(divergence(left_target,first)+divergence(right_target,second)).mean()
