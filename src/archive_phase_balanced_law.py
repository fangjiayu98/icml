"""Allocate each historical path's fixed probability budget across forecast phases."""
import torch
from torch import nn


def balance(logits, prior, duration, steps=14):
    """KL projection onto fixed phase lengths and trajectory probabilities."""
    target = duration[None, :, None] * prior[:, None]
    plan = target * logits.exp()
    for _ in range(steps):
        plan = plan * (duration[None, :, None] / plan.sum(-1, keepdim=True).clamp_min(1e-15))
        plan = plan * (prior[:, None] / plan.sum(1, keepdim=True).clamp_min(1e-15))
    return plan / duration[None, :, None]


def make_paths(paths, weights, chunks, prior):
    """Preserve maximal intact mass and couple all remaining phase marginals."""
    common = torch.minimum(weights.amin(1),prior)
    varying = (weights-common[:, None]).clamp_min(0.)
    remainder = (1.-common.sum(-1,keepdim=True)).clamp_min(0.)
    active = remainder>1.e-7
    if not active.any():
        return paths, prior
    normal = varying/varying.sum(-1,keepdim=True).clamp_min(1.e-15)
    orders = [v[..., [0,-1]].mean(-1).argsort(dim=-1,stable=True) for v in chunks]
    boundaries = [w.gather(1,order).cumsum(-1)[...,:-1].clamp(0.,1.)
                  for w,order in zip(normal.unbind(1), orders, strict=True)]
    zero = prior.new_zeros((len(prior),1))
    edges = torch.cat((zero, *boundaries, zero+1),-1).sort(-1).values
    widths = edges.diff(dim=-1)
    middle = edges[...,1:]-.5*widths
    segments = paths.tensor_split(len(chunks),dim=-1)
    pieces = []
    for segment,order,boundary in zip(segments,orders,boundaries,strict=True):
        slot = torch.searchsorted(boundary.contiguous(),middle.contiguous(),right=True)
        index = order.gather(1,slot)
        pieces.append(segment.gather(2,index[:,None,:,None].expand(-1,paths.shape[1],-1,segment.shape[-1])))
    whole = torch.cat(pieces,-1)
    return torch.cat((paths,whole),2),torch.cat((common,remainder*widths),-1)


class ArchivePhaseBalancedLaw(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.score = nn.Sequential(nn.Linear(6,12),nn.SiLU(),nn.Linear(12,1))
        nn.init.normal_(self.score[-1].weight,std=.03)
        nn.init.zeros_(self.score[-1].bias)

    def local_risk_loss(self, target):
        """Distill a feasible CRPS descent step using only training labels."""
        forecast, prior, duration, weights = self.teacher_payload
        del self.teacher_payload
        with torch.no_grad():
            pair = (forecast[:, :, None] - forecast[:, None, :]).abs()
            gradient = (forecast-target[:,None]).abs() - (pair*prior[:,None,:,None]).sum(2)
            local = torch.stack([v.mean(-1) for v in gradient.tensor_split(len(duration), -1)],1)
            local = local - (local*duration[None,:,None]).sum(1,keepdim=True)
            local = local - (local*prior[:,None]).sum(-1,keepdim=True)
            width = (local.square()*prior[:,None]*duration[None,:,None]).sum((1,2),keepdim=True)
            if self.mode.startswith("phase-target-scale"):
                reference = (pair*prior[:,:,None,None]*prior[:,None,:,None]).sum((1,2)).mean(-1)
                floor = (.05 * reference).square()[:, None, None].clamp_min(1.e-12)
            else:
                floor = .0001
            direction = (-local/(width+floor).sqrt()).clamp(-2.,2.)
            if self.mode.endswith("shifted"):
                direction = direction.roll(2,1)
            desired = balance(direction,prior,duration)
        divergence = desired * (desired.clamp_min(1.e-12).log()-weights.clamp_min(1.e-12).log())
        return (divergence.sum(-1)*duration[None]).sum(-1).mean()

    def forward(self, paths, prior, observed, level):
        active = prior.gt(0).any(0)
        paths, prior = paths[:, :, active], prior[:, active]
        forecast = paths.sum(1)/level
        context = observed.sum(1)/level
        chunks = forecast.tensor_split(4,-1)
        history = context.tensor_split(4,-1)
        features = []
        for stage,(curve,recent) in enumerate(zip(chunks,history,strict=True)):
            avg = curve.mean(-1)
            common = (avg*prior).sum(-1,keepdim=True)
            local = recent.mean(-1,keepdim=True).expand_as(avg)
            rise = (recent[..., -1:]-recent[..., :1]).expand_as(avg)
            slope = curve[..., -1]-curve[...,0]
            if self.mode.startswith("phase-target-scale"):
                bank_scale = ((avg-common).abs()*prior).sum(-1,keepdim=True)
                recent_scale = recent.diff(dim=-1).abs().mean(-1,keepdim=True)
                unit = (bank_scale+.25*recent_scale).clamp_min(1.e-5)
                features.append(torch.stack(((avg-common)/unit, (avg-local)/unit, slope/unit,
                                             rise/unit, local, torch.full_like(avg,stage/3.)), -1))
            else:
                features.append(torch.stack((avg-common,avg-local,slope,rise,local,
                                             torch.full_like(avg,stage/3.)), -1))
        logits = 2.*self.score(torch.stack(features,1).clamp(-6.,6.)).squeeze(-1).tanh()
        duration = prior.new_tensor([v.shape[-1]/paths.shape[-1] for v in chunks])
        if self.mode == "global":
            global_logit = (logits*duration[None,:,None]).sum(1)
            return paths, (prior.clamp_min(1.e-15).log()+global_logit).masked_fill(prior==0,-torch.inf).softmax(-1)
        if (self.mode == "phase-shifted") != getattr(self, "phase_shift_enabled", False):
            logits = logits.roll(2,1)
        weights = balance(logits,prior,duration)
        if self.mode == "unbalanced":
            weights = (prior[:,None].clamp_min(1.e-15).log()+logits).masked_fill(prior[:,None]==0,-torch.inf).softmax(-1)
        if self.training and self.mode.startswith("phase-target"):
            self.teacher_payload = (forecast.detach(),prior.detach(),duration,weights)
        if getattr(self,"record_allocations",None) is not None:
            average = (duration[None,:,None]*weights).sum(1)
            self.record_allocations.append(dict(
                maximum_average_error=float((average-prior).abs().max()),
                maximum_phase_error=float((weights.sum(-1)-1.).abs().max()),
                redistributed_mass=float((.5*(weights-prior[:,None]).abs().sum(-1)*duration).sum(-1).mean())))
        return make_paths(paths,weights,chunks,prior)
