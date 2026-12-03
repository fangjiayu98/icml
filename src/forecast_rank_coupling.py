"""Represent one trajectory law on equal-probability scenario coordinates."""

import torch
from torch import nn

from unified_curve_forecast import blend_head


def equal_probability_paths(paths, weights, count):
    """Integrate over probability cells; preserve the entire mean curve exactly."""
    order = paths.sum((1,3)).argsort(dim=-1,stable=True)
    probability = weights.gather(1,order).double()
    probability = probability/probability.sum(-1,keepdim=True)
    values = paths.gather(2,order[:,None,:,None].expand_as(paths))
    cumulative = probability.cumsum(-1)
    right = (torch.arange(1,count+1,device=paths.device,dtype=probability.dtype)/count)
    left = right-1./count
    upper = torch.minimum(cumulative[:,None],right[None,:,None])
    lower = torch.maximum((cumulative-probability)[:,None],left[None,:,None])
    coupling = ((upper-lower).clamp_min(0.)*count).to(paths.dtype)
    return torch.einsum("bmk,bckh->bcmh",coupling,values)


def observed_innovations(history,period,strength,count):
    """Observe increments in a chart that removes fitted recurrence."""
    available = min(count,history.shape[-1]-period,history.shape[-1]-1)
    recent = history[...,-available:]
    lagged = history[...,-available-period:-period]
    difference = history[...,-available-1:].diff(dim=-1)
    return torch.lerp(difference,recent-lagged,strength)


def observed_ranks(history,period,strength,count):
    innovations = observed_innovations(history,period,strength,count)
    return innovations.argsort(dim=-1,stable=True).argsort(-1)


def reorder_paths(uniform, ranks):
    """Change pairing between variables while retaining every variable's law."""
    count = uniform.shape[2]
    assert ranks.shape[-1]==count
    ordered = uniform.sum(-1).argsort(dim=-1,stable=True)
    ordered = uniform.gather(2,ordered[...,None].expand_as(uniform))
    # Align rows using their collective direction before keeping local ranks.
    shared = ranks.float().mean(1).argsort(dim=-1,stable=True)
    assignment = ranks.gather(2,shared[:,None].expand_as(ranks))
    return ordered.gather(2,assignment[...,None].expand_as(ordered))


class ForecastRankCoupling(nn.Module):
    """Learn a conditional path coupling with identical discretized margins."""

    def __init__(self):
        super().__init__()
        self.control = blend_head(7,1,32)
        nn.init.constant_(self.control[-1].bias,-1.4)

    @staticmethod
    def collective_ratio(deviation,probability):
        marginal = (deviation.square()*probability[:,None]).sum((1,2))
        joint = (deviation.sum(1).square()*probability).sum(1)
        strength = ((joint+1.e-7)/(marginal+1.e-7)).log()
        return strength,marginal

    def forward(self,paths,probability,visible,context):
        innovation = observed_innovations(visible,context.period,context.period_strength,24)
        count = innovation.shape[-1]
        ranks = innovation.argsort(dim=-1,stable=True).argsort(-1)
        reference = equal_probability_paths(paths,probability,count)
        rearranged = reorder_paths(reference,ranks)
        uniform = paths.new_full((len(paths),count),1./count)
        # These two joint measures share the same discrete marginal law for
        # every variable. Moving probability between their atoms only changes
        # the pairing of scenarios across variables.
        physical = (innovation-innovation.mean(-1,keepdim=True))*context.scale[None,:,None]/context.level
        observed,observed_var = self.collective_ratio(physical,uniform)
        old_radius = reference.mean(-1)/context.level
        old_delta = old_radius-old_radius.mean(-1,keepdim=True)
        base,base_var = self.collective_ratio(old_delta,uniform)
        new_radius = rearranged.mean(-1)/context.level
        new_delta = new_radius-new_radius.mean(-1,keepdim=True)
        shifted,_ = self.collective_ratio(new_delta,uniform)
        features = torch.stack((observed,base,shifted,observed-base,
                                ((observed_var+1.e-7)/(base_var+1.e-7)).log(),
                                context.period_strength.expand_as(base),
                                context.endpoint_reliability.expand_as(base)),-1)
        coupling = self.control(features.clamp(-8.,8.)).sigmoid()
        paths = torch.cat((reference,rearranged),2)
        weights = torch.cat((uniform*(1.-coupling),uniform*coupling),1)
        return paths,weights
