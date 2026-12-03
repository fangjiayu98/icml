"""Training interventions on causally eligible archive cases."""

import torch


def drop_archive(valid, archive, style, generator):
    """Remove a matched number of eligible donors in each training sample."""
    n = valid.sum(1)
    removable = ((n//5).minimum((n-24).clamp_min(0)))
    active = torch.rand(n.shape,device=valid.device,generator=generator)<.65
    count = removable*active
    draw = torch.rand(valid.shape,device=valid.device,generator=generator)
    if style == "temporal":
        center = draw.masked_fill(~valid,2.).argmin(1)
        priority = (archive[None]-archive[center,None]).abs().float()+.2*draw
    else:
        priority = draw
    order = priority.masked_fill(~valid,torch.inf).argsort(dim=-1)
    rank = torch.empty_like(order)
    rank.scatter_(1,order,torch.arange(order.shape[1],device=order.device).expand_as(order))
    return valid & (rank>=count[:,None])


def cdf_disagreement(full, weight, alternate, alternate_weight):
    """Integrated squared CDF distance, averaged across forecast leads."""
    cross = (full[:,:,None]-alternate[:,None]).abs().mean(-1)
    inner = (full[:,:,None]-full[:,None]).abs().mean(-1)
    alt_inner = (alternate[:,:,None]-alternate[:,None]).abs().mean(-1)
    first = torch.einsum("bij,bi,bj->b",cross,weight,alternate_weight)
    second = torch.einsum("bij,bi,bj->b",inner,weight,weight)
    third = torch.einsum("bij,bi,bj->b",alt_inner,alternate_weight,alternate_weight)
    return (first-.5*(second+third)).clamp_min(0.)
