"""Calendar-state distances defined by causal continuation responses."""

import torch


def bind_phase_response(context, shifted=False):
    h = context.horizon
    data = context.data[:,:context.end].sum(0)/context.level
    origins = torch.arange(h,len(data)-h+1,device=data.device)
    windows = data.unfold(0,h,1)
    changes = windows[origins]-windows[origins-h]
    blocks = torch.stack([x.mean(-1) for x in changes.tensor_split(6,dim=-1)],-1)
    group = (origins//h)%7
    fold = (origins//(7*h))%2
    assignment = torch.nn.functional.one_hot(7*fold+group,14).to(data.dtype)
    sums = (assignment[...,None]*blocks[:,None]).cumsum(0)
    counts = assignment.cumsum(0)
    context.phase_response = (torch.cat((counts.new_zeros((1,14)),counts)),
                              torch.cat((sums.new_zeros((1,14,6)),sums)),
                              3 if shifted else 0)


def response_phase_distance(context, origin, candidates, nominal):
    counts,sums,shift = context.phase_response
    h = context.horizon
    available = (origin-2*h+1).clamp(0,len(counts)-1)
    number = counts[available].unflatten(-1,(2,7))
    average = sums[available].unflatten(1,(2,7))/(number[...,None]+4.)
    centered = average-average.mean(2,keepdim=True)
    common = (centered[:,0]*centered[:,1]).mean(1).clamp_min(0.)
    energy = centered.square().mean((1,2))
    reliability = common/(energy+.0001)
    embedding = average.mean(1)*reliability[:,None].sqrt()
    case_stride = (candidates//h+shift)%7
    query_stride = (origin//h+shift)%7
    row = torch.arange(len(origin),device=origin.device)
    query = embedding[row,query_stride]
    cases = embedding[:,case_stride]
    amplitude = (query[:,None]-cases).norm(dim=-1)/(embedding.shape[-1]**.5)
    irregular = 3.5*amplitude/(.12+amplitude)
    share = .35*reliability.mean(-1,keepdim=True)
    return torch.lerp(nominal,irregular,share)
