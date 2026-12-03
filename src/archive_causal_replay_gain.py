"""Calibrate the amount of an analogue move on the already observed horizon."""

import torch

from stratified_transport import weighted_crps


def replay_gain(history, origin, context, scrambled=False):
    h = context.horizon
    dtype,device = history.dtype,history.device
    visible = (torch.ones(h,device=device,dtype=torch.bool) if context.observation_mask is None
               else context.observation_mask[-2*h:-h])
    if not visible.any():
        return history.new_ones(len(history))
    panel = (history*context.weights[None,:,None]).sum(1)
    prior = panel[...,-2*h:-h]
    realization = panel[...,-h:]
    candidates = context.archive_panel[:,0]
    local = prior[:,None]-candidates[None]
    distance = (local.square()*visible).sum(-1)/visible.sum()
    # A replay treats the start of the last horizon as its original forecast time.
    available = context.archive[None]+h <= origin[:,None]-h
    shortlist = min(16,len(context.archive))
    if not shortlist:
        return history.new_ones(len(history))
    cost, index = distance.masked_fill(~available,torch.inf).topk(shortlist,largest=False)
    valid = torch.isfinite(cost)
    cost = torch.where(valid,cost,0.)
    energy = cost.masked_fill(~valid,0.).sum(-1)/valid.sum(-1).clamp_min(1)
    logits = -2.*cost/(energy[:,None]+.015)
    probability = logits.masked_fill(~valid,-1.e4).softmax(-1)
    cutoff = (origin[:,None]-2*h).clamp_min(0)
    forecast_origin = torch.where(valid,context.archive[index],cutoff)
    normalized_total = (context.aggregate*context.level-context.center.sum())/context.scale.sum()
    donor = normalized_total[forecast_origin[...,None]+torch.arange(h,device=device)]
    correction = local.gather(1,index[...,None].expand(-1,-1,h))
    correction = torch.where(valid[...,None],correction,0.)
    level = (correction*visible).sum(-1,keepdim=True)/visible.sum()
    correction = torch.where(visible,correction,level)
    if scrambled:
        rotated = correction.roll(1,dims=1)
        correction = rotated + ((correction-rotated)*probability[...,None]).sum(1,keepdim=True)
    candidates = torch.linspace(0.,1.,6,device=device,dtype=dtype)
    paths = donor[:,None]+candidates[None,:,None,None]*correction[:,None]
    per_gain = weighted_crps(paths.flatten(0,1)[:,None],
                             realization[:,None,None].expand(-1,len(candidates),-1,-1).flatten(0,1),
                             probability[:,None].expand(-1,len(candidates),-1).flatten(0,1),
                             per_origin=True).reshape(len(origin),-1)
    uncertainty = per_gain[:,-1:].clamp_min(.025)
    posterior = (3.*candidates-12.*per_gain/uncertainty).softmax(-1)
    estimated = (posterior*candidates).sum(-1)
    return torch.where(valid.sum(-1)>=4,estimated,1.)
