"""Training-only supervision from a regularized CRPS projection over paths."""
import torch


def _project(alignment, pair_distance, initial, active_scale):
    active = initial > 0.
    log_initial = initial.clamp_min(1.e-10).log()
    if active_scale:
        scale = (alignment*active).sum(-1,keepdim=True)/active.sum(-1,keepdim=True).clamp_min(1)
    else:
        scale = alignment.mean(-1,keepdim=True)
    scale = scale.clamp_min(.03)
    target = initial
    for _ in range(8):
        if active_scale:
            correction = (pair_distance @ target[...,None]).squeeze(-1)
        else:
            correction = torch.einsum("bij,bj->bi",pair_distance,target)
        gradient = alignment - correction
        logits = log_initial - 3.*gradient/scale
        candidate = logits.masked_fill(~active,-torch.inf).softmax(-1)
        target = .60*target+.40*candidate
    return target


def _risk(alignment, pair_distance, probability):
    distance_to_paths = (pair_distance @ probability[...,None]).squeeze(-1)
    return (probability*(alignment-.5*distance_to_paths)).sum(-1)


def crossfit_teacher(aggregate, observed, initial, null_generator=None):
    """Retain probability revisions that generalize to a withheld lead block."""
    horizon = aggregate.shape[-1]
    lead = torch.arange(horizon,device=aggregate.device)
    by_block = lead[None]//((horizon+2)//3) == torch.arange(3,device=lead.device)[:,None]
    fit_mask = ~by_block
    fit_weights = fit_mask.float()/fit_mask.sum(-1,keepdim=True)
    test_weights = by_block.float()/by_block.sum(-1,keepdim=True)
    error = (aggregate-observed[:,None]).abs()
    distance = (aggregate[:,:,None]-aggregate[:,None]).abs()
    fit_alignment = torch.einsum("bah,kh->bka", error, fit_weights)
    fit_distance = torch.einsum("bijh,kh->bkij", distance, fit_weights)
    validation_alignment = torch.einsum("bah,kh->bka", error, test_weights)
    validation_distance = torch.einsum("bijh,kh->bkij", distance, test_weights)
    prior = initial[:,None].expand_as(fit_alignment)
    proposal = _project(fit_alignment,fit_distance,prior,active_scale=True)
    old = _risk(validation_alignment,validation_distance,prior)
    new = _risk(validation_alignment,validation_distance,proposal)
    gain = old-new
    if null_generator is not None:
        b, folds, k = proposal.shape
        null_size = 4
        copies = (b,folds,null_size,k)
        p0 = prior[:,:,None].expand(copies).reshape(-1,k)
        p1 = proposal[:,:,None].expand(copies).reshape(-1,k)
        shuffled, _, _ = matched_placebo(p0,p1,null_generator)
        shuffled = shuffled.reshape(copies)
        score = _risk(validation_alignment[:,:,None],validation_distance[:,:,None],shuffled)
        null_advantage = old[...,None]-score
        advantage_floor = (null_advantage.mean(-1)+.5*null_advantage.std(-1,unbiased=False)).clamp_min(0.)
        gain = gain-advantage_floor
    gain = gain.relu()/(.025+old.clamp_min(0.))
    trust = gain/(1.+gain.sum(1,keepdim=True))
    return initial + (trust[...,None]*(proposal-prior)).sum(1)


def guarded_teacher(aggregate, observed, initial, proposal=None):
    """Cap the exact CRPS deterioration of every contiguous lead block."""
    horizon = aggregate.shape[-1]
    lead = torch.arange(horizon,device=aggregate.device)
    block = lead[None]//((horizon+2)//3) == torch.arange(3,device=lead.device)[:,None]
    group = block.float()/block.sum(-1,keepdim=True)
    error = (aggregate-observed[:,None]).abs()
    distance = (aggregate[:,:,None]-aggregate[:,None]).abs()
    alignment = torch.einsum("bah,kh->bka",error,group)
    pair_distance = torch.einsum("bijh,kh->bkij",distance,group)
    if proposal is None:
        proposal = _project(error.mean(-1),distance.mean(-1),initial,active_scale=True)
    prior = initial[:,None].expand_as(alignment)
    change = (proposal-initial)[:,None].expand_as(prior)
    prior_cross = (pair_distance @ prior[...,None]).squeeze(-1)
    delta_cross = (pair_distance @ change[...,None]).squeeze(-1)
    slope = (change*(alignment-prior_cross)).sum(-1)
    curvature = (-.5*(change*delta_cross).sum(-1)).clamp_min(0.)
    margin = .01*_risk(alignment,pair_distance,prior).clamp_min(.002)
    root = (slope.square()+4.*curvature*margin).sqrt()
    positive = 2.*margin/(slope+root).clamp_min(1.e-9)
    negative = (root-slope)/(2.*curvature.clamp_min(1.e-9))
    allowable = torch.where(slope>=0.,positive,negative)
    step = torch.where(slope+curvature<=margin,1.,allowable).amin(-1).clamp(0.,1.)
    return initial + step[:,None]*(proposal-initial)


def _relative_entropy(proposal, log_prior):
    return (proposal*(proposal.clamp_min(1.e-10).log()-log_prior)).sum(-1,keepdim=True)


def matched_placebo(initial, teacher, generator):
    """Remove the association with case identity while preserving update magnitude."""
    active = initial > 0.
    log_prior = initial.clamp_min(1.e-10).log()
    desired = _relative_entropy(teacher, log_prior).clamp_min(0.)
    tilt = teacher.clamp_min(1.e-10).log()-log_prior
    random = torch.rand(tilt.shape, device=tilt.device, generator=generator)
    source = random.masked_fill(~active, 2.).argsort(-1)
    rank = active.long().cumsum(-1).sub(1).clamp_min(0)
    scrambled = tilt.gather(1,source.gather(1,rank)).masked_fill(~active,0.)

    def update(direction, scale):
        return (log_prior+scale*direction).masked_fill(~active,-torch.inf).softmax(-1)

    high = torch.full_like(desired, 96.)
    insufficient = _relative_entropy(update(scrambled, high), log_prior) < desired
    possible = active & (-log_prior>=desired)
    candidate = random.masked_fill(~possible,-1.).argmax(-1,keepdim=True)
    fallback = torch.zeros_like(tilt).scatter(1,candidate,1.)
    direction = torch.where(insufficient,fallback,scrambled)
    low = torch.zeros_like(high)
    for _ in range(16):
        midpoint = .5*(low+high)
        below = _relative_entropy(update(direction,midpoint), log_prior) < desired
        low = torch.where(below,midpoint,low)
        high = torch.where(below,high,midpoint)
    updated = update(direction,.5*(low+high))
    updated = torch.where(desired>1.e-7,updated,initial)
    return updated, desired, _relative_entropy(updated, log_prior).clamp_min(0.)


def cap_projection(initial, target, budget=.025):
    """Limit the training teacher's update in units of relative entropy."""
    log_prior = initial.clamp_min(1.e-10).log()
    delta = target-initial
    high = torch.ones_like(initial[..., :1])
    low = torch.zeros_like(high)
    for _ in range(15):
        mid = (low+high)*.5
        valid = _relative_entropy(initial+mid*delta,log_prior)<=budget
        low = torch.where(valid,mid,low)
        high = torch.where(valid,high,mid)
    return torch.where(_relative_entropy(target,log_prior)<=budget,target,initial+low*delta)


def projection_loss(paths, weight, truth, level, rule, generator=None, monitor=None):

    """Distill a soft teacher over the single existing forecast support."""
    with torch.no_grad():
        aggregate = paths.sum(1)/level
        observed = truth.sum(1)/level
        initial = weight.detach()
        if rule == "archive-crossfit-projection":
            target = crossfit_teacher(aggregate,observed,initial)
        elif rule == "archive-null-tested-projection":
            target = crossfit_teacher(aggregate,observed,initial,null_generator=generator)
        elif rule == "archive-guarded-projection":
            target = guarded_teacher(aggregate,observed,initial)
        elif rule == "archive-consensus-projection":
            proposal = crossfit_teacher(aggregate,observed,initial)
            target = guarded_teacher(aggregate,observed,initial,proposal)
        else:
            alignment = (aggregate-observed[:,None]).abs().mean(-1)
            pair_distance = (aggregate[:,:,None]-aggregate[:,None]).abs().mean(-1)
            target = _project(alignment,pair_distance,initial,active_scale=False)
        if rule == "archive-capped-projection":
            target = cap_projection(initial,target)
        if rule == "archive-projection-placebo":
            target, desired, achieved = matched_placebo(initial,target,generator)
            if monitor is not None:
                monitor.add_(torch.stack((desired.sum(), achieved.sum(), (achieved-desired).abs().sum(),
                                          desired.new_tensor(len(desired)))))
    log_prediction = weight.clamp_min(1.e-10).log()
    relative = target.clamp_min(1.e-10).log() - log_prediction
    return (target*relative).sum(-1).mean()
