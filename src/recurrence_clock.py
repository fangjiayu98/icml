"""A periodic time coordinate weighted by cross-cycle reproducibility."""

import torch


def phase_coordinate(aggregate, period, shifted=False):
    # Use actual consecutive changes, including each cycle boundary.
    steps = (aggregate.clamp_min(0.)+.04).log().diff()
    increments = steps[:(len(steps)//period)*period].reshape(-1,period)
    if len(increments)<4:
        return torch.arange(period,device=aggregate.device,dtype=aggregate.dtype)/period
    odd = increments[::2].mean(0)
    even = increments[1::2].mean(0)
    reproducible = (odd*even).clamp_min(0.)
    energy = increments.square().mean(0)
    feature = (reproducible/(energy+.0001)).clamp(0.,1.).sqrt()
    feature = (feature+feature.roll(1)+feature.roll(-1))/3.
    if shifted:
        feature = feature.roll(period//2)
    speed = 1.+1.4*feature
    return (speed.cumsum(0)-speed)/speed.sum()


def bind_recurrence_clock(context, shifted=False):
    periods = {7*context.horizon,int(context.period)}
    aggregate = context.data[:,:context.end].sum(0)/context.level
    context.recurrence_clock = {p:phase_coordinate(aggregate,p,shifted) for p in periods}


def clock_distance(left, right, period, coordinates):
    offset = (coordinates[left.remainder(period)]-coordinates[right.remainder(period)]).abs()
    return torch.minimum(offset,1.-offset)
