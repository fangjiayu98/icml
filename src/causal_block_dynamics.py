"""Carry locally observed discrepancy dynamics into the forecast horizon."""

import torch


def continuation(query_error, donor_error, weights, inverse=False):
    """Estimate a damped drift from the last complete observed block."""
    horizon = query_error.shape[-1]
    chunks = (query_error[:,None]-donor_error).tensor_split(4,dim=-1)
    states = torch.stack([piece.mean(-1) for piece in chunks],dim=-1)
    if inverse:
        # Preserve the current boundary and reverse only the preceding states.
        states = torch.cat((states[...,:3].flip(-1),states[...,3:]),dim=-1)
    increments = states.diff(dim=-1)
    field = (increments*weights).sum(-2)
    driver = field[...,:-1]
    response = field[...,1:]
    rate = (driver*response).sum(-1)/(driver.square().sum(-1)+.015)
    rate = rate.clamp(-.75,.75)
    t = torch.linspace(0,4,horizon,device=query_error.device,dtype=query_error.dtype)
    decay = (-.45*t).exp()
    profile = t*decay
    trend = increments[...,-1:]*rate[...,None,None]
    return states[...,-1:]*decay + trend*profile
