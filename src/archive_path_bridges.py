"""Paired alternatives that preserve the first moment of the archive path law."""

import torch


def bridge_pair(left, right, splice):
    """Return oriented paths with a shared mass and an unchanged pair mean."""
    horizon = left.shape[-1]
    if splice:
        lead = torch.arange(horizon,device=left.device,dtype=left.dtype)
        width = max(2,horizon//4)
        position = ((lead-(horizon-width-1)/2)/width).clamp(0.,1.)
        fraction = position.square()*(3.-2.*position)
    else:
        fraction = .25
    toward = (right-left)*fraction
    return left+toward, right-toward
