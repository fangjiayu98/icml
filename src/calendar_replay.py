"""Calibrate phase-distance strength by replaying an observed continuation."""

import torch

from stratified_transport import weighted_crps


def replay_phase_scale(query, archive, phase, valid, reverse=False):
    """Use an observed internal split to test the predictive value of phase."""
    if reverse:
        query = query.flip(-1)
        archive = archive.flip(-1)
    half = query.shape[-1]//2
    error = (query[:,None,:half]-archive[None,:,:half]).square().mean(-1)
    count = min(24,len(archive))
    indices = error.masked_fill(~valid,torch.inf).topk(count,largest=False).indices
    support = valid.gather(1,indices)
    # Unavailable slots have exactly zero likelihood; unsupported rows use
    # identity calibration and a finite placeholder calculation.
    usable = support.any(1)
    safe = support | ~usable[:,None]
    local_error = error.gather(1,indices)
    variation = (local_error*support).sum(1,keepdim=True)/support.sum(1,keepdim=True).clamp_min(1)
    scores = (-2.*local_error/(.04+variation)).masked_fill(~safe,-torch.inf)
    ordinary = scores.softmax(-1)
    by_phase = (scores-1.2*phase.gather(1,indices)).softmax(-1)
    proposed = archive[indices,half:]
    seen = query[:,None,half:]
    base = weighted_crps(proposed[:,None],seen,ordinary,per_origin=True)
    aligned = weighted_crps(proposed[:,None],seen,by_phase,per_origin=True)
    strength = .50*(4.*(base-aligned)/(.04+base.clamp_min(0.))).tanh()
    return 1.+strength*usable
