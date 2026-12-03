"""Projected CRPS for multiscale temporal averages and signed changes."""

import torch

from archive_time_flux import coordinate_order
from stratified_transport import weighted_crps


def temporal_directions(horizon, device, scrambled=False):
    """Use all sliding adjacent pairs of equal-length intervals at each scale."""
    lead = torch.arange(horizon, device=device)
    if scrambled:
        lead = coordinate_order(horizon,device)
    directions = []
    width = 1
    while 2*width <= horizon:
        start = torch.arange(horizon-2*width+1, device=device)[:, None]
        offset = lead[None, :] - start
        first = ((offset >= 0) & (offset < width)).float()
        second = ((offset >= width) & (offset < 2*width)).float()
        directions.append(torch.cat((first + second, second-first))/(2*width))
        width *= 2
    return directions


def temporal_contrast_score(paths, truth, weights, directions):
    score = [weighted_crps((paths @ projection.T)[:, None],
                           (truth @ projection.T)[:, None], weights)
             for projection in directions]
    return torch.stack(score).mean()
