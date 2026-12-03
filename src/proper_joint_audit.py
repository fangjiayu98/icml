"""Joint finite-law scores used by the frozen CommonSupport evaluation."""

import torch

from stratified_transport import weighted_crps


def metrics(paths, p, y, ctx, links):
    """Return marginal CRPS, energy score, and temporal/spatial variograms."""
    unit = ctx.scale.double().clamp_min(1.0e-7)
    x = paths.double() / unit[:, None, None]
    z = y.double() / unit[:, None]
    marginal = weighted_crps(x[None], z[None], p[None]).mean()
    error = (x - z[:, None]).square().mean((0, 2)).sqrt()
    matrix = x.transpose(0, 1).flatten(1).contiguous()
    pair = torch.cdist(
        matrix,
        matrix,
        compute_mode="donot_use_mm_for_euclid_dist",
    ) / matrix.shape[-1] ** 0.5
    energy = p @ error - 0.5 * (p @ pair @ p)

    def variogram(a, b, axis):
        dx = (x.index_select(axis, a) - x.index_select(axis, b)).abs().sqrt()
        dz = (
            z.index_select(-1 if axis == -1 else 0, a)
            - z.index_select(-1 if axis == -1 else 0, b)
        ).abs().sqrt()
        return ((dx * p[None, :, None]).sum(1) - dz).square().mean()

    temporal = []
    for lag in (1, 2, 4, 8):
        left = torch.arange(x.shape[-1] - lag)
        temporal.append(variogram(left, left + lag, -1))
    spatial = variogram(links[0], links[1], 0)
    return [
        float(v)
        for v in (
            marginal,
            energy,
            torch.stack(temporal).mean(),
            spatial,
        )
    ]
