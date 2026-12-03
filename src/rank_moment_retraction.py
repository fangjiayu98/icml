"""Move ordered quantiles on their fixed-mean, fixed-variance surface."""
import torch


def retract_shape(anchor, mass, coefficients, preserve_zeros=False, max_displacement=None,
                  empirical_quantiles=None, descent=None, rank_density=False, score_direction=None):
    if len(mass) < 2:
        return anchor
    active = anchor > 0. if preserve_zeros else torch.ones_like(anchor,dtype=torch.bool)
    active_mass = mass @ active.to(anchor.dtype)
    denominator = active_mass.clamp_min(1.e-14)
    mean = (mass @ anchor) / denominator
    centered = torch.where(active, anchor - mean, 0.)
    variance = mass @ centered.square()
    scale = variance.clamp_min(1.e-14).sqrt()
    z = (centered / scale).clamp(-6., 6.)
    linear = torch.zeros_like(z)
    if descent is not None:
        linear = descent
    elif coefficients.shape[0] >= 2:
        linear = coefficients[0] * z.square() + coefficients[1] * z.pow(3) / 3.
    if empirical_quantiles is not None:
        linear = linear + coefficients[-1] * (empirical_quantiles[:, None] - z)
    linear = torch.where(active,linear,0.)
    if rank_density:
        gap = anchor.diff(dim=0)
        adjacent_span = torch.cat((gap[:1], gap)) + torch.cat((gap, gap[-1:]))
        typical_span = (mass @ adjacent_span).clamp_min(1.e-14)
        mobility = (adjacent_span / typical_span).clamp(.2, 3.)
        metric_mass = mass[:, None] * mobility * active
        total = metric_mass.sum(0).clamp_min(1.e-14)
        basis = centered / scale
        radial = basis - (metric_mass * basis).sum(0) / total
        translation = (metric_mass * linear).sum(0) / total
        radial_coef = (metric_mass * radial * linear).sum(0)
        radial_coef = radial_coef / (metric_mass * radial.square()).sum(0).clamp_min(1.e-14)
        direction = torch.where(active, mobility * (linear - translation - radial * radial_coef), 0.)
    else:
        def tangent(vector):
            vector = torch.where(active, vector, 0.)
            vector = torch.where(active, vector - (mass @ vector) / denominator, 0.)
            radial = (mass @ (vector * centered)) / variance.clamp_min(1.e-14)
            return vector - centered * radial
        direction = tangent(linear)
        if score_direction is not None:
            feasible_score = tangent(score_direction)
            norm = mass @ feasible_score.square()
            alignment = mass @ (direction * feasible_score)
            shortfall = -alignment.clamp_max(0.)
            correction = torch.where(norm > 1.e-8, shortfall / norm.clamp_min(1.e-8), 0.)
            direction = direction + feasible_score * correction
    direction = scale * direction
    direction = torch.where((variance > 1.e-14)[None], direction, 0.)
    gaps = anchor.diff(dim=0)
    changes = direction.diff(dim=0)
    drop = -direction
    gap_limit = torch.where(changes < 0, gaps / (-changes).clamp_min(1.e-14), 2.)
    zero_limit = torch.where(drop > 0, anchor / drop.clamp_min(1.e-14), 2.)
    limit = torch.minimum(gap_limit.amin(0), zero_limit.amin(0))
    step = (.99 * limit).clamp(0., 1.)
    if max_displacement is not None:
        size = (mass @ direction.square()).clamp_min(1.e-14).sqrt()
        step = torch.minimum(step,max_displacement/size)
    shift = step * direction
    length = (1. + (mass @ shift.square()) / variance.clamp_min(1.e-14)).sqrt()
    return torch.where(active,mean + (centered + shift) / length,0.)


def multiscale_rank_direction(anchor, mass, global_factors, detail):
    """Resolve local details against the two global modes in the moment tangent space."""
    active = anchor > 0.
    total_mass = (mass @ active.to(anchor.dtype)).clamp_min(1.e-14)
    mean = (mass @ anchor) / total_mass
    centered = torch.where(active, anchor - mean, 0.)
    variance = (mass @ centered.square()).clamp_min(1.e-14)
    standardized = (centered / variance.sqrt()).clamp(-6., 6.)

    def tangent(vector):
        vector = torch.where(active, vector, 0.)
        vector = torch.where(active, vector - (mass @ vector) / total_mass, 0.)
        return vector - centered * (mass @ (vector * centered)) / variance

    def unit(vector):
        return vector / (mass @ vector.square()).clamp_min(1.e-12).sqrt()

    quadratic = tangent(standardized.square())
    cubic = tangent(standardized.pow(3) / 3.)
    first = unit(quadratic)
    second = unit(cubic - first * (mass @ (first * cubic)))
    local = tangent(detail)
    local = local - first * (mass @ (first * local))
    local = local - second * (mass @ (second * local))
    return global_factors[0] * quadratic + global_factors[1] * cubic + .5 * local


def compress_cdf(anchor, mass, source, source_mass, max_displacement):
    """Reduce source-to-anchor CRPS divergence on the anchor moment surface."""
    midpoint = mass.cumsum(0) - 0.5 * mass
    difference = anchor[:, None] - source[None]
    cdf = (source_mass[None, :, None] *
           ((difference > 0.).to(anchor.dtype) + 0.5 * (difference == 0.))).sum(1)
    gradient = 2. * (midpoint[:, None] - cdf)
    candidates = torch.stack([
        anchor, *(retract_shape(anchor, mass, None, preserve_zeros=True,
                                max_displacement=max_displacement, descent=step * gradient)
                  for step in (.25, .5, 1., 2.))
    ])
    error = (candidates[:, :, None] - source[None, None]).abs()
    cross = (error * source_mass[None, None, :, None]).sum(2)
    spread = candidates * (2. * midpoint[None, :, None] - 1.)
    objective = ((cross - spread) * mass[None, :, None]).sum(1)
    best = objective.detach().argmin(0)
    return candidates[best, :, torch.arange(anchor.shape[1], device=anchor.device)].T


def verify():
    torch.manual_seed(3712)
    for j in range(20):
        anchor = torch.rand(16, 24, dtype=torch.float64)
        anchor[anchor < j / 31] = 0.
        anchor = anchor.sort(dim=0).values
        anchor[:, 0] = 0.
        mass = torch.full((16,), 1 / 16, dtype=anchor.dtype)
        coef = (torch.randn(2, 24, dtype=anchor.dtype) * .3).requires_grad_()
        result = retract_shape(anchor, mass, coef, preserve_zeros=bool(j%2))
        if j%2:
            assert (result[anchor==0.]==0.).all()
        mean = mass @ anchor
        assert result.min() > -1.e-12 and result.diff(dim=0).min() > -1.e-12
        torch.testing.assert_close(mass @ result, mean, atol=1.e-12, rtol=1.e-12)
        torch.testing.assert_close(mass @ (result - mean).square(),
                                   mass @ (anchor - mean).square(), atol=1.e-12, rtol=1.e-12)
        result[1].sum().backward()
        assert torch.isfinite(coef.grad).all()


if __name__ == "__main__":
    verify()
    print("Verified feasible rank motion with exact first two moments and finite gradients.")
