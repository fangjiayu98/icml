"""Predict proper-score rank residuals from already realized forecast windows."""

import torch


def rank_key(recent):
    level = recent.abs().mean().clamp_min(1.e-7)
    normalized = recent / level
    change = normalized.diff()
    return torch.stack((level.log(), change.abs().mean().log1p(),
                        normalized[-1] - normalized[0], normalized.std(unbiased=False)))


def predict_rank_feedback(key, origin, horizon, keys, outcomes, origins, mass, prior=None, credibility=None, discount_overlap=True):
    eligible = origins + horizon <= origin
    weight = eligible.to(key.dtype)
    count = weight.sum().clamp_min(1.)
    center = (weight[:, None] * keys).sum(0) / count
    variance = (weight[:, None] * (keys - center).square()).sum(0) / count
    distance = ((keys - key).square() / variance.clamp_min(.025 ** 2)).mean(1)
    weights = torch.exp(-.5 * distance.clamp_max(60.)) * weight
    # Two prior neutral observations shrink imprecise feedback, including an empty archive.
    prior_mass = 2.
    if prior is not None and discount_overlap:
        # Sliding windows share labels. Limit their information to the equivalent
        # number of disjoint horizons before combining it with the predicted prior.
        covered = torch.cat((origins.new_full((1,), horizon), origins.diff()))
        weights = weights * covered.clamp(max=horizon) / horizon
    denominator = prior_mass + weights.sum()
    correction = (weights[:, None, None] * outcomes).sum(0) / denominator
    grid = (mass.cumsum(0) - .5 * mass) * outcomes.shape[1] - .5
    grid = grid.clamp(0., outcomes.shape[1] - 1)
    lower = grid.floor().long()
    upper = (lower + 1).clamp_max(outcomes.shape[1] - 1)
    adjusted = torch.lerp(correction[lower], correction[upper], (grid - lower)[:, None])
    if prior is None:
        return adjusted
    confidence = weights.sum() / denominator
    if credibility is not None:
        return prior + credibility * (adjusted - confidence * prior)
    return adjusted + (1. - confidence) * prior


def locally_observed_rank_direction(recent, lagged, anchor, mass, agree=False):
    """Use visible changes as a scale-free, contemporaneous rank-score estimate."""
    changes = recent - lagged
    centered = changes - changes.mean()
    variance = centered.square().mean()
    samples = centered / variance.clamp_min(1.e-14).sqrt()
    mean = mass @ anchor
    spread = (mass @ (anchor - mean).square()).clamp_min(1.e-14).sqrt()
    standardized = (anchor - mean) / spread
    indicator = ((standardized[:, None] - samples[None, :, None]) / .2).sigmoid()
    rank = mass.cumsum(0) - .5 * mass
    if agree:
        active = anchor > 0.
        support_mass = (mass @ active.to(anchor.dtype)).clamp_min(1.e-14)
        positive_mean = (mass @ anchor) / support_mass
        radial = torch.where(active, anchor - positive_mean, 0.)
        radial_norm = (mass @ radial.square()).clamp_min(1.e-14)

        def tangent(part):
            score = torch.where(active, 2. * (rank[:, None] - part.mean(1)), 0.)
            score = torch.where(active, score - (mass @ score) / support_mass, 0.)
            return score - radial * (mass @ (radial * score)) / radial_norm

        first, second = (tangent(part) for part in indicator.chunk(2, dim=1))
        edge = second - first
        offset = (-(mass @ (first * edge)) / (mass @ edge.square()).clamp_min(1.e-14)).clamp(0., 1.)
        common = first + offset * edge
        valid = (mass @ (common * first) > 1.e-10) & (mass @ (common * second) > 1.e-10)
        direction = torch.where(valid[None], common, 0.)
    else:
        direction = 2. * (rank[:, None] - indicator.mean(1))
    return torch.where(variance > 1.e-14, direction, 0.)


def archive_recency(origin, origins, horizon, smooth_start=False):
    usable = origins + horizon <= origin
    latest = torch.where(usable, origins + horizon, 0).amax()
    age = (origin - latest).clamp_min(0)
    # A stale archive carries progressively less weight after its last observed label.
    relative_age = age / (8. * horizon)
    loss = relative_age.square() if smooth_start else relative_age
    return torch.where(usable.any(), 1. / (1. + loss), 0.)
