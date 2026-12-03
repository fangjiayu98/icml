"""Construct a small history support with a bounded-score CRPS coreset."""
import torch


def empirical_support(paths, cost, valid, count, anchors=0):
    """Greedily reduce CRPS against a fixed weighted law of archived paths."""
    scale = (cost.masked_fill(~valid, 0.).sum(-1, keepdim=True) /
             valid.sum(-1, keepdim=True).clamp_min(1)).clamp_min(.002)
    weight = (-1.5*cost/scale).masked_fill(~valid,-torch.inf).softmax(-1)
    # Coordinate-average absolute distance yields integrated marginal CRPS.
    distance = (paths[:, :, None]-paths[:, None, :]).abs().mean(-1)
    target_distance = torch.einsum("bij,bj->bi", distance, weight)
    selected = torch.zeros_like(valid)
    within = torch.zeros_like(target_distance)
    picks = []
    for k in range(1, count+1):
        score = target_distance-within/k
        if k <= anchors:
            # The shortlist is sorted by the native retrieval cost.
            score = cost
        at = score.masked_fill(~valid | selected, torch.inf).argmin(-1,keepdim=True)
        picks.append(at)
        within = within + distance.gather(1,at[...,None].expand(-1,1,distance.shape[-1])).squeeze(1)
        # Avoid duplicate atoms unless fewer than count valid candidates exist.
        selected = selected.scatter(1,at,True)
    return torch.cat(picks, -1)
