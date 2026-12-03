"""Construct a local conditional path operator from fully observed donor pairs."""
import torch


def local_residual_update(panel, past, innovation, probability, mask, strength):
    """Apply a regularized, reliability-weighted change of conditioning state."""
    visible = mask[0]
    joint = mask[0] & mask[1]
    adjacent = visible[1:] & visible[:-1]
    near = visible & (torch.arange(visible.numel(), device=visible.device) >= visible.numel()*3//4)

    def summarize(path):
        level = (path[..., 0, :]*visible).sum(-1)/visible.sum().clamp_min(1)
        terminal = (path[..., 0, :]*near).sum(-1)/near.sum().clamp_min(1)-level
        change = ((path[..., 0, :]-path[..., 1, :])*joint).sum(-1)/joint.sum().clamp_min(1)
        speed = (path[..., 0, :].diff(dim=-1).abs()*adjacent).sum(-1)/adjacent.sum().clamp_min(1)
        return torch.stack((level, terminal, change, speed), -1)

    query = summarize(panel)
    observed = summarize(past)
    weights = probability[..., None]
    center = (weights*observed).sum(1, keepdim=True)
    deviations = observed-center
    scale = (.035+(weights*deviations.square()).sum(1,keepdim=True)).sqrt()
    normalized = deviations/scale
    normalized_query = (query[:, None]-center)/scale
    covariance = normalized.transpose(1,2) @ (normalized*weights)
    identity = torch.eye(covariance.shape[-1], dtype=covariance.dtype, device=covariance.device)
    ridge = covariance + .45*identity
    inverse_apply, _ = torch.linalg.solve_ex(ridge, normalized.transpose(1,2)*weights.transpose(1,2))
    mismatch = normalized_query-normalized
    # Limit extrapolation when the query lies well outside the donor neighborhood.
    reliability = (1+.35*normalized_query.square().sum(-1,keepdim=True)).reciprocal()
    transform = (mismatch @ inverse_apply)*reliability
    shift = torch.einsum("bij,bjch->bich", transform, innovation)
    return .6*strength[:,None,None,None].sigmoid()*shift
