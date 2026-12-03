"""Map an additive trajectory to nonnegative values at its proposed total."""

import torch


def project_positive_path(values, mode):
    total = values.sum(-1, keepdim=True).clamp_min(0.)
    if mode == "proportional":
        positive = values.clamp_min(0.)
        return positive * (total / positive.sum(-1, keepdim=True).clamp_min(
            torch.finfo(values.dtype).tiny))
    if mode != "euclidean":
        raise ValueError(f"Unknown positive path projection {mode}")
    ordered = values.sort(dim=-1, descending=True).values
    rank = torch.arange(1, values.shape[-1]+1, device=values.device, dtype=values.dtype)
    threshold = (ordered.cumsum(-1)-total)/rank
    return torch.where(total > 0., (values-threshold.amax(-1, keepdim=True)).clamp_min(0.), 0.)
