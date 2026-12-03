"""Common descent for forecast shape across chronological calibration blocks."""

import numpy as np
import torch


def shape_direction(gradients, enforce_consensus):
    unit = gradients / gradients.norm(dim=1, keepdim=True).clamp_min(1.e-12)
    direction = unit.mean(dim=0)
    if not enforce_consensus:
        return direction
    # Project zero onto the convex hull by Frank-Wolfe with exact line search.
    for _ in range(32):
        vertex = unit[torch.argmin(unit @ direction)]
        edge = vertex - direction
        step = (-(direction @ edge) / edge.square().sum().clamp_min(1.e-12)).clamp(0., 1.)
        direction = direction + step * edge
    # A zero update is feasible when the observed blocks disagree.
    return torch.where((unit @ direction).min() > 1.e-6, direction, 0.)


def fit_temporal_shape(model, optimizer, dates, load, evaluate, prior, enforce_consensus):
    shape = tuple(model.map.parameters())
    backbone = tuple(model.base.parameters())
    blocks = np.array_split(dates, 4)
    count = min(map(len, blocks))
    if count == 0:
        raise ValueError("Temporal shape training requires four chronological groups")
    history = []
    model.train()
    for epoch in range(2):
        accepted = 0
        indices = [np.linspace(0, len(block) - 1, count, dtype=int) for block in blocks]
        for order in range(count):
            model.zero_grad(set_to_none=True)
            group_gradients = []
            for block, index in zip(blocks, indices, strict=True):
                origin = int(block[index[order if epoch == 0 else count - order - 1]])
                aggregate, marginal, shape_score = evaluate(origin, load(origin))
                gradient = torch.autograd.grad(shape_score, shape, retain_graph=True, allow_unused=True)
                group_gradients.append(torch.cat([
                    (torch.zeros_like(parameter) if g is None else g.detach()).reshape(-1)
                    for parameter, g in zip(shape, gradient, strict=True)
                ]))
                ((aggregate + .025 * marginal) / len(blocks)).backward()
            penalty = sum((p - reference).square().mean()
                          for p, reference in zip(backbone, prior, strict=True))
            (.35 * penalty).backward()
            torch.nn.utils.clip_grad_norm_(backbone, 2., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                direction = shape_direction(torch.stack(group_gradients), enforce_consensus)
                accepted += int(bool(direction.any()))
                offset = 0
                for parameter in shape:
                    width = parameter.numel()
                    parameter.add_(direction[offset:offset + width].view_as(parameter), alpha=-.08)
                    offset += width
        history.append({"accepted_shape_updates": accepted, "attempted_shape_updates": count})
    return history
