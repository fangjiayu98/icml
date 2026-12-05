"""Validation-window helpers shared by the forecasting models."""

from copy import copy

import torch


def validation_context(first):
    """Build a chronological validation context before the first test origin."""
    context, horizon = first.context, first.horizon
    starts = first.validation_starts
    if starts is None:
        starts = torch.arange(
            first.end - context,
            first.data.shape[-1] - context - horizon + 1,
            horizon,
        )
    indices = torch.linspace(0, len(starts) - 1, min(16, len(starts))).long().unique()
    starts = starts[indices]
    assert (starts + context >= first.end).all()
    assert (starts + context + horizon <= min(first.test_origins)).all()
    result = copy(first)
    result.test_origins = (starts + context).tolist()
    result.blocks = first.data.T[
        starts[:, None] + torch.arange(context + horizon)
    ].transpose(1, 2)
    return result
