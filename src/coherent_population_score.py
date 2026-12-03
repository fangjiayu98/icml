"""Proper scores of causal co-movement portfolios and their contrasts."""

import torch
from stratified_transport import weighted_crps


def balanced_groups(data, scrambled=False):
    """Bisect a cloud of normalized historical increments on its diameter."""
    count = len(data)
    ids = torch.arange(count,device=data.device)
    if scrambled:
        generator = torch.Generator(device="cpu").manual_seed(2171)
        ids = torch.randperm(count,generator=generator).to(data.device)
        return [chunk for half in ids.tensor_split(2) for chunk in half.tensor_split(2)]

    def halves(subset):
        rows = data[subset]
        anchor = (rows@rows.mean(0)).argmin()
        opposite = (rows@rows[anchor]).argmin()
        coordinate = rows@(rows[anchor]-rows[opposite])
        ordered = subset[coordinate.argsort(stable=True)]
        return ordered.tensor_split(2)

    return [part for half in halves(ids) for part in halves(half)]


def population_axes(context, scrambled=False):
    # Fit geometry before the validation and forecast observations.
    fit = context.data[:,:context.end]
    increments = fit.diff(dim=-1)/context.scale[:,None]
    increments = increments.clamp(-6.,6.)
    increments = increments-increments.mean(-1,keepdim=True)
    normalized = torch.nn.functional.normalize(increments,dim=-1,eps=1.e-6)
    groups = balanced_groups(normalized,scrambled)
    axes = fit.new_zeros((len(fit),len(groups)))
    for index,ids in enumerate(groups):
        volume = context.center[ids].abs().sum().clamp_min(.01*context.level)
        axes[ids,index] = 1./volume
    contrasts = axes[:,::2]-axes[:,1::2]
    return torch.cat((axes,contrasts),-1)


def population_score(paths, truth, weights, axes):
    forecast = torch.einsum("bckh,cg->bgkh",paths,axes)
    target = torch.einsum("bch,cg->bgh",truth,axes)
    return weighted_crps(forecast,target,weights)
