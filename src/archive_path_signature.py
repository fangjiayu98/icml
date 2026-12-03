"""Compare directed curve shapes using their time/value signed areas."""

import torch


def oriented_area(curves):
    """Compute normalized signed areas against chords, with a floor for flat curves."""
    parts = [curves]
    parts.extend(curves.tensor_split(2,dim=-1))
    areas = []
    for piece in parts:
        if piece.shape[-1]<3:
            continue
        span = piece.shape[-1]
        phase = torch.linspace(0,1,span,device=piece.device,dtype=piece.dtype)
        chord = piece[...,:1]*(1.-phase)+piece[...,-1:]*phase
        loop = piece-chord
        spread = piece.std(dim=-1,unbiased=False).clamp_min(.015)
        areas.append(loop[...,1:-1].sum(-1)/(span-1)/spread)
    return torch.stack(areas,-1)


def bind_shape_distance(context, signed):
    old_adjustment = context.adjust_neighbor_cost
    archive = oriented_area(context.archive_panel[:,0])
    if not signed:
        archive = archive.abs()

    def adjust(cost, valid, observed):
        base = old_adjustment(cost,valid,observed)
        aggregate = (observed[:,:,0,:]*context.weights[:,None]).sum(1)
        query = oriented_area(aggregate)
        if not signed:
            query = query.abs()
        mismatch = (query[:,None]-archive).square().mean(-1)
        return base + .08*mismatch

    context.adjust_neighbor_cost = adjust


class AreaTransport(torch.nn.Module):
    """Reconcile observed directional area with minimum Dirichlet-energy edits."""

    def __init__(self, horizon, signed):
        super().__init__()
        self.signed = signed
        basis = torch.zeros(horizon,2)
        for axis,indices in enumerate(torch.arange(horizon).tensor_split(2)):
            n = len(indices)
            position = torch.arange(n).float()
            profile = position*(n-1-position)
            if n>2:
                basis[indices,axis] = profile*(n-1)/profile.sum()
        self.register_buffer("basis",basis,persistent=False)
        self.gate = torch.nn.Sequential(torch.nn.Linear(4,12),torch.nn.SiLU(),torch.nn.Linear(12,1))
        torch.nn.init.zeros_(self.gate[-1].weight)
        torch.nn.init.zeros_(self.gate[-1].bias)

    def forward(self, path, query, donor, weights):
        query_area = oriented_area(query)[...,1:]
        donor_area = oriented_area(donor)[...,1:]
        if not self.signed:
            query_area,donor_area = query_area.abs(),donor_area.abs()
        difference = query_area[:,None]-donor_area
        q = (query_area*weights).sum(1)[:,None].expand_as(difference.sum(2))
        d = (donor_area*weights).sum(2)
        dispersion = ((difference*weights).square().sum(2)+.01).sqrt()
        features = torch.stack((q-d,q,d,dispersion),-1)
        gain = .45*self.gate(features).squeeze(-1).tanh()
        scale = query.std(-1,unbiased=False).clamp(.015,2.)
        adjustment = (difference*scale[:,None,:,None]*gain[:,:,None]) @ self.basis.T
        return path+adjustment
