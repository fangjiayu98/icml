"""Move probability to a compatible archived continuation inside the horizon."""
import torch
from torch import nn


def repair_boundary(parent, donor, splice, span):
    """Cubic correction with matched first differences and a zero tail."""
    _, count, _, horizon = parent.shape
    boundary = (splice-1)[:, :, None, None].expand(-1, count, parent.shape[2], 1)
    def at(path, position):
        return path.gather(-1,boundary+position)
    left = at(parent,0)
    next_value = (2*left-at(parent,-1)).clamp_min(0.)
    start = left-at(donor,0)
    step = next_value-at(donor,1)
    a = start / ((span-1)*span)
    b = step / ((span-2)*(span-1)) - a
    relative = torch.arange(horizon,device=parent.device)-splice[...,None]+1
    r = relative[:, :, None]
    delta = (r-(span-1))*(r-span)*(a+b*r)
    joined = donor + torch.where((r>=1)&(r<span),delta,0.)
    return torch.where(r>=1,joined.clamp_min(0.),parent)


class ArchivePathHandoff(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.gate = nn.Linear(4, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.5)

    def forward(self, paths, mass, scale, level):
        active = mass.gt(0).any(0)
        bank = (paths[:, :, active] / scale[None, :, None, None]).transpose(1, 2)
        original, probability = paths[:, :, active], mass[:, active]
        count, horizon = original.shape[-2:]
        if count < 2:
            return paths, mass
        fraction = torch.arange(horizon, device=paths.device)
        taps = torch.arange(horizon//4, 3*horizon//4+1, device=paths.device)
        aggregate = original.sum(1) / level
        with torch.no_grad():
            # A valid transfer has a similar level and incoming slope around the join.
            shape = bank.index_select(-1, taps-1)
            speed = shape - bank.index_select(-1, taps-2)
            def pairwise(values):
                vectors = values.permute(0,3,1,2)
                return torch.cdist(vectors,vectors).square().permute(0,2,3,1)/values.shape[2]
            level_gap = pairwise(shape)
            speed_gap = pairwise(speed)
            gap = (level_gap+.25*speed_gap+1.e-6).sqrt()
            contrast = (aggregate[:, :, None]-aggregate[:, None]).abs()
            suffix = contrast.flip(-1).cumsum(-1).flip(-1).index_select(-1, taps)
            suffix = suffix / (horizon-taps).float()
            cost = gap/(.10+suffix).sqrt()
            cost = cost.masked_fill(torch.eye(count, dtype=torch.bool, device=paths.device)[None,:,:,None],
                                    torch.inf)
            cost = cost.masked_fill(probability[:,None,:,None]<=0,torch.inf)
            preferred = cost.roll(len(taps)//2, -1) if self.mode == "shifted" else cost
            pick = preferred.flatten(-2).argmin(-1)
            partner, site = pick // len(taps), pick % len(taps)
            batch = torch.arange(len(paths),device=paths.device)[:,None]
            parent = torch.arange(count,device=paths.device)[None]
            splice = taps[site]
            compatibility = gap[batch,parent,partner,site]
            variation = suffix[batch,parent,partner,site]
        if getattr(self, "capture", False):
            self.last_geometry = (compatibility.detach(), variation.detach(), splice.detach())
        source = probability.gather(1,partner)
        log_odds = (source.clamp_min(1.e-12).log()-probability.clamp_min(1.e-12).log()).clamp(-5.,5.)
        features = torch.stack((compatibility,variation,log_odds,splice/horizon),-1)
        share = self.gate(features.clamp(-6.,6.)).squeeze(-1).sigmoid()
        diverted = share*probability*(source>0)
        retained = probability-diverted
        if self.mode == "global":
            return original, retained.scatter_add(1,partner,diverted)
        following = original.gather(2,partner[:,None,:,None].expand_as(original))
        if self.mode == "projected":
            repaired = repair_boundary(original.transpose(1,2), following.transpose(1,2),
                                       splice, max(4, horizon//6)).transpose(1,2)
        else:
            repaired = torch.where(fraction < splice[:,None,:,None], original, following)
        return torch.cat((original,repaired),2),torch.cat((retained,diverted),1)
