"""Fit one forecast law against persistent excess risk across historical periods."""

import torch


class ChronologicalRegret:
    def __init__(self, context, adaptive, uncertainty=False):
        self.adaptive = adaptive
        self.uncertainty = uncertainty
        self.general = context.starts.tensor_split(3)
        self.aligned = []
        for dates in self.general:
            selected = context.aligned[(context.aligned>=dates[0]) & (context.aligned<=dates[-1])]
            self.aligned.append(selected if selected.numel() else dates)
        h = context.horizon
        day = torch.arange(h,device=context.device)
        reference = []
        for dates in self.general:
            origin = dates + context.context
            lag = min(int(context.period),context.contiguous_observed)
            y = context.aggregate[origin[:,None]+day]
            repeat = context.aggregate[origin[:,None]+day.remainder(lag)-lag]
            last = context.aggregate[origin[:,None]-1]
            # Exact CRPS for two equal atoms, based only on visible history.
            loss = .5*((repeat-y).abs()+(last-y).abs())-.25*(repeat-last).abs()
            reference.append(loss.mean())
        scale = torch.stack(reference)
        self.reference = scale.clamp_min(.20*scale.median().clamp_min(1.e-4))
        self.average_reference = self.reference.mean()
        self.regret = torch.zeros_like(self.reference)
        self.second_moment = torch.zeros_like(self.reference)
        self.group_ids = torch.arange(3,device=context.device).repeat_interleave(2)

    def sample(self):
        def choose(indices):
            return indices[torch.randint(len(indices),(1,),device=indices.device)]
        return torch.cat([torch.cat((choose(a),choose(b))) for a,b in zip(self.general,self.aligned)])

    @torch.no_grad()
    def scale(self):
        weight = torch.full_like(self.reference,1./3)
        if self.adaptive:
            signal = self.regret
            if self.uncertainty:
                variance = (self.second_moment-self.regret.square()).clamp_min(0.)
                signal = signal-(variance*(.12/1.88)).sqrt()
            weight = .5*weight+.5*(signal.clamp(-1.,3.)*2.).softmax(0)
        return 3.*weight*self.average_reference/self.reference

    @torch.no_grad()
    def observe(self, aggregate_loss):
        relative = aggregate_loss.reshape(3,2).mean(1)/self.reference-1.
        self.regret.lerp_(relative,.12)
        if self.uncertainty:
            self.second_moment.lerp_(relative.square(),.12)
