"""Route scenario probability toward donors whose transport lowers proper risk."""

import torch
from torch import nn


class ArchiveTransportRouting(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.head = nn.Sequential(nn.Linear(6,20),nn.SiLU(),nn.Linear(20,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.training_evidence = None

    def forward(self, probability, before, after, recent):
        supported = (probability>0.).any(0)
        p = probability[:,supported]
        old,new = before[:,supported],after[:,supported]
        delta = new-old
        radius = .025+recent.std(-1,unbiased=False)
        location = recent.mean(-1,keepdim=True)
        old_level = old.mean(-1)
        net = delta.mean(-1)
        variation = delta.std(-1,unbiased=False)
        level = (p*old_level).sum(-1,keepdim=True)
        features = torch.stack((old_level-location,old_level-level,net,variation,
                                (new[...,0]-recent[:,-1:]),delta.abs().mean(-1)),-1)
        logits = self.head((features/radius[:,None,None]).clamp(-8.,8.)).squeeze(-1)
        prior = p.clamp_min(1.e-20).log().masked_fill(p<=0.,-torch.inf)
        allocation = (prior+logits).softmax(-1)
        if self.training:
            self.training_evidence = (p.detach(),old.detach(),new.detach(),allocation)
        return probability.masked_scatter(supported[None].expand_as(probability),allocation)

    def auxiliary_loss(self, actual):
        prior,old,new,weights = self.training_evidence
        self.training_evidence = None
        with torch.no_grad():
            def gradient(path):
                absolute = (path-actual[:,None]).abs().mean(-1)
                diversity = (path[:,:,None]-path[:,None,:]).abs().mean(-1)
                return absolute-(diversity*prior[:,None]).sum(-1)
            routed_error = gradient(new)
            if self.mode!="direct":
                routed_error = routed_error-gradient(old)
                if self.mode=="scrambled":
                    routed_error = routed_error.flip(-1)
            centered = routed_error-(prior*routed_error).sum(-1,keepdim=True)
            radius = (.0004+(prior*centered.square()).sum(-1,keepdim=True)).sqrt()
            log_p = prior.clamp_min(1.e-20).log().masked_fill(prior<=0.,-torch.inf)
            teacher = (log_p-.65*(centered/radius).clamp(-2.,2.)).softmax(-1)
        loss = teacher*(teacher.clamp_min(1.e-20).log()-weights.clamp_min(1.e-20).log())
        return loss.sum(-1).mean()
