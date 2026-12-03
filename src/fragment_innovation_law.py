"""Generate forecast innovations by coupling historical fragments across intervals."""
import torch
from torch import nn
import numpy as np
from scipy.optimize import linear_sum_assignment

from quotient_lifting_law import QuotientLiftingLaw


def uniform_assignment(p,rank):
    """Mass transported to a uniform set of forecast particles."""
    k=p.shape[-1]
    local=p.gather(1,rank)
    end=local.cumsum(-1)
    start=end-local
    edges=torch.linspace(0.,1.,k+1,device=p.device,dtype=p.dtype)
    overlap=(torch.minimum(end[:,None],edges[1:,None])-
             torch.maximum(start[:,None],edges[:-1,None])).clamp_min(0.)
    inverse=rank.argsort(-1)
    return (k*overlap).gather(2,inverse[:,None].expand(-1,k,-1))


def match_seam(left,right,weights):
    """Reorder uniform path atoms by the minimum total value-and-slope mismatch."""
    previous=left[..., -1]
    following=right[...,0]
    before=previous-left[..., -2]
    after=right[...,1]-following
    gap=previous[:,:,None]-following[:,None]
    slope=before[:,:,None]-after[:,None]
    cost=((gap.square()+.25*slope.square())*weights[None,None,None]).sum(-1)
    choice=[linear_sum_assignment(row)[1] for row in cost.detach().cpu().numpy()]
    perm=torch.as_tensor(np.stack(choice),device=cost.device)
    return right.gather(1,perm[...,None,None].expand_as(right))


class FragmentInnovationLaw(QuotientLiftingLaw):
    def __init__(self,channels,horizon,chart,arm):
        super().__init__(channels,horizon,chart,'quotient_flow')
        self.fragment_arm=arm
        self.transitions=nn.Sequential(nn.Linear(27,20),nn.SiLU(),nn.Linear(20,1))
        nn.init.zeros_(self.transitions[-1].weight)
        nn.init.zeros_(self.transitions[-1].bias)

    def innovations_for(self,innovation,probability,history,state,cost,valid,context):
        b,k,c,h=innovation.shape
        edges=[i*h//4 for i in range(5)]
        cuts=list(zip(edges,edges[1:]))
        observed_panel=(history*context.weights[None,None,:,None]).sum(2)
        panel=(innovation*context.weights[None,None,:,None]).sum(2)
        delta=observed_panel[:,:1]-observed_panel[:,1:]
        anchor=probability.clamp_min(1.e-8).log()
        ranking=panel.mean(-1).argsort(dim=-1,stable=True)
        initial=uniform_assignment(probability,ranking)
        final=[]
        for index,(start,end) in enumerate(cuts):
            quality=delta[...,start:end].square().mean(-1)
            phase=torch.full_like(quality,(start+end)/(2.*h))
            local_variance=panel[...,start:end].square().mean(-1)
            features=torch.cat(((state[:,1:]-state[:,:1]).abs(),
                                quality[...,None],phase[...,None],local_variance[...,None]),-1)
            score=anchor-1.8*quality+1.5*self.transitions(features).squeeze(-1).tanh()
            probs=score.masked_fill(~valid,-torch.inf).softmax(-1)
            local=innovation[...,start:end]
            order=panel[...,start:end].mean(-1).argsort(dim=-1,stable=True)
            if self.fragment_arm=='fragments_whole':
                assignment=initial+0.*probs[:,None]
            else:
                assignment=uniform_assignment(probs,order)
            piece=torch.bmm(assignment,local.flatten(2)).reshape(b,k,c,end-start)
            if self.fragment_arm=='fragments_coupled' and index:
                piece=match_seam(final[-1],piece,context.weights)
            final.append(piece)
        return torch.cat(final,-1),torch.full_like(probability,1./k)

