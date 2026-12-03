"""Improve regime robustness by regularizing the innovation law at generation time."""
import torch
from torch import nn

from boundary_path_law import scenario_coordinates
from quotient_lifting_law import QuotientLiftingLaw


def equal_mass_paths(innovation,probability,coordinate):
    count=innovation.shape[1]
    order=coordinate.argsort(dim=-1,stable=True)
    p=probability.gather(1,order)
    end=p.cumsum(-1)
    start=end-p
    edges=torch.linspace(0.,1.,count+1,device=p.device,dtype=p.dtype)
    overlap=(torch.minimum(end[:,None],edges[1:,None])-torch.maximum(start[:,None],edges[:-1,None])).clamp_min(0.)
    sorted_innovation=innovation.gather(1,order[...,None,None].expand_as(innovation))
    return torch.bmm(count*overlap,sorted_innovation.flatten(2)).unflatten(2,innovation.shape[2:])


class RegularizedInnovationLaw(QuotientLiftingLaw):
    def __init__(self,channels,horizon,chart,arm):
        super().__init__(channels,horizon,chart,'quotient_flow')
        self.source_arm=arm
        self.trust=nn.Sequential(nn.Linear(29,20),nn.SiLU(),nn.Linear(20,2))
        nn.init.zeros_(self.trust[-1].weight)
        nn.init.zeros_(self.trust[-1].bias)
        interior,terminal=scenario_coordinates(horizon,'boundary_independent')
        time=(torch.arange(horizon,dtype=interior.dtype)+1.)/horizon
        self.register_buffer('reference',interior+terminal[...,None]*time)

    def innovations_for(self,innovation,probability,history,state,cost,valid,context):
        b,k,c,h=innovation.shape
        response=(innovation*context.weights[None,None,:,None]).mean((-1,-2))
        selected=equal_mass_paths(innovation,probability,response)
        # Couple trajectories by the sign and magnitude of the low-frequency
        # part of the aggregate innovation before moving them in path space.
        rank_reference=self.reference[:,0].mean(-1).argsort()
        base=self.reference[rank_reference]
        loading=self.channel.weight[:,:3].tanh()
        loading=loading/loading.norm(dim=-1,keepdim=True).clamp_min(.001)
        reference=base[:,0,None,:]+.4*torch.einsum('cd,kdh->kch',loading,base[:,1:])
        current=history[:,0]
        roughness=current.diff(dim=-1).square().mean((1,2)).clamp_max(10.)
        peak=selected.abs().mean((1,2,3)).clamp_max(8.)
        top=cost.masked_fill(~valid,torch.inf).min(1).values
        mean=(cost*probability).sum(1)
        diversity=probability.square().sum(1)
        inputs=torch.cat((state[:,0],torch.stack((top,mean,roughness,peak,diversity),-1)),-1)
        trust,log_scale=self.trust(inputs).unbind(-1)
        fraction=(trust-1.3-2.*top).sigmoid()
        amplitude=.4*(.7*log_scale.tanh()).exp()
        if self.source_arm=='source_reference':
            fraction=fraction*0.
        if self.source_arm=='source_archive':
            fraction=fraction*0.+1.
        reference=amplitude[:,None,None,None]*reference[None]
        final=torch.lerp(reference,selected,fraction[:,None,None,None])
        return final,torch.full_like(probability,1./k)

