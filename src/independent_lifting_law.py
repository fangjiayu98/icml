"""Generate native forecast paths with a horizon-independent causal lifting map."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from types import SimpleNamespace

from independent_innovation_law import CausalInnovationLaw

LAGS=(1,2,4,8,16)


def lift(y,observed,center,coefficients,scale):
    h=y.shape[-1]
    prefix=observed-observed[..., -1:]
    residual=y-center
    joined=torch.cat((prefix,residual),-1)
    offsets=torch.arange(h,device=y.device)+prefix.shape[-1]
    positions=torch.as_tensor(LAGS,device=y.device)[:,None]
    index=(offsets[None]-positions).clamp_min(0)
    lagged=joined.index_select(-1,index.flatten()).unflatten(-1,(len(LAGS),h))
    return (residual-(coefficients*lagged).sum(-2))/scale


def unlift(innovation,observed,center,coefficients,scale):
    h=innovation.shape[-1]
    prefix=observed-observed[...,-1:]
    prefix=prefix.expand(*innovation.shape[:-1],prefix.shape[-1])
    prior=list(prefix.unbind(-1))
    future=[]
    for t in range(h):
        memory=torch.stack([prior[max(0,len(prior)-j)] for j in LAGS],-1)
        signal=(coefficients[...,t]*memory).sum(-1)+scale[...,t]*innovation[...,t]
        future.append(signal+center[...,t])
        prior.append(signal)
    return torch.stack(future,-1)


class DelayInnovationLaw(nn.Module):
    candidates=CausalInnovationLaw.candidates
    configure_transport=CausalInnovationLaw.configure_transport

    def __init__(self,channels,horizon,chart,arm):
        super().__init__()
        self.horizon=horizon
        self.chart=chart
        self.arm=arm
        self.spectral_frame=SimpleNamespace(bind_geometry=lambda _:None)
        width=24
        self.channel=nn.Embedding(channels,6)
        self.encoder=nn.Sequential(nn.Conv1d(8,width,5,padding=2),nn.SiLU(),
                                   nn.Conv1d(width,width,3,padding=1),nn.SiLU())
        self.transition=nn.Sequential(nn.Linear(2*width+3,40),nn.SiLU(),nn.Linear(40,4+len(LAGS)))
        self.metric=nn.Sequential(nn.Linear(2*width+2,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(self.transition[-1].weight)
        nn.init.zeros_(self.transition[-1].bias)
        nn.init.zeros_(self.metric[-1].weight)
        nn.init.zeros_(self.metric[-1].bias)
        self.register_buffer("prior",torch.tensor([.45,.16,.08,.04,.02]))

    def state(self,x,context):
        b,j,c,h=x.shape
        displacement=torch.nn.functional.pad(x.diff(dim=-1),(1,0))
        u=self.channel.weight[None,None,:,:,None].expand(b,j,c,-1,h)
        data=torch.cat((x.clamp(-12.,12.)[...,None,:],displacement.clamp(-8.,8.)[...,None,:],u),-2)
        encoded=self.encoder(data.reshape(-1,8,h)).reshape(b,j,c,-1,h)
        panel=(encoded*context.weights[None,None,:,None,None]).sum(2)
        global_features=panel[:,:,None].expand_as(encoded)
        t=torch.linspace(0.,1.,h,device=x.device,dtype=x.dtype)
        clock=torch.stack((t,(2.*torch.pi*t).cos(),(2.*torch.pi*t).sin()),0)
        clock=clock[None,None,None].expand(b,j,c,-1,h)
        feature=torch.cat((encoded,global_features,clock),-2).transpose(-1,-2)
        raw=self.transition(feature)
        mix,drift,noise,memory=raw[...,:4].unbind(-1)
        weight=raw[...,4:]+self.prior
        displacement_variance=displacement.square().mean(-1)
        track_variance=(x-x.mean(-1,keepdim=True)).square().mean(-1)
        roughness=displacement_variance/(track_variance+.025)
        prior_mix=(1.15-4.*roughness).clamp(-2.,2.)
        shape=(mix+prior_mix[...,None]).sigmoid()
        center=torch.lerp(x,x[...,-1:],shape)+.5*(track_variance+.05).sqrt()[...,None]*drift.tanh()
        width=(.65*noise.tanh()).exp()
        weight=weight.tanh()
        norm=weight.abs().sum(-1,keepdim=True).clamp_min(1.)
        gate=.96*(memory-1.0).sigmoid()
        coefficients=(gate[...,None]*weight/norm).transpose(-1,-2)
        if self.arm=="lifting_single_delay":
            mask=torch.arange(len(LAGS),device=x.device)==0
            coefficients=coefficients*mask[:,None]
        elif self.arm=="lifting_memoryless":
            coefficients=0.*coefficients
        return center,coefficients,width,panel.mean(-1)

    def forward(self,x,origins,context):
        if context.observation_mask is not None:
            x=x*context.observation_mask
        observed=x[..., -self.horizon:]
        archive,future,cost,age,valid=self.candidates(observed,origins,context)
        history=torch.cat((observed[:,None],archive),1)
        if self.training:
            center,parameters,scale,state=checkpoint(self.state,history,context,use_reentrant=False)
        else:
            center,parameters,scale,state=self.state(history,context)
        innovation=lift(future,archive,center[:,1:],parameters[:,1:],scale[:,1:])
        output=unlift(innovation,observed[:,None],center[:,:1],parameters[:,:1],scale[:,:1])
        data=torch.cat((state[:,:1].expand_as(state[:,1:]),state[:,1:],cost[...,None],age[...,None]),-1)
        logits=-3.*cost-.05*age+1.5*self.metric(data).squeeze(-1).tanh()
        probability=logits.masked_fill(~valid,-torch.inf).softmax(1)
        value=(output*context.scale[None,None,:,None]+context.center[None,None,:,None]).clamp_min(0.)
        return value.transpose(1,2),probability

