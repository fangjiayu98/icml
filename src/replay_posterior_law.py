"""Infer the usable historical innovation mass from an observed replay experiment."""
from types import SimpleNamespace
import torch
from torch.utils.checkpoint import checkpoint

from boundary_path_law import BoundaryPathLaw
from quotient_lifting_law import gauge
from regularized_innovation_law import equal_mass_paths
from replay_transition_law import ReplayTransitionLaw


def replay_excess(query,donors,weights,probability):
    """Compare skill on the second half with the first half as the only input."""
    q=(query*weights[None,:,None]).sum(1)
    d=(donors*weights[None,None,:,None]).sum(2)
    half=q.shape[-1]//2
    x,y=q[...,:half],q[...,-half:]
    a,b=d[...,:half],d[...,-half:]
    reference,center,unit=gauge(x,minimum=.01)
    donor,old_center,old_unit=gauge(a,minimum=.01)
    contribution=(b-old_center)/old_unit-donor
    replay=(probability[...,None]*contribution).sum(1)+reference
    actual=(y-center)/unit
    stable=torch.lerp(reference,torch.zeros_like(reference),.45)
    error=(actual-stable).abs().mean(-1)
    recovered=(actual-replay).abs().mean(-1)
    return (error-recovered)/(.25+error)


class ReplayPosteriorLaw(BoundaryPathLaw):
    candidates=ReplayTransitionLaw.candidates

    def __init__(self,channels,horizon,chart,arm):
        super().__init__(channels,horizon,chart,'boundary_independent')
        self.quotient_arm='quotient_flow'

    def combine_latent(self,reference,donor,p,query,old,origins,context):
        ordering=(donor*context.weights[None,None,:,None]).mean((-1,-2))
        archive=equal_mass_paths(donor,p,ordering)
        key=(reference*context.weights[None,None,:,None]).mean((-1,-2)).argsort(dim=1)
        archive=archive.gather(1,key.argsort(dim=1)[:,:,None,None].expand_as(archive))
        reliability=replay_excess(query,old,context.weights,p)
        gate=(10.*reliability-2.7).sigmoid()
        return torch.lerp(reference,archive,gate[:,None,None,None])

    def combine_fields(self,reference,donor,p,query,old,origins,context,baseline,center,scale):
        return self.combine_latent(reference,donor,p,query,old,origins,context)

    def forward(self,x,origins,context):
        query=x[...,-self.horizon:]
        old,realized,cost,age,valid=self.candidates(query,origins,context)
        p=(-2.*cost-.06*age).masked_fill(~valid,-torch.inf).softmax(1)
        raw=torch.cat((query[:,None],old),1)
        inputs,center,scale=gauge(raw)
        b,k,c,h=inputs.shape
        readout=SimpleNamespace(observation_mask=None,weights=context.weights)
        def fields(v):
            return self.coordinates(v,readout,return_fields=True)
        v=inputs.reshape(b*k,c,h)
        if self.training:
            baseline,variation,noise,skew=checkpoint(fields,v,use_reentrant=False)
        else:
            baseline,variation,noise,skew=fields(v)
        baseline=baseline.reshape(b,k,c,h)
        variation=variation.reshape(b,k,c,h)
        skew=skew.reshape(b,k,c,h)
        reference=noise.reshape(b,k,c,16,h)[:,0].transpose(1,2)
        donor=((realized-center[:,1:])/scale[:,1:]-baseline[:,1:])/variation[:,1:].clamp_min(.02)
        donor=donor.clamp(-12.,12.)
        latent=self.combine_fields(reference,donor,p,query,old,origins,context,baseline,center,scale)
        distortion=(latent.square()-latent.square().mean(1,keepdim=True))
        trajectory=baseline[:,0,None]+variation[:,0,None]*(latent+.25*skew[:,0,None].tanh()*distortion)
        physical=trajectory*scale[:,:1]+center[:,:1]
        physical=physical*context.scale[None,None,:,None]+context.center[None,None,:,None]
        return physical.clamp_min(0.).transpose(1,2),torch.full_like(p,1./16.)

