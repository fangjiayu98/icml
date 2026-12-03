"""Transfer causal innovations through independently estimated local frames."""
import torch
from torch.utils.checkpoint import checkpoint

from independent_innovation_law import CausalInnovationLaw
from independent_lifting_law import DelayInnovationLaw, lift, unlift


def gauge(path,minimum=.035):
    loc=path.mean(-1,keepdim=True)
    scale=(path-loc).square().mean(-1,keepdim=True).clamp_min(minimum**2).sqrt()
    return (path-loc)/scale,loc,scale


class QuotientLiftingLaw(DelayInnovationLaw):
    def __init__(self,channels,horizon,chart,arm):
        underlying='lifting_memoryless' if arm=='quotient_no_delay' else 'lifting_flow'
        super().__init__(channels,horizon,chart,underlying)
        self.quotient_arm=arm

    def candidates(self,observed,origins,context):
        if self.quotient_arm=='quotient_global' or context.archive.numel()==0:
            return CausalInnovationLaw.candidates(self,observed,origins,context)
        h=self.horizon
        history=context.archive
        lag=origins[:,None]-history[None]-h
        eligible=lag>=getattr(context,"archive_delay",0)
        if context.same_phase:
            eligible &= (origins[:,None]-history[None]).remainder(h)==0
        panel=(observed*context.weights[None,:,None]).sum(1)
        time_shape,_,_=gauge(panel,minimum=.002)
        panel_archive,_,_=gauge(context.archive_panel[:,0],minimum=.002)
        mismatch=(time_shape[:,None]-panel_archive).square().mean(-1)
        age=(lag.clamp_min(0)/h).log1p()
        nearest=mismatch+.06*age
        count=min(16,len(history))
        ranked=nearest.masked_fill(~eligible,torch.inf).argsort(dim=-1,stable=True)[:,:count]
        if count<16:
            ranked=ranked[:,torch.arange(16,device=observed.device)%count]
        valid=eligible.gather(1,ranked)
        active=valid.any(1,keepdim=True)
        date=history[ranked].masked_fill(~valid,0)
        assert bool((date+h<=origins[:,None]).all())
        half=torch.arange(h,device=observed.device)[None,None,:]
        raw=context.normalized.T
        previous=raw[(date[...,None]-h+half).clamp_min(0)].transpose(-1,-2)
        future=raw[date[...,None]+half].transpose(-1,-2)
        previous=torch.where(valid[...,None,None],previous,observed[:,None])
        future=torch.where(valid[...,None,None],future,observed[:,None])
        cost=mismatch.gather(1,ranked).masked_fill(~valid,0.)
        return previous,future,cost,age.gather(1,ranked),torch.where(active,valid,torch.ones_like(valid))

    def innovations_for(self,innovation,probability,history,state,cost,valid,context):
        return innovation,probability

    def forward(self,x,origins,context):
        if self.quotient_arm in ('quotient_global','quotient_selection_only'):
            return super().forward(x,origins,context)
        if context.observation_mask is not None:
            x=x*context.observation_mask
        observed=x[..., -self.horizon:]
        archive,future,cost,age,valid=self.candidates(observed,origins,context)
        paths=torch.cat((observed[:,None],archive),1)
        history,local_center,local_scale=gauge(paths)
        target=(future-local_center[:,1:])/local_scale[:,1:]
        if self.training:
            center,parameters,scale,state=checkpoint(self.state,history,context,use_reentrant=False)
        else:
            center,parameters,scale,state=self.state(history,context)
        innovation=lift(target,history[:,1:],center[:,1:],parameters[:,1:],scale[:,1:])
        signals=torch.cat((state[:,:1].expand_as(state[:,1:]),state[:,1:],cost[...,None],age[...,None]),-1)
        logits=-3.*cost-.05*age+1.5*self.metric(signals).squeeze(-1).tanh()
        probability=logits.masked_fill(~valid,-torch.inf).softmax(1)
        innovation,probability=self.innovations_for(innovation,probability,history,state,cost,valid,context)
        output=unlift(innovation,history[:,:1],center[:,:1],parameters[:,:1],scale[:,:1])
        output=output*local_scale[:,:1]+local_center[:,:1]
        path=output*context.scale[None,None,:,None]+context.center[None,None,:,None]
        return path.clamp_min(0.).transpose(1,2),probability

