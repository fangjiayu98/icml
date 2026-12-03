"""Transport trajectories from precedents with compatible observed transitions."""
import torch
from independent_innovation_law import CausalInnovationLaw
from quotient_lifting_law import QuotientLiftingLaw, gauge


def replay_coordinates(x):
    """Apply the early window's change of frame to its observed successor."""
    split=x.shape[-1]//2
    before,after=x[...,:split],x[...,-split:]
    predecessor,level,unit=gauge(before,minimum=.025)
    observed_innovation=(after-level)/unit-predecessor
    grid=torch.linspace(-1.,1.,split,device=x.device,dtype=x.dtype)
    coarse=observed_innovation.mean(-1)
    tangent=(observed_innovation*grid).mean(-1)
    amplitude=(observed_innovation-coarse[...,None]).square().mean(-1).sqrt()
    return torch.stack((coarse.asinh(),(2.*tangent).asinh(),amplitude.log1p()),-1)


class ReplayTransitionLaw(QuotientLiftingLaw):
    """Identify a transition law by replaying it inside each observed window."""

    def __init__(self,channels,horizon,chart,arm):
        super().__init__(channels,horizon,chart,'quotient_flow')

    def candidates(self,observed,origins,context):
        if not context.archive.numel():
            return CausalInnovationLaw.candidates(self,observed,origins,context)
        h=self.horizon
        history=context.archive
        lag=origins[:,None]-history[None]-h
        allowed=lag>=getattr(context,'archive_delay',0)
        if context.same_phase:
            allowed=allowed & ((origins[:,None]-history[None]).remainder(h)==0)
        panel=(observed*context.weights[None,:,None]).sum(1)
        donors=context.archive_panel[:,0]
        future_mask = replay_coordinates(panel)
        precedent_mask = replay_coordinates(donors)
        regime_error=(future_mask[:,None]-precedent_mask[None]).square().mean(-1)
        state_error=(gauge(panel,.002)[0][:,None]-gauge(donors,.002)[0][None]).square().mean(-1)
        distance=.45*state_error+1.6*regime_error
        age=(lag.clamp_min(0)/h).log1p()
        order=(distance+.06*age).masked_fill(~allowed,torch.inf).argsort(dim=-1,stable=True)
        count=min(16,order.shape[-1])
        order=order[:,:count][:,torch.arange(16,device=order.device)%count]
        valid=allowed.gather(1,order)
        dates=history[order].masked_fill(~valid,0)
        assert bool((dates+h<=origins[:,None]).all())
        t=torch.arange(h,device=observed.device)[None,None,:]
        archive=context.normalized.T
        past=archive[(dates[...,None]-h+t).clamp_min(0)].transpose(-1,-2)
        future=archive[dates[...,None]+t].transpose(-1,-2)
        past=torch.where(valid[...,None,None],past,observed[:,None])
        future=torch.where(valid[...,None,None],future,observed[:,None])
        return (past,future,distance.gather(1,order).masked_fill(~valid,0.),
                age.gather(1,order),torch.where(valid.any(1,keepdim=True),valid,torch.ones_like(valid)))

