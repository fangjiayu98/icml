"""A differentiable proper-score projector for a shared finite trajectory law."""
import torch

from audit_crps_budget_projector import projection
from audit_crps_mean_orthogonal_law import continuous_atoms, exact_mean_atoms
from audit_observed_innovation_transfer import rectify
from fixed_path_budget import transport_budget
from dual_quantile_projection import mean_constrained_knots
from train_distribution_chart import extract_forecast


def marginal_projection(v,p,w):
    # The conditional CDF is a finite logistic mixture. Its midpoint quantiles
    # minimize expected CRPS over laws with the specified atom probabilities.
    avg=p@v
    normal=(p@(v-avg).square()).clamp_min(1.e-14).sqrt()
    temperature=(.09*normal).clamp_min(.01*normal.mean().clamp_min(.001))
    x=v.T[:,None,:]
    level=(w.cumsum(0)-.5*w)[None,:]
    with torch.no_grad():
        left=(v.amin(0)-12.*temperature)[:,None].expand(-1,len(w))
        right=(v.amax(0)+12.*temperature)[:,None].expand(-1,len(w))
        for _ in range(27):
            point=(left+right)*.5
            value=((point[:,:,None]-x)/temperature[:,None,None]).sigmoid()@p
            move=value>=level
            right=torch.where(move,point,right)
            left=torch.where(move,left,point)
        root=((left+right)*.5).detach()
    kernel=((root[:,:,None]-x)/temperature[:,None,None]).sigmoid()
    density=((kernel*(1.-kernel))@p/temperature[:,None]).detach().clamp_min(1.e-6)
    residual=level-kernel@p
    restored=root+(residual-residual.detach())/density
    return restored.clamp_min(0.)


def fixed_mean_projection(v,p,w,mode):
    values,order=v.T.sort(dim=1,stable=True)
    masses=p[order]
    probabilities=w.expand(len(values),-1)
    mean=p@v
    if mode=="mean-dual":
        return mean_constrained_knots(v,p,w)
    if mode=="mean-preserving":
        return continuous_atoms(values,masses,probabilities,mean)
    if mode=="empirical-mean":
        return exact_mean_atoms(values,masses.cumsum(1)[:,:-1],probabilities,mean)
    point=marginal_projection(v,p,w).T
    if mode=="mean-quadratic":
        weights=w[:,None]
        capacity=(weights*point).flip(0).cumsum(0)
        total=weights.flip(0).cumsum(0)
        threshold=((capacity-mean)/total).amax(0)
        return (point-threshold).clamp_min(0.).T
    return rectify(point,mean,w,mean-w@point).T


def match_positive_variance(ordered,p,mean,variance):
    # Multiplying by a scalar before a positive mass projection preserves ranks.
    weight=p[:,None]
    centered=ordered-mean
    cumulative_weight=weight.flip(0).cumsum(0)
    cumulative_value=(weight*centered).flip(0).cumsum(0)
    def support(gain):
        offset=((gain*cumulative_value-mean)/cumulative_weight).amax(0)
        return (gain*centered-offset).clamp_min(0.)
    with torch.no_grad():
        gap=ordered[-1]-ordered
        tol=1.e-12
        nonzero=gap>tol
        closest=gap.masked_fill(~nonzero,float("inf")).amin(0)
        max_weight=(weight*~nonzero).sum(0)
        saturation=(1.+mean/(closest*max_weight.clamp_min(tol))).clamp(1.,1.e6)
        max_points=support(saturation)
        max_var=(p@(max_points-mean).square()).clamp_min(0.)
        desired=variance.minimum(max_var)
        lo=torch.zeros_like(mean)
        hi=saturation
        for _ in range(30):
            mid=.5*(lo+hi)
            moments=p@(support(mid)-mean).square()
            lo=torch.where(moments<desired,mid,lo)
            hi=torch.where(moments<desired,hi,mid)
        preliminary=.5*(lo+hi)
        active=support(preliminary)>0.
    mass=(weight*active).sum(0).clamp_min(1.e-12)
    mu=(weight*active*ordered).sum(0)/mass
    radius=(weight*active*(ordered-mu).square()).sum(0).clamp_min(1.e-16)
    goal=variance.minimum(max_var)
    gain=((goal+mean.square()*(1.-mass.reciprocal())).clamp_min(1.e-16)/radius).sqrt()
    result=(mean/mass+gain*(ordered-mu)).clamp_min(0.)*active
    result=rectify(result,mean,p,mean-p@result)
    return torch.where(mean[None]>1.e-12,result,torch.zeros_like(result))


def compact_forecast(base,x,origin,ctx,case,uncertainty=False,strength_override=None,detach_loss=False):
    raw,p=extract_forecast(base,x,origin,ctx)
    packed,w=transport_budget(raw,p,16)
    if case=="identity" and not uncertainty:
        return packed,w
    original=raw.sum(0,dtype=torch.float64)/ctx.level
    summary=packed.sum(0,dtype=torch.float64)/ctx.level
    dense_var=(p@(original-p@original).square()).sum()
    compact_var=(w@(summary-w@summary).square()).sum()
    ratio=((dense_var-compact_var)/dense_var.clamp_min(1.e-10)).clamp(0.,.90)
    if detach_loss:
        ratio=ratio.detach()
    if case=="identity":
        return packed,w,ratio
    fixed_mean=case in ("mean-preserving","empirical-mean","mean-recenter","mean-quadratic","variance-only","variance-exact","mean-dual")
    if case in ("variance-only","variance-exact"):
        mean=p@original
        target=(p@(original-mean).square()).clamp_min(1.e-16)
        sort=summary.sort(0).values
        if case=="variance-exact":
            knots=match_positive_variance(sort,w,mean,target).T
        else:
            current=w@(summary-w@summary).square()
            gain=(target/current.clamp_min(1.e-16)).sqrt().clamp(.25,5.)
            spread=mean+(sort-mean)*gain
            knots=rectify(spread,mean,w,mean-w@spread).T
    else:
        knots=(fixed_mean_projection(original,p,w,case) if fixed_mean else
               marginal_projection(original,p,w))
    rank_first=case=="ranked-temporal"
    if uncertainty:
        strength=(1. if fixed_mean else ratio/(ratio+(1.-ratio).square()))
        if strength_override is not None:
            strength=strength_override
    if rank_first and uncertainty:
        knots=summary.sort(0).values.T.lerp(knots,strength)
    with torch.no_grad():
        geometry=summary
        if case in ("temporal","ranked-temporal"):
            geometry=projection(original,p,summary,w,knots,True,True)
        maps=geometry.argsort(dim=0,stable=True).T
    sparse=summary.T.new_empty(summary.T.shape).scatter(1,maps,knots).T
    movement=sparse-summary
    center=w@movement
    if case=="center":
        sparse=summary+center
    if case=="shape":
        sparse=sparse-center
    sparse=sparse.clamp_min(0.)
    if uncertainty and not rank_first:
        sparse=torch.lerp(summary,sparse,strength)
    mean=(x[0,:,-ctx.horizon:]*ctx.scale[:,None]+ctx.center[:,None]).clamp_min(0.).double().mean(1)
    mass=mean.sum()
    fallback=torch.where(mass>0,mean/mass.clamp_min(1.e-12),torch.full_like(mean,1./len(mean)))
    share=torch.where(summary[None]>1.e-10,packed.double()/ctx.level/summary[None].clamp_min(1.e-10),
                      fallback[:,None,None])
    paths=share*(sparse*ctx.level)[None]
    return (paths,w,ratio) if uncertainty else (paths,w)
