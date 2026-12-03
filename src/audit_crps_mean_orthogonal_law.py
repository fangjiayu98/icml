"""Project a conditional CDF onto an exact mean in the physical CRPS metric."""
import argparse
import json
from statistics import fmean

import torch

from audit_interval_covariance_transport import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_observed_innovation_transfer import rectify
from audit_quantile_cone_field import incoming
from audit_validation_shift_gain import validation_context
from fixed_mass_quantile_projection import barycentric_quantiles
from stratified_transport import weighted_crps
from train_distribution_chart import ChartForecaster

ARMS=("atoms_consistent","smooth_consistent","natural_band","smooth_band","smooth","smooth_unconstrained","smooth_shape","band","band_flat",
      "band_wrong","atoms_unconstrained",
      "atoms","atoms_mean","atoms_shape","orthogonal","native","mean","shape",
      "translate","unconstrained","wrong")


def project_cdf(cdf, knots, mean):
    """The CRPS metric projection adds one constant, then clips at 0 and 1."""
    length = knots.diff(dim=1)
    area = (knots[:,-1]-mean).clamp_min(0.)
    with torch.no_grad():
        lo,hi = torch.full_like(mean,-1.),torch.ones_like(mean)
        for _ in range(30):
            lam=.5*(lo+hi)
            current=((cdf+lam[:,None]).clamp(0.,1.)*length).sum(1)
            lo=torch.where(current<area,lam,lo)
            hi=torch.where(current<area,hi,lam)
        shifted = cdf+.5*(lo+hi)[:,None]
        active=(shifted>0.)&(shifted<1.)
        saturated=shifted>=1.
    denominator = (active*length).sum(1)
    fixed = ((saturated+active*cdf)*length).sum(1)
    intercept = (area-fixed)/denominator.clamp_min(1.e-13)
    intercept = torch.where(denominator>1.e-13,intercept,.5*(lo+hi))
    return (cdf+intercept[:,None]).clamp(0.,1.)


def exact_mean_atoms(knots, cdf, probabilities, mean):
    """Solve fixed-mass CRPS discretization with an exact forecast mean."""
    rank=probabilities.cumsum(1)-.5*probabilities
    sizes=knots.diff(dim=1)
    price=cdf[:,None,:]-rank[:,:,None]
    capacity=probabilities[:,:,None]*sizes[:,None,:]
    sequence=price.flatten(1).argsort(dim=1,stable=True)
    mass=capacity.flatten(1).gather(1,sequence)
    prior=mass.cumsum(1)-mass
    target=(mean-knots[:,0]).clamp_min(0.)
    assigned=torch.minimum((target[:,None]-prior).clamp_min(0.),mass)
    portion=torch.zeros_like(assigned).scatter(1,sequence,assigned).reshape_as(capacity)
    return knots[:,:1] + portion.sum(2)/probabilities


def continuous_atoms(knots, weights, probabilities, mean=None):
    """Exact fixed-mean quantization of the linearly interpolated quantile law."""
    ranks=probabilities.cumsum(1)-.5*probabilities
    grid=weights.cumsum(1)-.5*weights
    grid=torch.cat((torch.zeros_like(grid[:,:1]),grid,torch.ones_like(grid[:,:1])),1)
    support=torch.cat((knots[:,:1],knots,knots[:,-1:]),1)
    def line(displacement):
        raw=ranks-displacement
        u=raw.clamp(0.,1.)
        j=(torch.searchsorted(grid.contiguous(),u.contiguous(),right=True)-1).clamp(0,grid.shape[1]-2)
        a,b=grid.gather(1,j),grid.gather(1,j+1)
        left,right=support.gather(1,j),support.gather(1,j+1)
        slope=(right-left)/(b-a).clamp_min(1.e-12)
        x=left+(u-a)*slope
        active_slope=torch.where((raw>0.)&(raw<1.),slope,torch.zeros_like(slope))
        return x,active_slope
    if mean is None:
        return line(0.)[0]
    with torch.no_grad():
        lo=torch.full_like(mean[:,None],-1.)
        hi=torch.ones_like(lo)
        for _ in range(29):
            offset=.5*(lo+hi)
            place=line(offset)[0]
            above=(place*probabilities).sum(1,keepdim=True)>mean[:,None]
            lo=torch.where(above,offset,lo)
            hi=torch.where(above,hi,offset)
        offset=.5*(lo+hi)
    x,slope=line(offset)
    slope_total=(probabilities*slope).sum(1)
    change=((probabilities*x).sum(1)-mean)/slope_total.clamp_min(1.e-12)
    return x-slope*change[:,None]


def forecast(query, bank, mode, temperature=.65, shift=.27, shape=.53):
    a,p,_,m,s,state,obs=query
    if mode=="native":
        return a
    st,iv,res=bank
    features=torch.cat((st,iv*.55),1)
    given=torch.cat((state,obs*.55))
    dist=((features-given)/features.std(0,unbiased=False).clamp_min(.15)).square().mean(1)
    weight=.65*(-temperature*dist).softmax(0)+.35/len(dist)
    if mode in ("wrong","atoms_wrong"):
        weight=weight.roll(len(weight)//2)
    target=(m+s*res).clamp_min(0.)
    desired=m if mode in ("shape","atoms_shape","smooth_shape") else torch.lerp(m,weight@target,shift)
    if mode=="location_shift":
        return rectify(a,desired,p,desired-m)
    # Work over a common ordered atom support for the original and empirical laws.
    values=torch.cat((a,target)).T
    knots,pos=values.sort(dim=1,stable=True)
    original=torch.cat((p,torch.zeros_like(weight)))[pos]
    empirical=torch.cat((torch.zeros_like(p),weight))[pos]
    reference=original if mode in ("mean","atoms_mean") else torch.lerp(original,empirical,shape)
    if mode in ("atoms_consistent","smooth_consistent","natural_band"):
        desired=(knots*reference).sum(1)
    grid=reference.cumsum(1)[:,:-1]
    _,permutation=a.T.sort(dim=1,stable=True)
    budget=p[permutation]
    if mode.startswith("smooth"):
        if mode=="smooth_unconstrained":
            centers=continuous_atoms(knots,reference,budget)
        else:
            if mode=="smooth_band":
                centers=continuous_atoms(knots,reference,budget)
                stderr=(weight.square()[:,None]*(target-weight@target).square()).sum(0).add(1.e-14).sqrt()
                width=1.5*shift*stderr
                central=(centers*budget).sum(1)
                desired=central.maximum(desired-width).minimum(desired+width)
            centers=continuous_atoms(knots,reference,budget,desired)
    elif mode in ("atoms_unconstrained","natural_band") or mode.startswith("band"):
        ranks=budget.cumsum(1)-.5*budget
        ids=torch.searchsorted(reference.cumsum(1).contiguous(),ranks.contiguous()).clamp_max(knots.shape[1]-1)
        centers=knots.gather(1,ids)
        if mode=="natural_band" or mode.startswith("band"):
            # Each neighboring pair counts as one block in the uncertainty estimate.
            deviation=weight[:,None]*(target-weight@target)
            if len(deviation)%2:
                deviation=torch.cat((deviation,torch.zeros_like(deviation[:1])))
            stderr=(deviation.reshape(-1,2,len(m)).sum(1).square().sum(0)+1.e-14).sqrt()
            if mode=="band_flat":
                stderr=stderr.mean().expand_as(stderr)
            if mode=="band_wrong":
                stderr=stderr.roll(len(stderr)//2)
            width=1.5*shift*stderr
            center=(centers*budget).sum(1)
            admissible=center.maximum(desired-width).minimum(desired+width)
            centers=exact_mean_atoms(knots,grid,budget,admissible)
    elif mode.startswith("atoms"):
        centers=exact_mean_atoms(knots,grid,budget,desired)
    elif mode=="translate":
        centers=barycentric_quantiles(knots,reference,budget).T
        centers=rectify(centers,desired,p,desired-p@centers).T
    else:
        if mode!="unconstrained":
            grid=project_cdf(grid,knots,desired)
        distribution=torch.nn.functional.pad(grid,(1,1),value=0.)
        distribution=torch.cat((distribution[:,:-1],torch.ones_like(distribution[:,-1:])),1)
        centers=barycentric_quantiles(knots,distribution.diff(dim=1),budget)
    return torch.empty_like(centers).scatter(1,permutation,centers).T


@torch.inference_mode()
def run(dataset,seed,device):
    first,later=load_pair(dataset)
    fit=create_history(dataset,device,SPLITS[dataset],CHART,"timepre")
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    c,h=fit.context,fit.horizon
    end=min(full.data.shape[1],min(full.test_origins))
    dates=sorted(set(validation_context(first).test_origins+first.test_origins))
    assert fit.start==full.start and int(fit.archive[-1])+h<=min(dates)
    assert max(dates)+h<=min(later.test_origins)
    cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,end-h+1,h))}
    file=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not file.exists():
        file=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    base=create_model(len(fit.scale),h,CHART).to(device)
    base.configure_transport("archive-translate")
    base.load_state_dict(torch.load(file,weights_only=True,map_location=device))
    model=ChartForecaster(base,"native",16).eval()
    def query(i):
        return incoming(model,fit,full.data[:,i-c:i+h].to(device),i)
    def add(row):
        _,_,y,m,s,state,obs=row
        return state,obs,((y-m)/s).clamp(-5.,5.)
    bank=tuple(torch.stack(v) for v in zip(*(add(query(i)) for i in dates),strict=True))
    results={}
    for cut,origins in cuts.items():
        scores=[]
        for i in origins:
            row=query(i)
            p,y=row[1:3]
            vals={arm:float(weighted_crps(forecast(row,bank,arm)[None,None],y[None,None],p[None]))
                  for arm in ARMS}
            scores.append(dict(origin=i,scores=vals))
        results[cut]=dict(rows=scores,means={a:fmean(r["scores"][a] for r in scores) for a in ARMS})
    file=ROOT/f"archive-crps-mean-consistency-atoms-{dataset}-{seed}.json"
    file.write_text(json.dumps(dict(cuts=results,archive=dates),indent=2)+"\n")
    print(dataset,{c:{a:round(100*(1-z["means"]["atoms_consistent"]/z["means"][a]),3)
                      for a in ARMS[1:]} for c,z in results.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--seed",default=8011,type=int)
    parser.add_argument("--device",default="cpu")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
