"""Test a conditional cross-channel coupling without changing trajectory marginals."""
import argparse
import json

import torch

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from stratified_transport import weighted_crps


def group_pair(x):
    z=x.diff(dim=-1)
    z=z-z.mean(-1,keepdim=True)
    z=z/z.norm(dim=-1,keepdim=True).clamp_min(1.e-7)
    _,_,right=torch.linalg.svd(z,full_matrices=False)
    score=z@right[0]
    order=score.argsort(stable=True)
    return order[:len(order)//2],order[len(order)//2:]


def covariance(a,b):
    a=a-a.mean(-1,keepdim=True)
    b=b-b.mean(-1,keepdim=True)
    return (a*b).sum(-1)/(a.norm(dim=-1)*b.norm(dim=-1)).clamp_min(1.e-8)


def score_matrices(paths,p,x,level):
    left,right=group_pair(x)
    periods=[]
    for ids in (left,right):
        forecast=paths[ids].sum(0,dtype=torch.float64)/level
        obs=x[ids].sum(0,dtype=torch.float64)/level
        diff=forecast.diff(dim=-1)
        current=diff-(p[:,None]*diff).sum(0,keepdim=True)
        current=current/current.norm(dim=-1,keepdim=True).clamp_min(1.e-8)
        periods.append((forecast,obs.diff(),current))
    (a,seen_a,da),(b,seen_b,db)=periods
    lag=torch.stack((covariance(seen_a,seen_b),covariance(seen_a[1:],seen_b[:-1]),
                     covariance(seen_a[:-1],seen_b[1:])))
    correlation=torch.stack((da@db.T,da[:,1:]@db[:,:-1].T,da[:,:-1]@db[:,1:].T))
    geometry=(lag[:,None,None]*correlation).sum(0)/1.5
    timing=(lag[:,None,None]*correlation.roll(1,0)).sum(0)/1.5
    shuffled=geometry.roll(len(p)//2,dims=1).roll(len(p)//3,dims=0)
    reld=(a[:,None]+b[None]).flatten(0,1)
    return reld,geometry,timing,shuffled


def balance(logits,p):
    # Numerical support is strictly positive and normalized.
    marg=p.log()
    v=torch.zeros_like(p)
    for _ in range(70):
        u=marg-torch.logsumexp(logits+v[None],dim=1)
        v=marg-torch.logsumexp(logits+u[:,None],dim=0)
    probability=(logits+u[:,None]+v[None]).exp()
    probability=probability*(p/probability.sum(1).clamp_min(1.e-15)).clamp_max(1.)[:,None]
    probability=probability*(p/probability.sum(0).clamp_min(1.e-15)).clamp_max(1.)[None]
    a=(p-probability.sum(1)).clamp_min(0.)
    b=(p-probability.sum(0)).clamp_min(0.)
    return probability+a[:,None]*b[None]/a.sum().clamp_min(1.e-15)


def evaluate(paths,p,x,target,level):
    grid=[(d,g) for d in (1.5,3.,4.5,6.) for g in (.5,1.,2.)]
    forecast,observed,wrong,shuffled=score_matrices(paths,p,x,level)
    eye=torch.eye(len(p),dtype=p.dtype,device=p.device)
    result={}
    native=paths.sum(0,dtype=torch.float64)/level
    target=target[None,None]/level
    result["native"]={0:float(weighted_crps(native[None,None],target,p[None]))}
    for key,field in (("diagonal",torch.zeros_like(observed)),("geometry",observed),
                      ("wrong_lag",wrong),("shuffled",shuffled)):
        scores={}
        for j,(d,g) in enumerate(grid):
            q=balance(d*eye+g*field,p)
            assert (q.sum(0)-p).abs().max()<2.e-6
            assert (q.sum(1)-p).abs().max()<2.e-6
            scores[j]=float(weighted_crps(forecast[None,None],target,q.flatten()[None]))
        result[key]=scores
    return grid,result


@torch.inference_mode()
def run(dataset,seed):
    fit,later=load_pair(dataset)
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    h,c=fit.horizon,fit.context
    end=min(min(full.test_origins),full.data.shape[-1])
    cuts=dict(first=fit.test_origins,later=later.test_origins,fresh=list(range(max(later.test_origins)+h,end-h+1,h)))
    assert fit.start==full.start
    assert int(fit.archive[-1])+h<=min(fit.test_origins)
    model=create_model(len(fit.scale),h,CHART).eval()
    model.configure_transport("archive-translate")
    stem=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not stem.exists():
        stem=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    model.load_state_dict(torch.load(stem,weights_only=True,map_location="cpu"))
    variants={}
    for cut,dates in cuts.items():
        per_window=[]
        for i in dates:
            assert i+h<=end
            window=full.data[:,i-c:i+h]
            x=(window[None,:,:c]-fit.center[:,None])/fit.scale[:,None]
            paths,p=model(x,torch.tensor([i]),fit)
            active=p[0]>1.e-9
            p=p[0,active].double()
            truth=window[:,c:].sum(0,dtype=torch.float64)
            grid,v=evaluate(paths[0][:,active],p/p.sum(),
                            window[:,c-h:c].double(),truth,fit.level)
            per_window.append(dict(origin=i,scores=v))
        if per_window:
            variants[cut]=per_window
    learned={}
    for arm,options in variants["first"][0]["scores"].items():
        learned[arm]=min(options,key=lambda k:sum(r["scores"][arm][k] for r in variants["first"]))
    result={}
    for cut,rows in variants.items():
        vals=[dict(origin=r["origin"],**{arm:r["scores"][arm][k] for arm,k in learned.items()}) for r in rows]
        baseline=sum(r["native"] for r in vals)
        result[cut]=dict(rows=vals,improvement={a:100*(1-sum(r[a] for r in vals)/baseline) for a in learned})
    name=ROOT/f"archive-entropic-copula-{dataset}-{seed}.json"
    name.write_text(json.dumps(dict(cuts=result,choices={k:grid[v] if k!="native" else None
                                                       for k,v in learned.items()}),indent=2)+"\n")
    print(dataset,seed,{k:v["improvement"] for k,v in result.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=tuple(SPLITS))
    p.add_argument("--seed",type=int,default=8011)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
