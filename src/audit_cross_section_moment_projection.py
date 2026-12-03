"""Calibrate aggregate uncertainty through one identifiable cross-group moment."""
import argparse
import json

import numpy as np
import torch
from scipy.optimize import linprog

from audit_archive_entropic_copula import balance, covariance, group_pair
from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_validation_shift_gain import validation_context
from stratified_transport import weighted_crps


def case(paths,p,observed,truth,level):
    ids=group_pair(observed)
    a,b=[paths[k].sum(0,dtype=torch.float64)/level for k in ids]
    y,z=[truth[k].sum(0,dtype=torch.float64)/level for k in ids]
    first,second=[observed[k].sum(0,dtype=torch.float64)/level for k in ids]
    ma,mb=(p[:,None]*a).sum(0),(p[:,None]*b).sum(0)
    da,db=a-ma,b-mb
    va=(p*da.square().mean(-1)).sum().sqrt()
    vb=(p*db.square().mean(-1)).sum().sqrt()
    norm=(va*vb).clamp_min(1.e-8)
    interaction=(da@db.T)/(a.shape[-1]*norm)
    c0=(interaction.diagonal()*p).sum()
    residual_a,residual_b=y-ma,z-mb
    correlation=(residual_a*residual_b).mean()/norm
    shifted=(residual_a*residual_b.roll(len(z)//2)).mean()/norm
    recent=covariance(first.diff(),second.diff())
    width=(va+vb).clamp_min(1.e-6).log()
    traits=torch.stack((recent,c0,width,(torch.maximum(va,vb)/(torch.minimum(va,vb)+1.e-6)).clamp(0.,20.).log1p()))
    return a,b,p,y+z,interaction,traits,correlation.clamp(-3.,3.),shifted.clamp(-3.,3.)


def estimate(references,new,mode):
    state=torch.stack([r[5] for r in references])
    robust=state.std(0,unbiased=False).clamp_min(.025)
    distance=((state-new[5])/robust).square().mean(-1)
    probabilities=(-.5*distance).softmax(0)
    weights=.5*probabilities+.5/len(references)
    actual=torch.stack([r[7 if mode=="shifted_outcome" else 6] for r in references])
    if mode=="mispaired_state":
        actual=actual.roll(len(actual)//2)
    if mode=="unconditional":
        weights=torch.full_like(weights,1./len(weights))
    return (weights*actual).sum()


def transform(interaction,p,requested,diag):
    anchor=diag*torch.eye(len(p),dtype=p.dtype)
    def project(v):
        return balance(anchor+v*interaction,p)
    a,b=-10.,10.
    pivot=None
    for _ in range(14):
        tau=(a+b)/2
        pivot=project(tau)
        if (pivot*interaction).sum()<requested:
            a=tau
        else:
            b=tau
    return pivot


def evaluate(item,refs):
    a,b,p,truth,interaction,traits,actual,_=item
    sums=(a[:,None]+b[None]).flatten(0,1)
    gold=truth[None,None]
    def loss(q,paths=sums):
        return float(weighted_crps(paths[None,None],gold,q.reshape(1,-1)))
    result={"native":loss(p,a+b)}
    errors={"native":float((traits[1]-actual).abs())}
    diagonal=balance(5.*torch.eye(len(p),dtype=p.dtype),p)
    result["open_diagonal"]=loss(diagonal)
    for mode in ("conditional","unconditional","mispaired_state","shifted_outcome"):
        requested=estimate(refs,item,mode)
        # Shrink toward native co-movement given the short calibration period.
        requested=traits[1].lerp(requested,.6)
        q=transform(interaction,p,requested,5.)
        torch.testing.assert_close(q.sum(1),p,atol=2.e-6,rtol=1.e-5)
        torch.testing.assert_close(q.sum(0),p,atol=2.e-6,rtol=1.e-5)
        result[mode]=loss(q)
        errors[mode]=float(((q*interaction).sum()-actual).abs())
    return result,errors


def feasible(item,history):
    _,_,p,_,cost,state,actual,_=item
    k=len(p)
    rows=np.repeat(np.eye(k),k,axis=1)
    columns=np.tile(np.eye(k),(1,k))
    matrix=np.r_[rows,columns[:-1]]
    mass=p.numpy()
    rhs=np.r_[mass,mass[:-1]]
    def bound(sign):
        result=linprog(sign*cost.numpy().ravel(),A_eq=matrix,b_eq=rhs,
                       bounds=(0.,None),method="highs",
                       options={"primal_feasibility_tolerance":1.e-9,
                                "dual_feasibility_tolerance":1.e-9})
        if not result.success:
            raise RuntimeError(result.message)
        return sign*result.fun
    low,high=bound(1.),bound(-1.)
    target=state[1].lerp(estimate(history,item,"conditional"),.6)
    return dict(lower=low,upper=high,native=float(state[1]),allocated=float(target),
                realized=float(actual),requested_outside=float(max(low-target,target-high,0.)))


@torch.inference_mode()
def run(dataset,seed,bounds):
    fit,later=load_pair(dataset)
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    val=validation_context(fit)
    h,c=fit.horizon,fit.context
    end=min(min(full.test_origins),full.data.shape[-1])
    assert fit.start==full.start
    past=sorted(set(val.test_origins+fit.test_origins))
    assert int(fit.archive[-1])+h<=min(past) and max(past)+h<=min(later.test_origins)
    cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,end-h+1,h))}
    model=create_model(len(fit.scale),h,CHART).eval()
    model.configure_transport("archive-translate")
    stem=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not stem.exists():
        stem=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    model.load_state_dict(torch.load(stem,weights_only=True,map_location="cpu"))
    items={}
    for origin in sorted(set(past).union(*cuts.values())):
        block=full.data[:,origin-c:origin+h]
        x=(block[None,:,:c]-fit.center[:,None])/fit.scale[:,None]
        paths,p=model(x,torch.tensor([origin]),fit)
        active=p[0]>1.e-9
        p=p[0,active].double()
        items[origin]=case(paths[0][:,active],p/p.sum(),block[:,c-h:c].double(),block[:,c:].double(),fit.level)
    ref=[items[i] for i in past]
    result={}
    for phase,dates in cuts.items():
        if not dates:
            continue
        scores=[]
        for i in dates:
            if bounds:
                scores.append(dict(origin=i,**feasible(items[i],ref)))
            else:
                q,error=evaluate(items[i],ref)
                scores.append(dict(origin=i,score=q,errors=error))
        if bounds:
            result[phase]=scores
            continue
        ref_score=sum(r["score"]["native"] for r in scores)
        result[phase]=dict(rows=scores,improvement={a:100*(1-sum(r["score"][a] for r in scores)/ref_score) for a in q},
                           moment_error={a:sum(r["errors"][a] for r in scores)/len(scores) for a in error})
    stem="archive-cross-section-feasible" if bounds else "archive-cross-section-moment"
    out=ROOT/f"{stem}-{dataset}-{seed}.json"
    out.write_text(json.dumps(dict(cuts=result,calibration=past),indent=2)+"\n")
    print(dataset,seed,{k:len(v) if bounds else v["improvement"] for k,v in result.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=tuple(SPLITS))
    p.add_argument("--seed",type=int,default=8011)
    p.add_argument("--bounds",action="store_true")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
