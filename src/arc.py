"""Risk minimization over a signed two-dimensional chart of the moment sphere."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,"/root/autodl-tmp/rank-shape-v3")
from experiment import CHART, ROOT, create_history, streamed, backbone_for, forecast, history_arrays, retract, score, dot, metric

HERE=Path(__file__).parent
METHODS=("fixed_skew","pooled_arc","conditional_arc")
PENALTIES=(0.,.02,.06,.15,.5)
STEPS=(.04,.10,.20,.32,.45)


def normalize(weights, vector):
    scale = dot(weights, vector.square()).clamp_min(1.e-16).sqrt()
    return vector / scale


def chart(atoms,weights,mean,sd):
    active=atoms>0
    mass=dot(weights,active).clamp_min(1.e-14)
    center=dot(weights,atoms)/mass
    centered=torch.where(active,atoms-center,0.)
    length=dot(weights,centered.square()).clamp_min(1.e-14)
    def project(vector):
        vector=torch.where(active,vector-dot(weights,active*vector)/mass,0.)
        return vector-centered*(dot(weights,centered*vector)/length)
    z=((atoms-mean)/sd).clamp(-4.,4.)
    skew=normalize(weights,project(z.square()))
    tail=project(z.pow(3))
    tail=normalize(weights,tail-skew*dot(weights,tail*skew))
    return skew,tail


def corrections(row, state, errors):
    atoms,w,indices,path_weights,mean,sd=row
    skew,tail=chart(atoms,w,mean,sd)
    angles=torch.arange(12,device=atoms.device,dtype=atoms.dtype)*torch.pi/6.
    vectors=angles.cos()[:,None,None]*skew+angles.sin()[:,None,None]*tail
    candidates=[atoms]
    for step in STEPS:
        for vector in vectors:
            candidates.append(retract(atoms,w,vector,step))
    candidates=torch.stack(candidates)
    dist=(((candidates-atoms)/sd).square()*w).sum(1)
    rank=w.cumsum(0)-.5*w
    # Smoothed absolute loss corresponds to an explicit outcome-kernel law.
    z=(candidates-mean)/sd
    target=errors[:,None,None,:]
    residual=z[None]-target
    cost=(w*(torch.sqrt(residual.square()+.03**2)-z*(2*rank-1))).sum(2).mean(2)
    return candidates,dist.mean(1),cost


def risks(key, keys, losses):
    mu=keys.mean(0)
    spread=keys.std(0,unbiased=False).clamp_min(.025)
    d=(((keys-key)/spread).clamp(-4,4)).square().mean(-1)
    wt=(-.5*d).softmax(0)
    return losses.mean(0), wt @ losses


def choose(candidates, dist, losses, key, keys, method, penalty):
    pooled,conditional = risks(key,keys,losses)
    obj=conditional if method=="conditional_arc" else pooled
    if method=="fixed_skew":
        keep=torch.arange(0,len(candidates),device=candidates.device)
        eligible=(keep==0)|(keep.remainder(12)==1)
        obj=obj.masked_fill(~eligible,torch.inf)
    return candidates[(obj+penalty*dist).argmin()]


def fit(items,spec,h):
    m=len(items)//2
    validation=[]
    for row in items[m:]:
        if not validation or row[0] >= validation[-1][0]+h:
            validation.append(row)
    scores={mode:[0.]*len(PENALTIES) for mode in METHODS}
    for origin,key,forecast,y in validation:
        donors=[row for row in items[:m] if row[0]+h<=origin]
        if len(donors)<4:
            continue
        state,errors=history_arrays(donors,spec)
        a,w,*_=forecast[spec]
        ca,dist,loss=corrections(forecast[spec],state,errors)
        for mode in METHODS:
            for i,p in enumerate(PENALTIES):
                update=choose(ca,dist,loss,key,state,mode,p)
                scores[mode][i]+=float(score(update,w,y))
    return {mode:PENALTIES[min(range(len(PENALTIES)),key=lambda i:(errors[i],-PENALTIES[i]))]
            for mode,errors in scores.items()}


@torch.inference_mode()
def run(dataset,seed,ctx):
    stem=f"archive-score-path-mean-recenter-uncertainty-official-{dataset}-{seed}-native"
    saved=torch.load(ROOT/f"{stem}.pt",weights_only=True,map_location=ctx.device)
    state={n.removeprefix("base."):t for n,t in saved["state"].items() if n.startswith("base.")}
    base=backbone_for(ctx,state,"archive_shift_gain").eval()
    base.load_state_dict(state)
    h,c=ctx.horizon,ctx.context
    dates=json.loads((ROOT/f"rank-gap-consensus-aging-consensus-official-{dataset}-{seed}.json").read_text())["train_dates"]
    assert max(dates)+h<=min(ctx.test_origins)
    cal=[forecast(ctx,base,ctx.data[:,i-c:i+h],i) for i in dates]
    test=[forecast(ctx,base,block,i) for block,i in zip(ctx.blocks,ctx.test_origins,strict=True)]
    truths=[row[3].cpu().numpy() for row in test]
    report={}
    for spec in ("native","budget16"):
        fitted=fit(cal,spec,h)
        states,errors=history_arrays(cal,spec)
        rows={mode:[] for mode in ("none",*METHODS)}
        scores={mode:[] for mode in rows}
        for _,key,fc,y in test:
            a,w,indices,path_weights,mu,sd=fc[spec]
            candidates,distance,loss=corrections(fc[spec],states,errors)
            for mode in rows:
                moved=a if mode=="none" else choose(candidates,distance,loss,key,states,mode,fitted[mode])
                torch.testing.assert_close(dot(w,moved),mu,atol=1.e-10,rtol=1.e-9)
                torch.testing.assert_close(dot(w,(moved-mu).square()),dot(w,(a-mu).square()),atol=1.e-10,rtol=1.e-9)
                assert bool((moved.diff(dim=0)>=-1.e-10).all()) and torch.equal(a==0,moved==0)
                rows[mode].append((torch.empty_like(a).scatter(0,indices,moved).cpu().numpy(),path_weights.cpu().numpy()))
                scores[mode].append(float(score(moved,w,y)))
        report[spec]=dict(penalties=fitted,methods={mode:dict(exact=float(np.mean(scores[mode])/np.abs(np.stack(truths)).mean()),
                          official=metric(rows[mode],truths,seed),per_origin_exact=scores[mode]) for mode in rows})
    (HERE/f"{dataset}-{seed}.json").write_text(json.dumps(dict(dataset=dataset,seed=seed,results=report),indent=2)+"\n")
    print(dataset,seed,{spec:{k:r["official"] for k,r in panel["methods"].items()} for spec,panel in report.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("seeds",nargs="+",type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    with patch("extended_transport_protocol.load_data",side_effect=streamed):
        ctx=create_history(args.dataset,"cuda",0,CHART,"timepre")
    for seed in args.seeds:
        run(args.dataset,seed,ctx)
