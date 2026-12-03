"""Compress a counterfactual forecast tree into one probability-conserving path law."""
import argparse
import json

import torch

from audit_balanced_evidence_law import statistic
from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_observed_innovation_transfer import moments
from fixed_path_budget import transport_budget
from stratified_transport import weighted_crps
from train_distribution_chart import ChartForecaster, extract_forecast


def compress_joint(forecasts,weights,q,count=16):
    branches,channels,atoms,horizon=forecasts.shape
    flat=forecasts.transpose(0,1).reshape(channels,branches*atoms,horizon)
    source=(q[:,None]*weights).reshape(-1)
    rank=flat.sum(0,dtype=torch.float64).mean(1).argsort(stable=True)
    mass=source[rank]
    upper=mass.cumsum(0)
    lower=upper-mass
    breaks=torch.arange(count+1,device=mass.device,dtype=mass.dtype)/count
    allocated=(torch.minimum(upper[:,None],breaks[None,1:])-
               torch.maximum(lower[:,None],breaks[None,:-1])).clamp_min(0.)
    sorted_j=rank//atoms
    group=allocated.new_zeros((branches,count))
    group=group.index_add(0,sorted_j,allocated)
    law=allocated.new_full((count,),1./count)
    support=torch.einsum("ik,cih->ckh",allocated,flat[:,rank].double())*count
    torch.testing.assert_close(group.sum(0),law,atol=1.e-8,rtol=1.e-6)
    torch.testing.assert_close(group.sum(1),q,atol=1.e-8,rtol=1.e-6)
    return support,law,group


def balance_rect(logits,rows,cols):
    log_r,log_c=rows.log(),cols.log()
    right=torch.zeros_like(cols)
    for _ in range(38):
        left=log_r-torch.logsumexp(logits+right[None],dim=1)
        right=log_c-torch.logsumexp(logits+left[:,None],dim=0)
    plan=(logits+left[:,None]+right[None]).exp()
    plan=plan*(rows/plan.sum(1).clamp_min(1.e-15)).clamp_max(1.)[:,None]
    plan=plan*(cols/plan.sum(0).clamp_min(1.e-15)).clamp_max(1.)[None]
    a=(rows-plan.sum(1)).clamp_min(0.)
    b=(cols-plan.sum(0)).clamp_min(0.)
    return plan+a[:,None]*b[None]/a.sum().clamp_min(1.e-15)


def cdf_project(alternatives,p,q,nodes,nominal,joint):
    # Energy representation of squared CDF error, up to a target-only constant.
    cost=((nodes[None,:,None,:]-alternatives[:,None,:,:]).abs().mean(3)*p[:,None,:]).sum(2)
    cross=(nodes[:,None]-nodes[None,:]).abs().mean(-1)
    unit=(nodes.amax(0)-nodes.amin(0)).mean().clamp_min(.001)
    r=(.95*joint+.05*q[:,None]*nominal[None]).log()
    prior=joint
    def loss(total):
        conditional=total/q[:,None]
        return (total*cost).sum()-.5*(total*(conditional@cross)).sum()
    optimum=prior
    for _ in range(20):
        grad=(cost-(optimum/q[:,None])@cross)/unit
        optimum=balance_rect(.97*optimum.clamp_min(1.e-20).log()+.03*r-4.*grad,q,nominal)
    torch.testing.assert_close(optimum.sum(0),nominal,atol=1.e-8,rtol=1.e-7)
    torch.testing.assert_close(optimum.sum(1),q,atol=1.e-8,rtol=1.e-7)
    before,after=loss(prior),loss(optimum)
    return torch.where(after<=before,optimum,prior),float((before-after).clamp_min(0.))


def counterfactuals(model,x,raw,origin,ctx):
    c,h=ctx.context,ctx.horizon
    length=max(3,h//3)
    vis=ctx.observation_mask
    if vis is not None:
        assert vis[-length:].all()
        x=x*vis
    earlier=x.new_zeros(x.shape)
    earlier[...,length:]=x[...,:-length]
    paths,p=extract_forecast(model.base,earlier,torch.tensor([origin-length],device=x.device),ctx)
    prefix,q=transport_budget(paths[:,:,:length],p,6)
    branch=x.expand(len(q),-1,-1).clone()
    branch[...,-length:]=((prefix.transpose(0,1)-ctx.center[None,:,None])/
                          ctx.scale[None,:,None]).to(x.dtype)
    forecast,p=model.base(branch,torch.full((len(q),),origin,device=x.device,dtype=torch.long),ctx)
    p=p.double().clamp_min(0.)
    p=p/p.sum(1,keepdim=True)
    support,law,joint=compress_joint(forecast,p,q)
    summary=prefix.sum(0,dtype=torch.float64)/ctx.level
    center,width=moments(summary,q)
    alternatives=statistic(summary,center,width)
    actual=statistic(raw[:,-length:].sum(0,dtype=torch.float64)/ctx.level,center,width)
    coefficient=(alternatives-actual).square().mean(1)
    odds=(q.log()-coefficient/(2.*.45**2)).softmax(0)
    torch.testing.assert_close(q@(joint/q[:,None]),law,atol=1.e-8,rtol=1.e-6)
    return support,law,joint,q,odds,forecast,p


@torch.inference_mode()
def run(dataset,seed,device,project):
    fit,later=load_pair(dataset)
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    ctx=create_history(dataset,device,SPLITS[dataset],CHART,"timepre")
    c,h=ctx.context,ctx.horizon
    stop=min(full.data.shape[-1],min(full.test_origins))
    assert ctx.start==full.start
    cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,stop-h+1,h))}
    base=create_model(len(ctx.scale),h,CHART).to(device).eval()
    base.configure_transport("archive-translate")
    ckpt=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not ckpt.exists():
        ckpt=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    base.load_state_dict(torch.load(ckpt,weights_only=True,map_location=device))
    model=ChartForecaster(base,"native",16).eval()
    results={}
    for cut,origins in cuts.items():
        rows=[]
        for i in origins:
            assert ctx.end<=i-max(3,h//3) and i+h<=stop
            block=full.data[:,i-c:i+h].to(device)
            x=(block[None,:,:c]-ctx.center[:,None])/ctx.scale[:,None]
            native,p=model.source(x,torch.tensor([i],device=device),ctx)
            paths,prior,joint,q,odds,full_paths,r=counterfactuals(model,x,block[:,:c],i,ctx)
            target=block[:,c:].sum(0,dtype=torch.float64)/ctx.level
            def score(a,w):
                return float(weighted_crps(a[None,None],target[None,None],w[None]))
            total=paths.sum(0,dtype=torch.float64)/ctx.level
            uncompressed=full_paths.sum(1,dtype=torch.float64).flatten(0,1)/ctx.level
            updated=odds@(joint/q[:,None])
            mismatch=odds.roll(len(odds)//2)@(joint/q[:,None])
            rows.append(dict(origin=i,native=score(native.sum(0,dtype=torch.float64)/ctx.level,p),
                   prior=score(total,prior),conditioned=score(total,updated),
                   wrong=score(total,mismatch),tempered=score(total,.5*updated+.5*prior),
                   uncompressed=score(uncompressed,(odds[:,None]*r).flatten())))
            if project:
                matrix,gain=cdf_project(uncompressed.reshape(len(q),-1,h),r,q,total,prior,joint)
                rows[-1]["cdf_projected"]=score(total,odds@(matrix/q[:,None]))
                rows[-1]["cdf_model_improvement"]=gain
        raw=sum(s["native"] for s in rows)
        results[cut]=dict(rows=rows,gain={a:100.*(1.-sum(q[a] for q in rows)/raw)
                                        for a in rows[0] if a not in ("origin","cdf_model_improvement")})
    prefix="archive-crps-projected-tree" if project else "archive-counterfactual-tree"
    (ROOT/f"{prefix}-{dataset}-{seed}.json").write_text(
        json.dumps(results,indent=2)+"\n")
    print(dataset,seed,{c:v["gain"] for c,v in results.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--project",action="store_true")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
