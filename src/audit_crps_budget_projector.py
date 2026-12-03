"""Project a trajectory law to coherent atoms with optimal marginal quantiles."""
import argparse
import json

import torch

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_counterfactual_tree import balance_rect
from fixed_mass_quantile_projection import barycentric_quantiles
from fixed_path_budget import transport_budget
from stratified_transport import weighted_crps
from train_distribution_chart import extract_forecast


def optimal_marginals(raw,p,w):
    values,order=raw.T.sort(1)
    mass=p[order]
    q=(w.cumsum(0)-.5*w).expand(raw.shape[1],-1).contiguous()
    i=torch.searchsorted(mass.cumsum(1).contiguous(),q).clamp_max(len(p)-1)
    return values.gather(1,i),barycentric_quantiles(values,mass,w.expand_as(q))


def assign(approx,quantiles):
    index=approx.T.argsort(dim=1,stable=True)
    return approx.T.new_empty(approx.T.shape).scatter(1,index,quantiles).T


def projection(raw,p,initial,w,knots,texture,coordinate=False):
    # With the target marginals fixed, optimize only their temporal pairing.
    y=assign(initial,knots)
    width=(p@(raw-p@raw).square()).clamp_min(1.e-12).sqrt()
    scale=(.2*width.mean()+width).clamp_min(1.e-5)
    previous=None
    for _ in range(8):
        original=raw/scale
        proposal=y/scale
        score=(original[:,None]-proposal[None]).square().mean(2)
        if texture:
            diff=(original.diff(dim=1)[:,None]-proposal.diff(dim=1)[None]).square().mean(2)
            score=.7*score+.3*diff
        temp=(.15*score.detach().median()).clamp_min(.002)
        joint=balance_rect(-score/temp+p.log()[:,None]+w.log(),p,w)
        candidate=(joint.T@raw)/w[:,None]
        updated=assign(candidate,knots)
        if texture and coordinate:
            updated=y.clone()/scale
            translated=candidate/scale
            h=raw.shape[1]
            rate=.30*h/(.70*(h-1))
            for parity in (0,1,0,1):
                offset=updated-translated
                previous_error=torch.nn.functional.pad(offset[:,:-1],(1,0))
                next_error=torch.nn.functional.pad(offset[:,1:],(0,1))
                leads=torch.arange(h,device=y.device)
                count=((leads>0).to(raw.dtype)+(leads<h-1).to(raw.dtype))
                target=translated+rate*(previous_error+next_error)/(1.+rate*count)
                proposal=assign(target,knots/scale[:,None])
                updated=torch.where((leads%2==parity)[None],proposal,updated)
            updated=assign(updated,knots)
        before=(joint*score).sum()
        error=(original[:,None]-updated[None]/scale).square().mean(2)
        if texture:
            o=original.diff(dim=1)[:,None]
            z=(updated/scale).diff(dim=1)[None]
            error=.7*error+.3*(o-z).square().mean(2)
        after=(joint*error).sum()
        if after>=before-1.e-10:
            break
        if previous is not None and abs(float(before-previous))<1.e-10:
            break
        y=updated
        previous=after
    return y


def scores(v,p,y):
    return float(weighted_crps(v[None,None],y[None,None],p[None]))


def imitation(v,p,y,w):
    return sum(float(x)*scores(v,p,z) for x,z in zip(w,y,strict=True))


def posterior_score(v,p,y,arm):
    output=[]
    for cut in (y.shape[0]//3,2*y.shape[0]//3):
        prefix=v[:,:cut]
        mean=p@prefix
        scale=(p@(prefix-mean).square()).mean().clamp_min(1.e-5).sqrt()
        t=torch.linspace(-1.,1.,cut,dtype=y.dtype,device=y.device)
        residual=(prefix-y[None,:cut])/scale
        logw=p.log()-(residual.mean(1).square()+(residual@t/cut).square())/(2*.75**2)
        w=logw.softmax(0)
        suffix=v[:,cut:]
        if arm=="mean":
            suffix=(suffix+w@suffix-p@suffix).clamp_min(0.)
            w=p
        if arm=="wrong":
            w=w.roll(len(w)//2)
        output.append(scores(suffix,w,y[cut:]))
    return sum(output)/len(output)


def learned_geometry(raw,p,base,w,coordinate):
    q,wb=optimal_marginals(raw,p,w)
    first=assign(base,q)
    alternate=projection(raw,p,base,w,q,True,coordinate)
    assert torch.equal(first.sort(0).values,alternate.sort(0).values)
    displacement=(first-base)
    mean=w@displacement
    return dict(budget=base,quantile=first,geometry=alternate,barycentric=assign(base,wb),
                center=(base+mean).clamp_min(0.),shape=(first-mean).clamp_min(0.),
                small=(.5*base+.5*first).clamp_min(0.))


@torch.inference_mode()
def run(dataset,seed,device,coordinate):
    first,later=load_pair(dataset)
    fit=create_history(dataset,device,SPLITS[dataset],CHART,"timepre")
    all_data=create_history(dataset,"cpu",0,CHART,"timepre")
    c,h=fit.context,fit.horizon
    stop=min(all_data.data.shape[-1],min(all_data.test_origins))
    assert fit.start==all_data.start
    cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,stop-h+1,h))}
    model=create_model(len(fit.scale),h,CHART).to(device).eval()
    model.configure_transport("archive-translate")
    ckpt=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not ckpt.exists():
        ckpt=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    model.load_state_dict(torch.load(ckpt,weights_only=True,map_location=device))
    summary={}
    for cut,origins in cuts.items():
        rows=[]
        for i in origins:
            assert i+h<=stop and int(fit.archive[-1])+h<=i
            raw=all_data.data[:,i-c:i+h].to(device)
            x=(raw[None,:,:c]-fit.center[:,None])/fit.scale[:,None]
            sample,mass=extract_forecast(model,x,torch.tensor([i],device=device),fit)
            merged,p=transport_budget(sample,mass,16)
            full=sample.sum(0,dtype=torch.float64)/fit.level
            local=merged.sum(0,dtype=torch.float64)/fit.level
            proposals=learned_geometry(full,mass,local,p,coordinate)
            y=raw[:,c:].sum(0,dtype=torch.float64)/fit.level
            results={k:scores(z,p,y) for k,z in proposals.items()}
            results["uncompressed"]=scores(full,mass,y)
            assert abs(results["quantile"]-results["geometry"])<1.e-9
            posterior={k:posterior_score(proposals[k],p,y,"direct")
                       for k in ("budget","quantile","geometry")}
            posterior.update(geometry_mean=posterior_score(proposals["geometry"],p,y,"mean"),
                             geometry_wrong=posterior_score(proposals["geometry"],p,y,"wrong"))
            rows.append(dict(origin=i,scores=results,posterior=posterior,
                             representation=[imitation(proposals[k],p,full,mass)
                                             for k in ("budget","quantile")]))
        old=sum(x["scores"]["budget"] for x in rows)
        summary[cut]=dict(rows=rows,gain={k:100*(1-sum(z["scores"][k] for z in rows)/old)
                                         for k in rows[0]["scores"]})
    prefix="archive-assigned-crps-projector" if coordinate else "archive-crps-budget-projector"
    (ROOT/f"{prefix}-{dataset}-{seed}.json").write_text(
        json.dumps(summary,indent=2)+"\n")
    print(dataset,seed,{c:v["gain"] for c,v in summary.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=tuple(SPLITS))
    p.add_argument("--seed",type=int,default=8011)
    p.add_argument("--device",default="cuda")
    p.add_argument("--coordinate",action="store_true")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
