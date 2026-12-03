"""A probability-conserving forecast update after a withheld observed prefix."""
import argparse
import json
from statistics import fmean

import torch

from audit_archive_entropic_copula import balance
from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_observed_innovation_transfer import moments
from audit_validation_shift_gain import validation_context
from stratified_transport import weighted_crps
from train_distribution_chart import ChartForecaster

ARMS=("native","prior","balanced","row_normalized","wrong_pair","inverted",
      "kernel_only","balanced_soft")


def statistic(x,mean,scale):
    normal=((x-mean)/scale).clamp(-5.,5.)
    length=x.shape[-1]
    t=torch.linspace(-1.,1.,length,device=x.device,dtype=x.dtype)
    return torch.stack((normal.mean(-1),(normal*t).mean(-1)),dim=-1)


def forecast_parts(model,ctx,raw,origin):
    c,h=ctx.context,ctx.horizon
    length=max(3,h//3)
    observed=raw[:, :c]
    x=(observed[None]-ctx.center[:,None])/ctx.scale[:,None]
    visible=ctx.observation_mask
    if visible is not None:
        assert visible[-length:].all()
        x=x*visible
    early=x.new_zeros(x.shape)
    early[...,length:]=x[...,:-length]
    prefix,prefix_mass=model.source(early,torch.tensor([origin-length],device=x.device),ctx)
    prefix=prefix[:,:,:length]
    filled=x.clone()
    imputed=(prefix.double()*prefix_mass[None,:,None]).sum(1)
    filled[0,:,-length:]=((imputed-ctx.center[:,None])/ctx.scale[:,None]).to(x.dtype)
    fill_paths,p=model.source(filled,torch.tensor([origin],device=x.device),ctx)
    prior=fill_paths.sum(0,dtype=torch.float64)/ctx.level
    native,n=model.source(x,torch.tensor([origin],device=x.device),ctx)
    native=native.sum(0,dtype=torch.float64)/ctx.level
    prefix_values=prefix.sum(0,dtype=torch.float64)/ctx.level
    prefix_mu,prefix_width=moments(prefix_values,prefix_mass)
    prototypes=statistic(prefix_values,prefix_mu,prefix_width)
    observed_prefix=observed[:,-length:].sum(0,dtype=torch.float64)/ctx.level
    evidence=statistic(observed_prefix,prefix_mu,prefix_width)
    y=raw[:,c:].sum(0,dtype=torch.float64)/ctx.level
    mu,sigma=moments(prior,p)
    error=((y-mu)/sigma).clamp(-5.,5.)
    coordinates=((prior-mu)/sigma).clamp(-5.,5.)
    assert len(p)==len(prefix_mass)==16
    torch.testing.assert_close(p,prefix_mass)
    return prior,p,native,n,y,prototypes,evidence,error,coordinates


def corrected(item,archive,arm):
    _,p,_,_,y,u,e,_,future=item
    x,r=(torch.stack(z) for z in zip(*[(a[6],a[7]) for a in archive],strict=True))
    if arm=="wrong_pair":
        x=x.roll(len(x)//2,0)
    xmean=x.mean(0)
    unit=x.std(0,unbiased=False).clamp_min(.2)
    x=(x-xmean)/unit
    r=r-r.mean(0)
    info=x.T@x+(.30*len(x))*torch.eye(2,dtype=x.dtype,device=x.device)
    slope=torch.linalg.solve(info,x.T@r)
    if arm=="inverted":
        slope=-slope
    pseudo=(u-p@u)/unit
    if arm=="kernel_only":
        # Tie the observed prefix quantile to the marginal return ranks.
        pv=pseudo[:,0]
        q=(future.mean(1)-future.mean()).clamp(-4.,4.)
        affinity=-.6*(pv[:,None]-q[None,:]).square()
    else:
        proposal=pseudo@slope
        affinity=-.70*(proposal[:,None,:]-future[None,:,:]).square().mean(-1)
    row_prior=p.log()[None,:]
    if arm=="row_normalized":
        conditional=(affinity+row_prior).softmax(1)
    else:
        joint=balance(affinity,p)
        conditional=joint/p[:,None]
        torch.testing.assert_close(p@conditional,p,rtol=1.e-6,atol=1.e-9)
    distance=((u-e)/unit).square().mean(1)
    spread=.85 if arm=="balanced_soft" else .45
    observed=(p.log()-distance/(2.*spread**2)).softmax(0)
    updated=observed@conditional
    torch.testing.assert_close(updated.sum(),p.sum(),rtol=1.e-6,atol=1.e-9)
    return updated


@torch.inference_mode()
def run(dataset,seed,device):
    first,later=load_pair(dataset)
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    ctx=create_history(dataset,device,SPLITS[dataset],CHART,"timepre")
    c,h=ctx.context,ctx.horizon
    stop=min(full.data.shape[-1],min(full.test_origins))
    dates=sorted(set(validation_context(first).test_origins+first.test_origins))
    dates=[d for d in dates if d-max(3,h//3)>=ctx.end]
    assert ctx.start==full.start and min(dates)>=ctx.end and max(dates)+h<=min(later.test_origins)
    cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,stop-h+1,h))}
    base=create_model(len(ctx.scale),h,CHART).to(device).eval()
    base.configure_transport("archive-translate")
    ckpt=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not ckpt.exists():
        ckpt=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    base.load_state_dict(torch.load(ckpt,weights_only=True,map_location=device))
    model=ChartForecaster(base,"linear",16).eval()
    table={}
    for i in sorted(set(dates).union(*cuts.values())):
        assert i+h<=stop
        raw=full.data[:,i-c:i+h].to(device)
        table[i]=forecast_parts(model,ctx,raw,i)
    archive=[table[i] for i in dates]
    output={}
    for cut,origins in cuts.items():
        rows=[]
        for i in origins:
            item=table[i]
            prior,p,native,n,y,*_=item
            def score(a,w):
                return float(weighted_crps(a[None,None],y[None,None],w[None]))
            values=dict(native=score(native,n),prior=score(prior,p))
            for arm in ARMS[2:]:
                values[arm]=score(prior,corrected(item,archive,arm))
            rows.append(dict(origin=i,scores=values))
        score0=fmean(r["scores"]["native"] for r in rows)
        output[cut]=dict(rows=rows,gain={a:100.*(1.-fmean(r["scores"][a] for r in rows)/score0)
                                        for a in ARMS})
    (ROOT/f"archive-balanced-evidence-law-{dataset}-{seed}.json").write_text(
        json.dumps(dict(cuts=output,calibration=dates),indent=2)+"\n")
    print(dataset,seed,{c:v["gain"] for c,v in output.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--device",default="cuda")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
