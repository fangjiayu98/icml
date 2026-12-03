"""Forecast the total mass and timing of its delivery in separate coordinates."""
import argparse
import json

import torch

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_distribution_chart import interp
from audit_observed_innovation_transfer import isotonic
from audit_quantile_cone_field import incoming
from audit_validation_shift_gain import validation_context
from stratified_transport import weighted_crps
from train_distribution_chart import ChartForecaster

ARMS=("native","joint","time","volume","wrong_time","wrong_source","uniform","additive")
FLOOR=.003


def coordinates(rates):
    size=rates.shape[1]
    amount=rates.sum(1)
    p=rates/amount[:,None].clamp_min(1.e-12)
    p=torch.where(amount[:,None]>1.e-12,p,torch.full_like(p,1./size))
    smooth=(1.-FLOOR)*p+FLOOR/size
    cdf=torch.nn.functional.pad(smooth.cumsum(1),(1,0))
    return amount,cdf


def chart(rates,query):
    amount,cdf=coordinates(rates)
    time=torch.linspace(0.,1.,cdf.shape[1],dtype=cdf.dtype,device=cdf.device)
    quantile=interp(cdf,time.expand_as(cdf),query.expand(len(rates),-1))
    return amount,quantile


def latent(item):
    forecast,p,y,m,s,state,innovation=item
    knots=torch.linspace(0.,1.,2*forecast.shape[1]+1,device=forecast.device,dtype=forecast.dtype)[None]
    amount,timing=chart(forecast,knots)
    truth,phase=chart(y[None],knots)
    total_error=(truth.clamp_min(.005).log()-(p@amount).clamp_min(.005).log()).clamp(-1.2,1.2)[0]
    timing_error=(phase[0]-p@timing).clamp(-.3,.3)
    add=((y-m)/s).clamp(-5.,5.)
    return torch.cat((state,innovation*.50)),timing_error,total_error,add


def deform(rates,knots,residual,offset):
    total,cdf=coordinates(rates)
    n,h=rates.shape
    vertices=torch.linspace(0.,1.,h+1,dtype=rates.dtype,device=rates.device)[None].expand(n,-1)
    movement=interp(knots.expand(n,-1),residual.expand(n,-1),cdf)
    signs=vertices+movement
    affine=.025*vertices
    # Isotonic on the residual time permits an invertible clock after regularizing the slope.
    positive=signs-affine
    positive=torch.cat((torch.zeros_like(positive[:,:1]),positive[:,1:-1],
                         torch.full_like(positive[:,-1:],.975)),1).clamp(0.,.975)
    times=isotonic(positive,torch.ones_like(positive))+affine
    torch.testing.assert_close(times[:,0],torch.zeros_like(times[:,0]),atol=1.e-9,rtol=1.e-6)
    torch.testing.assert_close(times[:,-1],torch.ones_like(times[:,-1]),atol=1.e-9,rtol=1.e-6)
    moved=interp(times,cdf,vertices).diff(dim=1).sub(FLOOR/h).clamp_min(0.)
    rates=moved/moved.sum(1,keepdim=True).clamp_min(1.e-12)
    new_total=total*offset.exp()
    return rates*new_total[:,None]


def score(item,archive,mode):
    a,p,y,m,s,st,iv=item
    if mode=="native":
        v=a
    else:
        states,timing,total,value=archive
        state=torch.cat((st,iv*.50))
        sigma=states.std(0,unbiased=False).clamp_min(.08)
        local=(-.5*((states-state)/sigma).square().mean(1)).softmax(0)
        w=.65*local+.35/len(local)
        if mode=="wrong_source":
            w=w.roll(len(w)//2)
        if mode=="uniform":
            w=torch.full_like(w,1./len(w))
        delta=(w@timing)*.55
        if mode=="wrong_time":
            delta=torch.cat((delta[:1],delta[1:-1].roll(len(delta)//2),delta[-1:]))
        gain=.32*(w@total)
        if mode=="volume":
            delta=delta*0
        if mode=="time":
            gain=gain*0
        if mode=="additive":
            v=(a+.32*(w@value)*s).clamp_min(0.)
        else:
            knots=torch.linspace(0.,1.,len(delta),dtype=a.dtype,device=a.device)[None]
            v=deform(a,knots,delta[None],gain)
            torch.testing.assert_close(v.sum(1),a.sum(1)*gain.exp(),atol=2.e-6,rtol=1.e-6)
    return float(weighted_crps(v[None,None],y[None,None],p[None]))


@torch.inference_mode()
def run(dataset,seed,device):
    first,later=load_pair(dataset)
    fit=create_history(dataset,device,SPLITS[dataset],CHART,"timepre")
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    c,h=fit.context,fit.horizon
    stop=min(full.data.shape[-1],min(full.test_origins))
    assert full.start==fit.start
    dates=sorted(set(validation_context(first).test_origins+first.test_origins))
    assert int(fit.archive[-1])+h<=min(dates) and max(dates)+h<=min(later.test_origins)
    cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,stop-h+1,h))}
    base=create_model(len(fit.scale),h,CHART).to(device).eval()
    base.configure_transport("archive-translate")
    ckpt=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not ckpt.exists():
        ckpt=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    base.load_state_dict(torch.load(ckpt,weights_only=True,map_location=device))
    model=ChartForecaster(base,"native",16).eval()
    archive=tuple(torch.stack(x) for x in zip(*(latent(incoming(
                model,fit,full.data[:,i-c:i+h].to(device),i)) for i in dates),strict=True))
    output={}
    for c0,origins in cuts.items():
        rows=[]
        for i in origins:
            item=incoming(model,fit,full.data[:,i-c:i+h].to(device),i)
            rows.append(dict(origin=i,results={arm:score(item,archive,arm) for arm in ARMS}))
        base=sum(r["results"]["native"] for r in rows)
        output[c0]=dict(rows=rows,gain={a:100*(1.-sum(r["results"][a] for r in rows)/base)
                                        for a in ARMS})
    (ROOT/f"archive-mass-clock-forecast-{dataset}-{seed}.json").write_text(
        json.dumps(dict(cuts=output,archive=dates),indent=2)+"\n")
    print(dataset,seed,{k:z["gain"] for k,z in output.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=tuple(SPLITS))
    p.add_argument("--seed",type=int,default=8011)
    p.add_argument("--device",default="cpu")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
