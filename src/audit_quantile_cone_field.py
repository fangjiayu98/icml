"""Fit evidence-dependent moves in a fixed-mass quantile cone from resolved trials."""
import argparse
import json

import torch
from torch import nn

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_observed_innovation_transfer import correction, moments, past_innovation
from audit_validation_shift_gain import validation_context
from stratified_transport import weighted_crps
from train_distribution_chart import ChartForecaster, chart_state

ARMS=("native","state","innovation","learned","flat","wrong","mean","shape")


def incoming(model,ctx,raw,i):
    c,h=ctx.context,ctx.horizon
    available=raw[:,:c]
    x=(available[None]-ctx.center[:,None])/ctx.scale[:,None]
    path,p=model.source(x,torch.tensor([i],device=x.device),ctx)
    a=path.sum(0,dtype=torch.float64)/ctx.level
    m,s=moments(a,p)
    state=chart_state(a,p,available[:,-h:].sum(0,dtype=torch.float64)/ctx.level)
    ux=past_innovation(model,x,available,i,ctx)
    t=raw[:,c:].sum(0,dtype=torch.float64)/ctx.level
    return a,p,t,m,s,state,ux


def collect(query,data):
    s,z,res=(torch.stack(f) for f in zip(*[(r[5],r[6],((r[2]-r[3])/r[4]).clamp(-5,5))
                                          for r in data],strict=True))
    a,p,y,m,units,state,ux=query
    ap=correction(query,(s,z,res),"state")
    ev=correction(query,(s,z,res),"innovation")
    a,ids=a.T.sort(1)
    stat=ap.T.gather(1,ids)
    upd=ev.T.gather(1,ids)
    pc=p[ids]
    h=len(m)
    phase=torch.linspace(-1.,1.,h,dtype=p.dtype,device=p.device)
    signed_a=ux[0].clamp(-4.,4.)
    signed_b=ux[3].clamp(-4.,4.)
    shock=ux[[2,5]].mean().clamp(.0,4.)
    widths=(units/units.mean()).clamp(.2,4.).log()
    new_motion=(upd-stat)
    increment=m.diff(prepend=m[:1])/units
    summary=torch.stack((phase,phase.square()-.38,widths,
                         increment.clamp(-2.,2.),
                         signed_a.expand(h),signed_b.expand(h),(shock-1).expand(h),
                         signed_a*phase,signed_b*phase,(shock-1.)*widths),1)
    return a,pc,y,stat,upd,summary,units


class Field(nn.Module):
    def __init__(self,size,dtype,device,mode):
        super().__init__()
        self.location=nn.Parameter(torch.zeros((size+1,2),dtype=dtype,device=device))
        self.mode=mode

    def forward(self,item):
        a,p,y,prior,updated,feats,_=item
        if self.mode=="flat":
            feats=feats*0
        if self.mode=="wrong":
            feats=feats.roll(len(feats)//2,0)
        x=torch.cat((torch.ones_like(feats[:,:1]),feats),1)
        weights=(x@self.location+x.new_tensor([.80,.50])).softmax(1)
        strength=(.20+.80*(x@self.location[:,0]).sigmoid())[:,None]
        position=weights[:,0:1]*prior+weights[:,1:2]*updated
        if self.mode in ("mean","shape"):
            shift=position-a
            location=(shift*p).sum(1,keepdim=True)
            if self.mode=="mean":
                position=a+location
            else:
                position=position-location
        return torch.lerp(a,position,strength).clamp_min(0.)


def exact(a,p,y):
    rank=p.cumsum(1)-.5*p
    return ((p*(a-y[:,None]).abs()).sum(1)-(p*a*(2*rank-1)).sum(1))


def train(items,arm):
    example=items[0]
    v=example[0]
    model=Field(example[-2].shape[1],v.dtype,v.device,arm)
    opt=torch.optim.AdamW(model.parameters(),lr=.035)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        data=torch.stack([(exact(model(item),item[1],item[2])/item[-1].mean().clamp_min(.005)).mean()
                          for item in items]).mean()
        loss=data+.012*model.location[1:].square().sum()+.003*model.location[:1].square().sum()
        loss.backward()
        opt.step()
    return model.eval()


def run(dataset,seed,device):
    base_ctx,later=load_pair(dataset)
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    fit=create_history(dataset,device,SPLITS[dataset],CHART,"timepre")
    h,c=fit.horizon,fit.context
    stop=min(full.data.shape[-1],min(full.test_origins))
    dates=sorted(set(validation_context(base_ctx).test_origins+base_ctx.test_origins))
    assert fit.start==full.start and int(fit.archive[-1])+h<=min(dates)
    assert max(dates)+h<=min(later.test_origins)
    cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,stop-h+1,h))}
    model=create_model(len(fit.scale),h,CHART).to(device).eval()
    model.configure_transport("archive-translate")
    ckpt=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not ckpt.exists():
        ckpt=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    model.load_state_dict(torch.load(ckpt,weights_only=True,map_location=device))
    source=ChartForecaster(model,"native",16)
    out={}
    with torch.no_grad():
        cases={i:incoming(source,fit,full.data[:,i-c:i+h].to(device),i)
               for i in sorted(set(dates).union(*cuts.values()))}
        training=[collect(cases[i],[cases[j] for j in dates if j+h<=i]) for i in dates
                  if sum(j+h<=i for j in dates)>=5]
        assert len(training)>=2
        front=[cases[i] for i in dates]
    fitted={mode:train(training,mode) for mode in ARMS[3:]}
    with torch.inference_mode():
        for name,origins in cuts.items():
            rows=[]
            for i in origins:
                item=collect(cases[i],front)
                a,p,y,baseline,updated,*_=item
                value={"native":a,"state":baseline,"innovation":updated}
                value.update({mode:fun(item) for mode,fun in fitted.items()})
                row=dict(origin=i,scores={m:float(exact(f,p,y).mean()) for m,f in value.items()})
                rows.append(row)
            native=sum(r["scores"]["native"] for r in rows)
            out[name]=dict(rows=rows,gain={a:100*(1.-sum(q["scores"][a] for q in rows)/native)
                                           for a in ARMS})
    (ROOT/f"archive-quantile-cone-field-{dataset}-{seed}.json").write_text(
        json.dumps(dict(cuts=out,archive=dates,params={m:v.location.detach().tolist()
                                                     for m,v in fitted.items()}),indent=2)+"\n")
    print(dataset,seed,{c:v["gain"] for c,v in out.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--device",default="cpu")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
