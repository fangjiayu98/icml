"""Compare native distribution coordinates for transporting completed forecast errors."""
import argparse
import json

import torch

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_cross_section_moment_projection import case
from audit_validation_shift_gain import validation_context
from stratified_transport import weighted_crps

PERCENTILES=(.025,.075,.15,.25,.40,.50,.60,.75,.85,.925,.975)
ARMS=("shape","shape_phase_wrong","shape_state_wrong","shape_uniform","linear",
      "linear_phase_wrong","linear_state_wrong","linear_uniform","absolute","observed_width",
      "rank_clip","native")


def interp(knots,values,query):
    """Interpolate independent monotone charts in rows, with linear tails."""
    index=torch.searchsorted(knots.contiguous(),query.contiguous(),right=True)
    index=index.clamp(1,knots.shape[-1]-1)
    x0=knots.gather(1,index-1)
    x1=knots.gather(1,index)
    y0=values.gather(1,index-1)
    y1=values.gather(1,index)
    return y0+(query-x0)*(y1-y0)/(x1-x0).clamp_min(1.e-10)


def charts(v,p,observed):
    h=v.shape[-1]
    mu=(v*p[:,None]).sum(0)
    raw=(p[:,None]*(v-mu).square()).sum(0).clamp_min(1.e-16).sqrt()
    unit=raw.mean().clamp_min(1.e-4)
    s=raw.clamp_min(.3*unit)
    empirical=(observed-observed.mean()).square().mean().sqrt().clamp_min(.3*unit)
    u=v.new_tensor(PERCENTILES)
    norm=torch.special.ndtri(u)[None,:].expand(h,-1)
    x,order=v.T.sort(dim=-1)
    w=p[order]
    probs=w.cumsum(1)-.5*w
    values=interp(probs,x,u[None,:].expand(h,-1)).clamp(x[:,:1],x[:,-1:])
    shape=values+.08*s[:,None]*norm
    line=mu[:,None]+s[:,None]*norm
    flat=mu[:,None]+norm
    historical=mu[:,None]+empirical*norm
    return norm,{"shape":shape,"linear":line,"absolute":flat,"observed_width":historical,
                 "rank_clip":shape}


def record(item,past):
    a,b,p,y,*_=item
    v=a+b
    normal,coords=charts(v,p,past)
    code={name:interp(knots,normal,y[:,None]).squeeze(1).clamp(-5.,5.)
          for name,knots in coords.items() if name!="absolute"}
    code["absolute"]=interp(coords["absolute"],normal,y[:,None]).squeeze(1)
    code["rank_clip"]=code["rank_clip"].clamp(float(normal[0,0]),float(normal[0,-1]))
    return (item,normal,coords,code)


def law(query,archive,mode):
    item,norm,charts_now,_=query
    a,b,p,y,*_=item
    v=a+b
    if mode=="native":
        return v,p
    if mode.startswith("shape"):
        base="shape"
    elif mode.startswith("linear"):
        base="linear"
    else:
        base=mode
    feats=torch.stack([r[0][5] for r in archive])
    deviation=feats.std(0,unbiased=False).clamp_min(.025)
    w=(-.5*((feats-item[5])/deviation).square().mean(1)).softmax(0)
    w=.5*w+.5/len(w)
    if mode.endswith("_uniform"):
        w=torch.full_like(w,1./len(w))
    if mode.endswith("_state_wrong"):
        w=w.roll(len(w)//2)
    codes=torch.stack([r[3][base] for r in archive])
    if mode.endswith("_phase_wrong"):
        codes=codes.roll(codes.shape[1]//2,1)
    moved=interp(norm,charts_now[base],codes.T).T.clamp_min(0.)
    return torch.cat((v,moved)),torch.cat((.6*p,.4*w))


def score(query,archive):
    a,b,p,y,*_=query[0]
    out={}
    for mode in ARMS:
        v,w=law(query,archive,mode)
        out[mode]=float(weighted_crps(v[None,None],y[None,None],w[None]))
    return out


@torch.inference_mode()
def run(dataset,seed):
    fit,later=load_pair(dataset)
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    val=validation_context(fit)
    h,c=fit.horizon,fit.context
    end=min(full.data.shape[-1],min(full.test_origins))
    dates=sorted(set(val.test_origins+fit.test_origins))
    assert fit.start==full.start and int(fit.archive[-1])+h<=min(dates) and max(dates)+h<=min(later.test_origins)
    cuts={"later":later.test_origins,
          "fresh":list(range(max(later.test_origins)+h,end-h+1,h))}
    model=create_model(len(fit.scale),h,CHART).eval()
    model.configure_transport("archive-translate")
    ckpt=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not ckpt.exists():
        ckpt=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    model.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"))
    bank={}
    for i in sorted(set(dates).union(*cuts.values())):
        window=full.data[:,i-c:i+h]
        x=(window[None,:,:c]-fit.center[:,None])/fit.scale[:,None]
        paths,prob=model(x,torch.tensor([i]),fit)
        valid=prob[0]>1.e-9
        p=prob[0,valid].double()
        past=window[:,c-h:c].double()
        item=case(paths[0][:,valid],p/p.sum(),past,window[:,c:].double(),fit.level)
        bank[i]=record(item,past.sum(0)/fit.level)
    archive=[bank[i] for i in dates]
    result={}
    for cut,origins in cuts.items():
        if not origins:
            continue
        rows=[dict(origin=i,**score(bank[i],archive)) for i in origins]
        baseline=sum(row["native"] for row in rows)
        result[cut]=dict(rows=rows,gain={k:100.*(1.-sum(row[k] for row in rows)/baseline)
                                                 for k in ARMS})
    (ROOT/f"archive-distribution-chart-{dataset}-{seed}.json").write_text(
        json.dumps(dict(calibration=dates,cuts=result),indent=2)+"\n")
    print(dataset,seed,{k:v["gain"] for k,v in result.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--seed",type=int,default=8011)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
