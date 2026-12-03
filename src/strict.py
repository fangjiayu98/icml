"""Same-window strict look-back evaluation with fresh no-calendar fits."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

SERVER=Path("/root/autodl-tmp")
sys.path.insert(0,str(SERVER/"rank-shape-global-controls"))
from controls import JointShape, scores, CHART, ROOT, create_history, streamed, rank_key, metric, backbone_for
import innovation_transport as innov
from extended_transport_protocol import timepre_protocol

HERE=Path(__file__).parent
ARMS=("native_backbone","global_skew","global_chart")
SEEDS=(8011,8012,8013)

def spec(dataset):
    return replace(timepre_protocol(dataset),visible_lags=(0,))

def load_context(dataset):
    with patch.object(innov,"timepre_protocol",side_effect=spec),          patch("extended_transport_protocol.load_data",side_effect=streamed):
        ctx=create_history(dataset,"cuda",0,CHART,"timepre")
    return ctx

def prepare(d,seed):
    artifact=HERE/f"base-{d}-{seed}.pt"
    if artifact.exists():
        ctx=load_context(d)
        state=torch.load(artifact,weights_only=True,map_location="cuda")
        return state,ctx
    with patch.object(innov,"timepre_protocol",side_effect=spec),          patch("extended_transport_protocol.load_data",side_effect=streamed):
        base,ctx,epoch,risk=innov.train(d,seed,0,CHART,12,microbatch=2,
             observation="timepre",device="cuda",transport_rule="archive-translate",ablation="calendar")
    state={n:v.detach().clone() for n,v in base.state_dict().items()}
    torch.save({n:v.cpu() for n,v in state.items()},artifact)
    print("base",d,seed,epoch,risk,flush=True)
    return state,ctx

def build(ctx,state,keys,mode,seed):
    base=backbone_for(ctx,state,"archive_shift_gain").eval()
    base.load_state_dict(state)
    innov.configure_ablation(base,ctx,"calendar")
    torch.manual_seed(seed)
    net=JointShape(base,mode,keys,keys.new_empty((len(keys),0)),16).to("cuda")
    return net

def experiment(d,seed):
    initial,ctx=prepare(d,seed)
    h,c=ctx.horizon,ctx.context
    assert ctx.contiguous_observed==h
    assert ctx.observation_mask.sum()==h
    ref=json.loads((ROOT/f"rank-gap-consensus-aging-consensus-official-{d}-{seed}.json").read_text())
    assert list(ctx.test_origins)==[t["origin"] for t in ref["cuts"]["test"]]
    dates=ref["train_dates"]
    assert max(dates)+h<=min(ctx.test_origins)
    split=len(dates)//2
    steps=dates[split:]
    donors=[i for i in dates[:split] if i+h<=steps[0]]
    assert len(donors)>=4
    def load(i):
        return ctx.data[:,i-c:i+h]
    with torch.no_grad():
        keys=torch.stack([rank_key(load(i)[:,c-h:c].sum(0,dtype=torch.float64)/ctx.level) for i in donors])
    frozen={}
    for mode in ARMS:
        net=build(ctx,initial,keys,mode,seed)
        base=net.base
        prior=[t.detach().clone() for t in base.parameters()]
        opt=torch.optim.AdamW([{"params":base.parameters(),"lr":8.e-6},
                              {"params":net.head.parameters(),"lr":.004}])
        for order in (steps,steps[::-1]):
            net.train()
            for day in order:
                opt.zero_grad(set_to_none=True)
                a,b,*_=scores(net,ctx,load(day),day)
                reg=sum((p-q).square().mean() for p,q in zip(base.parameters(),prior,strict=True))
                (a+.025*b+.35*reg).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        path=HERE/f"{d}-{seed}-{mode}.pt"
        state={n:v.detach().cpu() for n,v in net.state_dict().items()}
        torch.save(state,path)
        frozen[mode]=state
    result={}
    with torch.inference_mode():
        for mode in ARMS:
            net=build(ctx,initial,keys,mode,seed).eval()
            net.load_state_dict(frozen[mode])
            y,forecasted,acc,marginal=[],[],[],[]
            for i,block in zip(ctx.test_origins,ctx.blocks,strict=True):
                # Every prediction must be invariant to arbitrary older data.
                if i in (ctx.test_origins[0],ctx.test_origins[-1]):
                    changed=block.clone()
                    changed[:,:c-h]=0.
                    first,w1=net(ctx,block,i)
                    second,w2=net(ctx,changed,i)
                    torch.testing.assert_close(first,second,rtol=0.,atol=0.)
                    torch.testing.assert_close(w1,w2,rtol=0.,atol=0.)
                a,b,paths,p,truth=scores(net,ctx,block,i)
                y.append(truth.cpu().numpy())
                forecasted.append((paths.cpu().numpy(),p.cpu().numpy()))
                acc.append(float(a))
                marginal.append(float(b))
            result[mode]=dict(official=metric(forecasted,y,seed),exact=float(np.mean(acc)/np.abs(np.stack(y)).mean()),
                             marginal=float(np.mean(marginal)),per_origin_exact=acc)
    output=dict(dataset=d,seed=seed,history=h,horizon=h,hypotheses=16,
                origins=list(ctx.test_origins),fit_dates=steps,mode="strict_recent_only",methods=result)
    path=HERE/f"{d}-{seed}.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(output,indent=2)+"\n")
    tmp.replace(path)
    print(d,seed,{k:v["official"] for k,v in result.items()},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("seeds",nargs="*",type=int,default=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    for seed in a.seeds:
        if not (HERE/f"{a.dataset}-{seed}.json").exists():
            experiment(a.dataset,seed)
