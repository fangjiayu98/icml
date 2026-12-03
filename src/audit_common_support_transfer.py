"""Describe when the frozen transfer moves the forecast toward or away from outcomes."""
import json

import torch

from audit_common_support_rotation import RotatedOperatorLaw
from independent_innovation_law import HERE,benchmark,spec,streamed,CHART,patch,pair_scores
from run_common_support_paper import Trial,verify_sources


@torch.inference_mode()
def analyze(dataset,period):
    with patch.object(benchmark,"timepre_protocol",side_effect=spec), \
         patch("extended_transport_protocol.load_data",side_effect=streamed):
        ctx=benchmark.create_history(dataset,"cpu",period,CHART,"timepre")
    model=RotatedOperatorLaw(len(ctx.scale),ctx.horizon,CHART,"full").eval()
    ckpt=Trial(dataset,"full",8011,period).path.with_suffix(".pt")
    model.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"))
    t=torch.tensor([min(ctx.test_origins)])
    data=[]
    for origin,block in zip(ctx.test_origins,ctx.blocks,strict=True):
        x=(block[None,:,:ctx.context]-ctx.center[:,None])/ctx.scale[:,None]
        y=block[:,ctx.context:]
        model.rotation=None
        full,prob=model(x,t,ctx)
        model.rotation=torch.zeros(6,6)
        base,w=model(x,t,ctx)
        full_mean=(full.sum(1)*prob[...,None]).sum(1)[0]/ctx.level
        base_mean=(base.sum(1)*w[...,None]).sum(1)[0]/ctx.level
        target=y.sum(0)/ctx.level
        err=target-base_mean
        delta=full_mean-base_mean
        e=(err*delta).mean()
        size=delta.square().mean()
        a=pair_scores(full,y,prob.double(),ctx.scale,ctx.level)[0]
        b=pair_scores(base,y,w.double(),ctx.scale,ctx.level)[0]
        data.append(dict(origin=int(origin),signal_alignment=float(e),transfer_energy=float(size),
                         point_mean_squared_improvement=float(2.*e-size),exact_crps_gain=float(b-a)))
    return data


if __name__=="__main__":
    verify_sources()
    torch.set_num_threads(1)
    reports={}
    for dataset in ("wiki","exchange"):
        reports[dataset]={}
        for period in (0,1):
            result=analyze(dataset,period)
            reports[dataset][period]=result
            print(dataset,period,
                  sum(v["point_mean_squared_improvement"]>0. for v in result),
                  sum(v["exact_crps_gain"]>0. for v in result),len(result),flush=True)
    (HERE/"common-support-transfer-diagnostics.json").write_text(json.dumps(reports,indent=2)+"\n")

