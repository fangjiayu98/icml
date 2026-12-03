"""Perturb direction while preserving each operator's spectrum at inference."""
import argparse
import json
import statistics

import torch

from common_support_law import CommonSupportLaw,common_support
from independent_innovation_law import HERE,benchmark,spec,streamed,CHART,patch,pair_scores
from run_common_support_paper import Trial,verify_sources


class RotatedOperatorLaw(CommonSupportLaw):
    def __init__(self,*args):
        super().__init__(*args)
        self.rotation=None

    def transport_filter(self,receiver,donors):
        q,operator=common_support(receiver,donors)
        if self.rotation is None:
            return q,operator
        return q,self.rotation@operator@self.rotation.T


@torch.inference_mode()
def audit(dataset,seed,period):
    with patch.object(benchmark,"timepre_protocol",side_effect=spec), \
         patch("extended_transport_protocol.load_data",side_effect=streamed):
        ctx=benchmark.create_history(dataset,"cpu",period,CHART,"timepre")
    checkpoint=Trial(dataset,"full",seed,period).path.with_suffix(".pt")
    model=RotatedOperatorLaw(len(ctx.scale),ctx.horizon,CHART,"full").eval()
    model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    t=torch.tensor([min(ctx.test_origins)])
    rng=torch.Generator().manual_seed(783325)
    baseline=[]
    interventions=[]
    for block in ctx.blocks:
        x=(block[None,:,:ctx.context]-ctx.center[:,None])/ctx.scale[:,None]
        y=block[:,ctx.context:]
        model.rotation=None
        paths,p=model(x,t,ctx)
        baseline.append(pair_scores(paths,y,p.double(),ctx.scale,ctx.level)[0])
        comparisons=[]
        for _ in range(4):
            model.rotation=torch.linalg.qr(torch.randn((6,6),generator=rng)).Q
            paths,p=model(x,t,ctx)
            comparisons.append(pair_scores(paths,y,p.double(),ctx.scale,ctx.level)[0])
        interventions.append(comparisons)
    result=dict(origins=ctx.test_origins,unperturbed=baseline,rotated=interventions)
    where=HERE/"common-support-rotation"
    where.mkdir(exist_ok=True)
    (where/f"{period}-{dataset}-{seed}.json").write_text(json.dumps(result,indent=2)+"\n")
    a=statistics.mean(baseline)
    b=statistics.mean(statistics.mean(row) for row in interventions)
    print(period,dataset,seed,round(100.*(1.-a/b),3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset")
    args=parser.parse_args()
    verify_sources()
    torch.set_num_threads(1)
    for t in (0,1):
        audit(args.dataset,8011,t)

