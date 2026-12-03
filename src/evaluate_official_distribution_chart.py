"""Evaluate one locked scenario-transport mechanism on the TimePre split."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model
from audit_validation_shift_gain import validation_context
from train_distribution_chart import ChartForecaster, basis_name, evaluation, pack, summarize
from transition_transport import evaluate

LOCKED=("linear","linear_shifted","linear_shuffled","linear_uniform","linear_center",
        "linear_shape","absolute","observed_width","native")


def backbone_for(context,state,key):
    model=create_model(len(context.scale),context.horizon,CHART).to(context.device)
    model.configure_transport("archive-translate")
    if key in state:
        model.archive_shift_gain=nn.Parameter(state[key].detach().clone(),requires_grad=False)
    return model


class BoundChart(nn.Module):
    def __init__(self,model,reference):
        super().__init__()
        self.model=model
        self.reference=reference

    def forward(self,x,origin,context):
        observation=(x[0,:,-context.horizon:]*context.scale[:,None])+context.center[:,None]
        output,weights=self.model.scenarios(x,origin,context,observation,self.reference)
        return output[None],weights[None]


def run(dataset,seed,device,which,budget):
    fit=create_history(dataset,device,0,CHART,"timepre")
    h=fit.horizon
    dates=validation_context(fit).test_origins
    assert int(fit.archive[-1])+h<=min(dates)
    assert max(dates)+h<=min(fit.test_origins)
    init=ROOT/f"warm-shift-calibration-{dataset}-{seed}-cuda-trust.pt"
    state=torch.load(init,weights_only=True,map_location=device)
    tables={}
    controls=LOCKED if budget is None else LOCKED[:6]+("native",)
    suffix="" if budget is None else f"-budget{budget}"
    for arm in controls if which=="matrix" else (which,):
        destination=ROOT/f"archive-chart-official{suffix}-{dataset}-{seed}-{arm}"
        if destination.with_suffix(".json").is_file() and destination.with_suffix(".pt").is_file():
            continue
        torch.manual_seed(seed)
        base=backbone_for(fit,state,"archive_shift_gain")
        base.load_state_dict(state)
        model=ChartForecaster(base,arm,budget).to(device)
        key=basis_name(arm)
        if key not in tables:
            tables[key]=summarize(base,fit.data,fit,dates,arm,budget)
        rows=[(i,pack(tables[key],[j for j in dates if j+h<=i],device))
              for i in dates[len(dates)//2:] if min(dates)+h<=i]
        assert rows
        coefficient=[model.trust,model.temperature,model.reliability]
        opt=torch.optim.AdamW([{"params":base.parameters(),"lr":4.e-5},
                               {"params":coefficient,"lr":.015}])
        for _ in range(3):
            model.train()
            for i,bank in rows:
                opt.zero_grad(set_to_none=True)
                aim,marginal=evaluation(model,fit,fit.data,i,bank)
                regularizer=.004*(model.temperature.square()+model.reliability.square())
                (aim+.025*marginal+regularizer).backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        reference=pack(summarize(base,fit.data,fit,dates,arm,budget),dates,device)
        result=evaluate(BoundChart(model,reference),fit,seed,np.arange(1,20)/20.,100)
        torch.save(dict(arm=arm,state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                        bank=tuple(t.cpu() for t in reference),calibration=dates,budget=budget),
                   destination.with_suffix(".pt"))
        temp=destination.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(score=result,calibration=dates,origins=fit.test_origins,
                                       seed=seed,arm=arm),indent=2)+"\n")
        temp.replace(destination.with_suffix(".json"))
        print(dataset,seed,arm,result["iid100"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("which",choices=("matrix",*LOCKED))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--budget",type=int,choices=(16,))
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
