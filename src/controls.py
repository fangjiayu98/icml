"""Joint CRPS fitting of a scenario forecast and a native weighted shape map."""
import argparse
import sys
sys.path.insert(0,"/root/autodl-tmp/rank-shape-v3")
sys.path.insert(1,"/root/autodl-tmp/rank-shape-v4")
from arc import chart
import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiment import (
    CHART, ROOT, create_history, streamed, metric, backbone_for, extract_forecast,
    rank_key, predict_directions, retract, dot, forecast, history_arrays, transport_budget,
)
from stratified_transport import weighted_crps

ARMS = ("global_skew", "global_tail", "first_order", "global_chart")
HERE = Path(__file__).parent

class JointShape(nn.Module):
    def __init__(self, base, mode, keys, errors, budget):
        super().__init__()
        self.base = base
        self.mode = mode
        self.budget = budget
        self.register_buffer("keys", keys)
        self.register_buffer("errors", errors)
        self.head = nn.Sequential(nn.Linear(7, 12), nn.SiLU(), nn.Linear(12, 2)).double()
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, .08)

    def forward(self, ctx, block, origin):
        c, h = ctx.context, ctx.horizon
        x = (block[None,:,:c] - ctx.center[:,None]) / ctx.scale[:,None]
        paths, p = extract_forecast(self.base, x, torch.tensor([origin], device=x.device), ctx)
        if self.budget is not None:
            paths, p = transport_budget(paths, p, self.budget)
        native = paths.sum(0, dtype=torch.float64)/ctx.level
        if self.mode == "native_backbone":
            return paths[None], p[None]
        atoms, order = native.sort(dim=0, stable=True)
        w = p[order]
        mu = p @ native
        sd = dot(w, (atoms-mu).square()).clamp_min(1.e-12).sqrt()
        recent = block[:, c-h:c].sum(0, dtype=torch.float64) / ctx.level
        key = rank_key(recent)
        with torch.no_grad():
            # The historical score estimate is a condition on the map; gradients
            # flow through the forecast atoms, moment constraints and radius head.
            offset = ((key - self.keys.mean(0)) /
                      self.keys.std(0,unbiased=False).clamp_min(.025)).clamp(-3,3)
        z = ((atoms-mu)/sd).clamp(-4,4)
        features = torch.cat((offset.expand(h,-1), torch.stack((dot(w,z.pow(3)).tanh(),
                               sd.log().tanh(), torch.linspace(0,1,h,device=x.device,dtype=sd.dtype)), dim=1)), dim=1)
        features=features.new_zeros(features.shape)
        local=self.head(features).tanh().T
        if self.mode=="global_skew":
            local=torch.stack((local[0],torch.zeros_like(local[1])))
        elif self.mode=="global_tail":
            local=torch.stack((torch.zeros_like(local[0]),local[1]))
        skew,tail=chart(atoms,w,mu,sd)
        direction=local[0]*skew+local[1]*tail
        radius=.32*(local.square().sum(0)+1.e-12).sqrt().clamp_max(1.)
        if self.mode=="first_order":
            # First-order tangent update matches the proposed chart's direction
            # and radius, so this isolates the finite moment retraction.
            active=atoms>0
            m=dot(w,active).clamp_min(1.e-14)
            x0=dot(w,atoms)/m
            z=torch.where(active,atoms-x0,0.)
            norm=dot(w,direction.square()).clamp_min(1.e-28).sqrt()
            step=direction/norm*dot(w,z.square()).clamp_min(1.e-14).sqrt()*radius
            gap=atoms.diff(dim=0)
            change=step.diff(dim=0)
            cap1=torch.where(change<0.,gap/(-change).clamp_min(1.e-28),torch.inf)
            cap2=torch.where(step<0.,atoms/(-step).clamp_min(1.e-28),torch.inf)
            floor=(.99*torch.minimum(cap1.amin(0),cap2.amin(0))).clamp(0,1)
            moved=atoms+floor*step
        else:
            moved=retract(atoms,w,direction,radius)
        updated = torch.empty_like(atoms).scatter(0,order,moved)
        scale = torch.where(native>1.e-12, updated/native.clamp_min(1.e-12), 1.)
        return (paths.double()*scale[None])[None], p[None]

def scores(model, ctx, block, origin):
    paths, mass = model(ctx, block, origin)
    y = block[:,ctx.context:].double()
    ysum = y.sum(0)/ctx.level
    aggregate = paths[0].sum(0)/ctx.level
    crps = weighted_crps(aggregate[None,None], ysum[None,None], mass)
    normalized = paths/ctx.scale[None,:,None,None]
    marginal = weighted_crps(normalized, (y/ctx.scale[:,None])[None], mass)
    return crps, marginal, aggregate, mass[0], ysum


def fit(ctx, dataset, seed, mode, device, budget):
    key = f"archive-score-path-mean-recenter-uncertainty-official-{dataset}-{seed}-native"
    saved = torch.load(ROOT/f"{key}.pt", weights_only=True, map_location=device)
    train = json.loads((ROOT/f"rank-gap-consensus-aging-consensus-official-{dataset}-{seed}.json").read_text())["train_dates"]
    assert max(train) + ctx.horizon <= min(ctx.test_origins)
    state = {n.removeprefix("base."):t for n,t in saved["state"].items() if n.startswith("base.")}
    base = backbone_for(ctx, state, "archive_shift_gain").eval()
    base.load_state_dict(state)
    h,c = ctx.horizon,ctx.context
    def load(i):
        return ctx.data[:,i-c:i+h]
    archive_cut = train[len(train)//2]
    donors = [i for i in train if i+h<=archive_cut]
    steps = [i for i in train if i>=archive_cut]
    assert len(donors)>=4 and steps
    with torch.no_grad():
        keys = torch.stack([rank_key(load(i)[:,c-h:c].sum(0,dtype=torch.float64)/ctx.level) for i in donors])
        errors = keys.new_empty((len(keys),0))
    torch.manual_seed(seed)
    model = JointShape(base,mode,keys,errors,budget).to(device)
    prior = [p.detach().clone() for p in base.parameters()]
    opt = torch.optim.AdamW([{"params":base.parameters(),"lr":8.e-6},
                             {"params":model.head.parameters(),"lr":.004}])
    for order in (steps, steps[::-1]):
        model.train()
        for i in order:
            opt.zero_grad(set_to_none=True)
            crps,marginal,*_ = scores(model,ctx,load(i),i)
            distance = sum((p-ref).square().mean() for p,ref in zip(base.parameters(),prior,strict=True))
            total = crps+.025*marginal+.35*distance
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
    rows, targets, exact, marginal = [],[],[],[]
    with torch.inference_mode():
        model.eval()
        for block, origin in zip(ctx.blocks,ctx.test_origins,strict=True):
            a,b,x,w,y = scores(model,ctx,block,origin)
            rows.append((x.cpu().numpy(),w.cpu().numpy()))
            targets.append(y.cpu().numpy())
            exact.append(float(a))
            marginal.append(float(b))
    result = dict(dataset=dataset,seed=seed,arm=mode,donors=donors,fit_origins=steps,
                  origins=list(ctx.test_origins),exact=float(np.mean(exact)/np.abs(np.stack(targets)).mean()),
                  marginal=float(np.mean(marginal)),official=metric(rows,targets,seed),
                  per_origin_exact=exact)
    path=path_for(mode,dataset,seed,budget)
    torch.save(dict(state={k:v.cpu() for k,v in model.state_dict().items()},arm=mode,budget=budget),path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    print(dataset,seed,mode,result["official"],result["exact"],result["marginal"],flush=True)

def path_for(mode,dataset,seed,budget):
    suffix = "" if budget is None else "-16"
    return HERE/f"joint{suffix}-{mode}-{dataset}-{seed}"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("seed",type=int)
    p.add_argument("arms",nargs="*",default=ARMS,choices=None)
    p.add_argument("--budget", type=int, choices=(16,))
    a=p.parse_args()
    torch.set_num_threads(1)
    with patch("extended_transport_protocol.load_data",side_effect=streamed):
        ctx=create_history(a.dataset,"cuda",0,CHART,"timepre")
    for mode in (a.arms or ARMS):
        assert mode in ARMS
        if not path_for(mode,a.dataset,a.seed,a.budget).with_suffix(".json").exists():
            fit(ctx,a.dataset,a.seed,mode,"cuda",a.budget)
