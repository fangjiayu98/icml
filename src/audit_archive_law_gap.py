"""Separate scoring headroom from trajectory weights and the archive support."""
import argparse
import json
import math

import torch

from evaluate_archive_chronological_later import load_pair
from innovation_transport import create_model
from report_archive_adaptive_pilot import CHART, ROOT, SPLITS


def diagnose(x, p, y):
    distance = (x[:, None] - x[None]).abs().mean(-1)
    residual = (x - y).abs().mean(-1)
    def value(w):
        return w @ residual - .5 * (w @ distance @ w)
    baseline = float(value(p))
    w = p.clone()
    gap = math.inf
    for _ in range(1024):
        gradient = residual - distance @ w
        direction = -w.clone()
        direction[gradient.argmin()] += 1
        gap = float(-(direction @ gradient))
        if gap < max(1.e-8, 1.e-4 * baseline):
            break
        curvature = -(direction @ distance @ direction)
        w += direction * min(1., gap / max(1.e-12, float(curvature)))
    oracle = float(value(w))
    gap = float((w @ (residual - distance @ w)) - (residual - distance @ w).min())

    left = torch.where(x <= y, x, -torch.inf).amax(0)
    right = torch.where(x >= y, x, torch.inf).amin(0)
    below, above = (y - left), (right - y)
    outside = left.isneginf() | right.isposinf()
    cell = torch.where(outside, torch.minimum(below, above),
                       below * above / (below + above).clamp_min(1.e-12))
    bounds = float(cell.mean())
    boundary = float(torch.where(outside, cell, 0.).mean())
    assert -1.e-7 <= boundary <= bounds <= oracle + 1.e-7 <= baseline + 2.e-7
    return dict(baseline=baseline, shared_oracle=oracle, optimization_gap=gap,
                independent_oracle=bounds, outside_loss=boundary,
                outside_steps=int(outside.sum()), horizon=len(y))


def self_test():
    x = torch.tensor([[0.,0.],[2.,2.]], dtype=torch.float64)
    p = torch.tensor([.5,.5], dtype=x.dtype)
    out = diagnose(x, p, torch.tensor([-1.,1.], dtype=x.dtype))
    assert abs(out["independent_oracle"]-.75) < 1.e-12
    assert abs(out["outside_loss"]-.50) < 1.e-12
    assert out["shared_oracle"] > out["independent_oracle"]


@torch.inference_mode()
def run(dataset, seed, partition=False):
    fit, later = load_pair(dataset)
    assert max(fit.test_origins) + fit.horizon <= min(later.test_origins)
    assert int(fit.archive[-1]) + fit.horizon <= min(fit.test_origins)
    model = create_model(len(fit.scale), fit.horizon, CHART).eval()
    model.configure_transport("archive-translate")
    stem = ROOT / f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not stem.exists():
        stem = ROOT / f"archive-deletion-{dataset}-{seed}-untreated.pt"
    model.load_state_dict(torch.load(stem,map_location="cpu",weights_only=True))
    result = {}
    for stage, dev in (("first",fit),("later",later)):
        rows = []
        for origin, data in zip(dev.test_origins, dev.blocks, strict=True):
            observed = (data[None, :, :fit.context] - fit.center[:,None]) / fit.scale[:,None]
            y = data[:,fit.context:].sum(0, dtype=torch.float64)
            candidates, probability = model(observed, torch.tensor([origin]), fit)
            active = probability[0]>0.
            paths = candidates[0].sum(0,dtype=torch.float64)[active]
            p = probability[0,active].double()
            p = p/p.sum()
            row = diagnose(paths,p,y)
            if partition:
                lead = torch.arange(fit.horizon)
                for count in (2,4):
                    lengths = [len(v) for v in lead.tensor_split(count)]
                    for mode in ("contiguous","interleaved"):
                        order = lead if mode == "contiguous" else torch.cat([lead[i::count] for i in range(count)])
                        if mode == "interleaved":
                            lengths = [len(lead[i::count]) for i in range(count)]
                        parts = order.split(lengths)
                        row[f"{mode}_{count}"] = sum(
                            len(ix)*diagnose(paths[:,ix],p,y[ix])["shared_oracle"] for ix in parts
                        )/len(y)
            rows.append(dict(origin=origin,norm=float(y.abs().mean()),**row))
        result[stage]=rows
        print(dataset,seed,stage,len(rows),flush=True)
    prefix = "archive-law-partition" if partition else "archive-law-gap"
    (ROOT/f"{prefix}-{dataset}-{seed}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=tuple(SPLITS))
    p.add_argument("--seed",type=int,default=8011)
    p.add_argument("--partition",action="store_true")
    torch.set_num_threads(1)
    self_test()
    run(**vars(p.parse_args()))
