"""Evaluate exact weighted CRPS alongside the historical sampling estimates."""

import argparse
import json
from pathlib import Path

import torch

from innovation_transport import create_history, create_model
from report_archive_adaptive_pilot import ROOT, CHART, SPLITS

RULES = (None, "archive-native", "archive-replay-search", "archive-state-transport",
         "archive-score-projection", "archive-anchored-coreset")


def exact(model, context):
    reference = context.blocks[..., context.context:].sum(1, dtype=torch.float64)
    total = reference.new_zeros(())
    for block, origin, target in zip(context.blocks, context.test_origins, reference, strict=True):
        history = block[None, :, :context.context]
        x = (history-context.center[None,:,None])/context.scale[None,:,None]
        paths, p = model(x,torch.tensor([origin]),context)
        paths = paths[0].sum(0,dtype=torch.float64)
        w = p[0].double()
        w /= w.sum()
        accuracy = (w[:,None]*(paths-target).abs()).sum()
        spread = ((paths[:,None]-paths[None,:]).abs()*w[:,None,None]*w[None,:,None]).sum()
        total += accuracy-.5*spread
    return float(total/reference.abs().sum().clamp_min(1.e-12))


def run(dataset):
    offset = SPLITS[dataset]
    context = create_history(dataset, "cpu", offset, CHART, "timepre")
    base = ROOT/f"{CHART}-{dataset}-8011-offset-{offset}-timepre"
    report = {}
    with torch.inference_mode():
        for rule in RULES:
            stem = str(base)+(f"-rule-{rule}" if rule else "")
            checkpoint = Path(stem+".pt")
            if not checkpoint.is_file():
                continue
            model = create_model(len(context.scale), context.horizon, CHART).eval()
            model.configure_transport(rule)
            context.transport_rule = rule
            model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
            report[rule or "original"] = exact(model, context)
    (ROOT/f"archive-exact-pilot-{dataset}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(dataset, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=tuple(SPLITS))
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.dataset)
