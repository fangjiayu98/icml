"""Evaluate the trained perturbation and risk alternatives on later fixed dates."""

import argparse
import json
from copy import copy
from functools import lru_cache

import torch

from evaluate_archive_projection_later import LATER
from innovation_transport import create_history, create_model
from report_archive_adaptive_pilot import CHART, ROOT, SPLITS
from verify_archive_pilot_scores import exact


@lru_cache(maxsize=1)
def load_pair(dataset):
    original = create_history(dataset,"cpu",SPLITS[dataset],CHART,"timepre")
    later = create_history(dataset,"cpu",LATER[dataset],CHART,"timepre")
    return original,later


def run(dataset, paired, seed, confirm, chrono_confirm, confidence, temporal_score):
    fit,later = load_pair(dataset)
    original = copy(fit)
    assert original.start==later.start and original.horizon==later.horizon
    assert max(original.test_origins)+original.horizon<=min(later.test_origins)
    original.test_origins = later.test_origins
    original.blocks = later.blocks
    output = {}
    with torch.inference_mode():
        experiments = (("paired-deletion",("scattered","temporal")),) if paired else (
            ("chronological",("balanced","regret")),("deletion",("scattered","temporal")))
        if confirm:
            experiments = (("deletion",("untreated","scattered","temporal")),)
        if chrono_confirm:
            experiments = (("chronological",("untreated","balanced","regret")),)
        if confidence:
            experiments = (("chronological",("untreated","balanced","regret","confidence")),)
        if temporal_score:
            experiments = (("temporal-score",("untreated","scrambled","ordered")),)
        for group,arms in experiments:
            pair={}
            for arm in arms:
                stem=ROOT/f"archive-{group}-{dataset}-{seed}-{arm}"
                if arm=="untreated":
                    stem=ROOT/f"archive-deletion-{dataset}-{seed}-untreated"
                    if seed==8011:
                        stem=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate"
                if not stem.with_suffix(".pt").is_file():
                    continue
                module=create_model(len(original.scale),original.horizon,CHART).eval()
                module.configure_transport("archive-translate")
                module.load_state_dict(torch.load(stem.with_suffix(".pt"),weights_only=True,map_location="cpu"))
                pair[arm]=exact(module,original)
            output[group]=pair
    stem = "archive-paired-deletion-later" if paired else "archive-chronological-later"
    name = f"archive-deletion-confirm-later-{dataset}-{seed}" if confirm else f"{stem}-{dataset}"
    if chrono_confirm:
        name=f"archive-chronological-confirm-later-{dataset}-{seed}"
    if confidence:
        name=f"archive-chronological-confidence-later-{dataset}-{seed}"
    if temporal_score:
        name=f"archive-temporal-score-later-{dataset}-{seed}"
    (ROOT/f"{name}.json").write_text(json.dumps(output,indent=2)+"\n")
    print(dataset,output,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=tuple(SPLITS))
    p.add_argument("--paired",action="store_true")
    p.add_argument("--confirm",action="store_true")
    p.add_argument("--seed",type=int,default=8011)
    p.add_argument("--chronology-confirm",action="store_true")
    p.add_argument("--all-seeds",action="store_true")
    p.add_argument("--confidence-test",action="store_true")
    p.add_argument("--temporal-score",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    for seed in ((8011,8012,8013) if args.all_seeds else (args.seed,)):
        run(args.dataset,args.paired,seed,args.confirm,args.chronology_confirm,args.confidence_test,args.temporal_score)
