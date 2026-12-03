"""Select a transport gain on validation alone before evaluating future origins."""

import argparse
import json
from copy import copy
from statistics import fmean

import torch

from audit_temporal_contrast_score import score
from evaluate_archive_chronological_later import load_pair
from innovation_transport import create_history,create_model
from report_archive_adaptive_pilot import CHART,ROOT,SPLITS


def aggregate(rows):
    return sum(row[1] for row in rows)/sum(row[3] for row in rows)


def validation_context(first):
    c,h=first.context,first.horizon
    starts=first.validation_starts
    if starts is None:
        starts=torch.arange(first.end-c,first.data.shape[-1]-c-h+1,h)
    indices=torch.linspace(0,len(starts)-1,min(16,len(starts))).long().unique()
    starts=starts[indices]
    assert (starts+c>=first.end).all()
    assert (starts+c+h<=min(first.test_origins)).all()
    result=copy(first)
    result.test_origins=(starts+c).tolist()
    result.blocks=first.data.T[starts[:,None]+torch.arange(c+h)].transpose(1,2)
    return result


def set_gain(model,gain,post):
    if post:
        model.post_shift_action=True
        model.archive_shift_gain=gain
    else:
        model.archive_shift_gains=(gain,gain)


@torch.inference_mode()
def run(dataset,official,post):
    offset=0 if official else SPLITS[dataset]
    if official:
        first=create_history(dataset,"cpu",0,CHART,"timepre")
        periods=(("official",first),)
    else:
        first,later=load_pair(dataset)
        assert max(first.test_origins)+first.horizon<=min(later.test_origins)
        periods=(("first",first),("later",later))
    val=validation_context(first)
    assert int(first.archive[-1])+first.horizon<=min(val.test_origins)
    context=copy(first)
    grid=(0.,.25,.5,.75,1.,1.25,1.5)
    results={}
    for seed in (8011,8012,8013):
        stem=ROOT/f"{CHART}-{dataset}-{seed}-offset-{offset}-timepre-rule-archive-translate.pt"
        if not stem.is_file() and not official:
            stem=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
        model=create_model(len(first.scale),first.horizon,CHART).eval()
        model.configure_transport("archive-translate")
        model.load_state_dict(torch.load(stem,map_location="cpu",weights_only=True))
        losses={}
        for gain in grid:
            set_gain(model,gain,post)
            losses[gain]=aggregate(score(model,val))
        winner=min(grid,key=lambda a:(losses[a],abs(1-a)))
        row={"gain":winner,"validation":losses,"validation_origins":val.test_origins}
        for cut,period in periods:
            context.test_origins,context.blocks=period.test_origins,period.blocks
            values={}
            for name,gain in (("full",1.),("calibrated",winner)):
                set_gain(model,gain,post)
                values[name]=aggregate(score(model,context))
            row[cut]=values
        results[seed]=row
    avg={cut:{a:fmean(r[cut][a] for r in results.values()) for a in ("full","calibrated")}
         for cut,_ in periods}
    mode="official" if official else "historical"
    prefix="validation-post-shift-gain" if post else "validation-shift-gain"
    (ROOT/f"{prefix}-{mode}-{dataset}.json").write_text(json.dumps(
        dict(summary=avg,seeds=results),indent=2)+"\n")
    print(dataset,mode,[row["gain"] for row in results.values()],avg,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--official",action="store_true")
    parser.add_argument("--post",action="store_true")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
