"""Replay fixed checkpoints on the immediately following historical interval."""

import argparse
import json

import torch

from innovation_transport import create_history, create_model
from report_archive_adaptive_pilot import CHART, ROOT, SPLITS
from report_archive_projection_confirmation import ARMS, SEEDS
from verify_archive_pilot_scores import exact

LATER = {"traffic":5, "electricity":5, "solar":13, "exchange":11, "wiki":2, "taxi":13}


def run(dataset, extra, null_tested, potential, affine, quantile):
    original_offset = SPLITS[dataset]
    context = create_history(dataset, "cpu", original_offset, CHART, "timepre")
    later = create_history(dataset, "cpu", LATER[dataset], CHART, "timepre")
    horizon = context.horizon
    assert context.start == later.start and context.context == later.context and horizon == later.horizon
    origin = min(later.test_origins)
    assert max(context.test_origins) + horizon <= origin
    assert int(context.archive[-1]) + horizon <= context.end <= origin
    context.test_origins = later.test_origins
    context.blocks = later.blocks
    scores = {}
    arms = ARMS if not extra else ("archive-native", "archive-crossfit-projection", "archive-guarded-projection")
    if null_tested:
        arms = ("archive-native", "archive-crossfit-projection", "archive-null-tested-projection")
    if potential:
        arms = ("archive-native", "archive-pair-control", "archive-potential", "same-fit-no-correction")
    if affine:
        arms = ("archive-native", "archive-affine-pair", "archive-affine-potential", "same-fit-no-correction")
    if quantile:
        arms = ("archive-native", "archive-level-control", "archive-quantile-map", "same-fit-no-correction")
    seeds = (8011,) if extra or null_tested or potential or affine or quantile else SEEDS
    with torch.inference_mode():
        for seed in seeds:
            pair = {}
            for arm in arms:
                fitted = arms[2] if arm == "same-fit-no-correction" else arm
                path = ROOT/f"{CHART}-{dataset}-{seed}-offset-{original_offset}-timepre-rule-{fitted}.pt"
                if not path.is_file() or not path.with_suffix(".json").is_file():
                    break
                model = create_model(len(context.scale), horizon, CHART).eval()
                model.configure_transport(fitted)
                model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
                rule = "archive-native" if arm == "same-fit-no-correction" else fitted
                model.transport_rule = rule
                context.transport_rule = rule
                pair[arm] = exact(model,context)
            if len(pair) == len(arms):
                scores[seed] = pair
    report = {"dataset": dataset, "fit_end": context.end, "first_target": origin,
              "origins": list(context.test_origins), "scores": scores}
    stem = "archive-guarded-later" if extra else "archive-projection-later"
    if null_tested:
        stem = "archive-null-tested-later"
    if potential:
        stem = "archive-potential-later"
    if affine:
        stem = "archive-affine-potential-later"
    if quantile:
        stem = "archive-quantile-map-later"
    (ROOT/f"{stem}-{dataset}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(dataset, len(scores), list(scores.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=tuple(SPLITS))
    p.add_argument("--extra", action="store_true")
    p.add_argument("--null-tested", action="store_true")
    p.add_argument("--potential", action="store_true")
    p.add_argument("--affine", action="store_true")
    p.add_argument("--quantile", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.dataset, args.extra, args.null_tested, args.potential, args.affine, args.quantile)
