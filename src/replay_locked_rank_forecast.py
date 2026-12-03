"""Replay saved forecasts, check their geometry and reproduce the published metric."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, WIDE, create_history
from evaluate_official_distribution_chart import backbone_for
from stratified_transport import weighted_crps
from train_rank_gap_forecast import RankGapForecast
from transition_transport import evaluate


def pair_scores(pred, truth, mass, scale, level):
    aggregate = pred.sum(1, dtype=torch.double)[:, None] / level
    target = truth.sum(0, dtype=torch.double)[None, None] / level
    joint = weighted_crps(aggregate, target, mass)
    marginal = weighted_crps(pred / scale[None, :, None, None], truth[None] / scale[None, :, None], mass)
    return float(joint), float(marginal)


@torch.inference_mode()
def replay(dataset, seed, scope, device):
    tag = f"rank-gap-consensus-aging-consensus-{scope}-{dataset}-{seed}"
    saved = torch.load(ROOT / f"{tag}.pt", weights_only=True, map_location=device)
    original = json.loads((ROOT / f"{tag}.json").read_text())
    offset = 0 if scope == "official" else (WIDE[dataset] if scope == "wide" else SPLITS[dataset])
    ctx = create_history(dataset, device, offset, CHART, "timepre")
    full = None if scope == "official" else create_history(dataset, "cpu", 0, CHART, "timepre")
    if full is not None:
        assert full.start == ctx.start
    base = backbone_for(ctx, saved["state"], "base.archive_shift_gain")
    assert saved["arm"] == "aging-consensus" and not saved.get("component_ablation")
    model = RankGapForecast(base, saved["arm"], use_incumbent_anchor=saved["incumbent_anchor"]).to(device).eval()
    model.gain = saved["gain"]
    model.load_state_dict(saved["state"])

    origin_list = [row["origin"] for cut in original["cuts"].values() for row in cut]
    if full is None:
        assert origin_list == list(ctx.test_origins)
    assert all(b - a >= ctx.horizon for a, b in zip(origin_list, origin_list[1:]))
    assert max(original["train_dates"]) + ctx.horizon <= min(origin_list)
    assert saved["calibration"] == original["calibration"]
    assert model.feedback_origins.tolist() == original["train_dates"]

    moment_errors = {"mean": 0., "variance": 0.}
    max_score_error = 0.
    index = 0
    for cut in original["cuts"].values():
        for row in cut:
            origin = row["origin"]
            c, h = ctx.context, ctx.horizon
            block = ctx.blocks[index] if full is None else full.data[:, origin-c:origin+h].to(device)
            index += 1
            x = (block[None, :, :c] - ctx.center[:, None]) / ctx.scale[:, None]
            origin_tensor = torch.tensor([origin], device=device)
            model.match_variance = False
            pred, w = model(x, origin_tensor, ctx)
            model.match_variance = True
            base_pred, base_w = model(x, origin_tensor, ctx)
            model.match_variance = False
            assert pred.shape[2] == 16
            torch.testing.assert_close(w, base_w, atol=1.e-12, rtol=1.e-12)
            torch.testing.assert_close(w.sum(), w.new_tensor(1.), atol=1.e-12, rtol=1.e-12)
            a, b = pred[0].sum(0) / ctx.level, base_pred[0].sum(0) / ctx.level
            assert torch.equal(a == 0., b == 0.)
            assert (a >= 0.).all()
            assert ((a[:, None] - a[None])[b[:, None] - b[None] > 1.e-10] >= -1.e-10).all()
            mean_a, mean_b = w[0] @ a, w[0] @ b
            var_a, var_b = w[0] @ (a - mean_a).square(), w[0] @ (b - mean_b).square()
            for name, first, second in (("mean", mean_a, mean_b), ("variance", var_a, var_b)):
                torch.testing.assert_close(first, second, atol=1.e-10, rtol=1.e-9)
                moment_errors[name] = max(moment_errors[name], float((first - second).abs().max()))
            score, marginal = pair_scores(pred, block[:, c:].double(), w, ctx.scale, ctx.level)
            matched, _ = pair_scores(base_pred, block[:, c:].double(), w, ctx.scale, ctx.level)
            actual = (score, marginal, matched)
            reference = (row["score"], row["marginal"], row["same_mean_variance"])
            np.testing.assert_allclose(actual, reference, atol=1.e-7, rtol=2.e-5)
            max_score_error = max(max_score_error, max(abs(x-y) for x, y in zip(actual, reference)))

    result = {"dataset": dataset, "seed": seed, "scope": scope, "origins": index,
              "moment_max_abs_error": moment_errors, "score_max_abs_error": max_score_error,
              "first_evaluation_origin": min(origin_list), "last_labeled_training_index": max(original["train_dates"]) + ctx.horizon}
    if full is None:
        metric = evaluate(model, ctx, seed, np.arange(1, 20) / 20., 1000)
        for name, val in metric.items():
            np.testing.assert_allclose(val, original["released_metric"][name], atol=1.e-7, rtol=2.e-5)
        result["released_metric"] = metric
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(SPLITS))
    parser.add_argument("seed", type=int, choices=(8011, 8012, 8013))
    parser.add_argument("--scope", choices=("official", "development", "wide"), default="official")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = replay(args.dataset, args.seed, args.scope, args.device)
    body = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(body)
    print(body, end="")
