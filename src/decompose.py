import argparse
import json
from pathlib import Path

import numpy as np
import torch
from unittest.mock import patch

import train_rank_gap_forecast as decoder

from audit_balanced_phase_oracle import CHART, ROOT, create_history
from evaluate_official_distribution_chart import backbone_for
from fixed_path_budget import transport_budget
from stratified_transport import weighted_crps
from train_distribution_chart import extract_forecast
from train_rank_gap_forecast import RankGapForecast

BUDGETS = (8, 16, 32, 64, 128)


def metric(rows, truths, seed):
    targets = np.stack(truths)
    levels = np.arange(1, 20) / 20
    ranks = np.round(999 * levels).astype(int)
    rng = np.random.default_rng(seed + 882)
    numerator = 0.
    for _ in range(200):
        drawn = np.stack([rng.choice(atoms, 1000, p=mass / mass.sum(), axis=0)
                          for atoms, mass in rows])
        errors = targets[:, None] - np.sort(drawn, axis=1)[:, ranks]
        losses = np.maximum(levels[None, :, None] * errors, (levels[None, :, None]-1) * errors)
        numerator += 2 * losses.mean(1).sum()
    return float(numerator / (200 * abs(targets).sum()))


@torch.inference_mode()
def run(dataset, seed, device):
    from wiki_loader import streamed
    with patch("extended_transport_protocol.load_data", side_effect=streamed):
        ctx = create_history(dataset, device, 0, CHART, "timepre")
    key = f"rank-gap-consensus-aging-consensus-official-{dataset}-{seed}"
    saved = torch.load(ROOT / f"{key}.pt", weights_only=True, map_location=device)
    reference = json.loads((ROOT / f"{key}.json").read_text())
    assert list(ctx.test_origins) == [row["origin"] for row in reference["cuts"]["test"]]
    assert max(reference["train_dates"]) + ctx.horizon <= min(ctx.test_origins)
    base = backbone_for(ctx, saved["state"], "base.archive_shift_gain")
    model = RankGapForecast(base, saved["arm"], use_incumbent_anchor=saved["incumbent_anchor"]).to(device).eval()
    model.gain = saved["gain"]
    model.load_state_dict(saved["state"])
    exact, sampled, truths, origins = {}, {}, [], []
    c = ctx.context
    for i, (block, origin) in enumerate(zip(ctx.blocks, ctx.test_origins)):
        x = (block[None, :, :c] - ctx.center[:, None]) / ctx.scale[:, None]
        at = torch.tensor([origin], device=device)
        truth = block[:, c:].double()
        target = truth.sum(0)
        truths.append(target.cpu().numpy())
        dense, p = extract_forecast(base, x, at, ctx)
        per_origin = {"origin": origin, "dense_atoms": len(p), "variants": {}}

        def record(name, paths, mass):
            atoms = paths.sum(0, dtype=torch.double)
            score = weighted_crps(atoms[None, None], target[None, None], mass[None])
            exact.setdefault(name, []).append(float(score))
            mu = mass @ atoms
            var = (mass @ (atoms - mu).square()).mean()
            row = {"effective_atoms": len(mass), "exact_crps": float(score), "mean_variance": float(var)}
            if name in ("dense", "budget16", "anchor", "full"):
                sampled.setdefault(name, []).append((atoms.cpu().numpy(), mass.cpu().numpy()))
                per_chunk = []
                for forecast, actual, scale in zip(paths.split(32), truth.split(32), ctx.scale.split(32)):
                    marginal = weighted_crps((forecast / scale[:, None, None])[None],
                                             (actual / scale[:, None])[None], mass[None])
                    per_chunk.append(float(marginal) * len(scale))
                row["scaled_marginal_crps"] = sum(per_chunk) / len(ctx.scale)
            per_origin["variants"][name] = row

        record("dense", dense, p)
        for budget in BUDGETS:
            record(f"budget{budget}", *transport_budget(dense, p, budget))
        with patch.object(decoder, "extract_forecast", return_value=(dense, p)):
            model.match_variance = True
            paths, probs = model(x, at, ctx)
            record("anchor", paths[0], probs[0])
            model.match_variance = False
            paths, probs = model(x, at, ctx)
            record("full", paths[0], probs[0])
            assert bool((model.feedback_origins + ctx.horizon <= origin).all())
            outcomes = model.feedback_values
            predict = decoder.predict_rank_feedback

            def intervention(key, origin, horizon, keys, outcomes, origins, mass, **kwargs):
                selected_keys = key.expand_as(keys) if control == "no_state_distance" else keys
                return predict(key, origin, horizon, selected_keys, replacement, origins, mass, **kwargs)

            generator = np.random.default_rng(115 + seed)
            controls = {"zero_archive": torch.zeros_like(outcomes), "reversed": -outcomes,
                        "no_state_distance": outcomes}
            for repeat in range(5):
                index = torch.as_tensor(generator.permutation(len(outcomes)), device=outcomes.device)
                controls[f"shuffle{repeat}"] = outcomes[index]
            for control, replacement in controls.items():
                with patch.object(decoder, "predict_rank_feedback", side_effect=intervention):
                    paths, probs = model(x, at, ctx)
                record(control, paths[0], probs[0])
        old = reference["cuts"]["test"][i]
        for stage, field in (("full", "score"), ("anchor", "same_mean_variance")):
            np.testing.assert_allclose(exact[stage][-1] / float(ctx.level), old[field], atol=1e-7, rtol=2e-5)
        origins.append(per_origin)
    denominator = float(np.abs(np.stack(truths)).mean())
    approximate = {stage: metric(rows, truths, seed) for stage, rows in sampled.items()}
    np.testing.assert_allclose(approximate["full"], reference["released_metric"]["iid1000"], atol=1e-7, rtol=2e-5)
    return {"dataset": dataset, "seed": seed, "exact": {stage: float(np.mean(values) / denominator)
            for stage, values in exact.items()}, "approximate": approximate, "origins": origins}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("seed", type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.dataset, args.seed, args.device)
    dest = Path(__file__).with_name(f"{args.dataset}-{args.seed}.json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(dest)
    print(args.dataset, args.seed, result["exact"], result["approximate"], flush=True)
