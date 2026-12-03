import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, "/root/autodl-tmp/rank-consensus-audit-v1")
from wiki_loader import streamed
from decompose import metric

from audit_balanced_phase_oracle import CHART, ROOT, create_history
from conditional_rank_feedback import rank_key
from evaluate_official_distribution_chart import backbone_for
from fixed_path_budget import transport_budget
from train_distribution_chart import extract_forecast

HERE = Path(__file__).parent
RADII = (0., .03, .08, .16, .32)
METHODS = ("fixed_skew", "quantile_shift", "pooled_score", "conditional_score",
           "smooth_pooled", "smooth_conditional", "low_rank_conditional")
SPECS = ("native", "budget16")


def dot(weights, values):
    return (weights * values).sum(0)


def retract(atoms, weights, direction, radius):
    active = atoms > 0
    mass = dot(weights, active).clamp_min(1.e-14)
    center = dot(weights, atoms) / mass
    centered = torch.where(active, atoms - center, 0.)
    square = dot(weights, centered.square())
    direction = torch.where(active, direction, 0.)
    direction = torch.where(active, direction - dot(weights, direction) / mass, 0.)
    direction = direction - centered * (dot(weights, centered * direction) / square.clamp_min(1.e-14))
    norm = dot(weights, direction.square()).clamp_min(1.e-28).sqrt()
    shift = direction * (radius * square.clamp_min(1.e-14).sqrt() / norm)
    gaps = atoms.diff(dim=0)
    changes = shift.diff(dim=0)
    limits = torch.where(changes < 0, gaps / (-changes).clamp_min(1.e-28), torch.inf)
    zeros = torch.where(shift < 0, atoms / (-shift).clamp_min(1.e-28), torch.inf)
    step = torch.minimum(limits.amin(0), zeros.amin(0)).mul(.99).clamp(0, 1)
    shift = shift * step
    length = (1 + dot(weights, shift.square()) / square.clamp_min(1.e-14)).sqrt()
    candidate = torch.where(active, center + (centered + shift) / length, 0.)
    return torch.where((square > 1.e-14) & (norm > 1.e-12) & (step > 0), candidate, atoms)


def score(atoms, w, y):
    rank = w.cumsum(0) - .5 * w
    return (w * ((atoms - y).abs() - atoms * (2 * rank - 1))).sum(0).mean()


def forecast(ctx, base, block, origin):
    c = ctx.context
    x = (block[None, :, :c] - ctx.center[:, None]) / ctx.scale[:, None]
    paths, weights = extract_forecast(base, x, torch.tensor([origin], device=x.device), ctx)
    plain = {}
    for spec in SPECS:
        p, w = (paths, weights) if spec == "native" else transport_budget(paths, weights, 16)
        aggregate = p.sum(0, dtype=torch.float64) / ctx.level
        values, order = aggregate.sort(dim=0, stable=True)
        masses = w[order]
        mean = w @ aggregate
        scale = (dot(masses, (values - mean).square()).clamp_min(1.e-12)).sqrt()
        plain[spec] = (values, masses, order, w, mean, scale)
    recent = block[:, c-ctx.horizon:c].sum(0, dtype=torch.float64) / ctx.level
    y = block[:, c:].sum(0, dtype=torch.float64) / ctx.level
    return origin, rank_key(recent), plain, y


def history_arrays(data, spec):
    keys, errors = [], []
    for _, key, forecasts, y in data:
        _, _, _, _, mu, sd = forecasts[spec]
        keys.append(key)
        errors.append(((y-mu)/sd).clamp(-10, 10))
    return torch.stack(keys), torch.stack(errors)


def predict_directions(key, forecast, keys, errors):
    atoms, weights, _, _, mean, scale = forecast
    standardized = ((atoms - mean) / scale).clamp(-10, 10)
    rank = weights.cumsum(0) - .5 * weights
    loc = keys.mean(0)
    sd = keys.std(0, unbiased=False).clamp_min(.025)
    design = ((keys-loc)/sd).clamp(-3, 3)
    query = ((key-loc)/sd).clamp(-3, 3)
    ridge = .5 * len(keys) * torch.eye(keys.shape[1], dtype=keys.dtype, device=keys.device)
    ux = design @ torch.linalg.solve(design.T @ design + ridge, query)
    ux = ux - ux.mean()
    cdf = ((standardized[None] - errors[:, None]) / .2).sigmoid()
    pooled = cdf.mean(0)
    conditional = (pooled + (cdf * ux[:, None, None]).sum(0)).clamp(0, 1)
    sample = errors.flatten().sort().values
    index = ((len(sample)-1) * rank).round().long()
    # Share CDF information across leads on the common standardized scale.
    # Lead pooling also leaves one shared forecast origin as the unit of evidence.
    distances = torch.arange(errors.shape[1], device=errors.device)
    proximity = (1.-(distances[:,None]-distances[None]).abs() / max(len(distances), 1))
    proximity = proximity / proximity.sum(1, keepdim=True)
    local_by_origin = (((standardized[None, :, :, None] - errors[:, None, None, :])/.2)
                       .sigmoid() * proximity).sum(-1)
    pooled_cdf = local_by_origin.mean(0)
    correction = (local_by_origin*ux[:,None,None]).sum(0)
    shared = 2*(rank-(.2*pooled + .8*pooled_cdf))
    learned = 2*(rank-(.2*conditional + .8*(pooled_cdf+correction).clamp(0, 1)))
    # Regress only the estimated gradient on stable rank modes. The moment
    # projection still acts on the actual weighted geometry of each forecast.
    z = standardized.clamp(-3, 3)
    modes = torch.stack((torch.ones_like(z), z, z.square(), z.pow(3)), dim=-1).transpose(0,1)
    a_weight = weights.T[...,None]
    gram = modes.transpose(1,2) @ (modes*a_weight)
    fix = .03*torch.eye(4, dtype=z.dtype, device=z.device)
    coefficients = torch.linalg.solve(gram+fix, modes.transpose(1,2) @ (learned.T[...,None]*a_weight))
    low_rank = (modes @ coefficients).squeeze(-1).T
    return dict(fixed_skew=standardized.square(), quantile_shift=sample[index]-standardized,
                pooled_score=2*(rank-pooled), conditional_score=2*(rank-conditional),
                smooth_pooled=shared, smooth_conditional=learned, low_rank_conditional=low_rank)


def fit_radii(items, spec, horizon):
    # Nonoverlapping validation windows and strictly matured training labels.
    mid = len(items)//2
    val = []
    for row in items[mid:]:
        if not val or row[0] >= val[-1][0] + horizon:
            val.append(row)
    totals = {name: {r: 0. for r in RADII} for name in METHODS}
    used = []
    for origin, key, forecasts, truth in val:
        train = [r for r in items[:mid] if r[0]+horizon <= origin]
        if len(train) < 4:
            continue
        used.append(origin)
        state, errors = history_arrays(train, spec)
        base, w, *_ = forecasts[spec]
        for name, direction in predict_directions(key, forecasts[spec], state, errors).items():
            for radius in RADII:
                totals[name][radius] += float(score(retract(base, w, direction, radius), w, truth))
    chosen = {name: min(RADII, key=lambda r: (cost[r], r)) for name, cost in totals.items()}
    return chosen, used, totals


@torch.inference_mode()
def run(dataset, seed, ctx, device):
    stem = f"archive-score-path-mean-recenter-uncertainty-official-{dataset}-{seed}-native"
    artifact = torch.load(ROOT / f"{stem}.pt", map_location=device, weights_only=True)
    base = backbone_for(ctx, artifact["state"], "base.archive_shift_gain").eval()
    base.load_state_dict({n.removeprefix("base."): t for n,t in artifact["state"].items() if n.startswith("base.")})
    locked = json.loads((ROOT / f"rank-gap-consensus-aging-consensus-official-{dataset}-{seed}.json").read_text())
    h, c = ctx.horizon, ctx.context
    dates = locked["train_dates"]
    assert max(dates) + h <= min(ctx.test_origins)
    caches = [forecast(ctx, base, ctx.data[:, i-c:i+h], i) for i in dates]
    test = [forecast(ctx, base, block, i) for block, i in zip(ctx.blocks, ctx.test_origins, strict=True)]
    targets = [row[3].cpu().numpy() for row in test]
    normalization = np.abs(np.stack(targets)).mean()
    results = {}
    for spec in SPECS:
        radii, validation, risk = fit_radii(caches, spec, h)
        archive, errors = history_arrays(caches, spec)
        results[spec] = dict(radii=radii, validation_origins=validation, validation_loss=risk, methods={})
        for method in ("none", *METHODS):
            rows, per_origin = [], []
            for origin, key, forecasts, truth in test:
                values, weights, order, path_weights, mu, sd = forecasts[spec]
                updated = values
                if method != "none":
                    direction = predict_directions(key, forecasts[spec], archive, errors)[method]
                    updated = retract(values, weights, direction, radii[method])
                assert torch.equal(values == 0, updated == 0)
                assert bool((updated.diff(dim=0) >= -1.e-10).all())
                torch.testing.assert_close(dot(weights, updated), mu, atol=1.e-10, rtol=1.e-9)
                torch.testing.assert_close(dot(weights, (updated-mu).square()),
                                           dot(weights, (values-mu).square()), atol=1.e-10, rtol=1.e-9)
                paths = torch.empty_like(values).scatter(0, order, updated)
                rows.append((paths.cpu().numpy(), path_weights.cpu().numpy()))
                per_origin.append(float(score(updated, weights, truth)))
            results[spec]["methods"][method] = dict(
                exact=float(np.mean(per_origin)/normalization), official=metric(rows, targets, seed),
                per_origin_exact=per_origin,
            )
    return dict(dataset=dataset, seed=seed, test_origins=list(ctx.test_origins), results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("seeds", nargs="+", type=int)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    with patch("extended_transport_protocol.load_data", side_effect=streamed):
        ctx = create_history(args.dataset, args.device, 0, CHART, "timepre")
    for seed in args.seeds:
        result = run(args.dataset, seed, ctx, args.device)
        dest = HERE / f"{args.dataset}-{seed}.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(dest)
        for spec, data in result["results"].items():
            print(args.dataset, seed, spec, data["radii"],
                  {name: row["official"] for name, row in data["methods"].items()}, flush=True)
