"""Forecast interval errors with a covariance map in a local temporal frame."""
import argparse
import json
from statistics import fmean
from functools import lru_cache

import torch

from audit_mass_clock_forecast import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_observed_innovation_transfer import rectify
from audit_quantile_cone_field import incoming
from audit_validation_shift_gain import validation_context
from stratified_transport import weighted_crps
from train_distribution_chart import ChartForecaster

ARMS = ("joint", "mean", "shape", "native", "diagonal", "wrong_time", "uniform",
        "guarded", "guarded_mean", "guarded_shape")


@lru_cache(maxsize=16)
def interval_frame(horizon, device, dtype):
    eye = torch.eye(horizon, device=device, dtype=dtype)
    return torch.stack([part.sum(0) / len(part)**.5 for part in eye.tensor_split(4)], 1)


def root(a, inverse=False):
    # Fixed Newton-Schulz iterations avoid derivatives of eigenvectors of repeated roots.
    a = .5 * (a + a.T)
    magnitude = a.norm().clamp_min(1.e-10)
    eye = torch.eye(len(a), dtype=a.dtype, device=a.device)
    y, z = a / magnitude, eye
    for _ in range(16):
        step = .5 * (3. * eye - z @ y)
        y, z = y @ step, step @ z
    return z / magnitude.sqrt() if inverse else y * magnitude.sqrt()


def covariance(z, w):
    return (z * w[:, None]).T @ z


def forecast(query, bank, frame, arm, temperature=.75, strength=.35, centering=.35):
    value, p, _, mean, scale, state, evidence = query
    if arm == "native":
        return value
    states, observations, residuals = bank
    context = torch.cat((states, observations * .65), 1)
    query_context = torch.cat((state, evidence * .65))
    distance = ((context - query_context) / context.std(0, unbiased=False).clamp_min(.15)).square().mean(1)
    w = .65 * (-distance * temperature).softmax(0) + .35 / len(states)
    if arm == "uniform":
        w = torch.full_like(w, 1. / len(w))
    guarded = arm.startswith("guarded")
    if arm == "wrong_time":
        residuals = residuals.roll(residuals.shape[1] // 3, 1)
    native = (value - mean) / scale
    target_mean = w @ residuals
    native_coords = native @ frame
    target_coords = (residuals - target_mean) @ frame
    src = covariance(native_coords, p)
    intended = covariance(target_coords, w)
    if arm == "diagonal" or guarded:
        diagonal_variance = (w @ (residuals - target_mean).square()).clamp_min(.01)
        reference = frame.T @ (diagonal_variance[:, None] * frame)
        if guarded:
            second_moment = target_coords[:, :, None] * target_coords[:, None, :]
            error = (w.square()[:, None, None] * (second_moment - intended).square()).sum(0)
            signal = (intended - reference).square().sum()
            reliability = signal / (signal + 2. * error.sum() + 1.e-8)
            intended = reference.lerp(intended, reliability)
            if arm != "guarded":
                arm = arm.removeprefix("guarded_")
        else:
            intended = reference
    regularizer = .12 * torch.eye(frame.shape[1], device=frame.device, dtype=frame.dtype)
    src = src + regularizer
    dst = (1. - strength) * src + strength * (intended + regularizer)
    a = root(src)
    ai = root(src, inverse=True)
    transport = ai @ root(a @ dst @ a) @ ai
    desired = mean if arm == "shape" else (mean + centering * target_mean * scale).clamp_min(0.)
    corrected = value if arm == "mean" else value + ((native_coords @ transport - native_coords) @ frame.T) * scale
    return rectify(corrected, desired, p, desired - p @ corrected)


@torch.inference_mode()
def run(dataset, seed, device):
    first, later = load_pair(dataset)
    fit = create_history(dataset, device, SPLITS[dataset], CHART, "timepre")
    full = create_history(dataset, "cpu", 0, CHART, "timepre")
    c, h = fit.context, fit.horizon
    stop = min(full.data.shape[-1], min(full.test_origins))
    assert fit.start == full.start
    dates = sorted(set(validation_context(first).test_origins + first.test_origins))
    assert int(fit.archive[-1]) + h <= min(dates) and max(dates) + h <= min(later.test_origins)
    cuts = {"later": later.test_origins, "fresh": list(range(max(later.test_origins) + h, stop - h + 1, h))}
    checkpoint = ROOT / f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not checkpoint.exists():
        checkpoint = ROOT / f"archive-deletion-{dataset}-{seed}-untreated.pt"
    base = create_model(len(fit.scale), h, CHART).to(device).eval()
    base.configure_transport("archive-translate")
    base.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    model = ChartForecaster(base, "native", 16).eval()
    def load(date):
        return incoming(model, fit, full.data[:, date-c:date+h].to(device), date)
    def entries(row):
        _, _, y, m, s, state, evidence = row
        return state, evidence, ((y - m) / s).clamp(-5., 5.)
    archive = tuple(torch.stack(rows) for rows in zip(*(entries(load(date)) for date in dates), strict=True))
    frame = interval_frame(h, torch.device(device), archive[-1].dtype)
    output = {}
    for cut, origins in cuts.items():
        rows = []
        for date in origins:
            row = load(date)
            p, y = row[1:3]
            scores = {arm: float(weighted_crps(forecast(row, archive, frame, arm)[None, None],
                                               y[None, None], p[None])) for arm in ARMS}
            rows.append(dict(origin=date, scores=scores))
        avg = {a: fmean(r["scores"][a] for r in rows) for a in ARMS}
        output[cut] = dict(rows=rows, means=avg)
    file = ROOT / f"archive-interval-covariance-estimation-{dataset}-{seed}.json"
    file.write_text(json.dumps(dict(cuts=output, archive=dates), indent=2) + "\n")
    print(dataset, {c: {a: round(100 * (1 - x["means"]["joint"] / x["means"][a]), 3)
                        for a in ARMS if a != "joint"} for c, x in output.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(SPLITS))
    parser.add_argument("--seed", default=8011, type=int)
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
