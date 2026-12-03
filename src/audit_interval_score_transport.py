"""Project an archived joint error law onto one path law using interval CRPS."""
import argparse
import json
from statistics import fmean

import torch

from audit_interval_covariance_transport import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_observed_innovation_transfer import rectify
from audit_quantile_cone_field import incoming
from audit_validation_shift_gain import validation_context
from stratified_transport import weighted_crps
from train_distribution_chart import ChartForecaster

ARMS = ("intervals", "location", "shape", "native", "marginal", "permuted", "flat")


def simplex(x):
    sorted_values = x.sort(descending=True).values
    ranks = torch.arange(1, len(x)+1, device=x.device, dtype=x.dtype)
    offset = ((sorted_values.cumsum(0) - 1.) / ranks).amax()
    return (x - offset).clamp_min(0.)


def projections(horizon, reference, mode):
    identity = torch.eye(horizon, dtype=reference.dtype, device=reference.device)
    if mode == "marginal":
        return identity, reference.new_full((horizon,), 1. / horizon)
    features, weights = [identity], [reference.new_full((horizon,), .65 / horizon)]
    starts = range(horizon)
    if mode == "permuted":
        # Deterministic interleaving preserves interval lengths and individual lead usage.
        order = list(starts)[::2] + list(starts)[1::2]
        identity = identity[order]
    for length in (horizon // 4, horizon // 2, 3 * horizon // 4):
        group = torch.stack([identity[t:t+length].mean(0)
                             for t in range(0, horizon-length+1, max(1, length//4))])
        features.append(group)
        weights.append(reference.new_full((len(group),), .35 / (3 * len(group))))
    return torch.cat(features), torch.cat(weights)


def posterior(paths, prior, targets, mass, mode):
    q, w = projections(paths.shape[1], prior, mode)
    x, y = paths @ q.T, targets @ q.T
    penalty = ((x[:, None] - y).abs() @ w) @ mass
    distance = (x[:, None] - x).abs() @ w
    # Distance is conditionally negative semidefinite. The ridge makes the fit unique.
    fraction = .65
    lower = (1. - fraction) * prior
    ridge = .08 * distance.mean().clamp_min(.004)
    bound = fraction**2 * distance.norm() + ridge
    p = prior
    z = p
    for i in range(45):
        guide = fraction * (penalty - distance @ (lower + fraction*z)) + ridge*(z-prior)
        step = simplex(z - guide / bound)
        z = step + i/(i+3.) * (step - p)
        p = step
    return lower + fraction * p


def forecast(query, archive, arm):
    x, p, _, mean, scale, state, evidence = query
    if arm == "native":
        return x, p
    states, observed, residuals = archive
    keys = torch.cat((states, observed*.60), 1)
    context = torch.cat((state, evidence*.60))
    gap = ((keys-context) / keys.std(0, unbiased=False).clamp_min(.15)).square().mean(1)
    w = .65 * (-.75 * gap).softmax(0) + .35 / len(keys)
    if arm == "flat":
        w = torch.full_like(w, 1. / len(w))
    target = (mean + scale * residuals).clamp_min(0.)
    location = mean if arm == "shape" else torch.lerp(mean, w @ target, .38)
    z = rectify(x, location, p, location - mean)
    if arm == "location":
        return z, p
    target = rectify(target, location, w, location - w @ target)
    width = scale.mean().clamp_min(.005)
    augmented = torch.cat((z, target)) / width
    mass = torch.cat((.42*p, .58*w))
    q = posterior(z/width, p, augmented, mass, arm)
    return rectify(z, location, q, location - q @ z), q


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
    output = {}
    for cut, origins in cuts.items():
        rows = []
        for date in origins:
            item = load(date)
            scores = {}
            for arm in ARMS:
                paths, p = forecast(item, archive, arm)
                assert (p >= 0.).all() and abs(p.sum()-1.) < 1.e-10
                scores[arm] = float(weighted_crps(paths[None,None], item[2][None,None], p[None]))
            rows.append(dict(origin=date, scores=scores))
        avg = {a: fmean(r["scores"][a] for r in rows) for a in ARMS}
        output[cut] = dict(rows=rows, means=avg)
    file = ROOT / f"archive-interval-score-transport-{dataset}-{seed}.json"
    file.write_text(json.dumps(dict(cuts=output, archive=dates), indent=2) + "\n")
    print(dataset, {c: {a: round(100*(1-x["means"]["intervals"]/x["means"][a]), 3)
                        for a in ARMS[1:]} for c, x in output.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(SPLITS))
    parser.add_argument("--seed", default=8011, type=int)
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
