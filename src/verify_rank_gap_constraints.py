"""Verify the equal-moment intervention on the paired original test origins."""
import argparse
import json

import torch

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history
from evaluate_official_distribution_chart import backbone_for
from train_rank_gap_forecast import RankGapForecast
from train_distribution_chart import extract_forecast
from stratified_transport import weighted_crps


def cdf_loss(points, weights, source, source_weights):
    def spread(q, w):
        sorted_q, order = q.sort(dim=0)
        mass = w[order]
        return (mass * (2. * mass.cumsum(0) - mass - 1.) * sorted_q).sum(0)
    delta = (points[:, None] - source[None]).abs()
    cross = (delta * weights[:, None, None] * source_weights[None, :, None]).sum((0, 1))
    return cross - spread(points, weights) - spread(source, source_weights)


@torch.inference_mode()
def run(dataset, seed, device, arm, protocol, development, verify_credibility):
    scope = "development" if development else "official"
    ctx = create_history(dataset, device, SPLITS[dataset] if development else 0, CHART, "timepre")
    prefix=f"{protocol}-" if protocol else ""
    case = ROOT / f"rank-gap-{prefix}{arm}-{scope}-{dataset}-{seed}"
    stored = torch.load(case.with_suffix(".pt"), weights_only=True, map_location=device)
    if development:
        evidence = json.loads(case.with_suffix(".json").read_text())
        origins = [row["origin"] for cut in evidence["cuts"].values() for row in cut]
        full = create_history(dataset, "cpu", 0, CHART, "timepre")
        assert full.start == ctx.start
        blocks = (full.data[:, origin-ctx.context:origin+ctx.horizon].to(device) for origin in origins)
    else:
        origins, blocks = ctx.test_origins, ctx.blocks
    assert max(stored["calibration"]) + ctx.horizon <= min(origins)
    base=backbone_for(ctx,stored["state"],"base.archive_shift_gain")
    model = RankGapForecast(base, arm, use_incumbent_anchor=stored.get("incumbent_anchor", False))
    model = model.to(device).eval()
    model.gain=stored.get("gain",1.)
    model.load_state_dict(stored["state"])
    if model.rank_feedback:
        assert int(model.feedback_origins.max()) + ctx.horizon <= min(origins)
    errors=[]
    cdf_divergence = []
    credibility_scores = []
    for position, row in zip(origins,blocks,strict=True):
        x=(row[None,:,:ctx.context]-ctx.center[:,None])/ctx.scale[:,None]
        origin=torch.tensor([position],device=device)
        model.match_variance=False
        pred,w=model(x,origin,ctx)
        model.match_variance=True
        matched,q=model(x,origin,ctx)
        pred,matched=pred[0].sum(0)/ctx.level,matched[0].sum(0)/ctx.level
        if arm in ("support","resolution","innovation","joint","cdf","localized","feedback","density","posterior","coherent","multiscale","score-projection","adaptive-feedback","fixed-feedback","aging-feedback","aging-smooth","aging-consensus"):
            assert torch.equal(pred==0.,matched==0.)
            initial_order = matched[:, None] - matched[None]
            adjusted_order = pred[:, None] - pred[None]
            assert (adjusted_order[initial_order > 1.e-10] >= -1.e-10).all()
            assert (pred >= 0.).all()
        torch.testing.assert_close(w,q,atol=1.e-12,rtol=1.e-12)
        first=w[0]@pred
        variance=w[0]@(pred-first).square()
        second=q[0]@matched
        measured=q[0]@(matched-second).square()
        torch.testing.assert_close(first,second,atol=1.e-8,rtol=1.e-7)
        torch.testing.assert_close(variance,measured,atol=1.e-8,rtol=1.e-5)
        errors.append(float((variance-measured).abs().max()))
        if verify_credibility and model.adaptive_feedback:
            model.match_variance = False
            model.credibility_override = .5
            control, control_mass = model(x, origin, ctx)
            model.credibility_override = None
            control = control.sum(1, dtype=torch.double) / ctx.level
            truth = row[:, ctx.context:].sum(0, dtype=torch.double)[None, None] / ctx.level
            a = weighted_crps(pred[None, None], truth, w)
            b = weighted_crps(control[:, None], truth, control_mass)
            credibility_scores.append((float(a), float(b)))
        if arm == "cdf":
            dense, p = extract_forecast(base, x, origin, ctx)
            source = dense.sum(0, dtype=torch.double) / ctx.level
            before = cdf_loss(matched, q[0], source, p)
            after = cdf_loss(pred, w[0], source, p)
            assert (after <= before + 1.e-9).all()
            cdf_divergence.append((float(before.sum()), float(after.sum())))
    if credibility_scores:
        candidate, fixed = map(sum, zip(*credibility_scores))
        print(dataset, seed, "learned versus fixed credibility", 1. - candidate / max(fixed, 1.e-12))
    if cdf_divergence:
        before, after = map(sum, zip(*cdf_divergence))
        print(dataset, seed, "relative CDF divergence reduction", 1. - after / max(before, 1.e-12))
    print(dataset,seed,len(errors),max(errors),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--arm",choices=("shape","orthogonal","spherical","support","resolution","innovation","joint","cdf","localized","feedback","density","posterior","coherent","multiscale","score-projection","adaptive-feedback","fixed-feedback","aging-feedback","aging-smooth","aging-consensus"),default="shape")
    parser.add_argument("--protocol",choices=("","dense","trust","gate","guard","consensus"),default="")
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--development",action="store_true")
    parser.add_argument("--verify-credibility",action="store_true")
    parser.add_argument("--device",default="cuda")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
