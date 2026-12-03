"""Single-model forecast with rank-aligned, mean-preserving scenario projection."""
import argparse
import json

import torch
from torch import nn

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history
from evaluate_official_distribution_chart import backbone_for
from score_constrained_path_law import compact_forecast
from train_distribution_chart import extract_forecast
from train_observed_innovation_transport import UncertaintyForecaster


class MeanPreservingForecast(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, inputs, origin, context):
        paths, p = compact_forecast(self.base, inputs, origin, context, "mean-recenter")
        return paths[None], p[None]


def load(dataset, seed, device):
    context = create_history(dataset, device, 0, CHART, "timepre")
    stem = ROOT / f"archive-score-path-mean-recenter-uncertainty-official-{dataset}-{seed}-native.pt"
    artifact = torch.load(stem, weights_only=True, map_location=device)
    weights = artifact["state"]
    assert artifact["arm"] == "native" and max(artifact["calibration"]) + context.horizon <= min(context.test_origins)
    base = backbone_for(context, weights, "base.archive_shift_gain")
    model = MeanPreservingForecast(base).eval()
    model.load_state_dict({key: value for key, value in weights.items() if key.startswith("base.")})
    return model, context, artifact


@torch.inference_mode()
def verify(dataset, seed, device):
    model, context, fit = load(dataset, seed, device)
    old = UncertaintyForecaster(model.base, "native", "mean-recenter").to(device).eval()
    old.load_state_dict(fit["state"])
    c, h = context.context, context.horizon
    rows = []
    for k in sorted({0, len(context.blocks)//2, len(context.blocks)-1}):
        block = context.blocks[k]
        origin = context.test_origins[k]
        raw = block[:, :c]
        x = (raw[None] - context.center[:,None]) / context.scale[:,None]
        pos = torch.tensor([origin], device=device)
        paths, p = model(x, pos, context)
        other, q = old.scenarios(x, pos, context, raw[:, -h:], ())
        assert paths.shape[2] == 16
        assert (paths >= 0.).all()
        torch.testing.assert_close(paths[0], other, atol=1.e-7, rtol=1.e-6)
        torch.testing.assert_close(p[0], q, atol=1.e-12, rtol=1.e-10)
        dense, w = extract_forecast(model.base, x, pos, context)
        actual_mean = p[0] @ paths[0].sum(0, dtype=torch.double)
        expected_mean = w @ dense.sum(0, dtype=torch.double)
        torch.testing.assert_close(actual_mean, expected_mean, atol=1.e-5, rtol=1.e-7)
        rows.append(dict(origin=origin,largest_mean_error=float((actual_mean-expected_mean).abs().max())))
    file = ROOT / f"standalone-mean-preserving-verification-{dataset}-{seed}.json"
    file.write_text(json.dumps(dict(origins=rows), indent=2) + "\n")
    print(dataset, seed, len(rows), "same predictions and model means", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(SPLITS))
    parser.add_argument("--seed", type=int, default=8011)
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    verify(**vars(parser.parse_args()))
