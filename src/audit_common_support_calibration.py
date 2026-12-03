"""Validation-only dispersion calibration for the frozen CommonSupport law."""
import json

import numpy as np
import torch

from common_support_law import CommonSupportLaw
from independent_innovation_law import HERE, benchmark, spec, streamed, CHART, patch
from run_common_support_paper import ORDER, SEEDS, Trial, verify_sources


LEVELS = (0.50, 0.80, 0.90, 0.95)


def rescale(paths, factor):
    center = paths.mean(dim=2, keepdim=True)
    return (center + factor * (paths - center)).clamp_min(0)


def interval_statistics(paths, truth, channel_scale):
    normalized_paths = paths / channel_scale[None, :, None, None]
    normalized_truth = truth / channel_scale[None, :, None]
    coverage, width, interval_scores = {}, {}, []
    for nominal in LEVELS:
        alpha = 1 - nominal
        lower = torch.quantile(normalized_paths, alpha / 2, dim=2)
        upper = torch.quantile(normalized_paths, 1 - alpha / 2, dim=2)
        inside = ((normalized_truth >= lower) & (normalized_truth <= upper)).float().mean()
        span = (upper - lower).mean()
        score = span + 2 / alpha * (lower - normalized_truth).clamp_min(0) \
                     + 2 / alpha * (normalized_truth - upper).clamp_min(0)
        coverage[str(nominal)] = float(inside)
        width[str(nominal)] = float(span)
        interval_scores.append((alpha / 2) * score.mean())
    median = torch.quantile(normalized_paths, 0.5, dim=2)
    wis = (0.5 * (median - normalized_truth).abs().mean() + sum(interval_scores)) / (len(LEVELS) + 0.5)

    particles = normalized_paths.permute(0, 2, 1, 3)
    first = (particles - normalized_truth[:, None]).abs().mean()
    pair = (particles[:, :, None] - particles[:, None]).abs().mean()
    marginal_crps = first - 0.5 * pair
    flat_particles = particles.flatten(2)
    flat_truth = normalized_truth.flatten(1)[:, None]
    dimension = flat_particles.shape[-1]
    energy = (torch.cdist(flat_particles, flat_truth).mean()
              - 0.5 * torch.cdist(flat_particles, flat_particles).mean()) / dimension**0.5
    aggregate_particles = paths.sum(1)
    aggregate_truth = truth.sum(1)
    aggregate_scale = aggregate_truth.abs().mean().clamp_min(1e-8)
    aggregate_particles = aggregate_particles / aggregate_scale
    aggregate_truth = aggregate_truth / aggregate_scale
    aggregate_first = (aggregate_particles - aggregate_truth[:, None]).abs().mean()
    aggregate_pair = (aggregate_particles[:, :, None] - aggregate_particles[:, None]).abs().mean()
    return {
        "coverage": coverage,
        "width": width,
        "calibration_error": float(np.mean([abs(coverage[str(level)] - level) for level in LEVELS])),
        "wis": float(wis),
        "marginal_crps": float(marginal_crps),
        "energy": float(energy),
        "aggregate_crps": float(aggregate_first - 0.5 * aggregate_pair),
    }


@torch.inference_mode()
def forecasts(dataset, seed, device):
    with patch.object(benchmark, "timepre_protocol", side_effect=spec), \
         patch("extended_transport_protocol.load_data", side_effect=streamed):
        context = benchmark.create_history(dataset, device, 0, CHART, "timepre")
    model = CommonSupportLaw(len(context.scale), context.horizon, CHART, "full").to(device).eval()
    model.load_state_dict(torch.load(Trial(dataset, "full", seed, 0).path.with_suffix(".pt"),
                                     weights_only=True, map_location=device))
    c, h = context.context, context.horizon
    validation = context.validation_starts
    if validation is None:
        validation = torch.arange(context.end - c, context.data.shape[-1] - c - h + 1,
                                  h, device=context.device)
    validation_paths, validation_truth = [], []
    for starts in validation.split(1):
        x, y = context.batch(starts)
        paths, _ = model(x, starts + c, context)
        validation_paths.append(paths)
        validation_truth.append(y)
    validation_paths = torch.cat(validation_paths)
    validation_truth = torch.cat(validation_truth)

    test_paths, test_truth = [], []
    fixed_origin = int(min(context.test_origins))
    for block in context.blocks:
        x = (block[None, :, :c] - context.center[:, None]) / context.scale[:, None]
        paths, _ = model(x, torch.as_tensor([fixed_origin], device=device), context)
        test_paths.append(paths)
        test_truth.append(block[None, :, c:])
    return context, validation_paths, validation_truth, torch.cat(test_paths), torch.cat(test_truth)


@torch.inference_mode()
def evaluate(dataset, seed, device):
    context, validation_paths, validation_truth, test_paths, test_truth = forecasts(dataset, seed, device)
    grid = torch.linspace(0.60, 3.50, 59, device=device)
    validation_wis = []
    for factor in grid:
        metrics = interval_statistics(rescale(validation_paths, factor), validation_truth, context.scale)
        validation_wis.append(metrics["wis"])
    best = int(np.argmin(validation_wis))
    factor = float(grid[best])
    return {
        "dataset": dataset,
        "seed": seed,
        "validation_origins": len(validation_paths),
        "factor": factor,
        "validation_wis": float(validation_wis[best]),
        "uncalibrated": interval_statistics(test_paths, test_truth, context.scale),
        "calibrated": interval_statistics(rescale(test_paths, factor), test_truth, context.scale),
    }


def aggregate(records):
    report = {}
    for dataset in ORDER:
        selected = [row for row in records if row["dataset"] == dataset]
        report[dataset] = {
            "factor_mean": float(np.mean([row["factor"] for row in selected])),
            "factor_std": float(np.std([row["factor"] for row in selected], ddof=1)),
        }
        for state in ("uncalibrated", "calibrated"):
            metrics = {}
            for name in ("calibration_error", "wis", "marginal_crps", "energy", "aggregate_crps"):
                values = [row[state][name] for row in selected]
                metrics[name] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
            metrics["coverage"] = {
                str(level): float(np.mean([row[state]["coverage"][str(level)] for row in selected]))
                for level in LEVELS
            }
            metrics["width"] = {
                str(level): float(np.mean([row[state]["width"][str(level)] for row in selected]))
                for level in LEVELS
            }
            report[dataset][state] = metrics
    return report


def main():
    verify_sources()
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = []
    for dataset in ORDER:
        for seed in SEEDS:
            row = evaluate(dataset, seed, device)
            records.append(row)
            print(dataset, seed, row["factor"], flush=True)
    destination = HERE / "common-support-calibration.json"
    destination.write_text(json.dumps({"records": records, "summary": aggregate(records)}, indent=2) + "\n")
    print(destination, flush=True)


if __name__ == "__main__":
    main()
