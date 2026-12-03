"""Continuous principal-angle control for bilateral innovation transport."""
import json
import math
from types import SimpleNamespace

import torch

from common_support_law import CommonSupportLaw
from common_support_reviewer_controls import ReviewerControlLaw
from common_support_validation import SupportControl
from independent_innovation_law import HERE


def score(forecast, truth):
    first = (forecast[:, :, None] - truth[:, None]).abs().mean()
    pair = (forecast[:, :, None] - forecast[:, None]).abs().mean()
    samples = forecast.flatten(2)
    targets = truth.flatten(2)
    horizon = samples.shape[-1]
    energy = (torch.cdist(samples, targets).mean() - 0.5 * torch.cdist(samples, samples).mean()) / math.sqrt(horizon)
    return {"crps": float(first - 0.5 * pair), "energy": float(energy)}


def construction(horizon, angle, noise, seed):
    generator = torch.Generator().manual_seed(seed)
    time = 2 * math.pi * torch.arange(horizon, dtype=torch.double) / horizon
    u = torch.sin(time)
    v = torch.cos(3 * time)
    u = u / u.norm()
    v = v - (v @ u) * u
    v = v / v.norm()
    theta = math.radians(angle)
    donor_direction = math.cos(theta) * u + math.sin(theta) * v
    batch, particles, channels = 48, 16, 1
    query = u.expand(batch, channels, horizon).clone()
    old = donor_direction.expand(batch, particles, channels, horizon).clone()
    grid = torch.linspace(-1, 1, particles, dtype=torch.double)
    reference = 0.14 * grid[None, :, None, None].expand(batch, particles, channels, horizon)
    amplitude = (0.75 + 0.12 * torch.randn(batch, 1, 1, 1, generator=generator, dtype=torch.double))
    donor = reference + amplitude * (1 + 0.2 * grid[None, :, None, None]) * donor_direction
    # The required query-frame motion is held fixed while donor support rotates.
    # This isolates the loss of reusable historical direction from a change in
    # target difficulty.
    expected = reference + 0.65 * amplitude * (1 + 0.2 * grid[None, :, None, None]) * u
    chosen = torch.randint(0, particles, (batch, 384, 1, 1), generator=generator)
    truth = expected.gather(1, chosen.expand(-1, -1, channels, horizon))
    truth = truth + noise * torch.randn(truth.shape, generator=generator, dtype=torch.double)
    probability = torch.full((batch, particles), 1 / particles, dtype=torch.double)
    context = SimpleNamespace(weights=torch.ones(channels, dtype=torch.double))
    return query, old, reference, donor, probability, truth, context


@torch.inference_mode()
def evaluate():
    report = {}
    for horizon in (24, 30, 42):
        report[horizon] = {}
        models = {
            "full": CommonSupportLaw(1, horizon, None, "full"),
            "receiver": SupportControl(1, horizon, None, "query_only"),
            "energy_i": ReviewerControlLaw(1, horizon, None, "energy_isotropic"),
            "rotated": ReviewerControlLaw(1, horizon, None, "spectrum_rotated"),
            "direct_b": ReviewerControlLaw(1, horizon, None, "square_overlap"),
            "local": SupportControl(1, horizon, None, "local_only"),
        }
        for noise in (0.05, 0.10, 0.20):
            rows = []
            base_update = None
            for angle in range(0, 91, 10):
                query, old, reference, donor, probability, truth, context = construction(
                    horizon, angle, noise, 9100 + horizon * 10 + int(noise * 100)
                )
                metrics = {}
                for name, model in models.items():
                    forecast = model.combine_latent(reference, donor, probability, query, old, None, context)
                    metrics[name] = score(forecast, truth)
                    if name == "full":
                        update = (forecast - reference).square().mean().sqrt().item()
                if base_update is None:
                    base_update = update
                rows.append({
                    "angle": angle,
                    "hard_attenuation": math.cos(math.radians(angle)),
                    "soft_transport_ratio": update / max(base_update, 1e-12),
                    "metrics": metrics,
                })
            report[horizon][noise] = rows
            print(horizon, noise, rows[-1]["soft_transport_ratio"], flush=True)
    destination = HERE / "common-support-continuous-angle.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(destination, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate()
