"""Frozen-checkpoint link between bilateral support compatibility and forecast gain."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from common_support_law import CommonSupportLaw, common_support, reduced_filter, symmetric_sqrt
from independent_innovation_law import HERE, benchmark, spec, streamed, CHART, patch, pair_scores
from run_common_support_paper import ORDER, SEEDS, Trial, verify_sources


class CompatibilityIntervention(CommonSupportLaw):
    """Reuse one fitted generator while intervening only on its transport operator."""

    def __init__(self, channels, horizon, chart, arm):
        super().__init__(channels, horizon, chart, arm)
        self.intervention = "full"
        self.last_operator = None
        self.last_probability = None
        self.last_cost = None
        self.last_age = None

    def candidates(self, query, origins, context):
        result = super().candidates(query, origins, context)
        _, _, cost, age, _ = result
        self.last_cost = cost.detach()
        self.last_age = age.detach()
        return result

    def transport_filter(self, receiver, donors):
        q, actual = common_support(receiver, donors)
        self.last_operator = actual.detach()
        if self.intervention == "full":
            return q, actual
        if self.intervention == "energy_isotropic":
            width = actual.shape[-1]
            energy = actual.square().sum((-1, -2)).sqrt()
            eye = torch.eye(width, dtype=actual.dtype, device=actual.device)
            return q, energy[..., None, None] * eye / width**0.5
        if self.intervention == "receiver":
            _, query_filter = reduced_filter(receiver)
            query_root = symmetric_sqrt(query_filter)
            magnitude = actual.diagonal(dim1=-2, dim2=-1).sum(-1)
            query_trace = query_root.diagonal(dim1=-2, dim2=-1).sum(-1)
            scale = magnitude / query_trace[:, None].clamp_min(1e-8)
            return q, query_root[:, None] * scale[..., None, None]
        return q, actual

    def combine_latent(self, reference, donor, probability, query, old, origins, context):
        self.last_probability = probability.detach()
        if self.intervention == "local":
            return reference
        return super().combine_latent(reference, donor, probability, query, old, origins, context)


def exact_score(model, x, y, origin, context, intervention):
    model.intervention = intervention
    paths, probability = model(x, torch.as_tensor([origin], device=x.device), context)
    return float(pair_scores(paths, y, probability.double(), context.scale, context.level)[0])


@torch.inference_mode()
def evaluate(dataset, seed, device):
    with patch.object(benchmark, "timepre_protocol", side_effect=spec), \
         patch("extended_transport_protocol.load_data", side_effect=streamed):
        context = benchmark.create_history(dataset, device, 0, CHART, "timepre")
    model = CompatibilityIntervention(len(context.scale), context.horizon, CHART, "full").to(device).eval()
    checkpoint = Trial(dataset, "full", seed, 0).path.with_suffix(".pt")
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    rows = []
    fixed_origin = int(min(context.test_origins))
    for origin, block in zip(context.test_origins, context.blocks, strict=True):
        x = (block[None, :, :context.context] - context.center[:, None]) / context.scale[:, None]
        y = block[:, context.context:]
        full = exact_score(model, x, y, fixed_origin, context, "full")
        operator = model.last_operator
        probability = model.last_probability
        width = operator.shape[-1]
        compatibility = (probability * operator.square().sum((-1, -2)) / width).sum(-1).item()
        retrieval = (probability * model.last_cost).sum(-1).item()
        recency = (probability * model.last_age).sum(-1).item()
        panel = (x * context.weights[None, :, None]).sum(1)
        volatility = panel.diff(dim=-1).square().mean().sqrt().item()
        local = exact_score(model, x, y, fixed_origin, context, "local")
        receiver = exact_score(model, x, y, fixed_origin, context, "receiver")
        isotropic = exact_score(model, x, y, fixed_origin, context, "energy_isotropic")
        rows.append({
            "dataset": dataset,
            "seed": seed,
            "origin": int(origin),
            "compatibility": compatibility,
            "retrieval_distance": retrieval,
            "donor_recency": recency,
            "history_volatility": volatility,
            "full_crps": full,
            "local_crps": local,
            "receiver_crps": receiver,
            "energy_i_crps": isotropic,
            "gain_local": local - full,
            "gain_receiver": receiver - full,
            "gain_energy_i": isotropic - full,
        })
    return rows


def partial_spearman(rows, target):
    names = ["compatibility", "retrieval_distance", "donor_recency", "history_volatility", "local_crps"]
    matrix = np.column_stack([[row[name] for row in rows] for name in names])
    response = np.asarray([row[target] for row in rows])
    ranked = np.column_stack([rankdata(matrix[:, j]) for j in range(matrix.shape[1])])
    ranked_y = rankdata(response)
    controls = np.column_stack([np.ones(len(rows)), ranked[:, 1:]])
    residual_x = ranked[:, 0] - controls @ np.linalg.lstsq(controls, ranked[:, 0], rcond=None)[0]
    residual_y = ranked_y - controls @ np.linalg.lstsq(controls, ranked_y, rcond=None)[0]
    return float(np.corrcoef(residual_x, residual_y)[0, 1])


def summarize(rows):
    result = {}
    for dataset in ORDER:
        selected = [row for row in rows if row["dataset"] == dataset]
        result[dataset] = {}
        for target in ("gain_local", "gain_receiver", "gain_energy_i"):
            rho, pvalue = spearmanr(
                [row["compatibility"] for row in selected],
                [row[target] for row in selected],
            )
            order = np.argsort([row["compatibility"] for row in selected])
            groups = np.array_split(order, 5)
            quintiles = [float(np.mean([selected[i][target] for i in group])) for group in groups]
            result[dataset][target] = {
                "spearman": float(rho),
                "pvalue": float(pvalue),
                "partial_spearman": partial_spearman(selected, target),
                "compatibility_quintile_gain": quintiles,
            }
    return result


def main():
    verify_sources()
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for dataset in ORDER:
        for seed in SEEDS:
            current = evaluate(dataset, seed, device)
            rows.extend(current)
            print(dataset, seed, len(current), flush=True)
    report = {"rows": rows, "summary": summarize(rows)}
    destination = HERE / "common-support-compatibility-gain.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(destination, flush=True)


if __name__ == "__main__":
    main()
