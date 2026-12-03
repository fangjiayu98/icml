"""Audit the held-out effect of temporal supervision using paired forecast origins."""

import argparse
import json
from copy import copy

import torch

from archive_path_signature import AreaTransport, bind_shape_distance
from archive_mass_calibration import ArchiveMassCalibration
from adaptive_period_metric import AdaptivePeriodMetric
from archive_chart_transport import ArchiveChartTransport
from archive_covariance_transport import ArchiveCovarianceTransport
from archive_pair_anchor import ArchivePairAnchor
from archive_group_coupling import ArchiveGroupCoupling
from archive_displacement_risk import ArchiveDisplacementRisk
from archive_transport_routing import ArchiveTransportRouting
from archive_static_anchor import bind_static_anchor
from archive_anchor_uncertainty import ArchiveAnchorUncertainty
from archive_precision_transport import ArchivePrecisionTransport
from archive_barycentric_transport import ArchiveBarycentricTransport
from archive_time_flux import coordinate_order
from archive_block_transport import ArchiveBlockTransport
from conditional_segment_measure import ConditionalSegmentMeasure, boundary_increment
from evaluate_archive_chronological_later import load_pair
from innovation_transport import create_model
from report_archive_adaptive_pilot import CHART, ROOT, SPLITS
from recurrence_clock import bind_recurrence_clock
from phase_response_geometry import bind_phase_response
from stratified_transport import weighted_crps
from temporal_contrast_score import temporal_contrast_score, temporal_directions


def score(model, context, boundary=False):
    directions = temporal_directions(context.horizon, "cpu")
    rows = []
    for origin, block in zip(context.test_origins, context.blocks, strict=True):
        observed = block[None, :, :context.context]
        x = (observed-context.center[None, :, None])/context.scale[None, :, None]
        truth = block[None, :, context.context:].sum(1,dtype=torch.float64)
        paths, probability = model(x,torch.tensor([origin]),context)
        joint = paths.sum(1,dtype=torch.float64)
        weight = probability.double()
        weight = weight / weight.sum(-1,keepdim=True)
        level = weighted_crps(joint[:,None],truth[:,None],weight)
        curve = temporal_contrast_score(joint,truth,weight,[a.double() for a in directions])
        row = (int(origin),float(level),float(curve),float(truth.abs().mean()))
        if boundary:
            adjacent = weighted_crps(boundary_increment(joint)[:,None,:,None],
                                     boundary_increment(truth)[:,None,None],weight)
            row += (float(adjacent),)
            segment = getattr(model,"conditional_segment_measure",None)
            if segment is not None and segment.mode in ("minimal","minimal-reverse"):
                count = (probability.shape[-1]+1)//3
                row += (float(weight[:,:count].sum()),)
        rows.append(row)
    return rows


def audit(dataset, seed, flux=False, frozen=False, replay=False, block=False, dynamic=False, segment=False, joint=False, teacher=False, signature=False, area=False, population=False, phase_filter=False, mass_calibration=False, recurrence_clock=False, phase_response=False, calendar_replay=False, adaptive_period=False, calendar_training=False, orthogonal_shrinkage=False, observed_anchor=False, chart_transport=False, barycentric_transport=False, covariance_transport=False, pair_anchor=False, group_coupling=False, displacement_risk=False, transport_routing=False, static_anchor=False, anchor_uncertainty=False, precision_transport=False):
    original,later = load_pair(dataset)
    context = copy(original)
    assert max(original.test_origins)+original.horizon <= min(later.test_origins)
    assert int(context.archive[-1])+context.horizon <= min(original.test_origins)
    stages = (("first",original),("later",later))
    values = {stage:{} for stage,_ in stages}
    experiment = "archive-temporal-flux" if flux else "archive-temporal-score"
    if block:
        experiment = "archive-block-transport"
    arms = ("untreated","scrambled","ordered","reversed") if frozen else (
        "untreated","scrambled","ordered")
    if block:
        arms = (*arms,"same-fit-no-correction")
        if (ROOT/f"{experiment}-{dataset}-{seed}-direct.json").is_file():
            arms = (*arms,"direct")
    if dynamic:
        experiment = "archive-block-dynamic-frozen"
        arms = ("untreated","ordered","reversed")
    if segment:
        experiment = "archive-segment-measure"
        arms = ("untreated","global","ordered","same-marginal-reversed",
                "same-marginal-minimal","same-marginal-minimal-reversed")
    if joint:
        experiment = "archive-segment-joint"
        arms = ("untreated","global","minimal","same-marginal-minimal-reversed")
    if teacher:
        experiment = "archive-segment-teacher"
        arms = ("untreated","scrambled","ordered","same-marginal-minimal-reversed")
    if signature:
        experiment = "archive-orientation-frozen"
        arms = ("untreated","unsigned","signed")
    if area:
        experiment = "archive-area-transport"
        arms = ("untreated","unsigned","signed","same-fit-no-correction")
    if population:
        experiment = "archive-population-score"
        arms = ("untreated","scrambled","coherent")
    if phase_filter:
        experiment = "archive-phase-filter-native" if phase_filter=="native" else "archive-phase-filter"
        arms = ("untreated","static","no-affinity","same-fit-no-affinity")
    if mass_calibration:
        experiment = "archive-mass-calibration"
        arms = ("untreated","scrambled","ordered","same-fit-no-correction")
    if recurrence_clock:
        experiment = "archive-recurrence-clock-frozen"
        arms = ("untreated","shifted","aligned")
    if phase_response:
        experiment = "archive-phase-response-frozen"
        arms = ("untreated","shifted","aligned")
    if calendar_replay:
        experiment = "archive-calendar-replay-frozen"
        arms = ("untreated","reversed","ordered")
    if adaptive_period:
        experiment = "archive-adaptive-period"
        arms = ("untreated","scale-only","adaptive","same-fit-no-correction")
    if calendar_training:
        experiment = "archive-calendar-training-v2"
        arms = ("untreated","mean","stochastic")
    if orthogonal_shrinkage:
        experiment = "archive-orthogonal-shrinkage-frozen"
        arms = ("untreated","scalar","orthogonal")
    if observed_anchor:
        experiment = "archive-observed-anchor-frozen"
        arms = ("untreated","scrambled","periodic")
    if chart_transport:
        experiment = "archive-chart-transport"
        arms = ("untreated","tangent","chart","same-fit-no-correction")
    if barycentric_transport:
        experiment = "archive-barycentric-transport"
        if barycentric_transport=="matched":
            experiment += "-v2"
        arms = ("untreated","common","decomposed","same-fit-no-correction")
    if covariance_transport:
        experiment = "archive-covariance-transport"
        arms = ("untreated","diagonal","bures","same-fit-no-correction")
    if pair_anchor:
        experiment = "archive-pair-anchor"
        arms = ("untreated","pooled","paired","same-fit-no-correction")
    if group_coupling:
        experiment = "archive-group-coupling"
        arms = ("untreated","global","scrambled","coherent","same-fit-no-correction")
    if displacement_risk:
        experiment = "archive-displacement-risk"
        arms = ("untreated","shared","orthogonal","same-fit-no-correction")
        if displacement_risk=="mixed":
            experiment = "archive-displacement-train-mix"
            arms = ("untreated","mean","forced","same-fit-no-correction")
    if transport_routing:
        experiment = "archive-transport-routing"
        arms = ("untreated","direct","scrambled","contrast","same-fit-no-correction")
    if static_anchor:
        experiment = "archive-static-anchor"
        arms = ("untreated","static","original-fit-static","static-fit-dynamic")
    if anchor_uncertainty:
        experiment = "archive-anchor-uncertainty"
        arms = ("untreated","shuffled","coupled","same-fit-no-correction")
        if anchor_uncertainty=="frozen":
            experiment += "-frozen"
            arms = ("untreated","shuffled","coupled")
    if precision_transport:
        experiment = "archive-precision-transport"
        arms = ("untreated","diagonal","posterior","same-fit-no-correction")
    for arm in arms:
        run_context = copy(context) if signature or recurrence_clock or phase_response or calendar_replay else context
        if calendar_replay and arm != "untreated":
            run_context.calendar_replay = "reverse" if arm=="reversed" else "forward"
        if phase_response and arm != "untreated":
            bind_phase_response(run_context,shifted=arm=="shifted")
        if recurrence_clock and arm != "untreated":
            bind_recurrence_clock(run_context,shifted=arm=="shifted")
        if signature and arm != "untreated":
            bind_shape_distance(run_context,arm=="signed")
        same_ordered_fit = arm=="same-fit-no-correction" or arm.startswith("same-marginal-")
        fitted = "signed" if area else ("minimal" if joint else "ordered")
        if adaptive_period:
            fitted = "adaptive"
        if chart_transport:
            fitted = "chart"
        if barycentric_transport:
            fitted = "decomposed"
        if covariance_transport:
            fitted = "bures"
        if pair_anchor:
            fitted = "paired"
        if group_coupling:
            fitted = "coherent"
        if displacement_risk:
            fitted = "forced" if displacement_risk=="mixed" else "orthogonal"
        if transport_routing:
            fitted = "contrast"
        if anchor_uncertainty:
            fitted = "coupled"
        if precision_transport:
            fitted = "posterior"
        state_arm = fitted if same_ordered_fit else arm
        if static_anchor:
            state_arm = {"original-fit-static":"untreated","static-fit-dynamic":"static"}.get(arm,arm)
        stem = ROOT/f"{experiment}-{dataset}-{seed}-{state_arm}"
        if phase_filter=="native":
            if arm=="same-fit-no-affinity":
                stem = ROOT/f"{experiment}-{dataset}-{seed}-untreated"
        elif (arm=="untreated" and barycentric_transport!="matched" and not covariance_transport and not pair_anchor and not group_coupling and not displacement_risk and not transport_routing and not static_anchor and not anchor_uncertainty and not precision_transport) or arm=="same-fit-no-affinity" or frozen or dynamic or signature or recurrence_clock or phase_response or calendar_replay or orthogonal_shrinkage or observed_anchor or anchor_uncertainty=="frozen":
            stem = ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate"
            if not stem.with_suffix(".pt").is_file():
                stem = ROOT/f"archive-deletion-{dataset}-{seed}-untreated"
        model = create_model(len(context.scale),context.horizon,CHART).eval()
        if phase_filter!="native":
            model.configure_transport("archive-translate")
        if orthogonal_shrinkage and arm!="untreated":
            model.orthogonal_shrinkage = arm
        if observed_anchor and arm!="untreated":
            model.observed_phase_anchor = arm
        if phase_filter and arm=="static":
            model.static_phase_filter = True
        if phase_filter and arm in ("no-affinity","same-fit-no-affinity"):
            model.omit = "phase-affinity"
        if dynamic and arm != "untreated":
            model.causal_block_dynamics = "reverse" if arm=="reversed" else "forward"
        if flux and arm != "untreated":
            model.forecast_time_flux = coordinate_order(context.horizon,"cpu") if arm=="scrambled" else None
            if arm=="reversed":
                model.reverse_time_flux = True
            if replay:
                model.replay_time_flux = True
        if block and arm != "untreated":
            model.forecast_block_transport = ArchiveBlockTransport(
                context.horizon,scrambled=arm=="scrambled",direct=arm=="direct")
        if (segment or joint or teacher) and arm != "untreated":
            mode = {"same-marginal-reversed":"reverse","same-marginal-minimal":"minimal",
                    "same-marginal-minimal-reversed":"minimal-reverse"}.get(arm,arm)
            if teacher and not same_ordered_fit:
                mode = "minimal"
            model.conditional_segment_measure = ConditionalSegmentMeasure(mode)
        if area and arm != "untreated":
            model.forecast_area_transport = AreaTransport(run_context.horizon,signed=arm!="unsigned")
        if mass_calibration and arm != "untreated":
            model.forecast_mass_calibration = ArchiveMassCalibration(scrambled=arm=="scrambled")
        if adaptive_period and arm != "untreated":
            model.adaptive_period_metric = AdaptivePeriodMetric(scale_only=arm=="scale-only")
        if chart_transport and arm != "untreated":
            model.archive_chart_transport = ArchiveChartTransport(tangent=arm=="tangent")
        if barycentric_transport and arm != "untreated":
            model.barycentric_transport = ArchiveBarycentricTransport(common_scale=arm=="common")
        if covariance_transport and arm!="untreated":
            model.archive_covariance_transport = ArchiveCovarianceTransport(diagonal=arm=="diagonal")
        if pair_anchor and arm!="untreated":
            model.archive_pair_anchor = ArchivePairAnchor(pooled=arm=="pooled")
        if group_coupling and arm!="untreated":
            model.archive_group_coupling = ArchiveGroupCoupling(run_context,"coherent" if same_ordered_fit else arm)
        if displacement_risk and arm!="untreated":
            model.archive_displacement_risk = ArchiveDisplacementRisk(shared=arm=="shared")
        if transport_routing and arm!="untreated":
            model.archive_transport_routing = ArchiveTransportRouting("contrast" if same_ordered_fit else arm)
        if static_anchor and arm in ("static","original-fit-static"):
            bind_static_anchor(model,run_context)
        if precision_transport and arm!="untreated":
            model.archive_precision_transport = ArchivePrecisionTransport(
                run_context.horizon,diagonal=arm=="diagonal")
        if anchor_uncertainty=="trained" and arm!="untreated":
            model.archive_anchor_uncertainty = ArchiveAnchorUncertainty(shuffled=arm=="shuffled")
        model.load_state_dict(torch.load(stem.with_suffix(".pt"),weights_only=True,map_location="cpu"))
        if anchor_uncertainty=="frozen" and arm!="untreated":
            model.archive_anchor_uncertainty = ArchiveAnchorUncertainty(shuffled=arm=="shuffled")
        model.eval()
        if arm=="same-fit-no-correction":
            if area:
                del model.forecast_area_transport
            elif mass_calibration:
                del model.forecast_mass_calibration
            elif adaptive_period:
                del model.adaptive_period_metric
            elif chart_transport:
                del model.archive_chart_transport
            elif barycentric_transport:
                del model.barycentric_transport
            elif covariance_transport:
                del model.archive_covariance_transport
            elif pair_anchor:
                del model.archive_pair_anchor
            elif group_coupling:
                del model.archive_group_coupling
            elif displacement_risk:
                del model.archive_displacement_risk
            elif transport_routing:
                del model.archive_transport_routing
            elif anchor_uncertainty:
                del model.archive_anchor_uncertainty
            elif precision_transport:
                del model.archive_precision_transport
            else:
                del model.forecast_block_transport
        with torch.inference_mode():
            for stage,cut in stages:
                run_context.test_origins,run_context.blocks = cut.test_origins,cut.blocks
                values[stage][arm] = score(model,run_context,boundary=segment or joint or teacher)
    summary = {stage:{arm:[sum(row[j] for row in rows)/sum(row[3] for row in rows)
                           for j in ((1,2,4) if segment or joint or teacher else (1,2))] for arm,rows in arms.items()}
               for stage,arms in values.items()}
    report = {"summary":summary,"origins":values}
    if segment or joint or teacher:
        report["retained_mass"] = {
            stage:{arm:sum(row[5] for row in rows)/len(rows)
                   for arm,rows in data.items() if len(rows[0])>5}
            for stage,data in values.items()
        }
    if segment or joint or teacher:
        for stage,arms in summary.items():
            for arm in arms:
                if arm.startswith("same-marginal-"):
                    assert abs(arms["minimal" if joint else "ordered"][0]-arms[arm][0]) < 1.e-6, (stage,arm)
    if frozen:
        experiment += "-replay-frozen" if replay else "-frozen"
    (ROOT/f"{experiment}-audit-{dataset}-{seed}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(dataset,seed,summary,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--flux",action="store_true")
    parser.add_argument("--frozen-flux",action="store_true")
    parser.add_argument("--replay-flux",action="store_true")
    parser.add_argument("--block-transport",action="store_true")
    parser.add_argument("--dynamic-block",action="store_true")
    parser.add_argument("--segment-measure",action="store_true")
    parser.add_argument("--segment-joint",action="store_true")
    parser.add_argument("--segment-teacher",action="store_true")
    parser.add_argument("--orientation",action="store_true")
    parser.add_argument("--area-transport",action="store_true")
    parser.add_argument("--population",action="store_true")
    parser.add_argument("--phase-filter",action="store_true")
    parser.add_argument("--phase-native",action="store_true")
    parser.add_argument("--mass-calibration",action="store_true")
    parser.add_argument("--recurrence-clock",action="store_true")
    parser.add_argument("--phase-response",action="store_true")
    parser.add_argument("--calendar-replay",action="store_true")
    parser.add_argument("--adaptive-period",action="store_true")
    parser.add_argument("--calendar-training",action="store_true")
    parser.add_argument("--orthogonal-shrinkage",action="store_true")
    parser.add_argument("--observed-anchor",action="store_true")
    parser.add_argument("--chart-transport",action="store_true")
    parser.add_argument("--barycentric-transport",dest="barycentric_transport",
                        action="store_const",const="matched")
    parser.add_argument("--barycentric-legacy",dest="barycentric_transport",
                        action="store_const",const="legacy")
    parser.add_argument("--covariance-transport",action="store_true")
    parser.add_argument("--pair-anchor",action="store_true")
    parser.add_argument("--group-coupling",action="store_true")
    parser.add_argument("--displacement-risk",dest="displacement_risk",action="store_const",const="risk")
    parser.add_argument("--displacement-train-mix",dest="displacement_risk",action="store_const",const="mixed")
    parser.add_argument("--transport-routing",action="store_true")
    parser.add_argument("--static-anchor",action="store_true")
    parser.add_argument("--anchor-uncertainty",dest="anchor_uncertainty",
                        action="store_const",const="trained")
    parser.add_argument("--anchor-uncertainty-frozen",dest="anchor_uncertainty",
                        action="store_const",const="frozen")
    parser.add_argument("--precision-transport",action="store_true")
    params = parser.parse_args()
    torch.set_num_threads(1)
    audit(params.dataset,params.seed,params.flux or params.frozen_flux or params.replay_flux,
          params.frozen_flux or params.replay_flux,params.replay_flux,params.block_transport,params.dynamic_block,params.segment_measure,params.segment_joint,params.segment_teacher,params.orientation,params.area_transport,params.population,"native" if params.phase_native else params.phase_filter,params.mass_calibration,params.recurrence_clock,params.phase_response,params.calendar_replay,params.adaptive_period,params.calendar_training,params.orthogonal_shrinkage,params.observed_anchor,params.chart_transport,params.barycentric_transport,params.covariance_transport,params.pair_anchor,params.group_coupling,params.displacement_risk,params.transport_routing,params.static_anchor,params.anchor_uncertainty,params.precision_transport)
