"""Conditional curve transport with an intrinsic causal error chart."""
import argparse
from prequential_geometry import conditional_path_score, consistency_loss, rolling_views, tower_loss
from causal_clock_connection import CausalClockConnection, clock_distribution
from radial_quantile_field import RadialQuantileField
from forecast_rank_coupling import ForecastRankCoupling
from geodesic_anchor_forecast import GeodesicAnchorForecast
from predictive_spectral_metric import LowRankSpectralMetric, PhaseSpectrum, PredictiveSpectralMetric, predictive_frame, spectral_energy, neighborhood_scale
from spectral_shape_geometry import SpectralFrame, SpectralRadius, SpectralShapeGeometry, exact_frame, transverse
import json

from archive_support_coreset import empirical_support
from archive_weight_projection import projection_loss
from archive_temporal_dropout import cdf_disagreement
from chronological_regret import ChronologicalRegret
from temporal_contrast_score import temporal_contrast_score, temporal_directions
from archive_time_flux import coordinate_order
from archive_block_transport import ArchiveBlockTransport
from archive_path_signature import AreaTransport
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
from archive_radial_score import radial_score as observed_radial_score
from recurrence_clock import clock_distance
from coherent_population_score import population_axes, population_score
from conditional_segment_measure import ConditionalSegmentMeasure, boundary_increment, specialization_loss
import torch
from torch import nn

from compositional_forecast import SimplexForecast
from curve_clock import ROOT
from extended_transport_protocol import EXTENDED, dvflow_protocol, timepre_protocol
from stratified_transport import weighted_crps
from transition_transport import DATASETS, TransitionHistory, TransitionTransport, blend_head, evaluate


class ResponseHistory(TransitionHistory):
    """Use a strictly historical local Jacobian to align transitions."""

    def __init__(self, dataset, device, earlier, protocol):
        super().__init__(dataset,device,"calibrated",earlier,protocol)
        h = self.horizon
        t = (torch.arange(h,device=device,dtype=self.data.dtype)+.5)/h
        self.tangent = (torch.pi*t[:,None]*torch.arange(4,device=device)[None]).cos()
        self.tangent[:,1:] *= 2.**.5
        self.coordinates = ((self.archive_panel[:,[0,1,6]]@self.tangent)/h).flatten(-2)
        indices = self.archive[:,None]+torch.arange(h,device=device)
        panel = (self.normalized*self.weights[:,None]).sum(0)
        self.archive_outcome = panel[indices]@self.tangent/h

    def select_neighbors(self, cost, valid, panel, recurrence, origin):
        h = self.horizon
        k = min(40,len(self.archive))
        shortlist = cost.masked_fill(~valid,torch.inf).topk(k,largest=False).indices
        allowed = valid.gather(1,shortlist)
        raw_cost = cost.gather(1,shortlist)
        raw_cost = torch.where(allowed,raw_cost,torch.zeros_like(raw_cost))
        state = self.coordinates[shortlist]
        query = ((panel[:,[0,1,6]]@self.tangent)/h).flatten(-2)
        sample_weight = (-raw_cost/.1).masked_fill(~allowed,-torch.inf).softmax(1)
        typical = (sample_weight*raw_cost).sum(1,keepdim=True).clamp_min(.015)
        sample_weight = (-raw_cost/typical).masked_fill(~allowed,-torch.inf).softmax(1)

        delta = state-query[:,None]
        scale = ( .0025+(sample_weight[...,None]*delta.square()).sum(1,keepdim=True)).sqrt()
        delta = (delta/scale).clamp(-5.,5.)
        design = torch.cat((torch.ones_like(delta[...,:1]),delta),-1)
        w_design = design*sample_weight[...,None]
        # Express the observed continuation relative to the same candidate's
        # recent and seasonal levels. Every successor predates the query.
        anchor = torch.lerp(state[...,:4],state[...,8:12],.7*recurrence[...,None])
        y = self.archive_outcome[shortlist]-anchor
        eye = torch.eye(design.shape[-1],device=cost.device,dtype=cost.dtype)
        gram = w_design.transpose(-1,-2)@design + .25*eye
        projected = torch.linalg.solve(gram,design.transpose(-1,-2))
        parameters = (projected*sample_weight[:,None])@y
        fitted = design@parameters
        leverage = sample_weight*(design*projected.transpose(-1,-2)).sum(-1)
        loo_error = ((y-fitted)/(1.-leverage).clamp_min(.2)[...,None]).square().mean(-1)
        null = (sample_weight[...,None]*y).sum(1,keepdim=True)
        null_error = (y-null).square().mean(-1)
        baseline = (sample_weight*null_error).sum(1,keepdim=True)
        risk = (sample_weight*loo_error).sum(1,keepdim=True)
        skill = ((baseline-risk)/(baseline+.002)).clamp(0.,1.)
        difference = (delta@parameters[:,1:]).square().mean(-1)
        relevance = difference/(baseline+.002)
        new_cost = raw_cost/typical + 1.5*skill*relevance
        rank = new_cost.masked_fill(~allowed,torch.inf).topk(12,largest=False).indices
        return shortlist.gather(1,rank)


def context_lag_limit(context):
    if context.observation_mask is None:
        return 6*context.horizon
    available = context.contiguous_observed
    if context.wide_overlap:
        return max(10,available-context.horizon//2)
    return max(10,available//2)


class PeriodHistory(TransitionHistory):
    """Estimate observable recurrence in sample units, independently of horizon."""

    def __init__(self, dataset, device, earlier, protocol, fundamental=False, wide_overlap=False):
        super().__init__(dataset,device,"calibrated",earlier,protocol)
        self.fundamental = fundamental
        self.wide_overlap = wide_overlap
        h = self.horizon
        # Differences remove level shifts before comparing candidate periods.
        # Use a shared endpoint and the median score across four fit-only folds.
        series = self.aggregate[:self.end].diff()
        maximum = min(6*h,self.end//8,context_lag_limit(self))
        lengths = torch.arange(2,maximum+1,device=device)
        offsets = torch.arange(maximum,len(series),device=device)
        difference = (series[offsets,None]-series[offsets[:,None]-lengths]).abs()
        error = torch.stack([z.mean(0) for z in difference.tensor_split(4)]).median(0).values
        null = series[offsets].abs().mean().clamp_min(1.e-6)
        scores = error/null + .0015*lengths/h
        index = scores.argmin()
        if getattr(self,"fundamental",False):
            # Prefer the shortest statistically similar recurrence instead
            # of a longer harmonic with a redundant period.
            near = scores <= scores[index]+.025
            index = torch.where(near,lengths,maximum+1).argmin()
        self.period = int(lengths[index])
        self.period_strength = ((.96-error[index]/null)/.55).clamp(0.,1.)
        _, self.period_indices = scores.topk(8,largest=False)
        self.periods = lengths[self.period_indices]
        self.period_prior = (-11.*scores[self.period_indices]).log_softmax(0)


class PackedHistory(PeriodHistory):
    """Select analogs with distinct historical neighborhoods."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.free_phase = float(self.endpoint_reliability)>.65
        if self.free_phase:
            self.same_phase = False

    def select_neighbors(self,cost,valid,panel,recurrence,origin):
        if not self.free_phase:
            return super().select_neighbors(cost,valid,panel,recurrence,origin)
        available = valid
        ranked = []
        radius = ((valid.sum(1,keepdim=True)-1)//24).clamp(1,self.horizon//3)
        priority = cost+0.1*(cost.sqrt())*recurrence
        for _ in range(12):
            chosen = priority.masked_fill(~available,torch.inf).argmin(1,keepdim=True)
            ranked.append(chosen)
            center = self.archive[chosen]
            apart = (self.archive[None]-center).abs()>=radius
            available = available & apart
        return torch.cat(ranked,1)


class PhaseAlignedHistory(PeriodHistory):
    """Measure neighbor distance in the observable phase fiber."""

    def __init__(self,*args,transition_evidence=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.transition_evidence = transition_evidence

    def select_neighbors(self,cost,valid,panel,recurrence,origin):
        offset = (origin[:,None]-self.archive[None]).remainder(self.period)
        distance = (torch.pi*offset/self.period).sin().square()
        magnitude = (cost.masked_fill(~valid,0.).sum(1,keepdim=True)/
                     valid.sum(1,keepdim=True).clamp_min(1)).clamp_min(.02)
        affinity = .85*magnitude*distance*self.period_strength
        if self.transition_evidence:
            # Reweight a neighbor by how well its already-finished
            # transition explains the latest completed transition.
            current = panel[:,0]-panel[:,1]
            old = self.archive_panel[:,0]-self.archive_panel[:,1]
            if self.observation_mask is not None:
                known = self.observable_taps[0]&self.observable_taps[1]
            else:
                known = torch.ones(self.horizon,device=cost.device,dtype=torch.bool)
            mismatch = ((current[:,None]-old[None]).square()*known).mean(-1)
            scale = (.02+(current.square()*known).mean(-1,keepdim=True))
            affinity = affinity+.45*magnitude*(mismatch/scale).clamp(max=4.)
        return super().select_neighbors(cost+affinity,valid,panel,recurrence,origin)


class PhaseMetricHistory(PackedHistory):
    """Use recurrence to determine which analogs carry independent evidence."""

    def __init__(self, dataset, device, earlier, protocol):
        super().__init__(dataset,device,earlier,protocol,fundamental=True,wide_overlap=True)
        lag_budget = self.contiguous_observed
        self.phase_weight = self.period_strength*max(
            0., min(1., (2.*self.period-lag_budget)/self.horizon))
        # A confirmed recurrence resolves the endpoint ambiguity that otherwise
        # calls for a wider analog search and lead-dependent spread correction.
        self.endpoint_reliability = self.endpoint_reliability*(1.-self.phase_weight)
        self.free_phase = float(self.endpoint_reliability)>.65
        if not self.free_phase:
            self.same_phase = protocol.same_phase if protocol is not None else True

    def cross_validated_cost(self, cost, valid, panel, origin):
        """Calibrate shape versus level matching on the last completed block."""
        h = self.horizon
        visible = torch.ones(h, dtype=torch.bool, device=panel.device)
        if self.observation_mask is not None:
            visible = self.observable_taps[0] & self.observable_taps[1]
        n = visible.sum().clamp_min(1)
        archive_prefix = self.archive_panel[:, 0]
        # A pseudo-origin is one horizon earlier than the forecast origin.
        # Its candidate outcomes must already have ended at the pseudo-origin.
        eligible = valid & (self.archive[None]+h <= origin[:, None]-h)
        previous, actual = panel[:, 1], panel[:, 0]
        delta = (archive_prefix[None]-previous[:, None])*visible
        mean = delta.sum(-1)/n
        forecast_shape = (delta-mean[..., None]*visible).square().sum(-1)/n
        forecast_level = forecast_shape+mean.square()
        sort_cost = torch.stack((forecast_level, forecast_shape), 1)
        idx = sort_cost.masked_fill(~eligible[:,None], torch.inf).topk(8, largest=False).indices
        available = eligible.gather(1,idx.flatten(1)).reshape_as(idx)
        steps = torch.arange(h, device=panel.device)
        normalized = self.normalized
        fallback = (origin-2*h).clamp(0, normalized.shape[-1]-h)
        starts = torch.where(available, self.archive[idx], fallback[:,None,None])
        archive_outcome = torch.einsum("bakhc,c->bakh",
            normalized.T[starts[..., None]+steps], self.weights)
        residue = (archive_outcome-archive_prefix[idx])*available[..., None]
        proposals = previous[:,None,None]+residue
        weight = available.float()/available.sum(-1,keepdim=True).clamp_min(1)
        error = (proposals-actual[:,None,None]).abs()
        first = (error*weight[...,None]).sum(2)
        pairs = (proposals[:,:,None]-proposals[:,:,:,None]).abs()
        second = (pairs*weight[...,None,None]*weight[:,:,None,:,None]).sum((2,3))
        risk = ((first-.5*second)*visible).sum(-1)/n
        advantage = (risk[:,0]-risk[:,1])/(.10+risk.mean(1))
        # Use the empirical risk difference as a continuous adjustment. A lack
        # of enough past completed cases leaves the base kernel unchanged.
        credibility = (eligible.sum(-1)>=8)*visible.float().mean()
        current_delta = (archive_prefix[None]-panel[:,0,None])*visible
        location_distance = (current_delta.sum(-1)/n).square()
        centered = current_delta-current_delta.sum(-1,keepdim=True)*visible/n
        shape_distance = centered.square().sum(-1)/n
        direction = advantage[:,None].tanh()
        adjustment = direction.relu()*shape_distance + (-direction).relu()*location_distance
        return cost + .75*credibility[:,None]*adjustment

    def select_neighbors(self,cost,valid,panel,recurrence,origin):
        if getattr(self, "transport_rule", None) == "archive-cross-validated":
            cost = self.cross_validated_cost(cost,valid,panel,origin)
        rule = getattr(self, "transport_rule", None)
        base_cost = cost
        if rule in ("archive-replay-search", "archive-dual-pool"):
            # Score how well each case explains a transition already observed
            # in the query, then use that signal to select the shortlist.
            taps = torch.ones(self.horizon, dtype=torch.bool, device=panel.device)
            if self.observation_mask is not None:
                taps = self.observable_taps[0] & self.observable_taps[1]
            q_change = (panel[:, 0] - panel[:, 1]) * taps
            d_change = (self.archive_panel[:, 0] - self.archive_panel[:, 1]) * taps
            n = taps.sum().clamp_min(1)
            disagreement = (q_change[:, None] - d_change[None]).square().sum(-1) / n
            activity = .04 + (q_change.square().sum(-1)[:, None] + d_change.square().sum(-1)[None]) / n
            loss = disagreement / activity
            normalizer = (cost.masked_fill(~valid, 0.).sum(-1, keepdim=True) /
                          valid.sum(-1, keepdim=True).clamp_min(1)).clamp_min(.001)
            cost = cost + .75*normalizer*loss
        offset = (origin[:,None]-self.archive[None]).remainder(self.period)
        phase_distance = (torch.pi*offset/self.period).sin().square()
        if hasattr(self,"recurrence_clock"):
            period = int(self.period)
            separation = clock_distance(origin[:,None],self.archive[None],period,self.recurrence_clock[period])
            phase_distance = (torch.pi*separation).sin().square()
        magnitude = (cost.masked_fill(~valid,0.).sum(1,keepdim=True)/
                     valid.sum(1,keepdim=True).clamp_min(1)).clamp_min(.02)
        phase_cost = .85*magnitude*phase_distance*self.phase_weight*getattr(self,"calendar_training_weight",1.)
        cost = cost+phase_cost
        if rule == "archive-dual-pool":
            native = super().select_neighbors(base_cost+phase_cost,valid,panel,recurrence,origin)[:, :6]
            unused = valid.scatter(1,native,False)
            ordered = cost.masked_fill(~unused,torch.inf).topk(6,largest=False).indices
            ordered = torch.where(unused.gather(1,ordered),ordered,native[:, :1])
            return torch.cat((native,ordered),-1)
        if rule in ("archive-coreset", "archive-anchored-coreset"):
            n = min(48,cost.shape[-1])
            short_cost, shortlist = cost.masked_fill(~valid,torch.inf).topk(n,largest=False)
            available = valid.gather(1,shortlist)
            # Ineligible positions are computational padding and use a past
            # fallback block. Their weight is exactly zero.
            fallback = (origin-self.horizon).clamp(0,self.normalized.shape[-1]-self.horizon)
            start = torch.where(available,self.archive[shortlist],fallback[:,None])
            t = start[...,None]+torch.arange(self.horizon,device=panel.device)
            outcomes = torch.einsum("bkhc,c->bkh", self.normalized.T[t], self.weights)
            prefix = self.archive_panel[shortlist,0]
            visible = self.observable_taps[0] if self.observation_mask is not None else torch.ones(self.horizon,dtype=torch.bool,device=panel.device)
            paths = outcomes-prefix*visible
            anchors = 4 if rule == "archive-anchored-coreset" else 0
            indices = empirical_support(paths,short_cost,available,12,anchors)
            return shortlist.gather(1,indices)
        return super().select_neighbors(cost,valid,panel,recurrence,origin)


class SpectralShapeHistory(PhaseMetricHistory):
    def __init__(self,dataset,device,earlier,protocol,exact=False,retrieve=False):
        super().__init__(dataset,device,earlier,protocol)
        if exact:
            self.spectral_geometry = SpectralShapeGeometry(self,frame=exact_frame,retrieve=retrieve)
        else:
            self.spectral_geometry = SpectralShapeGeometry(self)
        self.prepare_retrieval()

    def prepare_retrieval(self,weights=None):
        geometry = self.spectral_geometry
        if weights is None:
            self.spectral_frame = (geometry.center,geometry.basis,geometry.spread)
            self.spectral_matching = geometry.retrieval
        else:
            self.spectral_frame = (weights.fit_center,weights.fit_basis,weights.fit_spread)
            self.spectral_matching = weights.fit_retrieval
        self.use_spectral_matching = float(self.spectral_matching)>0.
        if self.use_spectral_matching:
            n,p = geometry.length,self.period
            integral = nn.functional.pad(self.normalized.cumsum(-1),(1,0))
            recent = integral[:,self.archive]-integral[:,self.archive-n]
            prior = integral[:,self.archive-p]-integral[:,self.archive-p-n]
            center,basis,spread = self.spectral_frame
            change = transverse((recent-prior).T/n,self.scale)
            self.archive_spectrum = ((change-center)@basis)/spread

    def query_spectrum(self,curves):
        length = self.period+self.spectral_geometry.length
        blocks = (length+self.horizon-1)//self.horizon
        history = curves[:,:,:blocks].flip(-2).flatten(-2)
        return self.spectral_geometry.project(history,self,self.spectral_frame)

    def spectral_residual(self,curves,neighbors,probability):
        represented = (self.archive_spectrum[neighbors]*probability[...,None]).sum(1)
        return self.query_spectrum(curves)-represented

    def adjust_neighbor_cost(self,cost,valid,curves):
        if not self.use_spectral_matching:
            return cost
        spot = self.query_spectrum(curves)
        distance = (spot[:,None]-self.archive_spectrum[None]).square().mean(-1)
        magnitude = (cost.masked_fill(~valid,0.).sum(1,keepdim=True)/
                     valid.sum(1,keepdim=True).clamp_min(1)).clamp_min(.02)
        return cost+.66*self.spectral_matching*magnitude*distance.clamp(max=5.)


class PredictiveSpectrumHistory(SpectralShapeHistory):
    def __init__(self, dataset, device, earlier, protocol, frame_type="principal", spectral_search=False, spectral_transport=False):
        self.frame_type = frame_type
        self.spectral_search = spectral_search
        self.spectral_transport = spectral_transport
        super().__init__(dataset, device, earlier, protocol, exact=True,
                         retrieve=spectral_search in ("anchored", "calibrated"))

    def prepare_retrieval(self, weights=None):
        geometry = self.spectral_geometry
        if weights is None and self.frame_type == "conditional":
            geometry.basis = predictive_frame(self)
        if weights is None and self.frame_type == "joint":
            complement = predictive_frame(self, orthogonal_to=geometry.basis)
            geometry.basis = torch.cat((geometry.basis, complement), dim=-1)
            geometry.spread = torch.cat((geometry.spread, torch.ones_like(geometry.spread)))
        if weights is None:
            frame = (geometry.center, geometry.basis, geometry.spread)
        else:
            frame = (weights.fit_center, weights.fit_basis, weights.fit_spread)
        self.use_spectral_matching = False
        self.phase_spectrum = PhaseSpectrum(self, frame, self.spectral_transport)
        self.spectral_penalty_scale = 1.
        if self.spectral_search in ("anchored", "calibrated"):
            center, basis, spread = frame
            strength = geometry.retrieval if weights is None else weights.fit_retrieval
            self.spectral_matching = strength
            self.spectral_penalty_scale = 1. - strength if self.spectral_search == "calibrated" else 1. - .90 * strength
            self.spectral_frame = (center, basis[:, :4], spread[:4])
            n, period = geometry.length, self.period
            integral = nn.functional.pad(self.normalized[:, :self.end].cumsum(-1), (1, 0))
            at = self.archive
            recent = integral[:, at] - integral[:, at-n]
            old = integral[:, at-period] - integral[:, at-period-n]
            transverse_change = transverse((recent-old).T/n,self.scale)
            self.archive_spectrum = ((transverse_change-center) @ basis[:, :4]) / spread[:4]

    def adjust_neighbor_cost(self, cost, valid, curves):
        if not self.spectral_search:
            return cost
        spectrum = self.phase_spectrum
        query = spectrum.query(curves)
        delta = (query[:, None] - spectrum.archive[None]).square()
        if self.spectral_search == "local":
            nearest_cost, nearest = cost.masked_fill(~valid, torch.inf).topk(
                min(32, cost.shape[-1]), largest=False)
            variance = neighborhood_scale(spectrum.archive[nearest], nearest_cost.isfinite())
            delta = delta / variance[:, None]
        distance = delta.log1p().mean(-1)
        scale = (cost.masked_fill(~valid, 0.).sum(-1, keepdim=True)
                 / valid.sum(-1, keepdim=True).clamp_min(1)).clamp_min(.02)
        if self.spectral_search == "relative":
            # A bounded change to relative distances preserves very close
            # phase matches while letting the spectrum reorder nearby cases.
            typical = (distance.masked_fill(~valid, 0.).sum(-1, keepdim=True)
                       / valid.sum(-1, keepdim=True).clamp_min(1))
            return cost * (.34 * (distance-typical).tanh()).exp()
        if self.spectral_search in ("anchored", "calibrated"):
            mean_difference = self.query_spectrum(curves)[:, None] - self.archive_spectrum[None]
            mean_distance = mean_difference.square().mean(-1).clamp(max=5.)
            strength = self.spectral_matching
            if self.spectral_search == "calibrated":
                # Interpolate the costs before selecting the single history set.
                correction = .66 * strength * mean_distance + .22 * (1. - strength) * distance
            else:
                correction = (.02 + .62*strength)*mean_distance + .22*(1.-.97*strength)*distance
            return cost + scale*correction
        return cost + .22 * scale * distance


class ClockConnectionHistory(PhaseMetricHistory):
    """Retrieve in the same positive time geometry used to move outcomes."""

    def __init__(self,dataset,device,earlier,protocol):
        super().__init__(dataset,device,earlier,protocol)
        self.mass_unit = self.scale.sum()/self.level
        archive,_ = clock_distribution(1.+self.mass_unit*self.archive_panel[:,0])
        self.clock_cdf = archive.cumsum(-1)

    def select_neighbors(self,cost,valid,panel,recurrence,origin):
        current,_ = clock_distribution(1.+self.mass_unit*panel[:,0])
        distance = (current.cumsum(-1)[:,None]-self.clock_cdf[None]).abs()
        wasserstein = distance[...,:-1].mean(-1)
        magnitude = (cost.masked_fill(~valid,0.).sum(1,keepdim=True)/
                     valid.sum(1,keepdim=True).clamp_min(1)).clamp_min(.02)
        penalty = 1.4*self.period_strength*magnitude*wasserstein
        return super().select_neighbors(cost+penalty,valid,panel,recurrence,origin)


class PhaseTorusHistory(PhaseMetricHistory):
    """Learn a longer phase coordinate only if it improves the daily match."""

    def __init__(self,dataset,device,earlier,protocol):
        super().__init__(dataset,device,earlier,protocol)
        last = max(1,min(8,(self.end-1)//(3*self.period)))
        candidates = torch.arange(1,last+1,device=device)*self.period
        changes = self.aggregate[:self.end].diff()
        index = torch.arange(last*self.period,len(changes),device=device)
        innovations = (changes[index,None]-changes[index[:,None]-candidates]).abs()
        fold = torch.stack([split.mean(0) for split in innovations.tensor_split(3)])
        risk = fold.median(0).values
        ratio = risk/risk[0].clamp_min(1.e-6)
        objective = ratio + (.004*candidates/self.period)
        best = objective.argmin()
        skill = ((1.-ratio[best]-.035)/.22).clamp(0.,1.)
        self.secondary_period = int(candidates[best])
        self.secondary_strength = skill*self.period_strength

    def select_neighbors(self,cost,valid,panel,recurrence,origin):
        offset = (origin[:,None]-self.archive[None]).remainder(self.secondary_period)
        distance = (torch.pi*offset/self.secondary_period).sin().square()
        magnitude = (cost.masked_fill(~valid,0.).sum(1,keepdim=True)/
                     valid.sum(1,keepdim=True).clamp_min(1)).clamp_min(.02)
        return super().select_neighbors(cost+.90*magnitude*self.secondary_strength*distance,
                                        valid,panel,recurrence,origin)


class VolatilityTransferHistory(PhaseMetricHistory):
    """Move each historical path between its observed and current volatility units."""

    def transitions(self,x,origin,panel,recurrence):
        outcome,memory,age,phase = super().transitions(x,origin,panel,recurrence)
        evidence = self.endpoint_reliability*(1.-self.period_strength)
        if float(evidence)==0.:
            return outcome,memory,age,phase
        x_scale = self.scale[None,:,None]
        x_center = self.center[None,:,None]
        scale = x_scale[:,None]
        center = x_center[:,None]
        floor = (.04*self.center.clamp_min(.001*self.center.mean()))[None,None,:,None]
        current = ((x[:,:,0]*x_scale+x_center).clamp_min(0.)[:,None]+floor).log()
        previous = ((memory[...,0,:]*scale+center).clamp_min(0.)+floor).log()
        future = ((outcome*scale+center).clamp_min(0.)+floor).log()
        current_returns = current.diff(dim=-1)
        past_returns = previous.diff(dim=-1)
        current_risk = current_returns.square().mean(-1,keepdim=True)
        past_risk = past_returns.square().mean(-1,keepdim=True)
        current_panel = (current_returns*self.weights[None,None,:,None]).sum(2,keepdim=True)
        past_panel = (past_returns*self.weights[None,None,:,None]).sum(2,keepdim=True)
        panel_ratio = ((current_panel.square().mean(-1,keepdim=True)+1.e-6)
                       /(past_panel.square().mean(-1,keepdim=True)+1.e-6)).log()
        component = ((current_risk+1.e-6)/(past_risk+1.e-6)).log()
        log_stretch = (.70*panel_ratio+.30*component).clamp(-.9,.9)*evidence*.5
        anchor = previous[...,-1:]
        displacement = future-anchor
        rebased = (anchor+log_stretch.exp()*displacement).exp()-floor
        candidate = (rebased.clamp_min(0.)-center)/scale
        return candidate,memory,age,phase


class InnovationMetricHistory(PhaseMetricHistory):
    """Retrieve analogs in the geometry of causal increment variance."""

    def __init__(self,dataset,device,earlier,protocol):
        super().__init__(dataset,device,earlier,protocol)
        descriptors = self.variogram(self.archive_panel[:,0])
        self.variogram_atoms = descriptors
        centered = descriptors-descriptors.mean(0)
        gram = centered.T@centered/len(descriptors)
        ridge = torch.eye(gram.shape[0],device=device,dtype=gram.dtype)
        self.variogram_root = torch.linalg.cholesky(gram+.25*ridge)

    def variogram(self,values):
        return torch.stack([(.0001+(values[...,lag:]-values[...,:-lag]).square().mean(-1)).log()
                            for lag in (1,2,4,8)],-1)

    def select_neighbors(self,cost,valid,panel,recurrence,origin):
        change = self.variogram(panel[:,0])[:,None]-self.variogram_atoms[None]
        standardized = torch.linalg.solve_triangular(
            self.variogram_root,change.transpose(1,2),upper=False)
        distance = standardized.square().mean(1).clamp(max=8.)
        magnitude = (cost.masked_fill(~valid,0.).sum(1,keepdim=True)/
                     valid.sum(1,keepdim=True).clamp_min(1)).clamp_min(.02)
        evidence = self.endpoint_reliability*(1.-self.period_strength)
        adjusted = cost+.54*evidence*magnitude*distance
        return super().select_neighbors(adjusted,valid,panel,recurrence,origin)


class CausalSpreadHistory(PhaseMetricHistory):
    """Store fit-only increment scales for the local backcast comparison."""

    def __init__(self,dataset,device,earlier,protocol):
        super().__init__(dataset,device,earlier,protocol)
        fitting = self.aggregate[:self.end]
        self.spread_prior = self.increment_variance(fitting)

    @staticmethod
    def increment_variance(values):
        return torch.stack([(values[...,lag:]-values[...,:-lag]).square().mean(-1)
                            for lag in (1,2,4,8)],-1).clamp_min(1.e-8)

    def calibration_evidence(self,panel):
        # The two subwindows are fully visible and precede the forecast.
        span = panel.shape[-1]
        split = max(9,min(span-9,2*span//3))
        observed = self.increment_variance(panel[...,split:])
        local = self.increment_variance(panel[...,:split])
        noise = .08*self.spread_prior
        local_error = ((observed+noise).log()-(local+noise).log()).abs().mean(-1)
        prior_error = ((observed+noise).log()-(self.spread_prior+noise).log()).abs().mean(-1)
        return (.12+.88*(3.*(prior_error-local_error)-.35).sigmoid())[:,None]


class TailCalibrationHistory(PhaseMetricHistory):
    """Estimate asymmetric log-innovation quantiles within each observed phase."""

    def __init__(self,dataset,device,earlier,protocol):
        super().__init__(dataset,device,earlier,protocol)
        p = self.period
        offset = torch.arange(p,self.end,device=device)
        logged = (self.aggregate[:self.end]+.025).log()
        error = logged[offset]-logged[offset-p]
        levels = torch.arange(9,device=device,dtype=error.dtype)/8.
        pooled = torch.quantile(error,levels)
        table = []
        for phase in range(p):
            difference = (offset-phase).remainder(p)
            mask = (difference<=1)|(difference>=p-1)
            observed = error[mask]
            trust = len(observed)/(len(observed)+28.)
            local = torch.quantile(observed,levels)
            table.append(torch.lerp(pooled,local,trust))
        self.phase_tails = torch.stack(table).clamp(-2.2,2.2)


class PhaseEvidenceHistory(PhaseMetricHistory):
    """Test endpoint continuation against the inferred physical period."""

    def __init__(self,dataset,device,earlier,protocol):
        super().__init__(dataset,device,earlier,protocol)
        h, p = self.horizon,self.period
        origins = torch.arange(p,self.end-h+1,h,device=device)
        lead = torch.arange(h,device=device)
        sample = self.normalized[:,:self.end]
        target = sample[:,origins[:,None]+lead]
        phase = sample[:,origins[:,None]+lead.remainder(p)-p]
        endpoint = sample[:,origins-1,None]
        phase_error = (target-phase).square().mean((0,2))
        endpoint_error = (target-endpoint).square().mean((0,2))
        ratio = ((endpoint_error+1.e-6)/(phase_error+1.e-6)).median()
        relative = ((1.-ratio)/.35).clamp(0.,1.)
        relevant = self.period_strength>.15
        self.spread_reliability = torch.where(
            relevant,torch.minimum(self.endpoint_reliability,relative),self.endpoint_reliability)


class CalendarPhaseHistory(PhaseMetricHistory):
    """Represent known forecast timestamps on daily and weekly circles."""

    def __init__(self,dataset,device,earlier,protocol):
        import pandas as pd

        super().__init__(dataset,device,earlier,protocol)
        length = max(int(max(self.test_origins))+self.horizon,self.data.shape[-1])
        index = pd.period_range(self.start,periods=length,freq=self.start.freq)
        minute = torch.as_tensor(index.hour.to_numpy()*60+index.minute.to_numpy(),
                                 device=device,dtype=self.data.dtype)/1440.
        week = (torch.as_tensor(index.dayofweek.to_numpy(),device=device,dtype=self.data.dtype)
                +minute)/7.
        coordinates = 2.*torch.pi*torch.stack((minute,week,2.*week),-1)
        self.calendar = torch.cat((coordinates.sin(),coordinates.cos()),-1)


class GaugeHistory(PeriodHistory):
    """Compute each continuation in its precursor's robust affine chart."""

    def transitions(self,x,origin,panel,recurrence):
        outcome,memory,age,phase = super().transitions(x,origin,panel,recurrence)
        query = x[:,:,0]
        past = memory[...,0,:]
        center = query.median(-1,keepdim=True).values
        location = past.median(-1,keepdim=True).values
        radius = (query-center).abs().median(-1,keepdim=True).values
        historical_radius = (past-location).abs().median(-1,keepdim=True).values
        contrast = (center[:,None]-location).abs()/(.10+radius[:,None]+historical_radius)
        strength = self.period_strength*(.42+.58*contrast.tanh())
        # A period shorter than the horizon allows a local level gauge to
        # be disentangled from the periodic shape within one forecast.
        cycles = max(0.,min(1.,(self.horizon/self.period-1.)/2.))
        gain = (.13+.73*cycles)*(1.-self.endpoint_reliability)*strength
        ratio = ((radius[:,None]+.12)/(historical_radius+.12)).log().clamp(-.7,.7)
        stretch = (.55*gain*ratio).exp()
        shift = (gain*(center[:,None]-location)).clamp(-1.4,1.4)
        outcome = location+(outcome-location)*stretch+shift
        memory = location[:,:,:,None]+(memory-location[:,:,:,None])*stretch[:,:,:,None]+shift[:,:,:,None]
        return outcome,memory,age,phase


class InnovationTransport(TransitionTransport):
    """Estimate a local correction field from completed forecast transitions."""

    def __init__(self, channels, horizon, chart="local"):
        super().__init__(channels, "calibrated", horizon)
        self.chart = chart
        self.ablation = None
        self.orthogonal_radius = chart == "orthogonal"
        self.correction = blend_head(17, 10, 40)
        self.correlation = blend_head(17, 3, 32)
        self.phase_projection = blend_head(14 if chart=="calendar-transport" else 8,5,32)
        self.moment_gate = blend_head(8,1,24)
        self.periodic_action = blend_head(8,6,24)
        self.variogram_gate = blend_head(6,1,24)
        self.velocity_projection = blend_head(10, 4, 40)
        if chart=="phase-spread":
            self.split_gate = blend_head(6,4,24)
        if chart in ("spectral-radius","spectral-exact","spectral-connection","spectral-residual","spectral-guided","spectral-retrieval","predictive-spectrum","predictive-partial-spectrum","joint-spectrum","spectral-search","low-rank-spectrum","spectral-pullback","spectral-energy","relative-spectrum","anchored-spectrum","local-spectrum","calibrated-spectrum","predictive-spectrum-control"):
            if chart in ("predictive-spectrum", "predictive-partial-spectrum", "joint-spectrum", "spectral-search", "low-rank-spectrum", "spectral-pullback", "spectral-energy", "relative-spectrum", "anchored-spectrum", "local-spectrum", "calibrated-spectrum"):
                rank = 8 if chart in ("joint-spectrum", "spectral-search", "low-rank-spectrum", "spectral-pullback", "relative-spectrum", "anchored-spectrum", "local-spectrum", "calibrated-spectrum") else 4
                if chart == "low-rank-spectrum":
                    self.predictive_metric = LowRankSpectralMetric(channels, rank)
                else:
                    self.predictive_metric = PredictiveSpectralMetric(channels, rank, local=chart=="local-spectrum")
            elif chart in ("spectral-retrieval", "predictive-spectrum-control"):
                self.spectral_frame = SpectralFrame(channels)
            else:
                self.spectral_radius = SpectralRadius(channels)
        if chart=="rank-coupling":
            self.rank_coupling = ForecastRankCoupling()
        if chart=="radial-quantile":
            self.radius_quantile = RadialQuantileField()
        if chart=="clock-connection":
            self.path_connection = CausalClockConnection()
        if chart=="defect-transport":
            self.defect_field = blend_head(6,3,24)
        if chart=="adaptive-tails":
            self.tail_gate = blend_head(7,1,24)
        time = (torch.arange(horizon, dtype=torch.float32)+.5)/horizon
        basis = torch.stack((torch.ones_like(time),
                             2.**.5*torch.cos(torch.pi*time),
                             2.**.5*torch.cos(2.*torch.pi*time),
                             2.**.5*torch.cos(3.*torch.pi*time),
                             2.**.5*torch.cos(4.*torch.pi*time)), -1)
        self.register_buffer("basis", basis)

    def forward(self,x,origins,context,return_moved=False):
        if context.observation_mask is not None:
            x = x*context.observation_mask
        residual = None
        use_residual = self.chart=="spectral-residual" or return_moved
        post_shift = getattr(self,"post_shift_action",False) and not getattr(self,"warm_use_full_shift",False)
        if post_shift:
            paths,weights,displacement = super().forward(x,origins,context,return_displacement=True)
        elif use_residual and context.use_spectral_matching:
            paths,weights,residual = super().forward(x,origins,context,return_spectrum=True)
        else:
            paths,weights = super().forward(x,origins,context)
        if self.chart in ("base", "response", "orthogonal", "gauge"):
            return paths, weights

        if self.chart in ("phase-mass","seasonal", "rebase", "quotient", "moment", "phase-drift", "cyclic-prox", "harmonic", "intrinsic", "phase-support", "phase-archive", "phase-transition", "balanced-volume", "balanced-volume-safe", "packed","phase-metric","phase-location","phase-sphere","conserved-shape","phase-endpoint","positive-variance","phase-torus","phase-evidence","phase-shock","learned-spread","path-score","phase-factor","observed-orbit","factor-variance","innovation-metric","causal-spread","bounded-score","cyclic-warp","calendar-transport","temporal-transport","phase-robust","local-mass-transport","scale-equivariant","volatility-transfer","balanced-risk","phase-tails","phase-spread","adaptive-tails","averaged-transport","local-phase-trust","defect-transport","prequential-transport","conditional-score","clock-connection","nested-prequential","radial-quantile","tower-transport","spectral-radius","spectral-exact","spectral-connection","credible-prequential","spectral-residual","rank-coupling","spectral-guided","spectral-retrieval","predictive-spectrum","predictive-partial-spectrum","joint-spectrum","spectral-search","low-rank-spectrum","spectral-pullback","spectral-energy","relative-spectrum","anchored-spectrum","local-spectrum","calibrated-spectrum","predictive-spectrum-control"):
            phase = paths if self.ablation in ("phase", "recenter") else self.phase_retraction(x,context,paths,weights,origins=origins)
            if self.chart in ("intrinsic","packed","phase-metric","phase-sphere","conserved-shape","phase-endpoint","positive-variance","phase-torus","phase-evidence","phase-shock","learned-spread","path-score","phase-factor","observed-orbit","factor-variance","innovation-metric","causal-spread","bounded-score","cyclic-warp","calendar-transport","temporal-transport","phase-robust","local-mass-transport","scale-equivariant","volatility-transfer","balanced-risk","phase-tails","phase-spread","adaptive-tails","averaged-transport","local-phase-trust","defect-transport","prequential-transport","conditional-score","clock-connection","nested-prequential","radial-quantile","tower-transport","spectral-radius","spectral-exact","spectral-connection","credible-prequential","spectral-residual","rank-coupling","spectral-guided","spectral-retrieval","predictive-spectrum","predictive-partial-spectrum","joint-spectrum","spectral-search","low-rank-spectrum","spectral-pullback","spectral-energy","relative-spectrum","anchored-spectrum","local-spectrum","calibrated-spectrum","predictive-spectrum-control"):
                if self.ablation != "spread":
                    phase = self.variogram_retraction(x,context,phase,weights)
            if return_moved:
                moved = self.spectral_radius(phase,weights,x,context,residual)
                return phase,weights,moved
            if self.chart in ("spectral-radius","spectral-exact","spectral-connection","spectral-residual"):
                phase = self.spectral_radius(phase,weights,x,context,residual)
            if self.chart=="radial-quantile":
                width = min(8*self.horizon,context.contiguous_observed)
                phase = self.radius_quantile(phase,weights,x[...,-width:],context)
            if self.chart=="defect-transport":
                phase = self.defect_retraction(x,context,phase)
            if self.chart=="factor-variance":
                phase = self.factor_variance_retraction(x,context,phase,weights)
            if self.chart in ("phase-endpoint","factor-variance","innovation-metric","volatility-transfer"):
                phase = self.endpoint_retraction(x,context,phase,weights)
            if self.chart in ("phase-tails","adaptive-tails"):
                phase = self.tail_retraction(x,context,phase,weights,origins)
            if self.chart=="rank-coupling":
                width = min(8*self.horizon,context.contiguous_observed)
                return self.rank_coupling(phase,weights,x[...,-width:],context)
            if self.chart=="phase-spread":
                return self.split_measure(x,context,phase,weights)
            if hasattr(self,"forecast_mass_calibration"):
                visible = x[...,-self.horizon:]*context.scale[:,None]+context.center[:,None]
                weights = self.forecast_mass_calibration(phase,weights,visible.sum(1),context.level)
            if hasattr(self,"archive_phase_balanced_law"):
                recent = x[...,-self.horizon:]*context.scale[:,None]+context.center[:,None]
                return self.archive_phase_balanced_law(phase,weights,recent,context.level)
            if hasattr(self,"archive_path_handoff"):
                return self.archive_path_handoff(phase,weights,context.scale,context.level)
            if hasattr(self,"conditional_segment_measure"):
                observed = x[...,-self.horizon:]*context.scale[:,None]+context.center[:,None]
                return self.conditional_segment_measure(phase,weights,observed.sum(1),context.level)
            if hasattr(self,"archive_group_coupling"):
                observed = x[...,-self.horizon:]*context.scale[:,None]+context.center[:,None]
                return self.archive_group_coupling(phase,weights,observed,context)
            if post_shift:
                phase = (phase+(self.archive_shift_gain-1.)*displacement).clamp_min(0.)
            return phase,weights
        if self.chart == "drift":
            return self.integrated_retraction(x,context,paths,weights),weights
        if self.chart == "posterior":
            return self.orbit_posterior(x,context,paths,weights),weights
        if self.chart in ("variogram","triangular","variogram-increment"):
            return self.variogram_retraction(x,context,paths,weights,coupling=self.chart=="triangular"),weights

        h = self.horizon
        # The eight blocks below are contiguous and directly observed under
        # both published lag schedules. Each response is already in the past.
        days = x[..., -8*h:].unflatten(-1, (8,h)).flip(-2)
        panel = (days*context.weights[None,:,None,None]).sum(1)
        scale_to_physical = context.scale.sum()/context.level
        physical = (1.+scale_to_physical*panel).clamp_min(0.)
        predecessor, successor = physical[:,1:7], physical[:,:6]
        previous = physical[:,2:8]
        endpoint = context.endpoint_reliability
        reference = torch.lerp(predecessor, predecessor[..., -1:].expand_as(predecessor), endpoint)
        present = torch.lerp(physical[:,0], physical[:,0,-1:].expand_as(physical[:,0]), endpoint)
        active = physical[:,:7].mean(1)
        quiet = (active < .06*active.amax(-1,keepdim=True)).float().mean(-1,keepdim=True)
        # A curve with little mass at some hours lives near the boundary of
        # the positive cone. A multiplicative retraction respects that face.
        multiplicative = (2.8*quiet).clamp(0.,1.)
        floor = .07
        chart_error = torch.lerp(successor-reference,
                                 (successor+floor).log()-(reference+floor).log(),
                                 multiplicative[:,None])
        velocity = (predecessor-previous)@self.basis[:,:3]/h
        query_velocity = (physical[:,0]-physical[:,1])@self.basis[:,:3]/h
        location = predecessor@self.basis[:,:3]/h
        query_location = physical[:,0]@self.basis[:,:3]/h

        # Estimate the tangent response by a signed local-linear projection.
        # The intercept transports past errors to the current coordinate.
        coordinate = torch.cat((location-query_location[:,None],
                                velocity-query_velocity[:,None]), -1)
        rms = (.006+coordinate.square().mean(1,keepdim=True)).sqrt()
        coordinate = (coordinate/rms).clamp(-4.,4.)
        past = torch.arange(6,device=x.device,dtype=x.dtype)
        response = chart_error@self.basis/h
        p = (-.30*coordinate.square().mean(-1)-.12*past).softmax(-1)
        design = torch.cat((torch.ones_like(coordinate[...,:1]),coordinate),-1)
        weighted = design*p[...,None]
        eye = torch.eye(design.shape[-1],device=x.device,dtype=x.dtype)
        moment = weighted.transpose(-1,-2)@design+.23*eye
        fit = torch.linalg.solve(moment, weighted.transpose(-1,-2)@response)
        estimated_error = fit[:,0]@self.basis.T
        conditional_variance = (p[...,None]*(response-design@fit).square()).sum(1)
        noise = (conditional_variance+.00005).sqrt()
        mean_response = (p[...,None]*response).sum(1)

        weighted_mean = (paths*weights[:,None,:,None]).sum(2)
        base = weighted_mean.sum(1)/context.level
        present_chart = torch.lerp(present,(present+floor).log(),multiplicative)
        base_chart = torch.lerp(base,(base+floor).log(),multiplicative)
        gap = ((present_chart+estimated_error-base_chart)@self.basis/h)
        descriptor = torch.cat((gap, mean_response, noise, quiet,
                                endpoint.expand(len(x),1)), -1)
        control, width = self.correction(descriptor.clamp(-5.,5.)).chunk(2,-1)
        signal = fit[:,0].abs()/(noise+fit[:,0].abs()+.005)
        effective = p.square().sum(-1,keepdim=True).reciprocal()
        local_reliability = signal*(effective-1.)/effective
        # Start close to the already measured forecasting model. The same
        # proper score learns a signed correction in each tangent direction.
        trust = (.05+.40*control.tanh()) * (.25+.75*local_reliability)
        if self.chart in ("validated","atlas"):
            # Score each pseudo-origin using exclusively older completed
            # errors. A direction with no out-of-time skill has zero update.
            difference = coordinate[:,:,None]-coordinate[:,None]
            squared = difference.square().mean(-1)
            older = past[None,:]>past[:,None]
            neighbors = (-.35*squared-.12*(past[None,:]-past[:,None]).abs())
            neighbor_weight = neighbors[:,:4].masked_fill(~older[:4],-torch.inf).softmax(-1)
            hindcast = neighbor_weight@response
            residual = response[:,:4]
            raw_error = residual.square().mean(1)
            corrected_error = (residual-hindcast).square().mean(1)
            skill = ((raw_error-corrected_error)/(.00008+raw_error)).clamp(0.,1.)
            trust = (.08+.36*control.tanh())*(.45+.55*local_reliability)*skill
        delta = ((trust*gap)@self.basis.T).clamp(-.28,.28)
        unit = context.center.clamp_min(0.)
        station = unit/unit.sum().clamp_min(1.e-6)
        absolute = delta*context.level
        additive = paths + absolute[:,None,None,:]*station[None,:,None,None]
        logarithmic = paths*(delta.exp())[:,None,None,:]
        moved = torch.lerp(additive, logarithmic, multiplicative[:,None,None])
        if self.chart in ("correlation", "coupled"):
            # Describe shared increments by low-frequency directions, then
            # pull the forecast tangent into their empirical correlation
            # geometry. The operator is factored through the directions.
            departure = (days[:,:,:3]-days[:,:,1:4])@self.basis / h
            directions = departure.flatten(-2)
            directions = directions/(.001+directions.square().sum(-1,keepdim=True)).sqrt()
            gram = directions.transpose(-1,-2)@directions
            size = gram.square().sum((-1,-2)).clamp_min(1.).sqrt()
            path_marginal = moved if self.chart == "coupled" else paths
            center = (path_marginal*weights[:,None,:,None]).sum(2,keepdim=True)
            deviation = (path_marginal-center)/context.scale[None,:,None,None]
            coordinates = torch.einsum("bcr,bckh->brkh", directions, deviation)
            coupling = torch.einsum("bcr,brkh->bckh", directions, coordinates)
            coupling = (coupling-deviation*directions.square().sum(-1)[:,:,None,None])/size[:,None,None,None]
            mass,angle,gate = self.correlation(descriptor.clamp(-5.,5.)).tanh().unbind(-1)
            response = mass[:,None,None,None]*coupling.mean(-1,keepdim=True)
            response = response+angle[:,None,None,None]*(coupling-coupling.mean(-1,keepdim=True))
            response = .45*(1.-.85*multiplicative[:,None,None])*response
            if self.chart == "coupled":
                response = response*(1.+.5*gate[:,None,None,None])
            return (path_marginal+response*context.scale[None,:,None,None]).clamp_min(0.),weights
        if self.chart == "atlas":
            location = moved.clamp_min(0.)
            # Only cycles completed within the forecast horizon identify a
            # repeatable short-period shape independently of the long drift.
            cycles = max(0.,min(1.,(h/context.period-1.)/2.))
            return self.phase_retraction(x,context,location,weights,cycles),weights
        if self.chart in ("local", "validated"):
            return moved.clamp_min(0.), weights

        chart_width = ((.22*width.tanh()*local_reliability)@self.basis.T).exp()
        center = (moved*weights[:,None,:,None]).sum(2,keepdim=True)
        moved = center+chart_width[:,None,None,:]*(moved-center)
        return moved.clamp_min(0.), weights


    def variogram_retraction(self,x,context,paths,weights,coupling=False):
        # A conditional semivariogram defines a lead-time metric. Move the
        # predicted spread according to that metric without shifting its mean.
        h = self.horizon
        width = min(8*h,context.contiguous_observed)
        x = x[...,-width:]
        panel = (x*context.scale[None,:,None]).sum(1)/context.level
        time = torch.arange(width,device=x.device)
        lag = torch.arange(1,h+1,device=x.device)
        offsets = time[None]-lag[:,None]
        mask = offsets>=0
        delta = panel[:,None,:]-panel[:,offsets.clamp_min(0)]
        count = mask.sum(-1).clamp_min(1.)
        lag_risk = (delta.square()*mask).sum(-1)/count
        noise = panel.diff().square().mean(-1,keepdim=True).clamp_min(1.e-8)
        reliability = count/(count+2.*lag)
        physical = paths.sum(1)/context.level
        mean_total = (physical*weights[...,None]).sum(1,keepdim=True)
        forecast_variance = ((physical-mean_total).square()*weights[...,None]).sum(1)
        stochastic = reliability*lag_risk+(1.-reliability)*lag*noise
        relative = ((stochastic+.10*noise)/(forecast_variance+.10*noise)).log()
        descriptor = torch.cat((relative[:,:1],relative.mean(-1,keepdim=True),relative[:,-1:],
                                reliability.mean().expand(len(x),1),noise.log(),
                                panel.diff().mean(-1,keepdim=True)/(noise.sqrt()+.002)), -1)
        control = self.variogram_gate(descriptor.clamp(-8.,8.))
        evidence = getattr(context,"spread_reliability",context.endpoint_reliability)
        if self.chart == "learned-spread":
            # Start at the identity and let the proper scoring loss decide
            # whether the observed variogram indicates expansion or contraction.
            rate = .65*control.tanh()*evidence
        else:
            rate = (.15+.60*control.sigmoid())*evidence
        if self.chart=="causal-spread":
            rate = rate*context.calibration_evidence(panel)
        scale = (.5*rate*relative.clamp(-1.8,1.8)).exp()[:,None,None]
        mean = (paths*weights[:,None,:,None]).sum(2,keepdim=True)
        if coupling and float(context.endpoint_reliability)>0.:
            # Whitening and coloring in causal order transports the lead
            # covariance, not only the marginal confidence interval widths.
            centered = physical-mean_total
            earlier = centered*weights[...,None]
            covariance = earlier.transpose(-1,-2)@centered
            sd = (stochastic/lag).clamp_min(1.e-8).sqrt()
            horizon_min = torch.minimum(lag[:,None],lag[None,:])
            prior = horizon_min*sd[:,:,None]*sd[:,None,:]
            eye = torch.eye(h,device=x.device,dtype=x.dtype)
            ridge = (.035*forecast_variance.mean(-1)+1.e-7)[:,None,None]*eye
            desired = torch.lerp(covariance,prior,rate[:,None])
            source_root = torch.linalg.cholesky(covariance+ridge)
            target_root = torch.linalg.cholesky(desired+ridge)
            centered_paths = (paths-mean).flatten(1,2).transpose(1,2)
            latent = torch.linalg.solve_triangular(source_root,centered_paths,upper=False)
            image = (target_root@latent).transpose(1,2).unflatten(1,paths.shape[1:3])
            moved = (mean+image).clamp_min(0.)
        elif self.chart in ("positive-variance","learned-spread","causal-spread"):
            # A positive power action preserves each path's zero support
            # and ranks. A common factor restores the original first moment.
            floor = (.01*context.center.clamp_min(.001*context.center.mean()))[None,:,None,None]
            log_radius = (paths/(mean+floor)).log1p()
            scaled = paths*((scale-1.)*log_radius).exp()
            size = (scaled*weights[:,None,:,None]).sum(2,keepdim=True)
            safe_size = torch.where(size>0.,size,1.)
            factor = torch.where(size>0.,mean/safe_size,1.)
            moved = scaled*factor
        else:
            moved = (mean+scale*(paths-mean)).clamp_min(0.)
        return torch.where(evidence>0.,moved,paths)

    def split_measure(self,x,context,paths,weights):
        """Split each atom symmetrically along observed log-volatility directions."""
        width = min(8*self.horizon,context.contiguous_observed)
        physical = (x[...,-width:]*context.scale[None,:,None]+context.center[None,:,None]).clamp_min(0.)
        floor = (.025*context.center.clamp_min(.001*context.center.mean()))[None,:,None]
        output = (physical+floor).log().diff(dim=-1)
        panel = (physical.sum(1)/context.level+.025).log().diff(dim=-1)
        recent = panel[...,-min(6,width-1):]
        rms = (.0001+panel.square().mean(-1,keepdim=True)).sqrt()
        local = (.0001+recent.square().mean(-1,keepdim=True)).sqrt()
        variation = (.0001+output.square().mean(-1,keepdim=True)).sqrt()
        features = torch.cat((rms.log(),local.log(),
                              panel.mean(-1,keepdim=True),recent.mean(-1,keepdim=True),
                              context.period_strength.expand(len(x),1),
                              context.endpoint_reliability.expand(len(x),1)),-1)
        control = self.split_gate(features.clamp(-8.,8.))
        axis = torch.arange(paths.shape[2],device=x.device,dtype=x.dtype)
        rotation = torch.stack((torch.cos(2.*torch.pi*axis/len(axis)),
                                torch.sin(2.*torch.pi*axis/len(axis))),-1)
        directions = (rotation@self.basis[:,1:3].T)[None,None]
        gain = (.08+.65*control[:,:1].sigmoid())[:,None,None]
        scale = (.65*local[:,None]+.35*variation).clamp(.018,.75)
        tilt = (control[:,1:4].tanh()@self.basis[:,0:3].T)[:,None,None]
        perturb = (gain*scale[:,:,None]*(.60+.55*directions+tilt)).tanh()
        more,less = paths*(1.+perturb),paths*(1.-perturb)
        return torch.cat((more,less),dim=2),torch.cat((weights,weights),dim=1)*.5

    def tail_retraction(self,x,context,paths,weights,origins):
        """Move aggregate tails monotonically while preserving each composition."""
        if float(context.period_strength)==0.:
            return paths
        physical = paths.sum(1)/context.level
        values,order = physical.sort(dim=1)
        ranked = weights[:,:,None].expand_as(physical).gather(1,order)
        cumulative = ranked.cumsum(1)
        center = (cumulative>=.5).to(torch.int64).argmax(1,keepdim=True)
        log_values = (values+.025).log()
        median = log_values.gather(1,center)
        rank = (8.*(cumulative-.5*ranked)).clamp(0.,8.-1.e-5)
        left = rank.floor().long()
        weight = rank-left
        lead = torch.arange(self.horizon,device=paths.device)
        table = context.phase_tails[(origins[:,None]+lead).remainder(context.period)]
        table = table.transpose(1,2)
        standard = torch.lerp(table.gather(1,left),table.gather(1,left+1),weight)
        standard = standard-table[:,4:5]
        old = log_values-median
        evidence = context.period_strength.expand(len(paths),1)
        mismatch = standard-old
        features = torch.cat((mismatch.mean((1,2))[:,None],
                              mismatch.abs().mean((1,2))[:,None],
                              median.mean(-1),evidence,
                              (old.square().mean((1,2))+.0001).sqrt()[:,None],
                              (standard.square().mean((1,2))+.0001).sqrt()[:,None]),-1)
        if self.chart=="adaptive-tails":
            width = min(context.contiguous_observed,8*self.horizon)
            recent = x[...,-width:]
            observed = ((recent*context.scale[None,:,None]+context.center[None,:,None])
                        .clamp_min(0.).sum(1)/context.level+.025).log()
            p = context.period
            errors = observed[:,p:]-observed[:,:-p]
            observed_positions = torch.arange(p,width,device=x.device)-width
            indices = (origins[:,None]+observed_positions).remainder(p)
            prior = context.phase_tails[indices]
            spread = (.18+prior[...,6]-prior[...,2]).clamp_min(.05)
            magnitude = ((errors-prior[...,4]).abs()/spread).mean(-1,keepdim=True)
            agreement = (1.+(magnitude-.5).clamp_min(0.).square()).reciprocal()
            conditional = torch.cat((features,magnitude),-1)
            strength = (.75*(self.tail_gate(conditional.clamp(-6.,6.))-1.25).sigmoid())
            amount = strength*evidence*agreement
        else:
            amount = (.12+.62*self.variogram_gate(features.clamp(-6.,6.)).sigmoid())*evidence
        transformed = (median+torch.lerp(old,standard,amount[:,None])).exp()-.025
        forecast = torch.empty_like(physical).scatter(1,order,transformed.clamp_min(0.))
        scale = (forecast/torch.where(physical>0.,physical,1.)).clamp_max(8.)
        return paths*scale[:,None]

    def factor_variance_retraction(self,x,context,paths,weights):
        """Color joint log deviations in an observable low-rank cross-series space."""
        width = min(8*self.horizon,context.contiguous_observed)
        physical = (x[...,-width:]*context.scale[None,:,None]+context.center[None,:,None]).clamp_min(0.)
        floor = (.03*context.center.clamp_min(.001*context.center.mean()))[None,:,None]
        returns = (physical+floor).log().diff(dim=-1)
        returns = returns-returns.mean(-1,keepdim=True)
        rank = min(4,returns.shape[1],returns.shape[-1])
        taps = torch.linspace(0,returns.shape[-1]-1,rank,device=x.device).round().long()
        basis = torch.linalg.qr(returns[...,taps],mode="reduced").Q
        history = basis.transpose(1,2)@returns
        expected_covariance = (history@history.transpose(1,2))/(4.*(width-2))

        probability = weights[:,None,:,None]
        expectation = (paths*probability).sum(2,keepdim=True)
        logged = (paths/(expectation+floor[:,:,None])).log1p()
        deviations = logged-(logged*probability).sum(2,keepdim=True)
        leads = torch.arange(1,self.horizon+1,device=x.device,dtype=x.dtype).sqrt()
        projected = (basis.transpose(1,2)@(deviations/leads).flatten(2)).unflatten(
            -1,paths.shape[2:])
        weighted = (projected*probability).flatten(2)
        coordinates = projected.flatten(2)
        empirical = weighted@coordinates.transpose(1,2)/self.horizon

        average = empirical.diagonal(dim1=-2,dim2=-1).mean(-1)
        ridge = (2.e-6+.12*average)[:,None,None]*torch.eye(rank,device=x.device)
        evidence = .45*context.endpoint_reliability
        wanted = torch.lerp(empirical,expected_covariance,evidence)
        original = torch.linalg.cholesky(empirical+ridge)
        updated = torch.linalg.cholesky(wanted+ridge)
        latent = torch.linalg.solve_triangular(original,coordinates,upper=False)
        correction = (basis@(updated@latent-coordinates)).unflatten(-1,paths.shape[2:])
        transformed = paths*(leads*correction).clamp(-.25,.25).exp()
        mass = (transformed*probability).sum(2,keepdim=True)
        safe_mass = torch.where(mass>0.,mass,1.)
        transformed = transformed*torch.where(mass>0.,expectation/safe_mass,1.)
        return torch.where(evidence>0.,transformed,paths)

    def endpoint_retraction(self,x,context,paths,weights):
        """Calibrate positive curves using the direction of local log returns."""
        width = min(8*self.horizon,context.contiguous_observed)
        physical = (x[...,-width:]*context.scale[None,:,None]
                    +context.center[None,:,None]).clamp_min(0.)
        floor = (.03*context.center.clamp_min(.001*context.center.mean()))[None,:,None]
        increments = (physical+floor).log().diff(dim=-1)
        time = torch.arange(increments.shape[-1],device=x.device,dtype=x.dtype)
        probability = (.11*time).softmax(0)
        impulse = (increments*probability).sum(-1,keepdim=True)
        noise = ((increments-impulse).square()*probability).sum(-1,keepdim=True)
        coherence = (impulse.square()/(noise+.0001)).clamp(0.,1.)
        panel = (impulse*context.weights[None,:,None]).sum(1,keepdim=True)
        contrast = impulse-panel
        lead = torch.arange(1,self.horizon+1,device=x.device,dtype=x.dtype)[None,None]
        progress = lead/(1.+lead/self.horizon)
        anchor = (physical[...,-1:]+floor) * ((.40*panel+.65*coherence*contrast)*progress).clamp(-.12,.12).exp()
        mean = (paths*weights[:,None,:,None]).sum(2)
        residual = (anchor/(mean+floor)).log().clamp(-.18,.18)
        noise_level = (noise*context.weights[None,:,None]).sum(1,keepdim=True)
        support = (1.+18.*noise_level.sqrt()).reciprocal()
        amount = .52*context.endpoint_reliability*support
        step = amount*residual
        return paths*step.exp()[:,:,None]

    def orbit_posterior(self,x,context,paths,weights):
        h = self.horizon
        history = x[...,-min(8*h,context.contiguous_observed):]
        width = history.shape[-1]
        period = context.periods
        norm = (history*context.weights[None,:,None]).sum(1)
        t = torch.arange(width,device=x.device)
        # Compare a period only on pairs available for every candidate.
        begin = int(period.max())
        prev = norm[:,(t[None,begin:]-period[:,None])]
        current = norm[:,None,begin:]
        discrepancy = (current-prev).abs()
        recency = torch.linspace(.16,1.,discrepancy.shape[-1],device=x.device)
        recent_risk = (discrepancy*recency).sum(-1)/recency.sum()
        null = norm.diff().abs().mean(-1,keepdim=True)
        posterior = (context.period_prior[None] - 2.*recent_risk/(null+.025)).softmax(-1)

        steps = torch.arange(h,device=x.device)
        offsets = ((steps[None]%period[:,None])-period[:,None])+width
        latest = history[...,offsets]
        past_offsets = offsets-period[:,None]
        one_older = history[...,past_offsets.clamp_min(0)]
        one_older = torch.where((past_offsets>=0)[None,None],one_older,latest)
        a = (latest*context.scale[None,:,None,None]+context.center[None,:,None,None]).clamp_min(0.)
        b = (one_older*context.scale[None,:,None,None]+context.center[None,:,None,None]).clamp_min(0.)
        local = .76*a+.24*b
        floor = (.045*context.center.clamp_min(.001*context.center.mean()))[None,:,None,None]
        # Integrate over transformations in log coordinates. The posterior
        # is over observable periodic actions, not over separately fitted laws.
        log_center = ((local+floor).log()*posterior[:,None,:,None]).sum(2)
        anchor = (log_center.exp()-floor[:,:,0]).clamp_min(0.)
        base = (paths*weights[:,None,:,None]).sum(2)
        total = anchor.sum(1)
        projected = ((total-base.sum(1))/context.level)@self.basis[:,:3]/h
        residual = (recent_risk*posterior).sum(1,keepdim=True)
        strength = context.period_strength.expand(len(x),1)
        mismatch = (total.mean(-1,keepdim=True)-base.sum(1).mean(-1,keepdim=True)).abs()/context.level
        dispersion = (posterior*(recent_risk-residual).square()).sum(1,keepdim=True).sqrt()
        features = torch.cat((projected,residual,null,strength,mismatch,dispersion),-1)
        controls = self.phase_projection(features.clamp(-5.,5.))
        degree = (.42+ .70*(mismatch/(.025+residual)).tanh())*strength.sqrt()
        gain = (degree*(.48+.85*controls[:,-1:].sigmoid())).clamp(0.,1.)
        ratio = ((anchor+floor[:,:,0])/(base+floor[:,:,0])).log()
        volume = ((anchor.mean(-1,keepdim=True)+floor[:,:,0])/
                  (base.mean(-1,keepdim=True)+floor[:,:,0])).log()
        angular = (ratio-volume).clamp(-1.1,1.1)
        shift = volume+(.69+.23*controls[:,:1].tanh())[:,None]*angular
        result = paths*(gain[:,None]*shift.clamp(-1.8,1.8)).exp()[:,:,None]
        return result.clamp_min(0.)

    def integrated_retraction(self,x,context,paths,weights):
        h = self.horizon
        path = x[...,-8*h:]*context.scale[None,:,None]+context.center[None,:,None]
        floor = .04*context.center.clamp_min(.001*context.center.mean())
        logged = (path.clamp_min(0.)+floor[None,:,None]).log()
        levels = logged.unflatten(-1,(8,h)).flip(-2)
        whole = levels.mean(-1)
        changes = whole[:,:,:7]-whole[:,:,1:8]
        changes = changes.clamp(-.25,.25)
        current = logged[...,-h:]
        endpoint_rate = current.diff(dim=-1)
        near = (current[...,-max(3,h//4):].mean(-1)
                - current[...,:max(3,h//4)].mean(-1))
        recent = changes[...,:2].mean(-1)
        older = changes[...,2:].mean(-1)
        moment = changes.square().mean(-1).clamp_min(1.e-6)
        shrink = (near+recent).square()/((near+recent).square()+4.*moment)
        channel_weight = context.center/context.level

        origin = (paths*weights[:,None,:,None]).sum(2)
        forecast_change = ((origin+floor[None,:,None]).log()-current[...,-1:]).mean(-1)
        deviation = (near+recent-2.*forecast_change)
        features = torch.stack((near, recent, older, deviation, moment.sqrt(),
                                shrink, endpoint_rate.abs().mean(-1),
                                changes[...,0], changes[...,1],
                                (recent-older).abs()), -1)
        channels = (features*channel_weight[None,:,None]).sum(1)
        amount,decay,mean_width,slope_width = self.velocity_projection(channels.clamp(-.4,.4)).unbind(-1)
        coordinate = (torch.arange(1,h+1,device=x.device,dtype=x.dtype)/h)[None,None]
        gain = context.endpoint_reliability
        trend = (.64*amount.tanh())[:,None]*shrink*deviation
        progress = coordinate/(1.+(.1+1.4*decay.sigmoid())[:,None,None]*coordinate)
        center_shift = (gain*trend[:,:,None]*progress).clamp(-.11,.11)
        width = (.38*mean_width[:,None,None].tanh()+.38*slope_width[:,None,None].tanh()*coordinate)*gain
        shifted = origin[:,:,None]+width.exp()[:,:,None]*(paths-origin[:,:,None])
        return (shifted*center_shift.exp()[:,:,None]).clamp_min(0.)

    @staticmethod
    def transport_time_mass(paths,weights,reference,strength,bandwidth=None):
        """Move scenario mass along time using a shared monotone coupling."""
        expected = (paths*weights[:,None,:,None]).sum(2)
        mass = expected.sum(-1,keepdim=True)
        total = reference.sum(-1,keepdim=True)
        previous = expected/torch.where(mass>0.,mass,1.)
        desired = reference/torch.where(total>0.,total,1.)
        a,b = previous.cumsum(-1),desired.cumsum(-1)
        left = torch.maximum((b-desired)[...,None],(a-previous)[...,None,:])
        right = torch.minimum(b[...,None],a[...,None,:])
        amount = (right-left).clamp_min(0.)
        weight = amount.sum(-2,keepdim=True)
        identity = torch.eye(paths.shape[-1],device=paths.device,dtype=paths.dtype)
        kernel = amount/torch.where(weight>0.,weight,1.)
        kernel = torch.where(weight>0.,kernel,identity)
        if bandwidth is not None:
            coordinate = torch.arange(paths.shape[-1],device=paths.device,dtype=paths.dtype)
            lag = (coordinate[:,None]-coordinate[None]).square()
            decay = (-lag/(2.*bandwidth.reshape(-1,1,1).square())).exp()
            kernel = kernel*decay[:,None]
            kernel = kernel+(1.-kernel.sum(-2,keepdim=True)).clamp_min(0.)*identity
        transported = paths@kernel.transpose(-1,-2)
        valid = (mass>0.)&(total>0.)
        return torch.lerp(paths,transported,(strength[:,None,:]*valid)[:,:,None])

    def warp_phase_shape(self,history,context,curve,controls,horizon):
        """Transport the phase of the curve while preserving its total mass."""
        period = context.period
        width = history.shape[-1]
        radius = min(3,max(1,period//8))
        if width-period-2*radius<5:
            return curve
        panel = (history*context.scale[None,:,None]).sum(1)/context.level
        query = torch.arange(period+radius,width-radius,device=history.device)
        offsets = torch.arange(-radius,radius+1,device=history.device)
        present = panel[:,query]
        recalled = panel[:,query[None]-period+offsets[:,None]]
        present = present-present.mean(-1,keepdim=True)
        recalled = recalled-recalled.mean(-1,keepdim=True)
        present = present/(.0006+present.square().mean(-1,keepdim=True)).sqrt()
        recalled = recalled/(.0006+recalled.square().mean(-1,keepdim=True)).sqrt()
        risk = (present[:,None]-recalled).square().mean(-1)
        posterior = (-6.*risk-.18*offsets.abs()).softmax(-1)
        delay = (posterior*offsets).sum(-1,keepdim=True)
        improvement = (risk[:,radius:radius+1]-(risk*posterior).sum(-1,keepdim=True)).clamp_min(0.)
        relevance = improvement/(.12+improvement)
        fraction = delay*context.period_strength
        clock = (horizon[None]+fraction*(-horizon[None]/max(period,8)).exp()).remainder(period)
        lower = clock.floor().long()
        upper = (lower+1).remainder(period)
        lo = history.gather(-1,(width-period+lower)[:,None].expand(-1,history.shape[1],-1))
        hi = history.gather(-1,(width-period+upper)[:,None].expand(-1,history.shape[1],-1))
        moved = torch.lerp(lo,hi,(clock-lower)[:,None])
        positive = (moved*context.scale[None,:,None]+context.center[None,:,None]).clamp_min(0.)
        total = positive.sum(-1,keepdim=True)
        new_shape = positive*curve.sum(-1,keepdim=True)/torch.where(total>0.,total,1.)
        weight = (.18+.65*controls[:,0:1].sigmoid())*relevance*context.period_strength
        return torch.lerp(curve,torch.where(total>0.,new_shape,curve),weight[:,None])

    def defect_retraction(self,x,context,paths):
        """Propagate a local log-mass deficit in the tangent space of the cone."""
        width = min(8*self.horizon,context.contiguous_observed)
        h, period = self.horizon,context.period
        panel = (x[...,-width:]*context.scale[None,:,None]
                 +context.center[None,:,None]).sum(1)/context.level
        logged = (panel.clamp_min(0.)+.035).log()
        residual = logged[:,period:]-logged[:,:-period]
        length = min(max(3,h//4),max(1,residual.shape[-1]//2))
        before = residual[:,:-length]
        typical = before.median(-1,keepdim=True).values
        pulse = residual[:,-length:]-typical
        location = pulse.median(-1,keepdim=True).values
        noise = .08+(before-typical).abs().median(-1,keepdim=True).values
        spread = .08+(pulse-location).abs().median(-1,keepdim=True).values
        slope = (pulse[:,-2:].mean(-1,keepdim=True)-pulse[:,:2].mean(-1,keepdim=True))
        strength = location.abs()/(location.abs()+1.5*(noise+spread))
        evidence = strength.square()*context.period_strength
        features = torch.cat((typical,location,noise,spread,slope,evidence),-1)
        magnitude, relaxation, delay = self.defect_field(features.clamp(-5.,5.)).unbind(-1)
        lead = (torch.arange(h,device=x.device,dtype=x.dtype)+.5)/h
        diffusion = (.18+1.7*relaxation.sigmoid())[:,None]
        transport = (-lead[None]/diffusion).exp()
        drift = location+(.45*delay.tanh())[:,None]*slope*lead[None]
        exponent = evidence*(1.7*magnitude.sigmoid())[:,None]*drift*transport
        return paths*exponent.clamp(-2.,2.).exp()[:,None,None]

    def phase_retraction(self,x,context,paths,weights,cycle_strength=1.,origins=None):
        h, period = self.horizon, context.period
        width = min(8*h,context.contiguous_observed)
        handle = x[..., -width:]
        horizon = torch.arange(h,device=x.device)
        phase = (horizon.remainder(period)-period)+width
        copies = torch.arange(5,device=x.device)*period
        positions = phase[:,None]-copies[None]
        available = positions>=0
        if self.chart == "observed-orbit" and context.observation_mask is not None:
            # Build the same-period orbit from all observed lags, including
            # blocks outside the contiguous interval. The forecast still
            # cannot depend on any hidden input entry.
            full_width = x.shape[-1]
            ages = torch.arange((full_width+period-1)//period,device=x.device)
            indices = full_width+(horizon.remainder(period)-period)[:,None]-ages[None]*period
            valid = (indices>=0)&context.observation_mask[indices.clamp_min(0)]
            priority = (-.65*ages.to(x.dtype).log1p())[None].expand_as(indices)
            values, nearest = priority.masked_fill(~valid,-torch.inf).topk(min(5,len(ages)),dim=-1)
            selected = indices.gather(-1,nearest).clamp_min(0)
            available = valid.gather(-1,nearest)
            candidate = x[...,selected]
            probs = values.softmax(-1)
        else:
            candidate = handle[..., positions.clamp_min(0)]
            probs = (-.43*torch.arange(5,device=x.device,dtype=x.dtype))[None].expand_as(positions)
            probs = probs.masked_fill(~available,-torch.inf).softmax(-1)
        season = (candidate*probs).sum(-1)
        physical = (season*context.scale[None,:,None]+context.center[None,:,None]).clamp_min(0.)

        # Local backcasts only consider seasonal residuals already observed.
        phase_change = handle[...,period:]-handle[...,:-period]
        total = (handle*context.weights[None,:,None]).sum(1)
        recent = total[:,-min(h,period):]
        local_error = (phase_change*context.weights[None,:,None]).sum(1)
        spread = (.00005+local_error.square().mean(-1,keepdim=True)).sqrt()
        shift = local_error[:,-min(h,period):].mean(-1,keepdim=True)
        fluctuation = (.00005+total.diff().square().mean(-1,keepdim=True)).sqrt()
        reliability = context.period_strength.expand(len(x),1)
        if self.chart=="local-phase-trust":
            # Compare two continuations on an already observed block of
            # the same trajectory. This tests current phase reliability
            # without observing any target in the forecast interval.
            length = min(h,period,width-period)
            verification = total[:,-length:]
            recurrence = total[:,width-length-period:width-period]
            endpoint = total[:,width-length-1:width-length]
            center = .06+verification.abs().mean(-1,keepdim=True)
            periodic_error = ((verification-recurrence).abs()/center).mean(-1,keepdim=True)
            endpoint_error = ((verification-endpoint).abs()/center).mean(-1,keepdim=True)
            log_ratio = ((.04+endpoint_error)/(.04+periodic_error)).log()
            confidence = (.48+.72*(1.6*log_ratio).sigmoid())
            reliability = (reliability*confidence).clamp(0.,1.)
        baseline = (paths*weights[:,None,:,None]).sum(2)
        gap = (physical-baseline).sum(1)/context.level
        features = torch.cat((gap@self.basis[:,:3]/h,spread,shift,fluctuation,
                              reliability,recent.mean(-1,keepdim=True)), -1)
        if self.chart=="calendar-transport":
            features = torch.cat((features,context.calendar[origins]),-1)
        change = self.phase_projection(features.clamp(-6.,6.))
        tilt = ((change[:,:4].tanh()@self.basis[:,:4].T)*.24).exp()
        target = physical*tilt[:,None]
        observed = (.13+.72*change[:,-1:].sigmoid())*reliability
        if self.chart in ("phase-mass","quotient","moment","atlas","phase-drift","cyclic-prox","harmonic","intrinsic","phase-support","phase-archive","phase-transition","balanced-volume","balanced-volume-safe","packed","phase-metric","phase-location","phase-sphere","conserved-shape","phase-endpoint","positive-variance","phase-torus","phase-evidence","phase-shock","learned-spread","path-score","phase-factor","observed-orbit","factor-variance","innovation-metric","causal-spread","bounded-score","cyclic-warp","calendar-transport","temporal-transport","phase-robust","local-mass-transport","scale-equivariant","volatility-transfer","balanced-risk","phase-tails","phase-spread","adaptive-tails","averaged-transport","local-phase-trust","defect-transport","prequential-transport","conditional-score","clock-connection","nested-prequential","radial-quantile","tower-transport","spectral-radius","spectral-exact","spectral-connection","credible-prequential","spectral-residual","rank-coupling","spectral-guided","spectral-retrieval","predictive-spectrum","predictive-partial-spectrum","joint-spectrum","spectral-search","low-rank-spectrum","spectral-pullback","spectral-energy","relative-spectrum","anchored-spectrum","local-spectrum","calibrated-spectrum","predictive-spectrum-control"):
            # A local estimate of the current phase orbit replaces the archive
            # radius. Standardized sample deviations stay in the learned law.
            phase_mean = (candidate*probs).sum(-1)
            latest = candidate[...,0]
            lag_volatility = (candidate-phase_mean[...,None]).square()
            lag_volatility = ((lag_volatility*probs).sum(-1)+.0001).sqrt()
            contrast = (latest-phase_mean)/(lag_volatility+.12)
            recency = (.35+.55*contrast.mean(-1,keepdim=True).abs().tanh())
            estimate = torch.lerp(phase_mean,latest,recency)
            robust = (estimate*context.scale[None,:,None]+context.center[None,:,None]).clamp_min(0.)
            if self.chart == "cyclic-warp":
                robust = self.warp_phase_shape(handle,context,robust,change,horizon)
            if self.chart == "phase-sphere":
                # Separate the mass and shape of each observed recurrence.
                # In square-root coordinates, the unit sphere gives a
                # Hellinger barycenter for the normalized seasonal curves.
                values = (candidate*context.scale[None,:,None,None]
                          +context.center[None,:,None,None]).clamp_min(0.)
                visible = available[None,None]
                floor = (.01*context.center.clamp_min(.001*context.center.mean()))[None,:,None,None]
                size = (values*visible).sum(2,keepdim=True)/visible.sum(2,keepdim=True).clamp_min(1)
                direction = ((values+floor)/(size+floor)).sqrt()*visible
                shape = (direction*probs).sum(-1).square()
                normalized = shape/shape.mean(-1,keepdim=True).clamp_min(1.e-6)
                count = visible.sum(-1).float().mean()
                confidence = ((count-1.)/count.clamp_min(1.))*context.period_strength
                coefficient = (.25+.65*change[:,1:2].sigmoid())[:,None]*confidence
                reoriented = robust.mean(-1,keepdim=True)*normalized
                robust = torch.lerp(robust,reoriented,coefficient)
            robust = robust*tilt[:,None]
            if self.chart == "harmonic":
                # Learn the generator of a phase-dependent displacement.
                # Normalize it on the positive cone to preserve total mass.
                angle = 2.*torch.pi*(origins[:,None]+horizon).remainder(period)/period
                frequency = torch.arange(1,4,device=x.device,dtype=x.dtype)
                fourier = angle[...,None]*frequency
                orbit = torch.cat((fourier.sin(),fourier.cos()),-1)
                coefficients = self.periodic_action(features.clamp(-6.,6.)).tanh()
                field = (.32*(orbit*coefficients[:,None]).sum(-1)*reliability).exp()
                reshaped = robust*field[:,None]
                total = robust.sum(-1,keepdim=True)
                robust = reshaped/reshaped.sum(-1,keepdim=True).clamp_min(1.e-8)*total
            if self.chart == "phase-drift":
                # Integrate changes between the same phase in successive
                # cycles. A coherent log velocity accumulates with lead.
                floor = (.04*context.center.clamp_min(.001*context.center.mean()))[None,:,None,None]
                physical_cases = (candidate*context.scale[None,:,None,None]
                                  +context.center[None,:,None,None]).clamp_min(0.)
                increments = (physical_cases+floor).log().diff(dim=-1).neg()
                paired = available[:,:-1]&available[:,1:]
                weight = (paired*probs[:,:-1])[None,None]
                weight = weight/weight.sum((-1,-2),keepdim=True).clamp_min(1.e-8)
                rate = (weight*increments).sum((-1,-2))
                scatter = (weight*(increments-rate[:,:,None,None]).square()).sum((-1,-2))
                chance = rate.square()/(.003+scatter+rate.square())
                lead = 1.+horizon/period
                effect = (.75+change[:,:1].tanh())*chance*rate
                correction = (effect[:,:,None]*lead[None,None]).clamp(-.23,.23)
                robust = robust*correction.exp()
            min_mass = .04*context.center.clamp_min(.001*context.center.mean())
            floor = min_mass[None,:,None]
            if self.chart == "phase-location":
                # Estimate an intrinsic center on the positive cone. Huber
                # weights in log coordinates limit one trajectory's leverage.
                samples = (paths+floor[:,:,None]).log()
                prior = weights[:,None,:,None]
                center = (samples*prior).sum(2,keepdim=True)
                radius = (.04+(prior*(samples-center).square()).sum(2,keepdim=True)).sqrt()
                for _ in range(3):
                    residual = (samples-center)/radius
                    local_weight = prior/(1.+residual.square()).sqrt()
                    center = (local_weight*samples).sum(2,keepdim=True)/local_weight.sum(
                        2,keepdim=True).clamp_min(1.e-6)
                intrinsic = (center.squeeze(2).exp()-floor).clamp_min(0.)
                reliability = context.period_strength
                blend = (.20+.65*change[:,1:2].sigmoid())[:,None]*reliability
                baseline = torch.lerp(baseline,intrinsic,blend)
            relative = ((robust+floor)/(baseline+floor)).log()
            radius = ((robust.mean(-1,keepdim=True)+floor)/(baseline.mean(-1,keepdim=True)+floor)).log()
            active = radius.abs().median(1).values
            confidence = (.38+1.05*(active/(.06+spread)).tanh())*reliability.sqrt()
            confidence = confidence.clamp(0.,1.)
            gain = cycle_strength*confidence*(.65+.65*change[:,-1:].sigmoid())
            log_update = (radius+.75*(relative-radius).clamp(-1.,1.)).clamp(-1.8,1.8)
            if self.chart in ("temporal-transport","local-mass-transport"):
                radial = (gain[:,None,:]*radius.clamp(-1.8,1.8)).exp()
                positive = paths*radial[:,:,None]
                strength = (.30+.66*change[:,2:3].sigmoid())*confidence
                bandwidth = None
                if self.chart=="local-mass-transport":
                    bandwidth = 1.+h*(.045+.16*change[:,1:2].sigmoid())
                return self.transport_time_mass(positive,weights,robust,strength,bandwidth)
            if self.chart == "cyclic-prox" and period<h:
                # The pullback metric links equal phases at adjacent cycles.
                # It permits within-cycle shape changes and penalizes
                # disagreement along repeated phase directions.
                eye = torch.eye(h,device=x.device,dtype=x.dtype)
                cyclic = eye[period:]-eye[:-period]
                gram = cyclic.T@cyclic
                penalty = (.25+4.*change[:,2].sigmoid())*reliability[:,0]
                system = eye[None]+penalty[:,None,None]*gram
                log_update = torch.linalg.solve(system,log_update.transpose(1,2)).transpose(1,2)
            if self.chart in ("balanced-volume","balanced-volume-safe"):
                # Project the expected nonnegative channel-by-time curve
                # toward its local station totals and aggregate temporal
                # profile, using the same positive factors on every path.
                mass_gain = gain[:,None,:]
                reference_mass = torch.lerp(baseline,robust,mass_gain)
                total = reference_mass.sum((1,2),keepdim=True)
                row_target = reference_mass.sum(-1,keepdim=True)
                col_target = reference_mass.sum(1,keepdim=True)
                # Regularized proportional fitting is differentiable and
                # cannot add probability on unseen support.
                hardened = self.chart=="balanced-volume-safe"
                eps = (1.e-5*total.detach().clamp_min(1.) if hardened else
                       1.e-8*total.clamp_min(1.))
                original = baseline
                row, col = torch.ones_like(row_target),torch.ones_like(col_target)
                penalty = (.48+.42*change[:,2:3].sigmoid())[:,None]
                for _ in range(6):
                    mass = (original*col).sum(-1,keepdim=True)
                    row = (penalty*((row_target+eps)/(mass+eps)).log().clamp(-2.,2.)).exp()
                    mass = (original*row).sum(1,keepdim=True)
                    col = (penalty*((col_target+eps)/(mass+eps)).log().clamp(-2.,2.)).exp()
                factor = row*col
                observed_total = (original*factor).sum((1,2),keepdim=True)
                residual = (total+eps).log()-(observed_total+eps).log()
                if hardened:
                    residual = residual.clamp(-1.2,1.2)
                factor = factor*residual.exp()
                return (paths*factor[:,:,None]).clamp_min(0.)
            if self.chart in ("conserved-shape","phase-factor"):
                # Shrink the within-panel allocation along level sets of
                # aggregate expected mass. Repeated observations supply
                # channel-specific evidence for leaving the pooled shape.
                physical_cases = (candidate*context.scale[None,:,None,None]
                                  +context.center[None,:,None,None]).clamp_min(0.)
                observed = (physical_cases+floor[...,None]).log()
                dispersion = ((observed-(observed*probs).sum(-1,keepdim=True)).square()
                              *probs).sum(-1).mean(-1,keepdim=True)
                local_support = available.sum(-1).float().mean()
                strength = (1.-1./local_support.clamp_min(1.))
                precision = strength/(.12+dispersion)
                trust = .22+.70*precision/(1.+precision)
                direct = (gain[:,None,:]*log_update).exp()
                expected = (baseline*direct).sum(1,keepdim=True)
                prior = baseline.sum(1,keepdim=True)
                pooled = ((expected+.0001*context.level)/(prior+.0001*context.level)).log()
                if self.chart=="phase-factor":
                    # Estimate a low-rank tangent space from completed
                    # same-phase log increments on the observed cone.
                    signal = (handle*context.scale[None,:,None]
                              +context.center[None,:,None]).clamp_min(0.)
                    logged = (signal+floor).log()
                    pair = logged[...,period:]-logged[...,:-period]
                    atoms = pair[...,-min(8,pair.shape[-1]):]
                    station_weight = context.center/context.level
                    atoms = atoms-(atoms*station_weight[None,:,None]).sum(1,keepdim=True)
                    weighted = atoms*station_weight[None,:,None]
                    basis = atoms.transpose(1,2)
                    gram = basis@weighted
                    eye = torch.eye(gram.shape[-1],device=x.device,dtype=x.dtype)
                    smoothing = .03+.10*change[:,2:3].sigmoid()
                    coefficients = torch.linalg.solve(
                        gram+smoothing[:,:,None]*eye,weighted.transpose(1,2)@(direct.log()-pooled))
                    coordinate = pooled+atoms@coefficients
                else:
                    coordinate = pooled
                factor = torch.lerp(coordinate,direct.log(),trust).exp()
                mass = (baseline*factor).sum(1,keepdim=True)
                scale = torch.where(mass>0.,expected/mass.clamp_min(1.e-8),1.)
                return (paths*(factor*scale)[:,:,None]).clamp_min(0.)
            if self.chart == "phase-shock":
                # Transfer the coherent, recent log-mass displacement on
                # the same cone while retaining each scenario's time shape.
                panel = (handle*context.scale[None,:,None]+context.center[None,:,None]).sum(1)
                residual = ((panel[:,period:]+.025*context.level).clamp_min(.025*context.level)
                           /(panel[:,:-period]+.025*context.level).clamp_min(.025*context.level)).log()
                length = min(max(3,period//6),residual.shape[-1])
                recent = residual[:,-length:]
                location = recent.median(-1,keepdim=True).values
                scatter = .035+(residual-location).abs().median(-1,keepdim=True).values
                agreement = (location.abs()/(1.8*scatter+location.abs())).clamp(0.,1.)
                evidence = ((location.abs()-.12)/.4).clamp(0.,1.)*agreement
                decay = (.22+.9*change[:,2:3].sigmoid())*max(period,h)
                relaxation = (-horizon[None]/decay).exp()
                amplitude = (.25+.62*change[:,3:4].sigmoid())*reliability
                shock = (amplitude*evidence*location.clamp(-1.6,1.6)*relaxation)[:,None]
                log_update = log_update+shock
            shifted = (paths*(gain[:,None,:]*log_update).exp()[:,:,None]).clamp_min(0.)
            if self.chart == "moment":
                # Strengthen or contract the radius without changing the
                # mean, the zero support or the coordinatewise ordering.
                observed = (candidate*context.scale[None,:,None,None]
                            +context.center[None,:,None,None]).clamp_min(0.)
                log_terms = (observed+floor[...,None]).log()
                log_mean = (log_terms*probs).sum(-1,keepdim=True)
                local_variance = ((log_terms-log_mean).square()*probs).sum(-1)
                prior = weights[:,None,:,None]
                log_forecasts = (shifted+floor[:,:,None]).log()
                center_log = (log_forecasts*prior).sum(2,keepdim=True)
                forecast_variance = ((log_forecasts-center_log).square()*prior).sum(2)
                ratio = ((local_variance+.006)/(forecast_variance+.006)).log()
                control = self.moment_gate(features.clamp(-6.,6.))
                strength = (.15+.42*control.sigmoid())*reliability
                power = (.5*strength[:,None,:]*ratio).clamp(-.45,.45).exp()
                mean = (shifted*prior).sum(2,keepdim=True)
                scaled = (shifted/(mean+floor[:,:,None]).clamp_min(1.e-8)).clamp_min(1.e-10)
                rotated = (power[:,:,None]*scaled.log()).exp()
                rotated = torch.where(shifted>0.,rotated,torch.zeros_like(rotated))
                return mean*rotated/(rotated*prior).sum(2,keepdim=True).clamp_min(1.e-10)
            return shifted
        if self.chart == "rebase":
            # Log scale remains equivariant to a change of measurement unit.
            # Learn a smooth adjustment around causal seasonal and recent
            # panels, with a stronger prior under archive-to-query drift.
            aggregate = physical.sum(1)
            center_level = baseline.sum(1)
            station_level = .04*context.center.clamp_min(.001*context.center.mean())
            # The forecast mean baseline and the local phase reference live
            # on the same positive cone, so use their relative displacement.
            volume_gap = ((.01+aggregate.mean(-1,keepdim=True)/context.level)/
                          (.01+center_level.mean(-1,keepdim=True)/context.level)).log()
            mass_drift = (volume_gap.abs()/(.04+spread)).clamp(0.,4.)
            anchor_strength = (.25+.75*mass_drift.tanh())*reliability.sqrt()
            observed = (.33+.66*change[:,-1:].sigmoid()) * anchor_strength
            local_level = target.mean(-1,keepdim=True)
            base_level = baseline.mean(-1,keepdim=True)
            floor = station_level[None,:,None]
            radial = ((local_level+floor)/(base_level+floor)).log().clamp(-1.5,1.5)
            angular = ((target+floor)/(baseline+floor)).log()-radial
            ratio = (radial+.40*angular.clamp(-1.2,1.2))*observed[:,None,:]
            shifted = paths*ratio.exp()[:,:,None]
            return shifted.clamp_min(0.)
        displacement = target-baseline
        proposed = paths+observed[:,None,None,:]*displacement[:,:,None]
        # Sparse positive trajectories keep zero hours under the same map.
        night = (physical.sum(1)<.07*physical.sum(1).amax(-1,keepdim=True)).float().mean(-1,keepdim=True)
        floor = .04*context.center.clamp_min(.001*context.center.mean())
        ratio = ((target+floor[None,:,None])/(baseline+floor[None,:,None])).log()
        scaled = paths*(observed[:,None,None,:]*ratio[:,:,None].clamp(-1.4,1.4)).exp()
        return torch.lerp(proposed, scaled,(2.5*night).clamp(0.,1.)[:,None,None]).clamp_min(0.)


def create_history(name,device,earlier,chart,observation="native"):
    if observation=="dvflow":
        if earlier:
            raise ValueError("The DV-Flow profile uses the published official split")
        protocol = dvflow_protocol(name)
    else:
        protocol = timepre_protocol(name) if observation=="timepre" else EXTENDED.get(name)
    if chart == "response":
        context = ResponseHistory(name,device,earlier,protocol)
    elif chart=="gauge":
        context = GaugeHistory(name,device,earlier,protocol,fundamental=True)
    elif chart in ("phase-evidence","phase-shock","phase-factor","observed-orbit","bounded-score","cyclic-warp","temporal-transport","local-mass-transport"):
        context = PhaseEvidenceHistory(name,device,earlier,protocol)
    elif chart in ("predictive-spectrum", "predictive-partial-spectrum", "joint-spectrum", "spectral-search", "low-rank-spectrum", "spectral-pullback", "spectral-energy", "relative-spectrum", "anchored-spectrum", "local-spectrum", "calibrated-spectrum", "predictive-spectrum-control"):
        frame_type = {"predictive-partial-spectrum":"conditional", "joint-spectrum":"joint", "spectral-search":"joint", "low-rank-spectrum":"joint", "spectral-pullback":"joint", "spectral-energy":"conditional", "relative-spectrum":"joint", "anchored-spectrum":"joint", "local-spectrum":"joint", "calibrated-spectrum":"joint"}.get(chart, "principal")
        search = {"relative-spectrum":"relative", "anchored-spectrum":"anchored", "local-spectrum":"local", "calibrated-spectrum":"calibrated", "spectral-search":True}.get(chart, False)
        context = PredictiveSpectrumHistory(name,device,earlier,protocol,frame_type,
                                            spectral_search=search,
                                            spectral_transport=chart=="spectral-pullback")
    elif chart in ("spectral-radius","spectral-exact","spectral-connection","spectral-residual","spectral-guided","spectral-retrieval"):
        context = SpectralShapeHistory(name,device,earlier,protocol,exact=chart!="spectral-radius",
                                       retrieve=chart in ("spectral-connection","spectral-residual","spectral-guided","spectral-retrieval","predictive-spectrum","predictive-partial-spectrum","joint-spectrum","spectral-search","low-rank-spectrum","spectral-pullback","spectral-energy","relative-spectrum","anchored-spectrum","local-spectrum","calibrated-spectrum","predictive-spectrum-control"))
    elif chart=="clock-connection":
        context = ClockConnectionHistory(name,device,earlier,protocol)
    elif chart=="phase-torus":
        context = PhaseTorusHistory(name,device,earlier,protocol)
    elif chart=="causal-spread":
        context = CausalSpreadHistory(name,device,earlier,protocol)
    elif chart=="calendar-transport":
        context = CalendarPhaseHistory(name,device,earlier,protocol)
    elif chart in ("anchor-geodesic","anchor-diffusion"):
        context = PhaseMetricHistory(name,device,earlier,protocol)
    elif chart in ("simplex-law","simplex-transport","simplex-bridge","simplex-field","simplex-analog"):
        context = PhaseMetricHistory(name,device,earlier,protocol)
    elif chart in ("phase-tails","adaptive-tails"):
        context = TailCalibrationHistory(name,device,earlier,protocol)
    elif chart=="volatility-transfer":
        context = VolatilityTransferHistory(name,device,earlier,protocol)
    elif chart=="innovation-metric":
        context = InnovationMetricHistory(name,device,earlier,protocol)
    elif chart in ("phase-mass","phase-metric","phase-sphere","conserved-shape","phase-endpoint","positive-variance","learned-spread","path-score","factor-variance","phase-robust","scale-equivariant","balanced-risk","phase-spread","averaged-transport","local-phase-trust","defect-transport","prequential-transport","conditional-score","clock-connection","nested-prequential","radial-quantile","tower-transport","spectral-radius","spectral-exact","spectral-connection","credible-prequential","spectral-residual","rank-coupling","spectral-guided","spectral-retrieval","predictive-spectrum","predictive-partial-spectrum","joint-spectrum","spectral-search","low-rank-spectrum","spectral-pullback","spectral-energy","relative-spectrum","anchored-spectrum","local-spectrum","calibrated-spectrum","predictive-spectrum-control"):
        context = PhaseMetricHistory(name,device,earlier,protocol)
    elif chart=="packed":
        context = PackedHistory(name,device,earlier,protocol,fundamental=True)
    elif chart in ("phase-archive","phase-transition"):
        context = PhaseAlignedHistory(name,device,earlier,protocol,fundamental=True,wide_overlap=True,
                                      transition_evidence=chart=="phase-transition")
    elif chart in ("seasonal", "rebase", "quotient", "posterior", "atlas", "moment", "phase-drift", "cyclic-prox", "harmonic", "intrinsic", "phase-support", "phase-archive", "phase-transition", "balanced-volume", "balanced-volume-safe", "packed","phase-metric","phase-location","phase-sphere","conserved-shape","phase-endpoint","positive-variance","phase-torus","phase-evidence","phase-shock","learned-spread","path-score","phase-factor","observed-orbit","factor-variance","innovation-metric","causal-spread","bounded-score","cyclic-warp","calendar-transport","temporal-transport","phase-robust","local-mass-transport","scale-equivariant","volatility-transfer","balanced-risk","phase-tails","phase-spread","adaptive-tails","averaged-transport","local-phase-trust","defect-transport","prequential-transport","conditional-score","clock-connection","nested-prequential","radial-quantile","tower-transport","spectral-radius","spectral-exact","spectral-connection","credible-prequential","spectral-residual","rank-coupling","spectral-guided","spectral-retrieval","predictive-spectrum","predictive-partial-spectrum","joint-spectrum","spectral-search","low-rank-spectrum","spectral-pullback","spectral-energy","relative-spectrum","anchored-spectrum","local-spectrum","calibrated-spectrum","predictive-spectrum-control"):
        context = PeriodHistory(name,device,earlier,protocol,fundamental=chart in ("rebase","quotient","atlas","moment","phase-drift","cyclic-prox","harmonic","intrinsic","phase-support","balanced-volume","balanced-volume-safe","phase-location"),
                                wide_overlap=chart in ("phase-support","balanced-volume","balanced-volume-safe"))
    else:
        context = TransitionHistory(name,device,"calibrated",earlier,protocol)
    return context


def create_model(channels,horizon,chart):
    if chart in ("anchor-geodesic","anchor-diffusion"):
        return GeodesicAnchorForecast(channels,horizon,chart)
    if chart in ("simplex-law","simplex-transport","simplex-bridge","simplex-field","simplex-analog"):
        return SimplexForecast(channels,horizon,chart)
    return InnovationTransport(channels,horizon,chart)


def configure_ablation(model, context, ablation):
    if ablation is None:
        return
    if model.chart != "predictive-spectrum-control":
        raise ValueError("The final-model ablation requires the no-spectrum configuration")
    model.ablation = ablation
    if ablation in ("phase","calendar"):
        if ablation == "phase":
            model.omit = "phase"
        else:
            model.omit_calendar = True
        context.phase_weight = torch.zeros_like(context.phase_weight)
        context.omit_phase = True
    if ablation == "affinity":
        model.omit = "phase-affinity"
    if ablation == "transport":
        model.omit = "trajectory-transport"

    displacement = {"shift-shape":"scalar","shift":"zero","shift-order":"rotated"}
    if ablation in displacement:
        if model.transport_rule != "archive-translate":
            raise ValueError("Shift ablations require the additive archive transport.")
        model.archive_displacement = displacement[ablation]


def train(name, seed, earlier, chart, epochs, microbatch=6, observation="native",
          device="cuda", ablation=None, transport_rule=None, chronological=None, archive_dropout=None,
          paired_deletion=False, temporal_score=None, temporal_flux=None, block_transport=None, segment_measure=None, segment_joint=False, segment_teacher=None, area_transport=None, population=None, phase_filter=None, mass_calibration=None, adaptive_period=None, calendar_training=None, chart_transport=None, barycentric_transport=None, radial_score=None, covariance_transport=None, pair_anchor=None, group_coupling=None, displacement_risk=None, transport_routing=None, static_anchor=False, anchor_uncertainty=None, precision_transport=None, warm_shift=None, path_handoff=None, path_handoff_lr=None):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    context = create_history(name,device,earlier,chart,observation)
    model = create_model(len(context.scale),context.horizon,chart)
    if transport_rule:
        model.configure_transport(transport_rule)
        context.transport_rule = transport_rule
    if static_anchor:
        bind_static_anchor(model,context)
    if anchor_uncertainty is not None:
        with torch.random.fork_rng(devices=[]):
            model.archive_anchor_uncertainty = ArchiveAnchorUncertainty(shuffled=anchor_uncertainty=="shuffled")
    if precision_transport is not None:
        with torch.random.fork_rng(devices=[]):
            model.archive_precision_transport = ArchivePrecisionTransport(
                context.horizon,diagonal=precision_transport=="diagonal")
    if block_transport is not None:
        model.forecast_block_transport = ArchiveBlockTransport(
            context.horizon,scrambled=block_transport=="scrambled",direct=block_transport=="direct")
    if segment_measure is not None:
        model.conditional_segment_measure = ConditionalSegmentMeasure(segment_measure)
        model.conditional_segment_measure.capture_teacher = segment_teacher is not None
    if area_transport is not None:
        model.forecast_area_transport = AreaTransport(context.horizon,signed=area_transport=="signed")
    if mass_calibration is not None:
        model.forecast_mass_calibration = ArchiveMassCalibration(scrambled=mass_calibration=="scrambled")
    if adaptive_period is not None:
        model.adaptive_period_metric = AdaptivePeriodMetric(scale_only=adaptive_period=="scale-only")
    if chart_transport is not None:
        model.archive_chart_transport = ArchiveChartTransport(tangent=chart_transport=="tangent")
    if barycentric_transport is not None:
        with torch.random.fork_rng(devices=[]):
            model.barycentric_transport = ArchiveBarycentricTransport(common_scale=barycentric_transport=="common")
    if covariance_transport is not None:
        with torch.random.fork_rng(devices=[]):
            model.archive_covariance_transport = ArchiveCovarianceTransport(diagonal=covariance_transport=="diagonal")
    if pair_anchor is not None:
        with torch.random.fork_rng(devices=[]):
            model.archive_pair_anchor = ArchivePairAnchor(pooled=pair_anchor=="pooled")
    if group_coupling is not None:
        with torch.random.fork_rng(devices=[]):
            model.archive_group_coupling = ArchiveGroupCoupling(context,group_coupling)
    if displacement_risk is not None:
        with torch.random.fork_rng(devices=[]):
            model.archive_displacement_risk = ArchiveDisplacementRisk(shared=displacement_risk=="shared")
    if transport_routing is not None:
        with torch.random.fork_rng(devices=[]):
            model.archive_transport_routing = ArchiveTransportRouting(transport_routing)
    if warm_shift is not None:
        checkpoint_path, initial_shift, learn_shift, *warm_options = warm_shift
        full_shift_probability = warm_options[0] if warm_options else .70
        shift_bounds = warm_options[2] if len(warm_options)>2 else (0.,1.5)
        if transport_rule!="archive-translate" or ablation is not None:
            raise ValueError("Warm calibration requires the unchanged archive transport.")
        model.load_state_dict(torch.load(checkpoint_path,map_location="cpu",weights_only=True))
        model.archive_shift_gain = nn.Parameter(torch.tensor(initial_shift),requires_grad=learn_shift)
        model.post_shift_action = len(warm_options)>1 and warm_options[1]
    if path_handoff is not None:
        from archive_path_handoff import ArchivePathHandoff

        # Match the baseline RNG stream for the three fitted arms.
        with torch.random.fork_rng(devices=[]):
            if path_handoff.startswith(("phase-", "unbalanced")):
                from archive_phase_balanced_law import ArchivePhaseBalancedLaw

                mode = "global" if path_handoff == "phase-global" else path_handoff
                model.archive_phase_balanced_law = ArchivePhaseBalancedLaw(mode)
            else:
                model.archive_path_handoff = ArchivePathHandoff(path_handoff)
    model = model.to(device)
    if temporal_flux is not None:
        model.forecast_time_flux = (coordinate_order(context.horizon,device)
                                    if temporal_flux=="scrambled" else None)
    if chart in ("predictive-spectrum", "predictive-partial-spectrum", "joint-spectrum", "spectral-search", "low-rank-spectrum", "spectral-pullback", "spectral-energy", "relative-spectrum", "anchored-spectrum", "local-spectrum", "calibrated-spectrum"):
        model.predictive_metric.bind_geometry(context.spectral_geometry)
    elif chart in ("spectral-retrieval", "predictive-spectrum-control"):
        model.spectral_frame.bind_geometry(context.spectral_geometry)
    elif hasattr(model,"spectral_radius"):
        model.spectral_radius.bind_geometry(context.spectral_geometry)
    configure_ablation(model, context, ablation)
    if phase_filter=="static":
        model.static_phase_filter = True
    c, h = context.context, context.horizon
    curriculum = None
    if chronological is not None:
        curriculum = ChronologicalRegret(context, adaptive=chronological in ("regret","confidence"),
                                          uncertainty=chronological=="confidence")
    placebo_generator = placebo_monitor = None
    if transport_rule in ("archive-projection-placebo","archive-null-tested-projection"):
        placebo_generator = torch.Generator(device=device).manual_seed(seed+19073)
    if transport_rule == "archive-projection-placebo":
        placebo_monitor = torch.zeros(4,device=device)
    archive_rng = None
    if archive_dropout is not None:
        archive_rng = torch.Generator(device=device).manual_seed(seed+47047)
    calendar_rng = (torch.Generator(device=device).manual_seed(seed+98207)
                    if calendar_training is not None else None)
    shift_training_rng = (torch.Generator(device=device).manual_seed(seed+48353)
                          if displacement_risk in ("forced","mean") else None)
    warm_rng = None
    if warm_shift is None:
        opt = torch.optim.AdamW(model.parameters(),lr=.0009)
    else:
        warm_rng = torch.Generator(device=device).manual_seed(seed+49697)
        gain = model.archive_shift_gain
        head = tuple(model.archive_phase_balanced_law.parameters()) if path_handoff_lr is not None else ()
        excluded = {id(gain), *(id(parameter) for parameter in head)}
        parameters = [parameter for parameter in model.parameters() if id(parameter) not in excluded]
        groups = [{"params":parameters,"lr":5.e-5},
                  {"params":[gain],"lr":.006,"weight_decay":0.}]
        if head:
            groups.append({"params":head,"lr":path_handoff_lr})
        opt = torch.optim.AdamW(groups)
    valid = context.validation_starts
    if valid is None:
        valid = torch.arange(context.end-c,context.data.shape[-1]-c-h+1,h,device=context.device)
    support = context.center.clamp_min(.01*context.center.mean())
    activity = (context.aggregate[:context.end] < .085*context.aggregate[:context.end].mean()).float().mean()
    unit = torch.lerp(context.scale,support,(3.*activity).clamp(0.,1.))
    marginal_weight = .25
    if chart=="balanced-risk":
        # Express both proper scores relative to the same fit-only naive
        # risk. This keeps the aggregate/marginal emphasis comparable
        # when datasets have different scales and numbers of variables.
        period = context.period
        origins = torch.arange(max(h,period),context.end-h+1,h,device=context.device)
        lead = torch.arange(h,device=context.device)
        fitted = context.data[:,:context.end].T
        observed = fitted[origins[:,None]+lead].transpose(1,2)
        repeated = fitted[origins[:,None]+lead.remainder(period)-period].transpose(1,2)
        ended = fitted[origins-1][:,:,None]
        errors = torch.stack((observed-repeated,observed-ended))
        reference_aggregate = errors.sum(2).abs().mean((1,2))/context.level
        reference_marginal = (errors.abs()/unit[None,None,:,None]).mean((1,2,3))
        best_reference = reference_aggregate.argmin()
        marginal_weight = (.4*reference_aggregate[best_reference]/
                           reference_marginal[best_reference].clamp_min(1.e-6)).clamp(.02,.5)
    if chart in ("path-score","bounded-score"):
        generator = torch.Generator().manual_seed(796301)
        rays = torch.randn((len(unit),h,16),generator=generator).to(context.device)
        rays = rays/rays.square().sum((0,1),keepdim=True).sqrt()

    directions = (temporal_directions(h,device,scrambled=temporal_score=="scrambled")
                  if temporal_score is not None else None)

    population_directions = (population_axes(context,scrambled=population=="scrambled")
                             if population is not None else None)

    def risk(points, aggregate_only=False, per_origin=False):
        x,y = context.batch(points)
        if chart=="scale-equivariant" and model.training:
            # Augment entire trajectories by the positive scale group,
            # keeping the same factor on history and future.
            common = torch.randn((len(x),1,1),device=x.device,dtype=x.dtype)*.18
            specific = torch.randn_like(x[...,:1])*.09
            multiplier = (common+specific).clamp(-.45,.45).exp()
            location = context.center[None,:,None]
            scale = context.scale[None,:,None]
            physical = (x*scale+location).clamp_min(0.)
            x = (physical*multiplier-location)/scale
            y = y*multiplier
        if chart=="defect-transport" and model.training:
            # Apply one smooth positive pulse to the complete trajectory.
            # The model sees only the input portion allowed by the protocol.
            shape = (len(x),1,1)
            onset = torch.rand(shape,device=x.device)*1.1-1.2
            duration = .45+2.25*torch.rand(shape,device=x.device)
            amplitude = 1.20*torch.randn(shape,device=x.device).clamp(-1.8,1.8)
            applied = torch.rand(shape,device=x.device)<.28
            clock = torch.arange(-c,h,device=x.device,dtype=x.dtype)[None,None]/h
            phase = ((clock-onset)/duration).clamp(0.,1.)
            multiplier = (amplitude*applied*(torch.pi*phase).sin().square()).exp()
            location = context.center[None,:,None]
            scale = context.scale[None,:,None]
            physical = (x*scale+location).clamp_min(0.)
            x = (physical*multiplier[...,:c]-location)/scale
            y = y*multiplier[...,c:]
        rollout = chart=="tower-transport" and model.training
        forecast_context = context
        if rollout:
            delay = int(torch.randint(max(2,h//4),max(3,h//2+1),()))
            forecast_context, later_context = rolling_views(context,delay)
        spectral_supervision = chart=="spectral-guided" and model.training
        calendar_edit = calendar_rng is not None and model.training
        if calendar_edit:
            if calendar_training=="stochastic":
                keep = torch.rand((len(x),1),device=device,generator=calendar_rng)>=.25
                forecast_context.calendar_training_weight = keep.to(x.dtype)
            else:
                forecast_context.calendar_training_weight = .75
        if warm_rng is not None and model.training:
            model.warm_use_full_shift = bool(torch.rand((),device=device,generator=warm_rng)<full_shift_probability)
        shift_mix = shift_training_rng is not None and model.training
        if shift_mix:
            if displacement_risk=="forced":
                model.archive_displacement_risk.training_strength = (
                    torch.rand((len(x),1),generator=shift_training_rng,device=x.device)>=.5).to(x.dtype)
            else:
                model.archive_displacement_risk.training_strength = .5
        try:
            if spectral_supervision:
                paths,p,supervised_curves = model(x,points+c,forecast_context,return_moved=True)
            else:
                paths,p = model(x,points+c,forecast_context)
        finally:
            if calendar_edit:
                del forecast_context.calendar_training_weight
            if shift_mix:
                model.archive_displacement_risk.training_strength = None
            if warm_rng is not None:
                model.warm_use_full_shift = False
        aggregate = weighted_crps(paths.sum(1,keepdim=True)/context.level,
                                  y.sum(1,keepdim=True)/context.level,p,per_origin=per_origin)
        if aggregate_only:
            return aggregate
        marginal = weighted_crps(paths/unit[None,:,None,None],y/unit[None,:,None],p,
                                 per_origin=per_origin)
        value = aggregate+marginal_weight*marginal
        if model.training and hasattr(model,"archive_phase_balanced_law"):
            operator = model.archive_phase_balanced_law
            if operator.mode.startswith("phase-target"):
                value = value + .15*operator.local_risk_loss(y.sum(1)/context.level)
        if warm_shift is not None and learn_shift and model.training:
            value = value+.04*(model.archive_shift_gain-initial_shift).square()
        if population_directions is not None and model.training:
            value = value + .25*population_score(paths,y,p,population_directions)
        if displacement_risk is not None and model.training:
            value = value + .08*model.archive_displacement_risk.auxiliary_loss(y.sum(1)/context.level)
        if transport_routing is not None and model.training:
            value = value + .12*model.archive_transport_routing.auxiliary_loss(y.sum(1)/context.level)
        if radial_score is not None and model.training:
            visible = (torch.ones(h,device=x.device,dtype=torch.bool) if context.observation_mask is None
                       else context.observation_mask[-h:])
            value = value + .25*observed_radial_score(
                paths,y,p,x[...,-h:],visible,context.center,context.scale,unit,radial_score=="shifted")
        if segment_joint and model.training:
            forecasts = boundary_increment(paths.sum(1)/context.level)
            observed_jump = boundary_increment(y.sum(1)/context.level)
            value = value + .40*weighted_crps(forecasts[:,None,:,None],
                                              observed_jump[:,None,None],p)
        if segment_teacher is not None and model.training:
            head = model.conditional_segment_measure
            value = value + .12*specialization_loss(
                head.teacher_payload,y.sum(1)/context.level,segment_teacher=="scrambled")
            del head.teacher_payload
        if per_origin:
            return value,aggregate.detach()
        if directions and model.training:
            value = value + .4*temporal_contrast_score(
                paths.sum(1)/context.level,y.sum(1)/context.level,p,directions)
        if paired_deletion and model.training:
            full = paths.sum(1)/context.level
            truth = y.sum(1,keepdim=True)/context.level
            with torch.no_grad():
                context.archive_dropout = (archive_dropout,archive_rng)
                try:
                    alternate, alternate_weight = model(x,points+c,context)
                finally:
                    context.archive_dropout = None
                alternate = alternate.sum(1)/context.level
                first = weighted_crps(full.detach()[:,None],truth,p.detach(),per_origin=True)
                second = weighted_crps(alternate[:,None],truth,alternate_weight,per_origin=True)
                # Restrict consistency to interventions with comparable accuracy.
                confidence = torch.sigmoid(6.*(first-second)/(.04+first))
            value = value + .3*(confidence*cdf_disagreement(full,p,alternate,alternate_weight)).mean()
        projection_rules = ("archive-score-projection", "archive-crossfit-projection", "archive-guarded-projection", "archive-consensus-projection", "archive-projection-placebo", "archive-capped-projection", "archive-null-tested-projection")
        if transport_rule in projection_rules and model.training:
            value = value + .06*projection_loss(paths,p,y,context.level,transport_rule,
                                               placebo_generator,placebo_monitor)
        if chart == "spectral-energy" and model.training:
            value = value + .08 * spectral_energy(paths, p, y, forecast_context)
        if spectral_supervision:
            geometric = weighted_crps(supervised_curves.sum(1,keepdim=True)/context.level,
                                      y.sum(1,keepdim=True)/context.level,p)
            geometric = geometric+marginal_weight*weighted_crps(
                supervised_curves/unit[None,:,None,None],y/unit[None,:,None],p)
            value = .65*value+.35*geometric
        if rollout:
            value = value+.12*tower_loss(model,later_context,x,points+c,paths,p,delay)
        if chart in ("prequential-transport","nested-prequential","credible-prequential") and model.training:
            value = value+.14*consistency_loss(model,context,points,paths,p,
                nested=chart!="prequential-transport",credible=chart=="credible-prequential")
        if chart=="radial-quantile" and model.training:
            radius = paths.sum((1,3))[:,None,:,None]/(h*context.level)
            actual = y.sum((1,2))[:,None,None]/(h*context.level)
            value = value+.15*weighted_crps(radius,actual,p)
        if chart=="conditional-score" and model.training:
            value = value+.18*conditional_path_score(paths,p,y,context.level)
        if chart in ("path-score","bounded-score"):
            scale = unit[None,:,None,None]
            trajectory = paths/scale
            truth = y/scale.squeeze(2)
            if chart=="bounded-score":
                # Compress heavy tails before scoring directional quantiles.
                # The same monotone chart applies to truth and forecast.
                trajectory = trajectory.asinh()
                truth = truth.asinh()
            projected = torch.einsum("bckh,chp->bkp",trajectory,rays)
            observed = torch.einsum("bch,chp->bp",truth,rays)
            value = value+.14*weighted_crps(projected[:,None],observed[:,None],p)
        if chart=="variogram-increment":
            # The same probability measure must also calibrate returns
            # between forecast leads, not only the marginal paths.
            prediction = paths.sum(1,keepdim=True)/context.level
            target = y.sum(1,keepdim=True)/context.level
            scores = []
            for lag in (1,max(2,h//6),h//2):
                scale = lag**.5
                change = (prediction[...,lag:]-prediction[...,:-lag])/scale
                truth_change = (target[...,lag:]-target[...,:-lag])/scale
                scores.append(weighted_crps(change,truth_change,p))
            value = value+.26*context.endpoint_reliability*torch.stack(scores).mean()
        return value

    averaged = None
    if chart=="averaged-transport":
        parameters = list(model.parameters())
        averaged = [p.detach().clone() for p in parameters]
    step = 0
    best, stale = float("inf"),0
    for epoch in range(epochs):
        model.train()
        if archive_rng is not None and not paired_deletion:
            context.archive_dropout = (archive_dropout,archive_rng)
        for _ in range(28):
            opt.zero_grad(set_to_none=True)
            if curriculum is None:
                general = context.starts[torch.randint(len(context.starts),(3,),device=context.device)]
                aligned = context.aligned[torch.randint(len(context.aligned),(3,),device=context.device)]
                points = torch.cat((general,aligned))
                for batch in points.split(microbatch):
                    (risk(batch)*(len(batch)/len(points))).backward()
            else:
                points = curriculum.sample()
                coeff = curriculum.scale()[curriculum.group_ids]
                observed_risk = []
                for batch, weight in zip(points.split(microbatch),coeff.split(microbatch),strict=True):
                    loss, aggregate = risk(batch,per_origin=True)
                    (loss*weight).sum().div(len(points)).backward()
                    observed_risk.append(aggregate)
                curriculum.observe(torch.cat(observed_risk))
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            if warm_shift is not None:
                with torch.no_grad():
                    model.archive_shift_gain.clamp_(*shift_bounds)
            if averaged is not None:
                step += 1
                update = max(.009,10./(step+10.))
                with torch.no_grad():
                    for value,parameter in zip(averaged,parameters):
                        value.lerp_(parameter,update)
        model.eval()
        if archive_rng is not None:
            context.archive_dropout = None
        with torch.no_grad():
            if averaged is not None:
                current = [p.detach().clone() for p in parameters]
                for parameter,value in zip(parameters,averaged):
                    parameter.copy_(value)
            if chart=="phase-robust":
                block_loss = torch.stack([risk(s,aggregate_only=True) for s in valid.split(1)])
                upper_tail = block_loss.topk(max(1,len(block_loss)//3)).values.mean()
                score = float(.75*block_loss.mean()+.25*upper_tail)
            else:
                score = float(torch.stack([risk(s) for s in valid.split(1)]).mean())
        if score<best-1.e-5:
            best,stale,selected = score,0,epoch+1
            checkpoint = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
        if averaged is not None:
            with torch.no_grad():
                for parameter,value in zip(parameters,current):
                    parameter.copy_(value)
        if epoch%5==0:
            print(name,chart,seed,earlier,epoch+1,score,flush=True)
        if stale>=12:
            break
    model.load_state_dict(checkpoint)
    if placebo_monitor is not None:
        desired, achieved, absolute_error, samples = placebo_monitor.cpu().tolist()
        model.placebo_match = dict(samples=int(samples), desired_kl=desired/max(1.,samples),
                                   placebo_kl=achieved/max(1.,samples),
                                   mean_absolute_error=absolute_error/max(1.,samples))
    return model,context,selected,best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",choices=DATASETS+tuple(EXTENDED))
    parser.add_argument("seed",type=int)
    parser.add_argument("--earlier",type=int,default=14)
    parser.add_argument("--chart",choices=("local","validated","location-spread","correlation","coupled","response","seasonal","rebase","quotient","posterior","drift","orthogonal","atlas","moment","gauge","phase-drift","cyclic-prox","harmonic","variogram","triangular","variogram-increment","intrinsic","phase-support","phase-archive","phase-transition","balanced-volume","balanced-volume-safe","packed","phase-metric","phase-location","phase-sphere","conserved-shape","phase-endpoint","positive-variance","phase-torus","phase-evidence","phase-shock","learned-spread","path-score","phase-factor","observed-orbit","factor-variance","innovation-metric","causal-spread","bounded-score","cyclic-warp","calendar-transport","temporal-transport","phase-robust","local-mass-transport","scale-equivariant","volatility-transfer","balanced-risk","phase-tails","phase-spread","adaptive-tails","averaged-transport","local-phase-trust","defect-transport","prequential-transport","conditional-score","clock-connection","nested-prequential","radial-quantile","tower-transport","spectral-radius","spectral-exact","spectral-connection","credible-prequential","spectral-residual","rank-coupling","spectral-guided","spectral-retrieval","predictive-spectrum","predictive-partial-spectrum","joint-spectrum","spectral-search","low-rank-spectrum","spectral-pullback","spectral-energy","relative-spectrum","anchored-spectrum","local-spectrum","calibrated-spectrum","predictive-spectrum-control","simplex-law","simplex-transport","simplex-bridge","simplex-field","simplex-analog","anchor-geodesic","anchor-diffusion","phase-mass","base"),default="local")
    parser.add_argument("--epochs",type=int,default=60)
    parser.add_argument("--microbatch",type=int,choices=range(1,7),default=6)
    parser.add_argument("--observation-set", choices=("native","timepre","dvflow"), default="native")
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--ablation", choices=("phase", "transport", "spread", "recenter", "affinity", "calendar",
                                             "shift-shape", "shift", "shift-order"))
    parser.add_argument("--transport-rule", choices=("translate", "phase-clock", "phase-pullback", "archive-translate", "archive-replay", "archive-adaptive", "archive-capacity", "archive-native", "archive-replay-search", "archive-cross-validated", "archive-state-transport", "archive-coreset", "archive-anchored-coreset", "archive-score-projection", "archive-dual-pool", "archive-crossfit-projection", "archive-guarded-projection", "archive-consensus-projection", "archive-projection-placebo", "archive-bridge", "archive-bridge-control", "archive-capped-projection", "archive-null-tested-projection", "archive-potential", "archive-pair-control", "archive-affine-potential", "archive-affine-pair", "archive-quantile-map", "archive-level-control"))
    args = parser.parse_args()
    model,context,epoch,best = train(args.dataset,args.seed,args.earlier,args.chart,args.epochs,
                                     args.microbatch,args.observation_set,args.device,args.ablation,args.transport_rule)
    result = dict(dataset=args.dataset,seed=args.seed,earlier=args.earlier,chart=args.chart,
                  epoch=epoch,validation=best,test=evaluate(model,context,args.seed))
    if isinstance(context,PeriodHistory):
        result.update(period=context.period,period_strength=float(context.period_strength))
    if args.earlier == 0:
        import numpy as np
        result["test_19q"] = evaluate(model,context,args.seed,np.arange(1,20)/20.)
        if args.observation_set in ("timepre","dvflow"):
            result["test_19q_1000"] = evaluate(model,context,args.seed,np.arange(1,20)/20.,draws=1000)
    directory = ROOT/"results/innovation_transport"
    directory.mkdir(parents=True,exist_ok=True)
    prefix = directory/f"{args.chart}-{args.dataset}-{args.seed}-offset-{args.earlier}"
    if args.observation_set!="native":
        prefix = prefix.with_name(prefix.name+"-"+args.observation_set)
        result["observation_set"]=args.observation_set
    if args.device!="cuda":
        prefix = prefix.with_name(prefix.name+"-"+args.device)
        result["device"] = args.device
    if args.ablation:
        result["ablation"] = args.ablation
        prefix = prefix.with_name(prefix.name+"-no-"+args.ablation)
    if args.transport_rule:
        result["transport_rule"] = args.transport_rule
        prefix = prefix.with_name(prefix.name+"-rule-"+args.transport_rule)
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},prefix.with_suffix(".pt"))
    prefix.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__ == "__main__":
    main()
