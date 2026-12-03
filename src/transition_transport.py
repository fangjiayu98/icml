"""Forecast via a shared transport of causal curve transitions."""
import argparse
import json

import numpy as np
import torch
from positive_path_projection import project_positive_path
from archive_causal_replay_gain import replay_gain
from archive_transport_chart import quotient_difference,transport_in_chart
from causal_clock_connection import phase_displacement
from archive_path_bridges import bridge_pair
from archive_quantile_transport import transport_level
from archive_time_flux import replay_alignment, time_flux
from causal_block_dynamics import continuation
from calendar_replay import replay_phase_scale
from archive_orthogonal_shrinkage import shrink_update
from adaptive_period_metric import periodic_distance
from observed_phase_anchor import anchor_weights, observed_phase_views
from recurrence_clock import clock_distance
from phase_response_geometry import response_phase_distance
from archive_temporal_dropout import drop_archive
from archive_potential_transport import ArchivePotentialTransport
from local_archive_regression import local_residual_update
from torch import nn

from curve_clock import ROOT, SPEC, load_data
from stratified_transport import weighted_crps
from unified_curve_forecast import (
    DATASETS as HOURLY_DATASETS, DAYS, HORIZON, UnifiedCurve, blend_head,
)


DATASETS = HOURLY_DATASETS + ("exchange",)

# Match the union of the two observed blocks spanned by each published lag.
LAGS_BY_FREQUENCY = {"h": DAYS, "B": tuple(range(13))}


class TransitionHistory:
    def __init__(self, dataset, device, geometry="direct", earlier=0, protocol=None):
        self.dataset = dataset
        self.geometry = geometry
        self.device = device
        if protocol is None:
            h = SPEC[dataset][1]
            days = LAGS_BY_FREQUENCY["h" if h == 24 else "B"]
            self.context = (days[-1]+1)*h
            raw, blocks, _, start, self.dates = load_data(dataset, self.context, True)
            validation_windows = len(self.dates)
            self.same_phase = True
        else:
            h, days = protocol.horizon, protocol.days
            self.context = (days[-1]+1)*h
            raw, blocks, start, self.dates = protocol.load(dataset,self.context)
            validation_windows = protocol.validation_windows
            self.same_phase = protocol.same_phase
        self.horizon = h
        self.observation_mask = None
        self.contiguous_observed = 8*h
        if protocol is not None and protocol.visible_lags:
            count = h+max(protocol.visible_lags)
            if count>self.context:
                raise ValueError("Observed lag extends beyond the context tensor")
            visible = np.zeros(self.context,dtype=bool)
            for lag in (0,)+protocol.visible_lags:
                visible[self.context-h-lag:self.context-lag] = True
            self.contiguous_observed = self.context-np.flatnonzero(~visible)[-1]-1 if not visible.all() else self.context
            self.observation_mask = torch.as_tensor(visible,device=device)
        if earlier:
            count = len(self.dates) if protocol is None else min(len(self.dates),7)
            stop = raw.shape[-1]-earlier*h
            points = range(stop-count*h, stop, h)
            blocks = np.stack([raw[:, i-self.context:i+h] for i in points])
            self.dates = [start+i for i in points]
            raw = raw[:, :stop-count*h]
            if protocol is not None:
                validation_windows = min(validation_windows, max(2,(raw.shape[-1]-self.context)//h-6))
        self.start = start
        self.data = torch.as_tensor(raw, device=device)
        self.blocks = torch.as_tensor(blocks, device=device)
        self.test_origins = [(date.ordinal-start.ordinal)//start.freq.n for date in self.dates]
        self.end = self.data.shape[-1]-validation_windows*h
        self.validation_starts = None
        if protocol is not None and protocol.validation_stride:
            stride = protocol.validation_stride
            end = self.data.shape[-1]
            span = validation_windows*stride
            self.end = end-span-2*h-protocol.validation_lag_padding
            self.validation_starts = torch.arange(
                end-self.context-h-span,end-self.context-h,stride,device=device)
        fitting = self.data[:, :self.end]
        self.center = fitting.mean(-1)
        self.scale = fitting.std(-1, unbiased=False).clamp_min(.002*fitting.mean().clamp_min(.001))
        self.level = self.center.sum().clamp_min(.001)
        self.normalized = (self.data-self.center[:, None])/self.scale[:, None]
        self.indices = torch.arange(self.context+h, device=device)
        self.weights = self.scale/self.scale.sum()
        self.aggregate = self.data.sum(0)/self.level
        self.archive = torch.arange(self.context, self.end-h+1, device=device)
        # The feature layout has fourteen slots. Repeated padding carries the
        # last available block and has zero mass as a transition candidate.
        self.phase_lags = days+(days[-1],)*(len(DAYS)-len(days))
        self.day_indices = torch.tensor(self.phase_lags, device=device)
        self.local_valid = torch.arange(len(DAYS), device=device)<len(days)
        self.orbit = [min(position, len(days)-1) for position in (6, 8, 10, 12)]
        available = {day:i for i,day in enumerate(days)}
        self.precursor = torch.tensor([available.get(day+1,i) for i,day in enumerate(self.phase_lags)], device=device)
        self.has_precursor = torch.tensor([day+1 in available for day in self.phase_lags], device=device)
        phase_lags = -h*(self.day_indices[:, None]+1)
        self.reference_times = phase_lags+torch.arange(h, device=device)
        panel = (self.normalized*self.weights[:, None]).sum(0)
        self.archive_panel = panel[self.archive[:, None, None]+self.reference_times]
        if self.observation_mask is not None:
            self.observable_taps = self.observation_mask[self.reference_times+self.context]
            self.archive_panel = self.archive_panel*self.observable_taps
        first_start = 14*h if self.same_phase else 2*h
        self.starts = torch.arange(first_start, self.end-self.context-h+1, device=device)
        self.aligned = self.starts[(self.starts+self.context).remainder(h)
                                   == self.data.shape[-1]%h]
        # A forecast rule can only favor endpoint continuation if it
        # actually beat lag-aligned copies on historical block pairs.
        count = self.end//h
        adjacent = self.normalized[:, self.end-count*h:self.end].reshape(len(self.scale), count,h)
        previous, next_block = adjacent[:,:-1], adjacent[:,1:]
        endpoint_error = (next_block-previous[...,-1:]).square().mean((0,2))
        lag_error = (next_block-previous).square().mean((0,2))
        relative_error = ((endpoint_error+1.e-6)/(lag_error+1.e-6)).median()
        self.endpoint_reliability = ((1.-relative_error)/.35).clamp(0.,1.)

    def batch(self, starts):
        windows = self.normalized.T[starts[:, None]+self.indices].transpose(-1,-2)
        x, y = windows.split((self.context,self.horizon),-1)
        return x, y*self.scale[None,:,None]+self.center[None,:,None]

    def transitions(self,x,origin,panel,recurrence,return_indices=False,phase_metric=None):
        h = self.horizon
        difference = self.archive_panel[None] - panel[:, None]
        if getattr(self,"archive_transport_chart",None) in ("metric","paired"):
            visible = None if self.observation_mask is None else self.observable_taps
            difference = quotient_difference(difference,visible)
        shape_distance = difference.square().mean((-1, -2))
        age = (origin[:, None] - self.archive[None] - h) / (7*h)
        residue = (origin[:, None] - self.archive[None]).remainder(7*h) / h
        phase = torch.minimum(residue, 7. - residue)
        clock = getattr(self,"recurrence_clock",None)
        if clock is not None:
            period = 7*h
            phase = 7.*clock_distance(origin[:,None],self.archive[None],period,clock[period])
        if hasattr(self,"phase_response"):
            phase = response_phase_distance(self,origin,self.archive,phase)
        if phase_metric is not None:
            eligible = (age >= 0.) & (origin[:,None]-self.archive[None]-h >=
                                       getattr(self,"archive_delay",0))
            if self.same_phase:
                eligible = eligible & ((origin[:,None]-self.archive[None]).remainder(h)==0)
            phase = periodic_distance(origin,self.archive,phase,eligible,phase_metric)
        if getattr(self, "omit_phase", False):
            phase = torch.zeros_like(phase)
        calendar_penalty = phase
        if hasattr(self,"calendar_replay"):
            available = (age >= 0.) & (origin[:,None]-self.archive[None]-h >=
                                        getattr(self,"archive_delay",0))
            if self.same_phase:
                available = available & ((origin[:,None]-self.archive[None]).remainder(h)==0)
            trust = replay_phase_scale(panel[:,0],self.archive_panel[:,0],phase,available,
                                       reverse=self.calendar_replay=="reverse")
            calendar_penalty = phase*trust[:,None]
        calendar_penalty = calendar_penalty*getattr(self,"calendar_training_weight",1.)
        cost = shape_distance + .006 * age.clamp_min(0.).log1p() + .018 * calendar_penalty * recurrence
        if self.geometry != "direct":
            # Retrieve neighbors under an input-derived temporal metric. The
            # last seven days are contiguous; the remaining days inform drift.
            recently = difference[:, :, :8].square().mean((-1,-2))
            displacement = difference[:, :, 6]-difference[:, :, 0]
            aligned = difference[:, :, [0, 1, 6]].square().mean((-1,-2))
            relative = displacement.square().mean(-1)
            short = .28*recently+.56*aligned+.16*relative
            orbit = .74*shape_distance+.26*recently
            cost = .53*short+.47*orbit + .007*age.clamp_min(0.).log1p()
            cost = cost + .035*calendar_penalty*recurrence
        valid = age >= 0.
        archive_delay = getattr(self,"archive_delay",0)
        if archive_delay:
            valid = valid & (origin[:,None]-self.archive[None]-h>=archive_delay)
        if self.same_phase:
            valid = valid & ((origin[:, None] - self.archive[None]).remainder(h) == 0)
        intervention = getattr(self,"archive_dropout",None)
        if intervention is not None:
            style, rng = intervention
            valid = drop_archive(valid,self.archive,style,rng)
        cost = self.adjust_neighbor_cost(cost,valid,x)
        nearest = self.select_neighbors(cost,valid,panel,recurrence,origin)
        index = self.archive[nearest]
        taps = self.reference_times[[0, 1, 7, 6]]
        precursor = self.normalized.T[index[..., None, None] + taps].permute(0, 1, 4, 2, 3)
        if self.observation_mask is not None:
            precursor = precursor*self.observable_taps[[0,1,7,6]]
        outcome = self.normalized.T[index[..., None] + torch.arange(h, device=x.device)]
        outcome = outcome.transpose(-1, -2)
        old = x.index_select(2, self.precursor).transpose(1, 2)
        previous = x.index_select(2, self.precursor[self.precursor]).transpose(1, 2)
        local = torch.stack((old, previous, old, old), -2)
        local_phase = (self.day_indices + 1) % 7
        local_phase = torch.minimum(local_phase, 7-local_phase)[None].expand(len(x),-1)
        if clock is not None:
            lags = h*(self.day_indices[None]+1)
            local_phase = 7.*clock_distance(origin[:,None],origin[:,None]-lags,period,clock[period])
        transitions = (
            torch.cat((outcome, x.transpose(1, 2)), 1),
            torch.cat((precursor, local), 1),
            torch.cat((age.gather(1, nearest), self.day_indices[None].expand(len(x), -1)/7.), 1),
            torch.cat((phase.gather(1, nearest), local_phase), 1),
        )

        if return_indices:
            return (*transitions,nearest)
        return transitions

    def adjust_neighbor_cost(self,cost,valid,curves):
        return cost

    def select_neighbors(self, cost, valid, panel, recurrence, origin):
        return cost.masked_fill(~valid,torch.inf).topk(12,largest=False).indices


class TransitionTransport(nn.Module):
    """One probability measure over recency and archive transitions."""

    def __init__(self, channels, geometry="direct", horizon=HORIZON):
        super().__init__()
        self.geometry = geometry
        self.omit = None
        self.transport_rule = None
        self.archive_readout = None
        h = self.horizon = horizon
        self.state = blend_head(4*h+17, h+10)
        self.metric = blend_head(3*h+7, 1, 64)
        self.local = blend_head(3*h+10, 3*h+4, 64)
        self.collective = blend_head(3*h, 2*h+3)
        self.channels = nn.Embedding(channels, 8)
        phase = torch.zeros(7, 8)
        phase[:, 0] = torch.tensor([.21, .17, .10, .06, .02, -.21, -.27])
        phase[:, 1] = -1.3
        phase[:, 2] = torch.linspace(-.12, .12, 7)
        self.phase_center = nn.Parameter(phase)
        self.phase_width = nn.Parameter(torch.zeros(7, 8))
        self.phase_step = nn.Parameter(torch.tensor([2.4, -.6, -1.7]))
        self.phase_strength = nn.Parameter(torch.tensor(-.5))
        self.register_buffer("archive", torch.arange(26) < 12)

    def emissions(self, curves):
        level = curves.mean(-1, keepdim=True)
        centered = curves-level
        amplitude = (.001+centered.square().mean(-1, keepdim=True)).sqrt()
        contour = (centered/(.10+amplitude)).unflatten(-1,(6,self.horizon//6)).mean(-1)
        feature = torch.cat((level-1.,(.10+amplitude).log(),contour),-1)
        width = .35*self.phase_width.tanh()
        dev = (feature[...,None,:]-self.phase_center)*(-width).exp()
        return -.5*dev.square().sum(-1)-width.sum(-1)

    def predict_phase(self, panel, lags):
        if lags == DAYS and not getattr(self,"static_phase_filter",False):
            return UnifiedCurve.predict_phase(self, panel)
        likelihood = self.emissions(panel)
        step = self.phase_step.log_softmax(-1)
        def advance(log_prob):
            return torch.stack([step[i]+log_prob.roll(i+1,-1) for i in range(3)],-1).logsumexp(-1)
        if getattr(self,"static_phase_filter",False):
            observed = [i for i,lag in enumerate(lags)
                        if i+1==len(lags) or lag!=lags[i+1]]
            return advance(likelihood[:,observed].sum(1).log_softmax(-1))
        prior = likelihood[:,-1].log_softmax(-1)
        for i in range(len(lags)-2,-1,-1):
            gap = lags[i+1]-lags[i]
            if gap == 0:
                continue
            for _ in range(gap):
                prior = advance(prior)
            prior = (prior+likelihood[:,i]).log_softmax(-1)
        return advance(prior)


    def configure_transport(self, rule):
        self.transport_rule = rule
        if rule in ("archive-potential", "archive-pair-control",
                    "archive-affine-potential", "archive-affine-pair"):
            affine = rule in ("archive-affine-potential", "archive-affine-pair")
            self.archive_potential = ArchivePotentialTransport(self.horizon,affine=affine)
        if rule in ("archive-adaptive", "archive-capacity"):
            self.archive_adapter = nn.Sequential(nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 3))
            nn.init.zeros_(self.archive_adapter[-1].weight)
            nn.init.zeros_(self.archive_adapter[-1].bias)

    def transport_evidence(self, panel, past, now, old, context, distance, age, phase):
        if context.observation_mask is None:
            visible = torch.ones(self.horizon, dtype=torch.bool, device=panel.device)
        else:
            visible = context.observable_taps[0] & context.observable_taps[1]
        count = visible.sum().clamp_min(1)
        query_step = panel[:, 0] - panel[:, 1]
        case_step = past[:, :, 0] - past[:, :, 1]
        channel_step = now[..., 0, :] - now[..., 1, :]
        donor_step = old[..., 0, :] - old[..., 1, :]
        if self.transport_rule == "archive-capacity":
            # The matched control uses the same head and transformations
            # with level agreement at the same observable positions.
            query_step, case_step = panel[:, 0], past[:, :, 0]
            channel_step, donor_step = now[..., 0, :], old[..., 0, :]
        error = (query_step[:, None] - case_step)*visible
        query_energy = (query_step.square()*visible).sum(-1)[:, None]/count
        case_energy = (case_step.square()*visible).sum(-1)/count
        scale = (.04 + query_energy + case_energy).sqrt()
        replay = torch.stack((error.abs().sum(-1)/count/scale,
                              error.sum(-1)/count/scale,
                              query_energy.sqrt().expand_as(age),
                              case_energy.sqrt(),
                              (case_step*query_step[:, None]*visible).sum(-1)/count/scale.square(),
                              visible.float().mean().expand_as(age)), -1)
        bias = ((channel_step[:, None]-donor_step)*visible).sum(-1, keepdim=True)/count
        keys = torch.stack((distance.log1p(), age.log1p(), phase/3.), -1)
        return self.archive_adapter(torch.cat((keys,replay), -1).clamp(-4.,4.)), bias.clamp(-2.,2.)

    def replay_cost(self, panel, past, context):
        """Score a candidate on a transition already observable at the query."""
        if context.observation_mask is None:
            visible = torch.ones(self.horizon, dtype=torch.bool, device=panel.device)
        else:
            visible = context.observable_taps[0] & context.observable_taps[1]
        observed = panel[:, 0] - panel[:, 1]
        historical = past[:, :, 0] - past[:, :, 1]
        denom = visible.sum().clamp_min(1)
        error = ((historical-observed[:, None]).square()*visible).sum(-1)/denom
        variation = ((observed.square()[:, None]+historical.square())*visible).sum(-1)/denom
        return (error/(.04+variation)).clamp(0., 2.)

    def forward(self,x,origins,context,return_spectrum=False,return_displacement=False):
        if context.observation_mask is not None:
            x = x*context.observation_mask
        h = self.horizon
        days = x.unflatten(-1, (context.context//h, h)).flip(-2).index_select(-2, context.day_indices)
        panel = (days * context.weights[None, :, None, None]).sum(1)
        physical_panel = (1. + panel * (context.scale.sum() / context.level)).clamp_min(0.)
        level = physical_panel.mean(-1)
        log_mass = (.025 + level).log()
        shape = physical_panel / level[..., None].clamp_min(.02)
        weekly = panel[:, [0, 6, 7, 8, 9, 10, 11]] - panel[:, [7, 8, 9, 10, 11, 12, 13]]
        daily = panel[:, :7] - panel[:, 1:8]
        skill = (.003 + daily.square().mean((1, 2))).log() - (.003 + weekly.square().mean((1, 2))).log()
        volatility = (.0025 + level[:, :7].var(1, unbiased=False)).sqrt()[:, None]
        active_curve = physical_panel[:, :7].mean(1)
        quiet = (active_curve < .06 * active_curve.amax(-1, keepdim=True)).float().mean(-1)
        signature = torch.cat((shape[:, 0], shape[:, :7].mean(1),
                               shape[:, [7, 9, 11, 13]].mean(1), shape[:, 0]-shape[:, 1],
                               log_mass, skill[:, None], volatility, quiet[:, None]), -1)
        angle, controls = self.state(signature.clamp(-8., 8.)).split((h, 10), -1)
        adjust, preference, translation, tilt, location, spread, allocation, temp, lag, boundary = controls.unbind(-1)
        recurrence = (2.4*skill + 2.2*adjust.tanh()).sigmoid()[:, None]
        affine = (3.4*skill + 4.*adjust.tanh() + 1.3 - 15.*quiet).sigmoid()[:, None]
        if self.geometry != "direct":
            weeks = physical_panel[:, [0, 6, 7, 8, 9, 10, 11]]-physical_panel[:, [7, 8, 9, 10, 11, 12, 13]]
            neighbors = physical_panel[:, :7]-physical_panel[:, 1:8]
            relative_skill = (.003+neighbors.square().mean((1,2))).log()-(.003+weeks.square().mean((1,2))).log()
            recurrence = (2.4*relative_skill[:, None]+2.2*adjust[:, None].tanh()).sigmoid()
            # A near-zero floor across many hours indicates that a
            # multiplicative move better preserves the boundary of support.
            affine = (3.4*skill+3.*adjust.tanh()+3.1-25.*quiet).sigmoid()[:, None]
        continuity = torch.zeros_like(affine)
        if self.geometry in ("continuity", "centered", "calibrated") and self.omit != "endpoint":
            # Compare a constant continuation with a lag-aligned trajectory
            # on already observed consecutive blocks.
            predecessor = days[:, :, 1:8]
            successor = days[:, :, :7]
            terminal = predecessor[..., -1:]
            closure_error = (successor-terminal).square().mean((1,2,3))[:,None]
            lag_error = (successor-predecessor).square().mean((1,2,3))[:,None]
            low_variation = (days[:, :, :8].diff(dim=-1).square().mean((1,2,3))
                             / days[:, :, :8].var(-1,unbiased=False).mean((1,2)).clamp_min(1.e-6))[:,None]
            ratio = (closure_error+1.e-6)/(lag_error+1.e-6)
            continuity = (7.*(.92-ratio)+2.6*(low_variation-.30)).sigmoid()
            continuity = continuity*(1.-4.*quiet[:,None]).clamp(0.,1.)
            if self.geometry == "calibrated":
                continuity = continuity*context.endpoint_reliability
        if self.omit == "trajectory-transport":
            continuity = torch.zeros_like(continuity)
        retrieval = affine * (1. - continuity)
        if self.transport_rule not in (None, "archive-native", "archive-replay-search", "archive-cross-validated", "archive-state-transport", "archive-coreset", "archive-anchored-coreset", "archive-score-projection", "archive-dual-pool", "archive-crossfit-projection", "archive-guarded-projection", "archive-consensus-projection", "archive-projection-placebo", "archive-bridge", "archive-bridge-control", "archive-capped-projection", "archive-null-tested-projection", "archive-potential", "archive-pair-control", "archive-affine-potential", "archive-affine-pair", "archive-quantile-map", "archive-level-control"):
            # Fix the shortlist at each origin across both trained controls.
            retrieval = torch.full_like(retrieval, .5)
        spectral_metric = getattr(self, "predictive_metric", None)
        metric_args = {}
        if hasattr(self,"adaptive_period_metric"):
            metric_args["phase_metric"] = self.adaptive_period_metric(physical_panel,context)
        if (return_spectrum or spectral_metric is not None or self.archive_readout is not None
                or hasattr(self,"observed_phase_anchor")):
            outcome,memory,age,phase,neighbors = context.transitions(
                days,origins,panel,retrieval,return_indices=True,**metric_args)
        else:
            outcome,memory,age,phase = context.transitions(days,origins,panel,retrieval,**metric_args)

        now = days[:, :, [0, 1, 7]]
        old = memory[:, :, :, :3]
        connection_cost = None
        connection = getattr(self,"path_connection",None)
        if connection is not None:
            outcome,connection_cost = connection(now[...,0,:],old[...,0,:],outcome,context)
        past = (old * context.weights[None, None, :, None, None]).sum(2)
        reference = panel[:, [0, 1, 7]]
        residual = past-reference[:, None]
        if getattr(context,"archive_transport_chart",None) in ("metric","paired"):
            visible = None if context.observation_mask is None else context.observable_taps[[0,1,7]]
            residual = quotient_difference(residual,visible)
        past_mass = (1.+past.mean(-1)*(context.scale.sum()/context.level)).clamp_min(0.)
        previous_level = (.025+past_mass[..., 0]).log()
        mass_step = log_mass[:, :1]-previous_level
        prior_speed = previous_level-(.025+past_mass[..., 1]).log()
        speed = log_mass[:, :1]-log_mass[:, 1:2]-prior_speed
        prior_shape = (1.+past[..., 0, :]*(context.scale.sum()/context.level)).clamp_min(0.)
        prior_shape = prior_shape/past_mass[..., :1].clamp_min(.02)
        angular_cost = (prior_shape-shape[:, None, 0]).square().mean(-1)
        calendar_weight = getattr(context,"calendar_training_weight",1.)
        available = torch.cat((torch.ones(12, device=x.device, dtype=torch.bool), context.has_precursor))
        has_velocity = self.archive | torch.cat((torch.zeros_like(self.archive[:12]), context.day_indices < 6))
        speed = speed*has_velocity
        distance = residual.square().mean((-1, -2))
        features = torch.cat((residual.flatten(-2), torch.stack((
            distance, age, calendar_weight*phase/3., mass_step, speed, angular_cost, self.archive.expand_as(age),
        ), -1)), -1)
        recurrence_cost = -1.25*distance - .05*calendar_weight*phase*(1.+lag[:, None].tanh()) - .055*age
        recent_cost = (-.15*age - .18*mass_step.abs() - .06*angular_cost - .24*speed.abs()
                       - .12*(~available) - .38*calendar_weight*recurrence*phase)
        source_prior = (16.*(affine-.5)+1.6*preference[:, None].tanh())*self.archive
        if self.omit == "phase" or getattr(self,"omit_calendar",False):
            phase = torch.zeros_like(phase)
        if self.geometry != "direct":
            angular_phase = 1.-(2.*torch.pi*phase/7.).cos()
            recent_cost = (-.15*age-.18*mass_step.abs()-.06*angular_cost-.24*speed.abs()
                           -.12*(~available)-3.8*calendar_weight*recurrence*angular_phase)
            recurrence_cost = -3.*distance-.30*calendar_weight*phase*(.60+.70*lag[:, None].sigmoid())
            source_prior = (23.*(affine-.53)+1.45*preference[:, None].tanh())*self.archive
        logits = torch.lerp(recent_cost, recurrence_cost, affine)+source_prior
        if self.geometry in ("continuity", "centered", "calibrated"):
            # Compare the observed oscillation in a translation-invariant
            # chart rather than rewarding similar absolute historical levels.
            relative = past[...,0,:]-past[...,0,-1:]
            observed = panel[:,None,0]-panel[:,None,0,-1:]
            recent = -1.5*(relative-observed).square().mean(-1)-.20*age
            recent = recent-.50*(~available)[None]
            logits = torch.lerp(logits,recent,continuity)
        learned_cost = self.metric(features.clamp(-8., 8.)).squeeze(-1)
        if self.geometry != "direct":
            logits = logits + .22*(1.-affine)*learned_cost.tanh()+affine*learned_cost
        else:
            logits = logits + (.22+.78*affine)*learned_cost.tanh()
        supported = (outcome*context.weights[None, None, :, None]).sum(2)
        ahead = self.predict_phase(physical_panel, context.phase_lags)
        implied = self.emissions(1.+supported*(context.scale.sum()/context.level)).log_softmax(-1)
        affinity = (ahead[:, None]+implied).logsumexp(-1)
        if self.omit not in ("phase", "phase-affinity"):
            logits = logits+2.4*self.phase_strength.sigmoid()*affine*affinity
        valid_candidates = torch.cat((self.archive[:12], context.local_valid))
        if self.transport_rule in ("archive-translate", "archive-replay", "archive-adaptive", "archive-capacity", "archive-native", "archive-replay-search", "archive-cross-validated", "archive-state-transport", "archive-coreset", "archive-anchored-coreset", "archive-score-projection", "archive-dual-pool", "archive-crossfit-projection", "archive-guarded-projection", "archive-consensus-projection", "archive-projection-placebo", "archive-bridge", "archive-bridge-control", "archive-capped-projection", "archive-null-tested-projection", "archive-potential", "archive-pair-control", "archive-affine-potential", "archive-affine-pair", "archive-quantile-map", "archive-level-control"):
            valid_candidates = self.archive
        if connection_cost is not None:
            logits = logits-connection_cost
        if spectral_metric is not None:
            penalty = spectral_metric(context.phase_spectrum, days, neighbors) * context.spectral_penalty_scale
            logits = logits - nn.functional.pad(penalty, (0, logits.shape[-1]-penalty.shape[-1]))
        if self.transport_rule == "archive-replay":
            # Compare how the query and analog entered their matching blocks.
            # The intersection of the masks is the available replay support.
            logits = logits - (1.+temp[:, None].sigmoid())*self.replay_cost(panel,past,context)
        adaptive = self.transport_rule in ("archive-adaptive", "archive-capacity")
        if adaptive:
            evidence, replay_bias = self.transport_evidence(
                panel, past, now, old, context, distance, age, phase)
            reweight, rescale, transfer_bias = evidence.unbind(-1)
            logits = logits + 1.5*reweight.tanh()
        scaled_logits = logits/(.90+.20*temp[:, None].sigmoid())
        if self.geometry in ("continuity", "centered", "calibrated") and self.omit != "endpoint":
            penalty = .9*low_variation.clamp(0.,1.)
            scaled_logits = scaled_logits-continuity*penalty*age.log1p()
        p = scaled_logits.masked_fill(~valid_candidates, -torch.inf).softmax(-1)
        if hasattr(self, "archive_probability_diagnostic"):
            p = self.archive_probability_diagnostic(p, age, valid_candidates)

        stats = torch.stack((context.center.log1p(), context.scale.log()), -1)
        ids = torch.cat((self.channels.weight, stats), -1)
        local = self.local(torch.cat((now.flatten(-2), ids[None].expand(len(x), -1, -1)), -1).clamp(-12., 12.))
        shift, stretch, geometry, selector, mix = local.split((h, h, h, 3, 1), -1)
        if hasattr(self,"archive_static_anchor"):
            fixed_features = torch.cat((self.archive_static_anchor.flatten(-2),ids),-1)
            selector = self.local(fixed_features.clamp(-12.,12.))[None,...,-4:-1].expand_as(selector)
        selector = (selector+selector.new_tensor([-.4, .2, 1.2])).softmax(-1)
        fixed_selector = getattr(self,"anchor_selector_override",None)
        if fixed_selector is not None:
            selector = fixed_selector.expand_as(selector)
        # Both precursor and query use exactly the same reference chart.
        query_week = days[:, :, 6]+.5*(days[:, :, 0]-days[:, :, 7]).mean(-1, keepdim=True)
        archive_week = memory[..., 3, :]+.5*(old[..., 0, :]-old[..., 2, :]).mean(-1, keepdim=True)
        if self.geometry != "direct":
            # Fit an hourly displacement while penalizing the week-to-week
            # deformation indicated by the other observed returns.
            weekly_stability = (weekly.square().mean((1,2))+.02).sqrt()
            trend_gain = (.65+.55*lag.sigmoid())/(1.+weekly_stability)
            query_week = days[:, :, 6]+trend_gain[:, None, None]*(days[:, :, 0]-days[:, :, 7]).mean(-1, keepdim=True)
            archive_week = memory[..., 3, :]+trend_gain[:, None, None, None]*(old[..., 0, :]-old[..., 2, :]).mean(-1, keepdim=True)
        visible_phase = None
        if hasattr(self,"observed_phase_anchor"):
            query_week,archive_week,visible_phase = observed_phase_views(
                x,context,neighbors,archive_week,scrambled=self.observed_phase_anchor=="scrambled")
        query_view = torch.stack((now[..., 0, -1:].expand(-1, -1, h), now[..., 0, :], query_week), -2)
        case_view = torch.stack((old[..., 0, -1:].expand(-1, -1, -1, h), old[..., 0, :], archive_week), -2)
        weight_by_view = anchor_weights(selector,visible_phase)
        anchor = (query_view*weight_by_view).sum(-2)
        past_anchor = (case_view*weight_by_view[:,None]).sum(-2)
        innovation = outcome-past_anchor
        if getattr(self,"trace_block_bias",False):
            # Diagnostics only. Keep conditionally weighted query/donor
            # mismatches in aggregate physical units.
            amount = (p[...,None,None]*(now[:,None,:,0,:]-old[...,0,:])).sum(1)
            accounted = anchor-(p[...,None,None]*past_anchor).sum(1)
            scale = context.scale[:,None]
            self.traced_block_bias = ((amount*scale).sum(-2),
                                      ((amount-accounted)*scale).sum(-2))
        if self.archive_readout is not None:
            seasonal_anchor, learned_weight, archive_only = self.archive_readout
            count = neighbors.shape[1] if archive_only else outcome.shape[1]
            if seasonal_anchor:
                lead = torch.arange(h, device=x.device)
                lag = lead.remainder(context.period)-context.period
                case_origins = context.archive[neighbors]
                older = context.normalized.T[case_origins[...,None]+lag].transpose(-2,-1)
                values = x[...,lag][:,None] + outcome[:,:count] - older
            else:
                values = anchor[:,None] + innovation[:,:count]
            probs = p[:,:count]
            if learned_weight:
                probs = probs / probs.sum(-1,keepdim=True).clamp_min(1.e-12)
            else:
                probs = torch.full_like(probs, 1/count)
            physical = (values*context.scale[None,None,:,None] + context.center[None,None,:,None]).clamp_min(0.)
            return physical.transpose(1,2), probs
        weight = p[..., None, None]
        mean_innovation = (weight*innovation).sum(1)
        mean_outcome = (weight*outcome).sum(1)
        drift, width, center_controls = self.collective(reference.flatten(-2)).split((h, h, 3), -1)
        mix_center = (center_controls+center_controls.new_tensor([.60, .70, -.80])).softmax(-1)
        centers = torch.stack((anchor+mean_innovation, mean_outcome, anchor), -2)
        weekly_orbit = days[:, :, [6, 8, 10, 12]]
        orbit_displacement = weekly_orbit[:, :, 0]-weekly_orbit.mean(-2)
        center = (centers*mix_center[:, None, :, None]).sum(-2)+.35*shift+.50*drift[:, None]
        center = center+.55*geometry.tanh()*orbit_displacement
        deviation = torch.lerp(outcome-mean_outcome[:, None], innovation-mean_innovation[:, None], mix[:, None].sigmoid())
        transported = center[:, None]+(stretch+.25*width[:, None]).clamp(-1.4, 1.4).exp()[:, None]*deviation
        step = torch.arange(1, h+1, device=x.device)
        through_boundary = (now[..., 0, -3:].mean(-1, keepdim=True)[:, None]
                            - old[..., 0, -3:].mean(-1, keepdim=True)).clamp(-2., 2.)
        transported = transported + .45*boundary[:, None, None, None].sigmoid()*through_boundary*(-step/6.).exp()
        strength = affine[:, None, None]*(.75+.50*translation[:, None, None, None].sigmoid())
        if self.omit in ("residual", "trajectory-transport"):
            strength = torch.zeros_like(strength)
        moved = torch.lerp(outcome, transported, strength)
        if self.geometry in ("continuity", "centered", "calibrated"):
            # Lift the time-local residual by identifying its initial point
            # with the query endpoint. Its levels are gauge coordinates.
            local_anchor = now[...,0,-1:][:,None]
            remote_anchor = old[...,0,-1:]
            displacement = outcome-remote_anchor
            query_vol = days[:,:,:7].diff(dim=-1).square().mean((-1,-2)).sqrt()
            case_vol = old[...,0,:].diff(dim=-1).square().mean(-1).sqrt()
            ratio = ((query_vol[:,None]+.012)/(case_vol+.012)).clamp(.50,2.)
            local_vol = ratio.pow(.25+.50*stretch.mean(-1).sigmoid()[:,None])
            factor = .45+.55*translation[:,None,None,None].sigmoid()
            increment = displacement*local_vol[...,None]
            if self.geometry in ("centered", "calibrated"):
                # Estimate a local drift from the same path measure. Its
                # precision relative to diffusion determines how much of
                # the drift can be retained away from the initial point.
                drift = (increment*p[...,None,None]).sum(1,keepdim=True)
                variance = ((increment-drift).square()*p[...,None,None]).sum(1,keepdim=True)
                confidence = drift.square()/(drift.square()+4.*variance+1.e-6)
                increment = increment - drift*(1.-confidence)
            lifted = local_anchor+factor*increment
            moved = torch.lerp(moved,lifted,continuity[:,None,None])
        if self.transport_rule not in (None, "archive-native", "archive-replay-search", "archive-cross-validated", "archive-state-transport", "archive-coreset", "archive-anchored-coreset", "archive-score-projection", "archive-dual-pool", "archive-crossfit-projection", "archive-guarded-projection", "archive-consensus-projection", "archive-projection-placebo", "archive-bridge", "archive-bridge-control", "archive-capped-projection", "archive-null-tested-projection", "archive-potential", "archive-pair-control", "archive-affine-potential", "archive-affine-pair", "archive-quantile-map", "archive-level-control"):
            displacement = innovation
            if self.transport_rule in ("phase-clock", "phase-pullback"):
                displacement = phase_displacement(
                    innovation, now[..., 0, :], old[..., 0, :], context.weights,
                    .75 * translation.sigmoid(), point_values=self.transport_rule == "phase-pullback")
            if adaptive:
                # Preserve the common archived motion while adapting a
                # candidate's deviation and carrying forward replay error.
                common = (p[..., None, None]*innovation).sum(1, keepdim=True)
                displacement = innovation + .45*rescale.tanh()[..., None, None]*(innovation-common)
                displacement = displacement + .65*transfer_bias.tanh()[..., None, None]*replay_bias
            displacement_ablation = getattr(self,"archive_displacement",None)
            if displacement_ablation=="scalar":
                shift = (anchor[:,None]-past_anchor).mean(-1,keepdim=True)
                moved = outcome+getattr(self,"archive_shift_gain",1.)*shift
            elif displacement_ablation=="zero":
                moved = outcome
            elif displacement_ablation=="rotated":
                shift = (anchor[:,None]-past_anchor).roll(h//2,dims=-1)
                moved = outcome+getattr(self,"archive_shift_gain",1.)*shift
            elif getattr(context,"archive_transport_chart",None) in ("shift","paired"):
                moved = outcome+transport_in_chart(anchor[:,None]-past_anchor)
            elif hasattr(self,"archive_precision_transport"):
                adjusted = self.archive_precision_transport(
                    anchor[:,None]-past_anchor,query_view,case_view,p,context.weights)
                moved = outcome+adjusted
            elif hasattr(self,"archive_displacement_risk"):
                moved = self.archive_displacement_risk(
                    outcome,anchor[:,None]-past_anchor,p,now[...,0,:],context)
            elif (hasattr(self,"archive_shift_gain") and not getattr(self,"warm_use_full_shift",False)
                  and not getattr(self,"post_shift_action",False)):
                moved = outcome+self.archive_shift_gain*(anchor[:,None]-past_anchor)
            elif hasattr(self,"archive_shift_gains"):
                level_gain,shape_gain = self.archive_shift_gains
                shift = anchor[:,None]-past_anchor
                level_shift = shift.mean(-1,keepdim=True)
                moved = outcome+level_gain*level_shift+shape_gain*(shift-level_shift)
            elif hasattr(self,"archive_replay_displacement"):
                gain = replay_gain(x,origins,context,self.archive_replay_displacement=="scrambled")
                moved = outcome+gain[:,None,None,None]*(anchor[:,None]-past_anchor)
            elif hasattr(self,"archive_pair_anchor"):
                displacement = self.archive_pair_anchor(
                    query_view,case_view,selector,p,context.center,context.scale)
                moved = outcome+displacement
            elif hasattr(self,"archive_residual_diagnostic"):
                moved = anchor[:,None]+self.archive_residual_diagnostic(innovation,p)
            elif hasattr(self,"archive_covariance_transport"):
                displacement = self.archive_covariance_transport(
                    innovation,now[...,0,:],old[...,0,:],context.weights)
                moved = anchor[:,None]+displacement
            elif hasattr(self,"barycentric_transport"):
                shift = self.barycentric_transport(
                    anchor[:,None]-past_anchor,p,now[...,0,:],context.weights)
                moved = outcome+shift
            elif hasattr(self,"archive_chart_transport"):
                moved = self.archive_chart_transport(
                    outcome,anchor,past_anchor,now[...,0,:],context.center,context.scale)
            elif hasattr(self,"orthogonal_shrinkage"):
                visible = (torch.ones(h,device=x.device,dtype=torch.bool)
                           if context.observation_mask is None else
                           context.observable_taps[0] & context.observable_taps[1])
                shift = shrink_update(anchor[:,None]-past_anchor,now[...,:2,:],
                                      old[...,:2,:],context.weights[:,None],visible,
                                      scalar_only=self.orthogonal_shrinkage=="scalar")
                moved = outcome+shift
            else:
                moved = anchor[:, None] + displacement
        if self.transport_rule == "archive-state-transport":
            observed = (torch.ones_like(panel[0], dtype=torch.bool)
                        if context.observation_mask is None else context.observable_taps)
            moved = moved + local_residual_update(
                reference, past, innovation, p, observed, translation)
        if self.transport_rule in ("archive-potential", "archive-pair-control",
                                   "archive-affine-potential", "archive-affine-pair"):
            # Both arguments use the same historical observation mask.
            active = memory.shape[1] - context.local_valid.numel()
            current, donors = now[:,None], old[:,:active]
            if self.archive_potential.affine:
                corrected = self.archive_potential.transform(
                    current,donors,moved[:,:active],self.transport_rule=="archive-affine-potential")
            else:
                correction = self.archive_potential(current,donors,self.transport_rule=="archive-potential")
                corrected = moved[:,:active]+correction
            moved = torch.cat((corrected,moved[:,active:]),dim=1)
        if self.transport_rule in ("archive-quantile-map","archive-level-control"):
            k = memory.shape[1]-context.local_valid.numel()
            proposal = transport_level(outcome[:,:k],old[:,:k,:,0,:],
                                       now[:,None,:,0,:],self.transport_rule=="archive-quantile-map")
            strength = .60*boundary[:,None,None,None].sigmoid()
            moved = torch.cat((torch.lerp(moved[:,:k],proposal,strength),moved[:,k:]),dim=1)
        if hasattr(self,"forecast_block_transport"):
            # The latest horizon is fully available under the published lag set.
            k = len(self.archive)-len(context.local_valid)
            query_departure = now[...,0,:]
            donor_departure = old[:,:k,:,0,:]
            if not self.forecast_block_transport.direct:
                query_departure = query_departure - anchor
                donor_departure = donor_departure - past_anchor[:,:k]
            updated = self.forecast_block_transport(
                moved[:,:k],query_departure,donor_departure,
                context.weights[:,None],age[:,:k],phase[:,:k])
            moved = torch.cat((updated,moved[:,k:]),1)
        if hasattr(self,"causal_block_dynamics"):
            k = len(self.archive)-len(context.local_valid)
            correction = continuation(now[...,0,:]-anchor,old[:,:k,:,0,:]-past_anchor[:,:k],
                                      context.weights[:,None],self.causal_block_dynamics=="reverse")
            gain = .45 * boundary[:,None,None,None].sigmoid()
            moved = torch.cat((moved[:,:k]+gain*correction,moved[:,k:]),1)
        if hasattr(self,"forecast_area_transport"):
            k = len(self.archive)-len(context.local_valid)
            updated = self.forecast_area_transport(
                moved[:,:k],now[...,0,:],old[:,:k,:,0,:],context.weights[:,None])
            moved = torch.cat((updated,moved[:,k:]),1)
        physical = moved*context.scale[None,None,:,None]+context.center[None,None,:,None]
        projection = getattr(self,"positive_path_projection",None)
        physical = physical.clamp_min(0.) if projection is None else project_positive_path(physical,projection)
        if hasattr(self,"archive_transport_routing"):
            before = (outcome*context.scale[None,None,:,None]+context.center[None,None,:,None]).clamp_min(0.)
            observed = (now[...,0,:]*context.scale[:,None]+context.center[:,None]).sum(1)/context.level
            p = self.archive_transport_routing(
                p,before.sum(2)/context.level,physical.sum(2)/context.level,observed)
        if hasattr(self,"forecast_time_flux"):
            channel_scale = context.scale[:,None]
            channel_center = context.center[:,None]
            query_mass = (now[...,0,:]*channel_scale+channel_center).clamp_min(0.).sum(-2)
            donor_mass = (old[...,0,:]*channel_scale+channel_center).clamp_min(0.).sum(-2)
            strength = .38*boundary[:,None,None].sigmoid()
            if getattr(self,"reverse_time_flux",False):
                strength = -strength
            if getattr(self,"replay_time_flux",False):
                query_previous = (now[...,1,:]*channel_scale+channel_center).clamp_min(0.).sum(-2)
                donor_previous = (old[...,1,:]*channel_scale+channel_center).clamp_min(0.).sum(-2)
                visible = None if context.observation_mask is None else (
                    context.observable_taps[0] & context.observable_taps[1])
                alignment = replay_alignment(query_mass[:,None],donor_mass,
                                             query_previous[:,None],donor_previous,
                                             strength,self.forecast_time_flux,visible)
                strength = strength * alignment
            physical = time_flux(physical,query_mass[:,None],donor_mass,
                                 strength,self.forecast_time_flux)
        station_mass = physical.sum(-1, keepdim=True)
        shaped = physical * (.16*(1.-affine)*angle.tanh()).exp()[:, None, None]
        motion = (.24*location[:, None].tanh()
                  + .45*(1.-.67*recurrence)*tilt[:, None].tanh()*mass_step.clamp(-1.1, 1.1)*available
                  + .25*tilt[:, None].tanh()*speed.clamp(-1.2, 1.2))
        if self.omit == "mass":
            motion = torch.zeros_like(motion)
        p_curve = shaped/shaped.sum(-1, keepdim=True).clamp_min(1.e-9)*station_mass
        relative_motion = (1.-affine)*(1.-continuity)*motion
        if getattr(self,"orthogonal_radius",False):
            # Terminal transport already accounts for the persistent level.
            # Its direction is orthogonal to the seasonal-radius correction.
            relative_motion = relative_motion*(1.-context.endpoint_reliability)
        path = p_curve*relative_motion.exp()[:, :, None, None]

        partner = path.roll(1, 1)
        difference = (path-partner).sum(2)/context.level
        bridge = self.transport_rule in ("archive-bridge", "archive-bridge-control")
        if bridge:
            middle = h//2
            radius = max(2,h//8)
            difference = difference[..., middle-radius:middle+radius]
        sensitivity = 1.+10.*spread[:, None].sigmoid()
        transfer = .47*(allocation[:, None].sigmoid())*affine*torch.minimum(p, p.roll(1, 1))
        transfer = transfer*(-sensitivity*difference.square().mean(-1)).exp()
        rest = p-transfer-transfer.roll(-1, 1)
        tail = (1.-affine)*.8*allocation[:, None].sigmoid()
        deviation = (.02+.40*spread[:, None].sigmoid())*volatility/(.10+level.mean(-1, keepdim=True))
        low = (-deviation.clamp(max=.8)).exp()
        body = (1.-tail)*rest
        lower, upper = path*low[:, :, None, None], path*(2.-low)[:, :, None, None]
        tail_mass = .5*tail*p
        if bridge:
            a,b = bridge_pair(path,partner,self.transport_rule == "archive-bridge")
            bridge_mass = (1.-tail)*transfer
            paths = torch.cat((path,a,b,lower,upper),1)
            prob = torch.cat((body,bridge_mass,bridge_mass,tail_mass,tail_mass),1)
        else:
            paths = torch.cat((path,.5*(path+partner),lower,upper),1)
            prob = torch.cat((body,(1.-tail)*2.*transfer,tail_mass,tail_mass),1)
        if hasattr(self,"archive_anchor_uncertainty"):
            paths,prob = self.archive_anchor_uncertainty(
                paths,prob,query_view,case_view,selector,p,context.weights,
                context.scale,low)
        self.last_geometry = (affine.detach(), (p*self.archive).sum(-1).detach(), continuity.detach())
        if return_displacement:
            if bridge or hasattr(self,"archive_anchor_uncertainty"):
                raise ValueError("The displacement chart requires the four native scenario types.")
            action = (anchor[:,None]-past_anchor)*context.scale[None,None,:,None]
            action = action*relative_motion.exp()[:,:,None,None]
            bridge_action = .5*(action+action.roll(1,dims=1))
            displacement = torch.cat((action,bridge_action,action*low[:,:,None,None],
                                      action*(2.-low[:,:,None,None])),1)
            return paths.transpose(1,2),prob,displacement.transpose(1,2)
        if return_spectrum:
            residual = context.spectral_residual(days,neighbors,p[:,:neighbors.shape[-1]])
            return paths.transpose(1,2),prob,residual
        return paths.transpose(1, 2), prob


def train(dataset, seed, epochs, geometry, earlier=0):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    entry = TransitionHistory(dataset, "cuda", geometry, earlier)
    model = TransitionTransport(len(entry.scale), geometry, entry.horizon).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0009)
    h, c = entry.horizon, entry.context
    valid = torch.arange(entry.end-c, entry.data.shape[-1]-c-h+1, h, device=entry.device)
    support = entry.center.clamp_min(.01*entry.center.mean())
    activity = (entry.aggregate[:entry.end] < .085*entry.aggregate[:entry.end].mean()).float().mean()
    unit = torch.lerp(entry.scale, support, (3.*activity).clamp(0., 1.))
    def risk(points):
        x,y = entry.batch(points)
        paths,p = model(x, points+c, entry)
        aggregate = weighted_crps(paths.sum(1, keepdim=True)/entry.level,
                                  y.sum(1, keepdim=True)/entry.level, p)
        marginal = weighted_crps(paths/unit[None, :, None, None], y/unit[None, :, None], p)
        return aggregate+.25*marginal
    best, stale = float("inf"), 0
    for epoch in range(epochs):
        model.train()
        for _ in range(28):
            general = entry.starts[torch.randint(len(entry.starts), (3,), device=entry.device)]
            aligned = entry.aligned[torch.randint(len(entry.aligned), (3,), device=entry.device)]
            optimizer.zero_grad(set_to_none=True)
            risk(torch.cat((general, aligned))).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = float(torch.stack([risk(z) for z in valid.split(1)]).mean())
        if score<best-1.e-5:
            best, stale, selected = score, 0, epoch+1
            checkpoint = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
        if epoch%5==0:
            print(dataset, seed, epoch+1, score, flush=True)
        if stale>=12:
            break
    model.load_state_dict(checkpoint)
    return model, entry, selected, best


def evaluate(model, entry, seed, quantiles=None, draws=100):
    model.eval()
    raw, probabilities, aligned = [], [], []
    c = entry.context
    with torch.inference_mode():
        for block, origin in zip(entry.blocks, entry.test_origins):
            x = (block[None,:,:c]-entry.center[None,:,None])/entry.scale[None,:,None]
            paths, prob = model(x, torch.tensor([origin],device=entry.device), entry)
            samples = paths[0].sum(0)
            prob = prob[0]
            ids = torch.searchsorted(prob.cumsum(0), (torch.arange(draws,device=entry.device)+.5)/draws)
            aligned.append(samples[ids.clamp_max(len(prob)-1)].cpu().numpy())
            raw.append(samples.cpu().numpy())
            probabilities.append(prob.cpu().numpy())
    truth = entry.blocks[...,c:].cpu().numpy().sum(1,dtype=np.float64)
    if quantiles is None:
        quantiles = np.arange(1,10)/10.
    ranks = np.round((draws-1)*quantiles).astype(int)
    def score(draws):
        forecast = np.sort(draws,axis=1)[:,ranks]
        error = truth[:,None]-forecast
        return float(2*np.maximum(quantiles[None,:,None]*error,
                                  (quantiles[None,:,None]-1)*error).mean(1).sum()/abs(truth).sum())
    rng = np.random.default_rng(seed+882)
    iid = [score(np.stack([rng.choice(s,draws,p=p/p.sum(),axis=0)
                           for s,p in zip(raw,probabilities)])) for _ in range(200)]
    return {"crps_sum":score(aligned),f"iid{draws}":float(np.mean(iid))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--geometry", choices=("direct", "orbit", "continuity", "centered", "calibrated"), default="calibrated")
    parser.add_argument("--earlier", type=int, default=0, help="Offset the rolling test by this many forecast blocks")
    args = parser.parse_args()
    model, entry, epoch, validation = train(args.dataset, args.seed, args.epochs, args.geometry, args.earlier)
    result = {"dataset": args.dataset, "seed": args.seed, "geometry": args.geometry, "epoch": epoch,
              "validation": validation, "earlier": args.earlier, "test": evaluate(model, entry, args.seed)}
    directory = ROOT/"results/transition_transport"
    directory.mkdir(parents=True, exist_ok=True)
    label = "" if args.geometry == "direct" else f"{args.geometry}-"
    suffix = f"-earlier-{args.earlier}" if args.earlier else ""
    prefix = directory/f"{label}{args.dataset}-{args.seed}{suffix}"
    torch.save({k:v.cpu() for k,v in model.state_dict().items()}, prefix.with_suffix(".pt"))
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
