"""Train a mean-preserving forecast decoder on rank spacings."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, WIDE, create_history, load_pair
from audit_observed_innovation_transfer import rectify
from audit_validation_shift_gain import validation_context
from conditional_rank_feedback import archive_recency, locally_observed_rank_direction, predict_rank_feedback, rank_key
from dual_quantile_projection import mean_constrained_knots
from evaluate_official_distribution_chart import backbone_for
from fixed_path_budget import transport_budget
from stratified_transport import weighted_crps
from score_constrained_path_law import fixed_mean_projection, match_positive_variance
from rank_moment_retraction import compress_cdf, multiscale_rank_direction, retract_shape
from train_distribution_chart import extract_forecast
from transition_transport import evaluate
from temporal_shape_descent import fit_temporal_shape


class RankGapForecast(nn.Module):
    feedback_buffers = ("feedback_keys", "feedback_values", "feedback_origins")
    def __init__(self, base, arm, *, use_incumbent_anchor=False):
        super().__init__()
        self.base = base
        self.shape = arm not in ("width", "anchor")
        self.orthogonal = arm == "orthogonal"
        self.support = arm in ("support", "static", "resolution", "innovation", "joint", "cdf", "localized", "feedback", "density", "posterior", "coherent", "multiscale", "score-projection", "adaptive-feedback", "fixed-feedback", "aging-feedback", "aging-smooth", "aging-consensus")
        self.spherical = self.support or arm == "spherical"
        self.static_shape = arm == "static"
        self.resolution_cap = arm in ("anchor", "resolution", "innovation", "joint", "cdf", "localized", "feedback", "density", "posterior", "coherent", "multiscale", "score-projection", "adaptive-feedback", "fixed-feedback", "aging-feedback", "aging-smooth", "aging-consensus")
        self.cdf_projection = arm == "cdf"
        self.localized_shape = arm in ("localized", "density", "posterior", "coherent", "multiscale", "score-projection", "adaptive-feedback", "fixed-feedback", "aging-feedback", "aging-smooth", "aging-consensus")
        self.density_metric = arm == "density"
        self.multiscale = arm == "multiscale"
        self.coherent_context = arm == "coherent"
        self.rank_feedback = arm in ("feedback", "posterior", "score-projection", "adaptive-feedback", "fixed-feedback", "aging-feedback", "aging-smooth", "aging-consensus")
        self.score_projection = arm == "score-projection"
        self.learned_prior = arm in ("posterior", "adaptive-feedback", "fixed-feedback", "aging-feedback", "aging-smooth", "aging-consensus")
        self.fixed_feedback = arm in ("fixed-feedback", "aging-feedback", "aging-smooth", "aging-consensus")
        self.aging_feedback = arm in ("aging-feedback", "aging-smooth", "aging-consensus")
        self.smooth_aging = arm in ("aging-smooth", "aging-consensus")
        self.agree_aging = arm == "aging-consensus"
        self.adaptive_feedback = arm == "adaptive-feedback"
        self.credibility_override = None
        self.component_ablation = None
        if self.rank_feedback:
            self.register_buffer("feedback_keys", torch.empty(0, 4, dtype=torch.double))
            self.register_buffer("feedback_values", torch.empty(0, 16, 0, dtype=torch.double))
            self.register_buffer("feedback_origins", torch.empty(0, dtype=torch.long))
        self.historical_chart = arm in ("innovation", "joint")
        self.incumbent_anchor = use_incumbent_anchor or self.resolution_cap
        self.gain = 1.
        self.match_variance = False
        size = 1
        if self.adaptive_feedback:
            size = 5
        elif self.multiscale:
            size = 6
        elif self.localized_shape:
            size = 4
        elif self.shape and arm not in ("innovation", "feedback"):
            size = 3
        self.map = None
        if not self.cdf_projection:
            inputs = nn.Linear(7, 16)
            output = nn.Linear(16, size)
            if self.coherent_context:
                expanded = nn.Linear(10, 16)
                with torch.no_grad():
                    expanded.weight.zero_()
                    expanded.weight[:, :7].copy_(inputs.weight)
                    expanded.bias.copy_(inputs.bias)
                inputs = expanded
            self.map = nn.Sequential(inputs, nn.SiLU(), output)
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if self.rank_feedback:
            for name in self.feedback_buffers:
                if name in state_dict:
                    getattr(self, name).resize_(state_dict[name].shape)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, x, origin, ctx):
        dense, p = extract_forecast(self.base,x,origin,ctx)
        centers, w = transport_budget(dense,p,16)
        normalized = dense.sum(0,dtype=torch.double)/ctx.level
        compact = centers.sum(0,dtype=torch.double)/ctx.level
        mean = p @ normalized
        scale = (p @ (normalized-mean).square()).clamp_min(1.e-12).sqrt()
        st = ((normalized-mean)/scale).clamp(-5.,5.)
        raw = (x[0,:,-ctx.horizon:]*ctx.scale[:,None]+ctx.center[:,None]).double()
        recent = raw.sum(0)/ctx.level
        baseline_avg = recent.abs().mean().clamp_min(1.e-8)
        delta = recent.diff().abs().mean()/baseline_avg
        slope = (recent[-1]-recent[0])/baseline_avg
        t = torch.linspace(0.,1.,len(mean),dtype=mean.dtype,device=mean.device)
        features = torch.stack((mean.clamp_min(1.e-7).log().tanh(),
                                (scale/mean.clamp_min(1.e-7)).log().tanh(),
                                (p @ st.pow(3)).tanh(), t,
                                delta.tanh().expand_as(t),slope.tanh().expand_as(t),
                                (recent[-1]/baseline_avg-1.).tanh().expand_as(t)),dim=1)
        if self.coherent_context:
            early, late = raw.clamp_min(0.).chunk(2, dim=1)
            def alignment(block):
                changes = block.diff(dim=1)
                total = changes.sum(0).square().sum()
                radius = changes.square().sum(1).sqrt().sum()
                return total / radius.square().clamp_min(1.e-12)
            before, after = alignment(early), alignment(late)
            initial_mix, current_mix = early.mean(1), late.mean(1)
            both = initial_mix.norm() * current_mix.norm()
            stable_mix = ((initial_mix @ current_mix) / both.clamp_min(1.e-12)).clamp(0., 1.)
            adaptation = torch.stack((after.sqrt(), (after - before).tanh(), 1. - stable_mix))
            features = torch.cat((features, adaptation.expand(len(mean), -1)), dim=1)
        logits = mean.new_zeros(1, len(mean)) if self.map is None else self.map(features.float()).T
        factors = (.5 * self.gain * logits.tanh()).double()
        if self.static_shape:
            time_only = torch.zeros_like(features)
            time_only[:,3] = t
            fixed = (.5 * self.gain * self.map(time_only.float()).tanh()).double().T
            factors = torch.cat((factors[:1],fixed[1:]),dim=0)
        if self.incumbent_anchor:
            knots = fixed_mean_projection(normalized,p,w,"mean-recenter").T
        else:
            knots = mean_constrained_knots(normalized,p,w).T
        anchor = knots
        if self.shape and not self.spherical:
            mids = w.cumsum(0)-.5*w
            rank = 2.*mids-1.
            direction = rank[:,None]*factors[1] + (rank[:,None].square()-.3333)*factors[2]
            gaps = torch.diff(knots,dim=0,prepend=torch.zeros_like(knots[:1]))
            stretched = (gaps*direction.exp()).cumsum(0)
            knots = rectify(stretched,mean,w,torch.zeros_like(mean))
        width = torch.zeros_like(factors[0]) if self.resolution_cap else factors[0]
        amplified = mean + (knots-mean)*width.exp()
        knots = rectify(amplified,mean,w,torch.zeros_like(mean))
        if self.spherical:
            if not self.match_variance:
                cap = None
                if self.resolution_cap:
                    lost_variance = (scale.square()-w @ (compact-w @ compact).square()).clamp_min(1.e-14)
                    cap = .75*lost_variance.sqrt()
                empirical_quantiles = None
                shape_factors = factors[1:]
                if self.historical_chart:
                    lag = min(ctx.horizon, ctx.contiguous_observed - ctx.horizon)
                    assert lag > 0
                    preceding = x[0, :, -ctx.horizon-lag:-lag] * ctx.scale[:, None] + ctx.center[:, None]
                    innovations = recent - preceding.double().sum(0) / ctx.level
                    centered = innovations - innovations.mean()
                    standardized = centered / centered.square().mean().clamp_min(1.e-14).sqrt()
                    empirical_quantiles = torch.quantile(standardized.clamp(-6., 6.), w.cumsum(0) - .5*w)
                    shape_factors = factors
                if self.cdf_projection:
                    knots = compress_cdf(knots, w, normalized, p, cap)
                elif self.localized_shape or self.rank_feedback:
                    direction = None
                    if self.localized_shape:
                        rank = w.cumsum(0) - .5 * w
                        bump_centers = rank.new_tensor((.125, .375, .625, .875))
                        distance = ((rank[:, None] - bump_centers).abs() / .32).clamp_max(1.)
                        basis = .5 + .5 * (torch.pi * distance).cos()
                        if self.adaptive_feedback:
                            local_factors = factors[:4]
                        else:
                            local_factors = factors[2:] if self.multiscale else factors
                        direction = (basis / basis.sum(1, keepdim=True)) @ local_factors
                        if self.multiscale:
                            direction = multiscale_rank_direction(knots, w, factors[:2], direction)
                    feedback_direction = None
                    if self.rank_feedback:
                        credibility = .5 if self.fixed_feedback else None
                        if self.adaptive_feedback:
                            credibility = (logits[4].sigmoid() if self.credibility_override is None
                                           else self.credibility_override)
                        feedback_direction = predict_rank_feedback(rank_key(recent), origin[0], ctx.horizon,
                                                          self.feedback_keys, self.feedback_values,
                                                          self.feedback_origins, w,
                                                          prior=direction if self.learned_prior else None,
                                                          credibility=credibility,
                                                          discount_overlap=self.component_ablation != "no-overlap")
                        if self.aging_feedback:
                            lag = min(ctx.horizon, ctx.contiguous_observed - ctx.horizon)
                            observed = x[0, :, -ctx.horizon-lag:-lag] * ctx.scale[:, None] + ctx.center[:, None]
                            lagged = observed.double().sum(0) / ctx.level
                            immediate = locally_observed_rank_direction(recent, lagged, knots, w,
                                                                       agree=self.agree_aging)
                            retention = archive_recency(origin[0], self.feedback_origins, ctx.horizon,
                                                        smooth_start=self.smooth_aging)
                            if self.component_ablation == "fixed-recency":
                                retention = retention.new_tensor(.5)
                            direction = torch.lerp(immediate, feedback_direction, retention.double())
                        elif self.learned_prior:
                            direction = feedback_direction
                        elif not self.score_projection:
                            direction = (1. + factors) * feedback_direction
                    knots = retract_shape(knots, w, None, preserve_zeros=True,
                                          max_displacement=cap, descent=direction,
                                          rank_density=self.density_metric,
                                          score_direction=feedback_direction if self.score_projection else None)
                else:
                    knots = retract_shape(knots, w, shape_factors, preserve_zeros=self.support,
                                          max_displacement=cap, empirical_quantiles=empirical_quantiles)
        elif self.orthogonal:
            width_action = mean + (anchor-mean)*factors[0].exp()
            width_anchor = rectify(width_action,mean,w,torch.zeros_like(mean))
            variance = w @ (width_anchor-mean).square()
            if self.match_variance:
                knots = width_anchor
            else:
                knots = match_positive_variance(knots,w,mean,variance)
        elif self.match_variance:
            variance = w @ (knots-mean).square()
            knots = match_positive_variance(anchor,w,mean,variance)
        ids = compact.argsort(dim=0,stable=True)
        target = torch.empty_like(knots).scatter(0,ids,knots)
        share = raw.clamp_min(0.).mean(1)
        share = torch.where(share.sum()>1.e-10,share/share.sum().clamp_min(1.e-10),torch.full_like(share,1./len(share)))
        path = torch.where(compact[None]>1.e-10,centers.double()/ctx.level/compact[None].clamp_min(1.e-10),
                           share[:,None,None])*target[None]*ctx.level
        return path[None], w[None]


def run(dataset, seed, device, formal, arm, wide, dense, trust, gate, guard, normalized_risk, robust_shape, temporal_shape, historical_init, component_ablation):
    if component_ablation and (arm != "aging-consensus" or temporal_shape != "consensus"):
        raise ValueError("Component ablations require the locked forecast architecture and consensus training.")
    if historical_init and (arm != "localized" or not trust or not dense or wide or temporal_shape != "consensus"):
        raise ValueError("Historical shape initialization requires the localized consensus refit.")
    if arm in ("anchor","resolution","innovation","joint","cdf","localized","feedback","density","posterior","coherent","multiscale","score-projection","adaptive-feedback","fixed-feedback","aging-feedback","aging-smooth","aging-consensus") and not trust:
        raise ValueError("The resolution-capped correction starts from the released forecast.")
    if temporal_shape and (gate or guard or robust_shape or normalized_risk or not trust or not dense or arm not in ("anchor","resolution","localized","density","posterior","coherent","multiscale","score-projection","adaptive-feedback","fixed-feedback","aging-feedback","aging-smooth","aging-consensus")):
        raise ValueError("Temporal shape training requires the trusted resolution refit.")
    if robust_shape and (gate or guard or normalized_risk or not dense or not trust or arm != "resolution"):
        raise ValueError("Chronological shape risk requires the trusted resolution refit.")
    if normalized_risk and (gate or guard or not dense or not trust or arm != "resolution"):
        raise ValueError("Normalized shape risk requires the trusted resolution refit.")
    if guard and (gate or not formal or arm != "resolution" or not trust or not dense):
        raise ValueError("The shape guard requires a trusted resolution refit.")
    if gate and not trust:
        raise ValueError("The held-out gate uses the incumbent starting checkpoint.")
    if formal and wide:
        raise ValueError("Choose one evaluation protocol.")
    offset = 0 if formal else (WIDE[dataset] if wide else SPLITS[dataset])
    ctx=create_history(dataset,device,offset,CHART,"timepre")
    c,h=ctx.context,ctx.horizon
    dates=validation_context(ctx).test_origins
    if formal:
        source=ROOT/f"warm-shift-calibration-{dataset}-{seed}-cuda-trust.pt"
        full=ctx
        cuts={"test":ctx.test_origins}
    else:
        first,later=load_pair(dataset)
        full=create_history(dataset,"cpu",0,CHART,"timepre")
        assert full.start==ctx.start
        source=ROOT/f"{CHART}-{dataset}-{seed}-offset-{offset}-timepre-rule-archive-translate.pt"
        if wide and not source.exists():
            raise FileNotFoundError(source)
        if not source.exists():
            source=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"

        if wide:
            origins=list(range(min(ctx.test_origins),min(first.test_origins)-h+1,h))
            assert len(origins)>=24
            half=len(origins)//2
            cuts={"wide_first":origins[:half],"wide_later":origins[half:]}
        else:
            dates=sorted(set(dates+first.test_origins))
            stop=min(full.data.shape[-1],min(full.test_origins))
            cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,stop-h+1,h))}
    dates=[d for d in dates if d-max(3,h//3)>=ctx.end]
    assert int(ctx.archive[-1])+h<=min(dates)
    assert max(dates)+h<=min(cuts[next(iter(cuts))])
    train_dates=[i for i in dates[len(dates)//2:] if min(dates)+h<=i]
    if dense:
        first_origin = max(c, ctx.end + max(3,h//3), int(ctx.archive[-1])+h)
        last_origin = min(min(cuts[next(iter(cuts))])-h, full.data.shape[-1]-h)
        eligible = list(range(first_origin,last_origin+1,max(1,h//4)))
        if len(eligible) > 60:
            indices=np.linspace(0,len(eligible)-1,60,dtype=int)
            eligible=[eligible[j] for j in indices]
        train_dates = eligible
        assert train_dates and max(train_dates)+h<=min(cuts[next(iter(cuts))])
        dates=train_dates
    assert train_dates
    gate_dates=[]
    if gate or guard:
        start = train_dates[len(train_dates)*2//3]
        gate_stride = 4 if guard else 2
        gate_dates=[i for i in train_dates if i>=start][::gate_stride]
        train_dates=[i for i in train_dates if i+h<=start]
        assert train_dates and gate_dates and max(train_dates)+h<=min(gate_dates)
        assert max(gate_dates)+h<=min(cuts[next(iter(cuts))])
    if trust and not dense:
        raise ValueError("The trusted refit requires a matched, chronologically fitted starting checkpoint.")
    if trust and not wide:
        baseline_scope="official" if formal and not guard else "development"
        source=ROOT/f"archive-score-path-mean-recenter-uncertainty-{baseline_scope}-{dataset}-{seed}-native.pt"
        checked=torch.load(source,map_location=device,weights_only=True)
        assert max(checked["calibration"])+h<=min(cuts[next(iter(cuts))])
        if guard:
            assert max(checked["calibration"]) + h <= min(gate_dates)
        state={key.removeprefix("base."):value for key,value in checked["state"].items()
               if key.startswith("base.")}
    else:
        state=torch.load(source,map_location=device,weights_only=True)
    torch.manual_seed(seed)
    base=backbone_for(ctx,state,"archive_shift_gain")
    base.load_state_dict(state)
    model = RankGapForecast(base, arm, use_incumbent_anchor=gate).to(device)
    model.component_ablation = component_ablation
    if historical_init:
        previous_scope = "development" if formal else "wide"
        earlier = ROOT / f"rank-gap-consensus-localized-{previous_scope}-{dataset}-{seed}.pt"
        start = torch.load(earlier, weights_only=True, map_location=device)
        cutoff = max(start["calibration"]) + h
        assert cutoff <= min(cuts[next(iter(cuts))])
        train_dates = [origin for origin in train_dates if origin >= cutoff]
        assert len(train_dates) >= 8
        shape_state = {name.removeprefix("map."): value for name, value in start["state"].items()
                       if name.startswith("map.")}
        model.map.load_state_dict(shape_state)
    if model.rank_feedback:
        keys, feedback = [], []
        reference_mass = ctx.center.new_full((16,), 1. / 16, dtype=torch.double)
        rank = reference_mass.cumsum(0) - .5 * reference_mass
        model.eval()
        with torch.no_grad():
            for origin in train_dates:
                block = full.data[:, origin-c:origin+h].to(device)
                x = (block[None, :, :c] - ctx.center[:, None]) / ctx.scale[:, None]
                scenario, mass = extract_forecast(base, x, torch.tensor([origin], device=device), ctx)
                source = scenario.sum(0, dtype=torch.double) / ctx.level
                anchor = fixed_mean_projection(source, mass, reference_mass, "mean-recenter").T
                actual = block[:, c:].sum(0, dtype=torch.double) / ctx.level
                residual = 2. * (rank[:, None] - (actual[None] <= anchor).to(rank.dtype))
                recent = block[:, c-h:c].sum(0, dtype=torch.double) / ctx.level
                keys.append(rank_key(recent))
                feedback.append(residual)
        model.feedback_keys = torch.stack(keys)
        model.feedback_values = torch.stack(feedback)
        model.feedback_origins = torch.tensor(train_dates, device=device)
        model.train()
    parameters = [{"params": base.parameters(), "lr": 8.e-6 if trust else 4.e-5}]
    if model.map is not None and not temporal_shape:
        parameters.append({"params": model.map.parameters(), "lr": .003 if trust else .004})
    optimizer = torch.optim.AdamW(parameters)
    def evaluate_row(i,block,temporal=False):
        x=(block[None,:,:c]-ctx.center[:,None])/ctx.scale[:,None]
        paths,mass=model(x,torch.tensor([i],device=device),ctx)
        truth=block[:,c:].double()
        sums = paths.sum(1, dtype=torch.double)[:, None] / ctx.level
        actual = truth.sum(0)[None, None] / ctx.level
        total = weighted_crps(sums, actual, mass)
        variable=weighted_crps(paths/ctx.scale[None,:,None,None],truth[None]/ctx.scale[None,:,None],mass)
        if temporal:
            if temporal_shape == "lead-scaled":
                with torch.no_grad():
                    mean = torch.einsum("bs,bcsh->bch", mass, sums)
                    variance = torch.einsum("bs,bcsh->bch", mass, (sums - mean[:, :, None]).square())
                    radius = variance.sqrt()
                    typical = radius.mean(dim=-1, keepdim=True).clamp_min(1.e-7)
                    units = (radius / typical).clamp(.25, 4.)
                shape_score = weighted_crps(sums / units[:, :, None], actual / units, mass)
            else:
                shape_score = total
            return total, variable, shape_score
        return total, variable
    prior = [parameter.detach().clone() for parameter in base.parameters()] if trust else []
    group_count = 4
    group_scores = []
    group_weight = np.ones(group_count)
    if temporal_shape:
        def load_training_block(origin):
            return full.data[:, origin-c:origin+h].to(device)
        def evaluate_training_block(origin, block):
            return evaluate_row(origin, block, temporal=True)
        group_scores = fit_temporal_shape(model, optimizer, train_dates, load_training_block,
                                          evaluate_training_block, prior, temporal_shape != "temporal-average")
    epochs = 0 if temporal_shape else (2 if dense else 3)
    for _ in range(epochs):
        model.train()
        group_regret = np.zeros(group_count)
        group_size = np.zeros(group_count)
        for index,origin in enumerate(train_dates):
            optimizer.zero_grad(set_to_none=True)
            block = full.data[:, origin-c:origin+h].to(device)
            a, b = evaluate_row(origin, block)
            if normalized_risk:
                lag = min(h, ctx.contiguous_observed - h)
                present = block[:, c-h:c].sum(0, dtype=torch.double)
                previous = block[:, c-h-lag:c-lag].sum(0, dtype=torch.double)
                noise = ((present - previous) / ctx.level).std(unbiased=False)
                a = a / noise.clamp(.05, 1.5)
            loss = a + .025 * b
            if robust_shape:
                group = min(group_count - 1, index * group_count // len(train_dates))
                model.match_variance = True
                baseline, _ = evaluate_row(origin, block)
                model.match_variance = False
                scale = baseline.detach().clamp_min(1.e-5)
                regret = float(((a - baseline).detach() / scale).clamp(-1., 1.))
                group_regret[group] += regret
                group_size[group] += 1.
                loss = loss + (group_weight[group] - 1.) * (a - baseline)
            if trust:
                recency=(.35 + .65*(index+1)/len(train_dates))
                movement=sum((parameter-initial).square().mean()
                             for parameter,initial in zip(base.parameters(),prior,strict=True))
                loss=recency*loss+.35*movement
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
        if robust_shape:
            mean_regret = group_regret / np.maximum(group_size, 1.)
            # Exponentiated group weights respond to deterioration of shape alone.
            emphasis = np.exp(18. * np.clip(mean_regret, -.06, .06))
            group_weight = emphasis / emphasis.mean()
            group_scores.append(dict(regret=mean_regret.tolist(), next_weight=group_weight.tolist()))
    model.eval()
    gate_scores={}
    if gate:
        learned=[parameter.detach().clone() for parameter in base.parameters()]
        with torch.inference_mode():
            for g in (0.,.25,.5,.75,1.):
                for parameter, initial, latest in zip(base.parameters(),prior,learned,strict=True):
                    parameter.copy_(torch.lerp(initial,latest,g))
                model.gain=g
                losses=[]
                for i in gate_dates:
                    a,_=evaluate_row(i,full.data[:,i-c:i+h].to(device))
                    losses.append(float(a))
                gate_scores[g]=float(np.mean(losses))
            baseline=gate_scores[0.]
            chosen=min(gate_scores,key=lambda g:(gate_scores[g]+.001*baseline*g,g))
            for parameter, initial, latest in zip(base.parameters(),prior,learned,strict=True):
                parameter.copy_(torch.lerp(initial,latest,chosen))
            model.gain=chosen
    if guard:
        levels = (0., .25, .5, .75, 1.)
        with torch.inference_mode():
            for level in levels:
                model.gain = level
                gate_scores[level] = []
                for i in gate_dates:
                    loss, _ = evaluate_row(i, full.data[:, i-c:i+h].to(device))
                    gate_scores[level].append(float(loss))
        base_losses = np.asarray(gate_scores[0.])
        # Use disjoint validation windows and leave each one out in turn.
        # A large gain at one origin cannot by itself enable the change.
        def risk(level):
            change = np.asarray(gate_scores[level]) - base_losses
            scale = max(float(np.mean(base_losses)), 1.e-12)
            leave_one_out = (change.sum() - change) / (len(change) - 1)
            return float(leave_one_out.max()) / scale + .0005 * level
        model.gain = min(levels, key=lambda level: (risk(level), level)) if len(base_losses) >= 3 else 0.
    score={}
    with torch.inference_mode():
        for cut,origins in cuts.items():
            score[cut]=[]
            for i,origin in enumerate(origins):
                block=ctx.blocks[i] if formal else full.data[:,origin-c:origin+h].to(device)
                a,b=evaluate_row(origin,block)
                row=dict(origin=origin,score=float(a),marginal=float(b))
                if model.shape:
                    model.match_variance=True
                    variance,_=evaluate_row(origin,block)
                    row["same_mean_variance"]=float(variance)
                    model.match_variance=False
                score[cut].append(row)
    scope = "official" if formal else ("wide" if wide else "development")
    protocols = (
        (component_ablation, f"{component_ablation}-"),
        (historical_init, "historical-init-"), (temporal_shape, f"{temporal_shape}-"), (robust_shape, "robust-"), (normalized_risk, "normalized-"), (guard, "guard-"),
        (gate, "gate-"), (trust, "trust-"), (dense, "dense-"),
    )
    protocol = next((name for active, name in protocols if active), "")
    stem=ROOT/f"rank-gap-{protocol}{arm}-{scope}-{dataset}-{seed}"
    output=dict(cuts=score,calibration=dates,train_dates=train_dates,gate_dates=gate_dates,gate_scores=gate_scores,gain=model.gain,group_scores=group_scores)
    if component_ablation:
        output["component_ablation"] = component_ablation
    if formal:
        output["released_metric"]=evaluate(model,ctx,seed,np.arange(1,20)/20.,1000)
    torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    calibration=dates,arm=arm,gain=model.gain,incumbent_anchor=model.incumbent_anchor,
                    component_ablation=component_ablation),stem.with_suffix(".pt"))
    stem.with_suffix(".json").write_text(json.dumps(output,indent=2)+"\n")
    print(dataset,seed,arm,{k:float(np.mean([row['score'] for row in v]))
                           for k,v in score.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--formal",action="store_true")
    parser.add_argument("--wide",action="store_true")
    parser.add_argument("--dense",action="store_true")
    parser.add_argument("--trust",action="store_true")
    parser.add_argument("--gate",action="store_true")
    parser.add_argument("--guard",action="store_true")
    parser.add_argument("--normalized-risk",action="store_true")
    parser.add_argument("--robust-shape",action="store_true")
    parser.add_argument("--component-ablation", choices=("fixed-recency", "no-overlap"))
    parser.add_argument("--historical-init",action="store_true")
    parser.add_argument("--temporal-shape",choices=("consensus","temporal-average","lead-scaled"))
    parser.add_argument("--arm",choices=("shape","width","orthogonal","spherical","support","static","resolution","innovation","joint","anchor","cdf","localized","feedback","density","posterior","coherent","multiscale","score-projection","adaptive-feedback","fixed-feedback","aging-feedback","aging-smooth","aging-consensus"),default="shape")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
