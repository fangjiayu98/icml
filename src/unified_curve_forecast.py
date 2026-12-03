"""A channel-count invariant joint forecaster for periodic and intermittent curves."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from curve_clock import ROOT, load_data
from stratified_transport import weighted_crps


DATASETS = ("traffic", "electricity", "solar")
HORIZON = 24
CONTEXT = 696
DAYS = (0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 20, 21, 27, 28)


def blend_head(inputs, outputs, width=64):
    head = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, outputs))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class ConditionedHead(nn.Module):
    """A single context-conditioned operator with shared projection matrices."""
    def __init__(self, inputs, outputs, width=80):
        super().__init__()
        self.first=nn.Linear(inputs,width)
        self.second=nn.Linear(width,width)
        self.output=nn.Linear(width,outputs)
        self.modulator=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,4*width))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,x,geometry):
        conditioning=self.modulator(geometry)
        while conditioning.ndim<x.ndim:
            conditioning=conditioning.unsqueeze(-2)
        scale,shift,next_scale,next_shift=conditioning.chunk(4,-1)
        first=torch.nn.functional.silu(self.first(x)*(1.+.8*scale.tanh())+.7*shift.tanh())
        second=torch.nn.functional.silu(self.second(first)*(1.+.8*next_scale.tanh())+.7*next_shift.tanh())
        return self.output(second)


class History:
    def __init__(self, dataset, device, fit_only=False):
        self.dataset = dataset
        raw, blocks, horizon, start, dates = load_data(dataset, CONTEXT, True)
        if horizon != HORIZON:
            raise ValueError(f"Expected a {HORIZON}-step forecast")
        self.data = torch.as_tensor(raw, device=device)
        self.blocks = torch.as_tensor(blocks, device=device)
        self.dates = dates
        self.test_origins = [date.ordinal-start.ordinal for date in dates]
        self.device = device
        self.end = self.data.shape[-1]-7*HORIZON
        fitting = self.data[:, :self.end]
        self.center = fitting.mean(-1)
        self.scale = fitting.std(-1, unbiased=False).clamp_min(.002*fitting.mean().clamp_min(.001))
        self.level = self.center.sum().clamp_min(.001)
        self.normalized = (self.data-self.center[:, None])/self.scale[:, None]
        self.indices = torch.arange(CONTEXT+HORIZON, device=device)
        memory_end=self.end if fit_only else self.data.shape[-1]
        self.archive = torch.arange(CONTEXT, memory_end-HORIZON+1, device=device)
        self.day_indices = torch.tensor(DAYS, device=device)
        self.bands = -HORIZON*(self.day_indices[:, None]+1)+torch.arange(HORIZON,device=device)
        self.aggregate = self.data.sum(0)/self.level
        self.reference = self.aggregate[self.archive[:,None,None]+self.bands]
        available = {day: i for i, day in enumerate(DAYS)}
        self.precursor = torch.tensor([available.get(day+1,i) for i,day in enumerate(DAYS)],device=device)
        self.has_precursor = torch.tensor([day+1 in available for day in DAYS],device=device)
        self.previous = torch.arange(self.data.shape[-1]%HORIZON,
                                     self.end-CONTEXT-HORIZON+1,HORIZON,device=device)
        self.query_days = torch.tensor([0,1,7,6],device=device)
        self.local_reference = self.precursor
        self.weights = self.scale/self.scale.sum()
        raw_agg=self.aggregate[:self.end]
        width=7*HORIZON
        phase_error=(raw_agg[width:]-raw_agg[:-width]).abs().mean()
        local_error=(self.normalized[:,width:self.end]-self.normalized[:,:self.end-width]).abs().mean()
        self.risk_scale=(phase_error+.22*local_error).clamp_min(.07)

    def batch(self, starts):
        windows = self.normalized.T[starts[:, None]+self.indices].transpose(-1,-2)
        x,y = windows.split((CONTEXT,HORIZON),-1)
        return x,y*self.scale[None,:,None]+self.center[None,:,None]

    def candidates(self, normalized, origins, confidence, wide=False):
        x = normalized.unflatten(-1,(29,HORIZON)).flip(-2).index_select(-2,self.day_indices)
        aggregate = ((x*self.scale[None,:,None,None]).sum(1)+self.level)/self.level
        observed = aggregate[:,[0,1,7]]
        comparison = self.reference[:,[0,1,7]]
        delta = comparison[None]-observed[:,None]
        fine = delta.square().mean((-1,-2))
        short = (self.reference[None,:,0]-aggregate[:,None,0]).square().mean(-1)
        recent = (self.reference[None,:,0].mean(-1)-aggregate[:,None,0].mean(-1)).abs()
        age = (origins[:,None]-self.archive[None]-HORIZON).clamp_min(0)/168.
        phase = (origins[:,None]-self.archive[None]).div(HORIZON,rounding_mode="floor").remainder(7)
        phase_cost = torch.minimum(phase,7-phase)
        distance = .58*fine+.42*short+.035*recent + .022*phase_cost*confidence.detach()
        if wide:
            history=(self.reference[None,:,:8]-aggregate[:,None,:8]).square().mean((-1,-2))
            history=history+.30*(self.reference[None,:,[9,11,13]]-aggregate[:,None,[9,11,13]]).square().mean((-1,-2))
            distance=.55*distance+.45*history
        distance = distance+.003*age.log1p()
        ranked = ((origins[:, None]-self.archive[None]).remainder(HORIZON)==0)
        right = self.archive[None]+HORIZON
        allowed = (right<=origins[:,None]) & ((right<=self.end)|(right>=origins[:,None]-CONTEXT))
        cost, select = distance.masked_fill(~(ranked&allowed),float("inf")).topk(12,largest=False)
        if not torch.isfinite(cost).all():
            raise ValueError("Insufficient causal archive candidates")
        absolute = self.archive[select]
        history_idx = absolute[...,None,None]+self.bands[self.query_days]
        memory = self.normalized.T[history_idx].permute(0,1,4,2,3).contiguous()
        outcome = self.normalized.T[absolute[...,None]+torch.arange(HORIZON,device=x.device)].transpose(-1,-2)
        local_old = x.index_select(2,self.precursor).transpose(1,2)
        local_second = x.index_select(2,self.precursor[self.precursor]).transpose(1,2)
        local = torch.stack((local_old,local_second,local_old,local_old),-2)
        candidate = torch.cat((outcome,x.transpose(1,2)),dim=1)
        memory = torch.cat((memory,local),dim=1)
        similarity = torch.cat((phase_cost.gather(1,select),torch.minimum((self.day_indices+1)%7,
                                      7-(self.day_indices+1)%7)[None].expand(len(x),-1)),dim=1)
        age = torch.cat((age.gather(1,select),self.day_indices[None].expand(len(x),-1)/7.),dim=1)
        return x, candidate, memory, similarity, age


def probability_entropy(p):
    return -(p*p.clamp_min(1.e-9).log()).sum(1,keepdim=True)


class UnifiedCurve(nn.Module):
    def __init__(self, mode="adaptive"):
        super().__init__()
        self.mode = mode
        h = HORIZON
        self.state = blend_head(4*h+18, 8)
        self.metric = blend_head(3*h+7, 1, 48)
        self.channel = blend_head(4*h+4, 2*h+5, 48)
        self.collective = blend_head(4*h+18, 2*h)
        self.register_buffer("archive_mask", torch.arange(26)<12)
        if mode in ("latent","balanced","barycenter","chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            initial=torch.zeros(7,8)
            initial[:,0]=torch.linspace(.20,-.20,7)
            initial[:,1]=-1.3
            initial[:,2]=torch.linspace(-.15,.15,7)
            self.phase_center=nn.Parameter(initial)
            self.phase_width=nn.Parameter(torch.zeros(7,8))
            self.phase_step=nn.Parameter(torch.tensor([2.4,-.6,-1.7]))
            self.phase_strength=nn.Parameter(torch.tensor(-.5))
        if mode in ("barycenter","chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            self.location=blend_head(4*h+18,3)
        if mode in ("tangent","entropic"):
            orders=torch.arange(5,dtype=torch.float32)
            times=torch.arange(h,dtype=torch.float32)+.5
            basis=(torch.pi/h*times[:,None]*orders[None]).cos()*(2./h)**.5
            basis[:,0]=h**-.5
            self.register_buffer("tangent_basis",basis)
            self.inverse_gain=blend_head(4*h+18,2)
        if mode in ("operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            self.state=ConditionedHead(4*h+18,8)
            self.metric=ConditionedHead(3*h+7,1)
            self.channel=ConditionedHead(4*h+4,2*h+5)
            self.collective=ConditionedHead(4*h+18,2*h)
            self.location=ConditionedHead(4*h+18,3)

    def emissions(self, curves):
        level=curves.mean(-1,keepdim=True)
        centered=curves-level
        amplitude=(.001+centered.square().mean(-1,keepdim=True)).sqrt()
        contour=(centered/(.10+amplitude)).unflatten(-1,(6,4)).mean(-1)
        feature=torch.cat((level-1.,(.10+amplitude).log(),contour),-1)
        width=.35*self.phase_width.tanh()
        dev=(feature[...,None,:]-self.phase_center)*(-width).exp()
        return -.5*dev.square().sum(-1)-width.sum(-1)

    def predict_phase(self, panel):
        likelihood=self.emissions(panel)
        step=self.phase_step.log_softmax(-1)
        def advance(values):
            return torch.stack((step[0]+values.roll(1,-1),step[1]+values.roll(2,-1),
                                step[2]+values.roll(3,-1)),-1).logsumexp(-1)
        prior=likelihood[:,-1].log_softmax(-1)
        for i in range(len(DAYS)-2,-1,-1):
            for _ in range(DAYS[i+1]-DAYS[i]):
                prior=advance(prior)
            prior=(prior+likelihood[:,i]).log_softmax(-1)
        return advance(prior)

    def forward(self, x, origins, context):
        h=HORIZON
        normalized = x.unflatten(-1,(29,h)).flip(-2).index_select(-2,context.day_indices)
        panel = ((normalized*context.scale[None,:,None,None]).sum(1)+context.level)/context.level
        total = panel.mean(-1)
        level = (total.clamp_min(0)+.035).log()
        week = panel[:,[0,6,7,8,9,10,11]]-panel[:,[7,8,9,10,11,12,13]]
        day = panel[:,:7]-panel[:,1:8]
        weekly_error = week.square().mean((-1,-2),keepdim=False)[:,None]
        daily_error = day.square().mean((-1,-2),keepdim=False)[:,None]
        skill = (.006+daily_error).log()-(.006+weekly_error).log()
        if self.mode=="prequential":
            observed_last=panel[:,0]
            earlier=panel[:,1:8]
            same_phase=panel[:,[7,9,11,13]]
            prior=earlier.mean(1)
            phase_prior=.65*same_phase[:,0]+.35*same_phase.mean(1)
            one_step=(observed_last-prior).square().mean(-1,keepdim=True)
            periodic=(observed_last-phase_prior).square().mean(-1,keepdim=True)
            skill=.55*skill+.45*((.006+one_step).log()-(.006+periodic).log())
        volatility = (.001+level[:,:7].var(-1,unbiased=False)).sqrt()[:,None]
        recent = total[:,:7].mean(-1,keepdim=True)
        age_change = (level[:,:1]-level[:,1:2])
        summary=torch.stack((panel[:,0],panel[:,1],panel[:,6],panel[:,7]),1)
        if self.mode in ("quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            hourly=panel[:,:8].mean(1)
            inactive=(hourly<.08*hourly.amax(-1,keepdim=True)).float().mean(-1,keepdim=True)
            angular=panel/(.045+total.clamp_min(0)[...,None])
            daily=angular[:,0]
            neighbor=angular[:,:7].mean(1)
            cycle=angular[:,[6,8,10,12]].mean(1)
            delta=angular[:,0]-angular[:,1]
            quotient=torch.stack((daily,neighbor,cycle,delta),1)
            summary=torch.lerp(summary,quotient,(2.3*inactive).clamp(0,1)[:,None])
        descriptor = torch.cat((*summary.unbind(1),
                                level,skill,volatility,recent,age_change),-1).clamp(-8,8)
        def projected(head,value):
            return head(value,geometry) if self.mode in ("operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented") else head(value)
        if self.mode in ("operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            physical=(normalized*context.scale[None,:,None,None]+context.center[None,:,None,None]).clamp_min(0.)
            station=physical[:,:,:8].mean(-1)
            variation=station.std(1,unbiased=False).mean(1,keepdim=True)/(station.mean((1,2))[:,None]+.01*context.center.mean())
            darkness=(panel[:,:8]<.06*panel[:,:8].amax(-1,keepdim=True)).float().mean((-1,-2))[:,None]
            contrast=(panel[:,0]-panel[:,7]).abs().mean(-1,keepdim=True)
            geometry=torch.cat((skill,volatility,recent,age_change,darkness,contrast,
                                variation,total[:,:1]/(recent+.04)),1).clamp(-6,6)
        controls = projected(self.state,descriptor)
        confidence, archive_bias, transport, spread, correction, radial, mixing, temperature = controls.unbind(-1)
        trust = (1.8*skill+1.8*confidence[:,None].tanh()+.85-.95*volatility).sigmoid()
        if self.mode in ("chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            support=panel[:,:8].mean(1)
            quiet=(support<.08*support.amax(-1,keepdim=True)).float().mean(-1,keepdim=True)
            if self.mode in ("measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
                phase_confidence=trust
                trust=trust*(1.-2.35*quiet).clamp_min(.025)
            else:
                trust=trust*(1.-1.9*quiet).clamp_min(.05)
        if self.mode=="fixed":
            trust = torch.ones_like(trust)*.5
        observed,future,memory,phase,age = context.candidates(x,origins,trust,self.mode in ("latent","balanced","barycenter","chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"))
        views = observed.index_select(2,context.query_days)
        past = ((memory*context.scale[None,None,:,None,None]).sum(2)+context.level)/context.level
        q = panel[:,[0,1,7]]
        differences = past[:,:,:3]-q[:,None]
        amplitude=(past[:,:,0].mean(-1).clamp_min(0)+.035).log()
        prev=(past[:,:,1].mean(-1).clamp_min(0)+.035).log()
        logmass=level[:,:1]-amplitude
        velocity=age_change-(amplitude-prev)
        archive=self.archive_mask[None].expand(len(x),-1)
        available=torch.cat((torch.ones(12,device=x.device,dtype=torch.bool),context.has_precursor))
        logmass=logmass*available
        velocity=velocity*available
        if self.mode in ("measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            two_days=torch.cat((torch.ones(12,device=x.device,dtype=torch.bool),context.day_indices<6))
            velocity=velocity*two_days
        distance=differences.square().mean((-1,-2))
        features=torch.cat((differences.flatten(-2),distance[...,None],phase[...,None]/3,age[...,None],
                         archive[...,None],logmass[...,None],velocity[...,None],
                         trust[:,None].expand(-1,len(available),-1)),-1)
        logit=-1.9*distance-.40*phase*trust-.16*age
        logit=logit-.22*(1.-trust)*logmass.abs()-.15*(1.-trust)*velocity.abs()
        logit=logit+(3.6*(trust-.52)+1.6*archive_bias[:,None].tanh())*archive
        logit=logit+.85*projected(self.metric,features.clamp(-8,8)).squeeze(-1).tanh()
        if self.mode in ("chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            case_shape=past[:,:,0]/(past[:,:,0].mean(-1,keepdim=True).clamp_min(0)+.08)
            current_shape=panel[:,0]/(total[:,:1].clamp_min(0)+.08)
            angular=(case_shape-current_shape[:,None]).square().mean(-1)
            local_kernel=-.10*angular-.18*logmass.abs()-.21*velocity.abs()-.25*age
            phase_kernel=logit-.11*phase*trust
            logit=trust*phase_kernel+(1.-trust)*local_kernel
            logit=logit+(5.2*(trust-.49)+.8*archive_bias[:,None].tanh())*archive
        if self.mode in ("measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            # In the sparse-support limit, reconstruct a recent transition law.
            # The phase prior may still organize these recent outcomes even
            # when the learned residual map remains close to logarithmic mass.
            local_age=age*.5
            local_kernel=-.30*local_age-.18*logmass.abs()-.06*angular-.24*velocity.abs()
            local_kernel=local_kernel-.12*(~available)[None]-.36*phase_confidence*phase
            active=5.4*(trust-.62)+.8*archive_bias[:,None].tanh()
            logit=trust*phase_kernel+(1.-trust)*local_kernel+active*archive
            logit=logit+.52*projected(self.metric,features.clamp(-8,8)).squeeze(-1).tanh()
        if self.mode in ("latent","balanced","barycenter","chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            tomorrow=self.predict_phase(panel)
            outcome=((future*context.scale[None,None,:,None]).sum(2)+context.level)/context.level
            implied=self.emissions(outcome).log_softmax(-1)
            affinity=(tomorrow[:,None]+implied).logsumexp(-1)
            phase_scale=(.15+.85*trust) if self.mode in ("chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented") else (.4+.6*trust)
            logit=logit+2.4*self.phase_strength.sigmoid()*phase_scale*affinity
        natural=logit/(.7+.60*temperature[:,None].sigmoid())
        probabilities=natural.softmax(-1)
        if self.mode=="entropic":
            shape=(differences@self.tangent_basis).flatten(-2)
            scale=(.4*shape.square().mean(1,keepdim=True)+.02).sqrt()
            shape=shape/scale
            coords=torch.cat((shape*trust[:,None],logmass[...,None]*(1.-trust[:,None]),
                             velocity[...,None]*(1.-trust[:,None])),-1).clamp(-4,4)
            strength,_=self.inverse_gain(descriptor).unbind(-1)
            learning=.2+.6*strength[:,None].sigmoid()
            dual=torch.zeros_like(coords[:,0])
            for _ in range(5):
                residual=(coords*probabilities[...,None]).sum(1)
                dual=.64*dual+learning*residual
                correction_logit=(coords*dual[:,None]).mean(-1)
                probabilities=(natural-correction_logit).softmax(-1)

        a,b,c,w=views.unbind(-2)
        old_a,old_b,old_c,old_w=memory.unbind(-2)
        input_stats=torch.stack((a.mean(-1),a.std(-1,unbiased=False),
                                  (a-c).abs().mean(-1), (a-b).abs().mean(-1)),-1)
        params=projected(self.channel,torch.cat((views.flatten(-2),input_stats),-1).clamp(-10,10))
        local_shift,stretch,selector,local_gain,local_blend=params.split((h,h,3,1,1),-1)
        anchor_weights=(selector+selector.new_tensor([-1.,-.3,1.25])).softmax(-1)
        cur_week=w+.5*(a-c).mean(-1,keepdim=True)
        old_week=old_w+.5*(old_a-old_c).mean(-1,keepdim=True)
        anchors=torch.stack((a[...,-1:].expand(-1,-1,h),a,cur_week),-2)
        before=torch.stack((old_a[...,-1:].expand(-1,-1,-1,h),old_a,old_week),-2)
        anchor=(anchors*anchor_weights[...,None]).sum(-2)
        case=(before*anchor_weights[:,None,:,:,None]).sum(-2)
        if self.mode in ("barycenter","chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            gauge=probabilities[...,None,None]
            reference=(future*gauge).sum(1)
            residual=future-case
            residual_mean=(residual*gauge).sum(1)
            transported=anchor+residual_mean
            coefficients=(projected(self.location,descriptor)+descriptor.new_tensor([.63,.68,-.82])).softmax(-1)
            centers=torch.stack((transported,reference,anchor),-2)
            barycenter=(centers*coefficients[:,None,:,None]).sum(-2)
            location=torch.lerp(reference,barycenter,trust[:,None])
            from_raw=future-reference[:,None]
            from_residual=residual-residual_mean[:,None]
            residual_weight=trust[:,None,None]*(.35+.55*local_blend[:,None].sigmoid())
            future=location[:,None]+torch.lerp(from_raw,from_residual,residual_weight)
        else:
            influence=(.85*trust[:,None,None]+.25*local_gain.tanh()[:,None]).clamp(.0,1.1)
            future=future+influence*(anchor[:,None]-case)
        physical=(future*context.scale[None,None,:,None]+context.center[None,None,:,None]).clamp_min(0.)
        late=(1.-trust)*(.43*transport[:,None].tanh()+.18)
        motion=(late*logmass+.19*(1.-trust)*correction[:,None].tanh()*velocity).clamp(-.7,.7)
        if self.mode in ("chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            motion=((1.-trust)*(.45*transport[:,None].tanh()*logmass
                    +.30*correction[:,None].tanh()*velocity)).clamp(-.8,.8)
        if self.mode in ("measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            drift_gate=.55*transport[:,None].tanh()
            acceleration=.30*transport[:,None].tanh()
            motion=((1.-trust)*(drift_gate*logmass+acceleration*velocity)).clamp(-.85,.85)
        physical=physical*motion.exp()[:,:,None,None]
        center=(physical*probabilities[...,None,None]).sum(1)
        shared_shift, hour_scale=projected(self.collective,descriptor).split(h,-1)
        shift=(.26*local_shift+.18*shared_shift[:,None])*context.scale[None,:,None]*trust[:,None]
        log_size=.60*stretch+.30*hour_scale[:,None]
        if self.mode in ("volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            log_size=log_size*(.08+.92*trust[:,None])
        size=log_size.clamp(-1.2,1.2).exp()
        physical=(center[:,None]+shift[:,None]+size[:,None]*(physical-center[:,None])).clamp_min(0.)
        if self.mode in ("volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            mass=physical.sum((-1,-2),keepdim=True)
            tilt=(.23*shared_shift.tanh()*(1.-trust)).exp()
            angular=physical*tilt[:,None,None,:]
            physical=angular/angular.sum((-1,-2),keepdim=True).clamp_min(1.e-8)*mass
            relative=total[:,[6,8,10,12]].mean(-1,keepdim=True)
            drift=(total[:,0:1]-total[:,7:8])
            target=(relative+.45*drift).clamp_min(.02)
            actual=physical.sum(2).mean(-1)/context.level
            average=(actual*probabilities).sum(-1,keepdim=True)
            factor=(.14*(1-trust)*radial[:,None].tanh()*
                    ((.035+target).log()-(.035+average).log())).clamp(-.18,.18)
            physical=physical*factor.exp()[:,:,None,None]

        if self.mode=="tangent":
            # Solve a local tangent normal equation using only observed
            # precursor coordinates. Coefficients sum to zero.
            linear=(differences@self.tangent_basis).flatten(-2)
            charts=torch.cat((linear*trust[:,None],logmass[...,None]*(1.-trust[:,None]),
                              velocity[...,None]*(1.-trust[:,None])),-1)
            point=(charts*probabilities[...,None]).sum(1)
            centered=charts-point[:,None]
            squared=probabilities.clamp_min(1.e-7).sqrt()
            tangent=centered*squared[...,None]
            gram=tangent@tangent.transpose(-1,-2)
            strength,regularizer=self.inverse_gain(descriptor).unbind(-1)
            shrink=(.025+.35*regularizer.sigmoid())[:,None,None]
            identity=torch.eye(gram.shape[-1],device=x.device)
            direction=torch.linalg.solve(gram+shrink*identity,-(tangent@point[...,None]))
            response=direction.squeeze(-1)*squared
            response=response-probabilities*response.sum(-1,keepdim=True)
            response=response/(1.+response.abs().sum(-1,keepdim=True))
            avg=(physical*probabilities[...,None,None]).sum(1)
            displacement=(physical*response[...,None,None]).sum(1)
            effect=(.65*strength.sigmoid())[:,None,None]
            translated=(physical+effect[:,None]*displacement[:,None]).clamp_min(0.)
            relative=displacement/(avg+.08*context.level/physical.shape[2])
            modulated=physical*(effect*relative.clamp(-1.,1.)).exp()[:,None]
            physical=torch.lerp(modulated,translated,trust[:,None,None])

        if self.mode in ("boundary","support","projected","closed","prequential","entropic","level","augmented"):
            recent_endpoint=a[...,-3:].mean(-1,keepdim=True)
            stored_endpoint=old_a[...,-3:].mean(-1,keepdim=True)
            match=(recent_endpoint[:,None]-stored_endpoint).clamp(-1.8,1.8)
            decay=(1.4+8.*correction.sigmoid())[:,None]
            elapsed=torch.arange(1,h+1,dtype=x.dtype,device=x.device)[None]
            kernel=(-elapsed/decay).exp()
            strength=trust[:,None,None]*(.62*local_gain.sigmoid()[:,None])
            physical=(physical+context.scale[None,None,:,None]*match*strength*kernel[:,None,None,:]).clamp_min(0.)

        if self.mode=="prequential":
            # The signed reconstruction error is known before the next
            # forecast. Use it as a transition coordinate for the same law.
            date_backcast=torch.lerp(prior,phase_prior,trust)
            reconstructed=(observed_last-date_backcast)
            recon_level=reconstructed.mean(-1,keepdim=True)
            recon_shape=reconstructed-recon_level
            known=observed_last.mean(-1,keepdim=True)
            error=(recon_level/(.08+known)).clamp(-.7,.7)
            factor=(.32*radial[:,None].tanh()*error).exp()
            shift=(.2*correction[:,None].tanh()*recon_shape*trust)
            physical=(physical*factor[:,:,None,None]
                      +shift[:,None,None,:]*context.center[None,None,:,None]).clamp_min(0.)
        if self.mode in ("support","projected","closed","prequential","entropic","level","augmented"):
            # On a nonnegative curve, observed support defines a face
            # of the cone. Retract toward that face before redistributing.
            upper=panel[:,:8].amax(1).clamp_min(0.)
            typical=upper.amax(-1,keepdim=True)
            support=upper/(upper+.003*typical+.0001)
            activation=((1.-trust)*(2.4*quiet).clamp(0,1))
            support=(1.-activation)+activation*support
            physical=physical*support[:,None,None,:]

        if self.mode=="level":
            # Compare conditional location in the positive log-mass chart
            # to a long-enough causal estimate that discounts bright spikes.
            daily_mass=physical.sum(2).mean(-1)/context.level
            daily_chart=(.035+daily_mass).log()
            chart_center=(daily_chart*probabilities).sum(-1,keepdim=True)
            geometry_center=.58*level[:,:7].mean(-1,keepdim=True)+.42*level[:,:1]
            magnitude=(.12+.64*correction[:,None].sigmoid())*(1.-trust)
            delta=(magnitude*(geometry_center-chart_center)).clamp(-.45,.45)
            near_week=(total[:,6:7]+.50*(total[:,0:1]-total[:,7:8])).clamp_min(.025)
            weekly=(.025+near_week).log()
            delta=delta+(.18*trust*radial[:,None].sigmoid()*(weekly-chart_center)).clamp(-.15,.15)
            physical=physical*delta.exp()[:,:,None,None]

        midpoint=.5*(physical+physical.roll(1,dims=1))
        dissimilarity=((physical.sum(2)-physical.roll(1,dims=1).sum(2))/context.level).square().mean(-1)
        transfer=(.39*mixing[:,None].sigmoid()*trust+.02)*torch.minimum(probabilities,probabilities.roll(1,dims=1))
        transfer=transfer*(-dissimilarity).exp()
        remaining=probabilities-transfer-transfer.roll(-1,dims=1)
        magnitude=(.035+.62*spread[:,None].sigmoid()*volatility*(1.-trust)).clamp(max=.6)
        if self.mode in ("measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            amplitude=(.0025+total[:,:7].var(-1,unbiased=False)).sqrt()[:,None]
            physical_spread=amplitude/(.10+total.mean(-1,keepdim=True))
            radial_width=((.04+.42*spread[:,None].sigmoid())*physical_spread).clamp(max=.64)
            magnitude=trust*magnitude+(1.-trust)*(1.-(-radial_width).exp())
        lower=1.-magnitude
        upper=1.+magnitude
        tail=.40*(1.-trust)*radial[:,None].sigmoid()
        if self.mode in ("measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            tail=.65*(1.-trust)*radial[:,None].sigmoid()
        paths=torch.cat((physical,midpoint,
                         lower[:,:,None,None]*physical,upper[:,:,None,None]*physical),1)
        masses=torch.cat(((1.-tail)*remaining,2.*transfer,.5*tail*remaining,.5*tail*remaining),1)
        if not self.training:
            self.diagnostics = torch.cat((trust,probabilities[:,:12].sum(1,keepdim=True),
                                          probability_entropy(probabilities)),1).detach()
        return paths.transpose(1,2),masses


def fit(names,seed,mode,epochs):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    device="cuda"
    histories=[History(name,device,mode in ("closed","prequential","entropic","level","augmented")) for name in names]
    model=UnifiedCurve(mode).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    def risk(entry,indices):
        x,y=entry.batch(indices)
        if mode=="augmented" and model.training:
            scaled=x*entry.scale[None,:,None]+entry.center[None,:,None]
            panel=scaled.sum(1).unflatten(-1,(29,HORIZON))[:,-7:].mean(-1)/entry.level
            variance=(.0025+panel.var(-1,unbiased=False)).sqrt()
            intensity=(.04+.4*variance).clamp(max=.22)
            radius=(intensity*torch.randn_like(intensity))[:,None,None]
            position=2.*torch.pi*(torch.arange(HORIZON,device=device)+.5)/HORIZON
            shape=(.35*intensity*torch.randn_like(intensity))[:,None,None]
            factors=(radius+shape*position.cos()).exp()
            scaled=(scaled.unflatten(-1,(29,HORIZON))*factors[:,:,None,:]).flatten(-2)
            x=(scaled-entry.center[None,:,None])/entry.scale[None,:,None]
            y=y*factors
        paths,prob=model(x,indices+CONTEXT,entry)
        aggregate_paths=paths.sum(1,keepdim=True)/entry.level
        aggregate_truth=y.sum(1,keepdim=True)/entry.level
        aggregate=weighted_crps(aggregate_paths,aggregate_truth,prob)
        normalizer=entry.scale
        if mode in ("quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            near_zero=(entry.center-.45*entry.scale).lt(0.).float().mean()
            mean_scale=entry.center.clamp_min(.01*entry.center.mean())
            normalizer=torch.lerp(entry.scale,mean_scale,near_zero)
        local=weighted_crps(paths/normalizer[None,:,None,None],
                            y/normalizer[None,:,None],prob)
        # Normalize the marginal regularizer against the range of that panel's
        # normalized signals without privileging any channel count.
        marginal=.16 if mode in ("saddle","boundary","support","projected","closed","prequential","entropic","level","augmented") else .22
        value=aggregate+marginal*local
        if mode in ("projected","closed","prequential","entropic","level","augmented"):
            # Proper scores on the total and on four within-day volume bands.
            # Same projections and weights for every input channel count.
            daily=weighted_crps(aggregate_paths.mean(-1,keepdim=True),
                                aggregate_truth.mean(-1,keepdim=True),prob)
            bands=weighted_crps(aggregate_paths.unflatten(-1,(4,6)).mean(-1),
                                aggregate_truth.unflatten(-1,(4,6)).mean(-1),prob)
            value=value+.22*daily+.13*bands
        return value
    def validation(entry):
        points=torch.arange(entry.end-CONTEXT,entry.data.shape[-1]-CONTEXT-HORIZON+1,HORIZON,device=device)
        return float(torch.stack([risk(entry,z) for z in points.split(2)]).mean())
    reference=None
    if mode in ("saddle","boundary","support","projected","closed","prequential","entropic","level","augmented"):
        model.eval()
        with torch.no_grad():
            reference=[max(.01,validation(entry)) for entry in histories]
    best,stale=float("inf"),0
    for epoch in range(epochs):
        model.train()
        def indices(entry):
            general=torch.randint(14*HORIZON,entry.end-CONTEXT-HORIZON+1,(2,),device=device)
            pool=entry.previous[entry.previous>=14*HORIZON]
            phase=pool[torch.randint(len(pool),(2,),device=device)]
            return torch.cat((general,phase))

        if mode in ("saddle","boundary","support","projected","closed","prequential","entropic","level","augmented") and len(histories)>1:
            allowance=torch.tensor(reference,device=device)
            for _ in range(24):
                optimizer.zero_grad(set_to_none=True)
                observed=[]
                slices=[indices(entry) for entry in histories]
                with torch.no_grad():
                    for entry,z in zip(histories,slices):
                        observed.append(risk(entry,z))
                    normalized=torch.stack(observed)/allowance
                    weights=.50/len(histories)+.50*(2.0*normalized).softmax(0)
                for i,(entry,z) in enumerate(zip(histories,slices)):
                    (weights[i]*risk(entry,z)/allowance[i]).backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
        elif mode=="pareto" and len(histories)>1:
            for _ in range(12):
                parameters=tuple(model.parameters())
                gradients=[]
                for entry in histories:
                    objective=risk(entry,indices(entry))/entry.risk_scale
                    g=torch.autograd.grad(objective,parameters,allow_unused=True)
                    gradients.append(torch.cat([(x if x is not None else torch.zeros_like(p)).flatten()
                                                for p,x in zip(parameters,g)]))
                projected=[]
                for i,g in enumerate(gradients):
                    candidate=g.clone()
                    for j in range(len(gradients)):
                        if i!=j:
                            other=gradients[j]
                            value=(candidate@other).clamp_max(0.)/(other.square().sum()+1.e-10)
                            candidate=candidate-value*other
                    projected.append(candidate)
                g=torch.stack(projected).mean(0)
                for p,part in zip(parameters,g.split([p.numel() for p in parameters])):
                    p.grad=part.view_as(p).detach()
                nn.utils.clip_grad_norm_(parameters,2.,error_if_nonfinite=True)
                optimizer.step()
        elif mode in ("balanced","barycenter","chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented") and len(histories)>1:
            for _ in range(12):
                optimizer.zero_grad(set_to_none=True)
                for entry in histories:
                    (risk(entry,indices(entry))/(entry.risk_scale*len(histories))).backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
        else:
            for i in range(30):
                entry=histories[i%len(histories)]
                optimizer.zero_grad(set_to_none=True)
                risk(entry,indices(entry)).backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            values=[validation(entry) for entry in histories]
        if mode in ("saddle","boundary","support","projected","closed","prequential","entropic","level","augmented"):
            ratios=[v/r for v,r in zip(values,reference)]
            loss=max(ratios)+.20*float(np.mean(ratios))
        elif mode in ("balanced","barycenter","chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented") and len(histories)>1:
            loss=float(np.mean([v/float(entry.risk_scale) for v,entry in zip(values,histories)]))
        else:
            loss=float(np.mean(values))
        if loss<best-1.e-5:
            best,stale,checkpoint_epoch=loss,0,epoch+1
            checkpoint={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
        if epoch%5==0:
            print(names,mode,seed,epoch+1,[round(v,5) for v in values],flush=True)
        if stale>=12:
            break
    model.load_state_dict(checkpoint)
    return model,histories,checkpoint_epoch,best


def evaluate(model,entry,seed):
    model.eval()
    forecasts,raw,weights=[],[],[]
    with torch.inference_mode():
        for b,origin in zip(entry.blocks,entry.test_origins):
            hist=(b[None,:,:CONTEXT]-entry.center[None,:,None])/entry.scale[None,:,None]
            paths,prob=model(hist,torch.tensor([origin],device=entry.device),entry)
            prob=prob[0]
            samples=paths[0].sum(0)
            ids=torch.searchsorted(prob.cumsum(0),(torch.arange(100,device=entry.device)+.5)/100)
            forecasts.append(samples[ids.clamp_max(len(prob)-1)].cpu().numpy())
            raw.append(samples.cpu().numpy())
            weights.append(prob.cpu().numpy())
    truth=entry.blocks[...,CONTEXT:].cpu().numpy().sum(1,dtype=np.float64)
    q=np.arange(1,10)/10.
    def score(draw):
        pred=np.sort(draw,axis=1)[:,np.round(99*q).astype(int)]
        d=truth[:,None]-pred
        return float(2*np.maximum(q[None,:,None]*d,(q[None,:,None]-1)*d).mean(1).sum()/abs(truth).sum())
    rng=np.random.default_rng(seed+882)
    iid=[score(np.stack([rng.choice(s,size=100,p=p/p.sum(),axis=0) for s,p in zip(raw,weights)]))
         for _ in range(200)]
    return {"crps_sum":score(forecasts),"iid100":float(np.mean(iid))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=DATASETS+("joint",))
    parser.add_argument("seed",type=int)
    parser.add_argument("--mode",choices=("adaptive","fixed","latent","balanced","barycenter","chart","volume","pareto","measure","quotient","operator","saddle","tangent","boundary","support","projected","closed","prequential","entropic","level","augmented"),default="closed")
    parser.add_argument("--epochs",type=int,default=60)
    args=parser.parse_args()
    names=DATASETS if args.dataset=="joint" else (args.dataset,)
    model,histories,ep,validation_score=fit(names,args.seed,args.mode,args.epochs)
    result={"fit":args.dataset,"mode":args.mode,"seed":args.seed,"checkpoint_epoch":ep,"validation_score":validation_score,
            "test":{entry.dataset:evaluate(model,entry,args.seed) for entry in histories}}
    path=ROOT/"results/unified_curve_forecast"/f"{args.dataset}-{args.mode}-{args.seed}"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},path.with_suffix(".pt"))
    print(result,flush=True)


if __name__=="__main__":
    main()
