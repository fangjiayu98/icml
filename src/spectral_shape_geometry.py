"""Separate level from coherent cross-channel fluctuations before forecasting."""

import torch
from torch import nn


def transverse(values, units):
    normal = units/units.norm().clamp_min(1.e-8)
    return values-(values@normal)[...,None]*normal


def principal_frame(values,k=4):
    rank = min(k+3,*values.shape)
    generator = torch.Generator(device=values.device).manual_seed(26960)
    projection = torch.randn(values.shape[-1],rank,device=values.device,
                             dtype=values.dtype,generator=generator)
    q = torch.linalg.qr(values@projection,mode="reduced").Q
    q = torch.linalg.qr(values@(values.T@q),mode="reduced").Q
    _,_,right = torch.linalg.svd(q.T@values,full_matrices=False)
    basis = right[:k].T
    return nn.functional.pad(basis,(0,k-basis.shape[-1]))


def exact_frame(values,k=4):
    basis = torch.linalg.svd(values,full_matrices=False).Vh[:k].T
    return nn.functional.pad(basis,(0,k-basis.shape[-1]))


def ridge(training, outcome, testing):
    center = training.mean(0)
    scale = training.std(0,unbiased=False).clamp_min(.001)
    a = (training-center)/scale
    b = (testing-center)/scale
    target_center = outcome.mean()
    eye = torch.eye(a.shape[-1],dtype=a.dtype,device=a.device)
    coefficient = torch.linalg.solve(a.T@a+.18*len(a)*eye,a.T@(outcome-target_center))
    return b@coefficient+target_center


def neighbor_errors(series,features,target,cut,holdout):
    units = series[:cut].std(0,unbiased=False).clamp_min(.04)
    mode = features/features[:cut].std(0,unbiased=False).clamp_min(.03)
    level_cost = torch.cdist(series[holdout]/units,series[:cut]/units).square()/series.shape[-1]
    mode_cost = torch.cdist(mode[holdout],mode[:cut]).square()/mode.shape[-1]
    errors = []
    for cost in (level_cost,level_cost+.25*mode_cost):
        values,selected = cost.topk(min(12,max(4,cut//6)),largest=False)
        weight = (-3.*values/(values[:,-1:]+.03)).softmax(-1)
        estimate = (target[:cut][selected]*weight).sum(-1)
        errors.append((estimate-target[holdout]).abs().mean().item())
    return errors


def cross_validated_support(advantage, origins):
    ordered = sorted(advantage)
    median = ordered[len(ordered)//2] if len(ordered)>=3 else 0.
    return min(1.,max(0.,median/.12))*min(1.,origins/90.)


class SpectralShapeGeometry:
    """A fit-only tangent frame and forward-validation evidence for using it."""

    def __init__(self,entry,frame=principal_frame,retrieve=False):
        h,p = entry.horizon,entry.period
        device = entry.device
        step = max(1,h//3)
        self.length = min(h,entry.contiguous_observed-p)
        data = entry.data[:,:entry.end]
        origins = torch.arange(max(2*h,p+self.length),entry.end-h+1,step,device=device)
        recent = origins[:,None]+torch.arange(-self.length,0,device=device)
        past = origins[:,None]+torch.arange(-h,0,device=device)
        future = origins[:,None]+torch.arange(h,device=device)
        expected = origins[:,None]+torch.arange(h,device=device).remainder(p)-p
        changes = data[:,recent].mean(-1).T-data[:,recent-p].mean(-1).T
        physical_total = data.sum(0)
        self.rows = []
        retrieval_advantage = []
        if len(origins)<5:
            self.evidence = torch.zeros((),device=device,dtype=entry.scale.dtype)
            self.retrieval = torch.zeros_like(self.evidence)
            self.center = torch.zeros_like(entry.scale)
            self.basis = entry.scale.new_zeros(len(entry.scale),4)
            self.spread = entry.scale.new_ones(4)
            return
        for cut in (.45,.60,.75):
            first = int(cut*len(origins))
            start = first+(h+step-1)//step
            end = min(len(origins),start+max(4,len(origins)//6))
            if first<6 or end<=start:
                continue
            training = data[:,:int(origins[first-1])+h]
            units = training.std(-1,unbiased=False).clamp_min(.004*training.mean().clamp_min(.001))
            panel = physical_total/training.mean(-1).sum().clamp_min(.001)
            target = ((panel[future].mean(-1)+.04)/(panel[expected].mean(-1)+.04)).log()
            coarse = panel[past].unflatten(-1,(3,h//3)).mean(-1)
            baseline = torch.cat((coarse,panel[recent].mean(-1,keepdim=True),
                                    panel[recent-p].mean(-1,keepdim=True),
                                    panel[expected].mean(-1,keepdim=True)),-1)
            shape = transverse(changes/units,units)
            center = shape[:first].mean(0)
            features = (shape-center)@frame(shape[:first]-center)
            combined = torch.cat((baseline,features),-1)
            holdout = slice(start,end)
            observed = target[holdout]
            local = ridge(baseline[:first],target[:first],baseline[holdout])
            spectral = ridge(combined[:first],target[:first],combined[holdout])
            self.rows.append(dict(train=first,validation=end-start,
                                  base=(local-observed).abs().mean().item(),
                                  spatial=(spectral-observed).abs().mean().item()))
            if retrieve:
                outcome = (panel[future].mean(-1)+.004).log()
                raw_error,adjusted_error = neighbor_errors(panel[past],features,outcome,first,holdout)
                retrieval_advantage.append(1.-adjusted_error/max(1.e-6,raw_error))
        advantage = [1.-row["spatial"]/max(1.e-6,row["base"]) for row in self.rows]
        evidence = cross_validated_support(advantage,len(origins))
        self.retrieval = torch.as_tensor(cross_validated_support(retrieval_advantage,len(origins)),
                                         device=device,dtype=entry.scale.dtype)
        self.evidence = torch.as_tensor(evidence,device=device,dtype=entry.scale.dtype)
        coordinates = transverse(changes/entry.scale,entry.scale)
        self.center = coordinates.mean(0)
        self.basis = frame(coordinates-self.center)
        self.spread = ((coordinates-self.center)@self.basis).std(0,unbiased=False).clamp_min(.04)

    def project(self,history,entry,frame):
        center,basis,spread = frame
        n,p = self.length,entry.period
        difference = history[...,-n:].mean(-1)-history[...,-n-p:-p].mean(-1)
        shape = transverse(difference,entry.scale)-center
        return (shape@basis)/spread


class SpectralFrame(nn.Module):
    """Store the fitted transverse coordinates used by scenario retrieval."""

    def __init__(self,channels,rank=4):
        super().__init__()
        self.register_buffer("fit_center",torch.zeros(channels))
        self.register_buffer("fit_basis",torch.zeros(channels,rank))
        self.register_buffer("fit_spread",torch.ones(rank))
        self.register_buffer("fit_evidence",torch.zeros(()))
        self.register_buffer("fit_retrieval",torch.zeros(()))
        self.register_buffer("fit_bound",torch.tensor(False))

    @torch.no_grad()
    def bind_geometry(self,spectral):
        self.fit_center.copy_(spectral.center)
        self.fit_basis.copy_(spectral.basis)
        self.fit_spread.copy_(spectral.spread)
        self.fit_evidence.copy_(spectral.evidence)
        self.fit_retrieval.copy_(spectral.retrieval)
        self.fit_bound.fill_(True)


class SpectralRadius(SpectralFrame):
    """Move the forecast along its radial coordinate using transverse evidence."""

    def __init__(self,channels):
        super().__init__(channels)
        self.control = nn.Sequential(nn.Linear(8,28),nn.SiLU(),nn.Linear(28,2))
        nn.init.zeros_(self.control[-1].weight)
        nn.init.zeros_(self.control[-1].bias)

    def forward(self,paths,probability,history,entry,residual=None):
        spectral = entry.spectral_geometry
        active = self.fit_bound
        frame = (torch.where(active,self.fit_center,spectral.center),
                 torch.where(active,self.fit_basis,spectral.basis),
                 torch.where(active,self.fit_spread,spectral.spread))
        evidence = torch.where(active,self.fit_evidence,spectral.evidence)
        if residual is None:
            shape = spectral.project(history,entry,frame)
        else:
            shape = residual
            evidence = evidence*(residual.norm(dim=-1)/residual.shape[-1]**.5).tanh()[:,None]
        h = paths.shape[-1]
        total = paths.sum((1,3))/(entry.level*h)
        log_total = (total+.02).log()
        center = (log_total*probability).sum(-1,keepdim=True)
        deviations = log_total-center
        variation = (.0001+(deviations.square()*probability).sum(-1,keepdim=True)).sqrt()
        observed = history[...,-spectral.length:].mean(-1)
        panel = ((observed*entry.scale[None]+entry.center[None]).sum(-1)/entry.level+.02)
        feature = torch.cat((shape,panel.clamp_min(.02).log()[:,None],center,variation,
                             evidence.expand(len(shape),1)),-1)
        shift, stretch = self.control(feature.clamp(-6.,6.)).tanh().unbind(-1)
        retraction = (.56*shift[:,None]+.45*stretch[:,None]*deviations)*evidence
        return paths*retraction.clamp(-1.5,1.5).exp()[:,None,:,None]
