"""A conditional distribution on positive mass and compositional time shape."""

import math

import torch
from torch import nn

from unified_curve_forecast import blend_head


class SimplexForecast(nn.Module):
    """Generate complete multivariate trajectories from one conditional law."""

    def __init__(self, channels, horizon, chart):
        super().__init__()
        self.chart = chart
        self.horizon = horizon
        self.control = blend_head(24,12,64)
        self.samples = 12 if chart=="simplex-analog" else 24
        self.probability = blend_head(12,self.samples,48)
        t = (torch.arange(horizon,dtype=torch.float32)+.5)/horizon
        basis = (math.pi*t[:,None]*torch.arange(1,4)[None]).cos()
        self.register_buffer("basis",basis)
        sobol = torch.quasirandom.SobolEngine(channels+4,scramble=True,seed=46143)
        uniforms = sobol.draw(self.samples).clamp(.002,.998)
        normal = (2.*uniforms-1.).erfinv()*math.sqrt(2.)
        self.register_buffer("shared",normal[:,:4])
        self.register_buffer("specific",normal[:,4:].T)
        self.register_buffer("lead",torch.arange(horizon))
        if chart=="simplex-field":
            self.tangent = nn.Sequential(nn.Conv1d(4,24,5,padding=2),nn.SiLU(),
                                         nn.Conv1d(24,3,5,padding=2))
            nn.init.zeros_(self.tangent[-1].weight)
            nn.init.zeros_(self.tangent[-1].bias)
        if chart=="simplex-bridge":
            time = (torch.arange(horizon,dtype=torch.float32)+1.)/horizon
            harmonic = math.pi*torch.arange(1,4)
            bridge = math.sqrt(2.)*(time[:,None]*harmonic[None]).sin()/harmonic
            self.register_buffer("bridge_time",time)
            self.register_buffer("bridge",torch.cat((time[:,None],bridge),-1))

    def phase_reference(self,visible,context):
        p = context.period
        width = visible.shape[-1]
        recurrences = torch.arange(5,device=visible.device)
        location = width-p+self.lead.remainder(p)[:,None]-p*recurrences
        known = location>=0
        weights = (-.54*recurrences)[None].expand_as(location)
        weights = weights.masked_fill(~known,-torch.inf).softmax(-1)
        curves = visible[...,location.clamp_min(0)]
        typical = (curves*weights).sum(-1)
        reference = torch.lerp(visible[...,-1:],typical,context.period_strength)
        return reference,typical

    def transport_reference(self,x,origins,context,reference,recent,floor):
        """Estimate the local tangent of completed mass and shape transitions."""
        strength = context.period_strength
        if float(strength)==0. and self.chart!="simplex-analog":
            return reference
        if context.observation_mask is not None:
            x = x*context.observation_mask
        days = x.unflatten(-1,(context.context//self.horizon,self.horizon)).flip(-2)
        days = days.index_select(-2,context.day_indices)
        panel = (days*context.weights[None,:,None,None]).sum(1)
        future, history, _, _ = context.transitions(days,origins,panel,strength.expand(len(x),1))
        scale = context.scale[None,None,:,None]
        center = context.center[None,None,:,None]
        previous = (history[:,:12,:,0]*scale+center).clamp_min(0.)
        observed = (future[:,:12]*scale+center).clamp_min(0.)
        shape = previous.sum(2)
        query = recent.sum(1,keepdim=True)
        shape = shape/(shape.mean(-1,keepdim=True)+.04*context.level)
        query = query/(query.mean(-1,keepdim=True)+.04*context.level)
        distance = (shape-query).square().mean(-1)
        temperature = (.06+.70*distance.median(-1,keepdim=True).values)
        probability = (-distance/temperature).softmax(1)[:,:,None,None]
        protective = floor[:,None]
        mass = ((observed.mean(-1,keepdim=True)+protective)/
                (previous.mean(-1,keepdim=True)+protective)).log()
        response = ((observed+protective)/(previous+protective)).log()-mass
        amplitude = (mass.clamp(-1.,1.)*probability).sum(1)
        tangent = (response.clamp(-1.3,1.3)*probability).sum(1)
        target = reference*(.45*strength*tangent).exp()
        normalization = target.sum(-1,keepdim=True)
        factor = reference.sum(-1,keepdim=True)/torch.where(normalization>0.,normalization,1.)
        rebased = target*factor*(.55*strength*amplitude).exp()
        if self.chart=="simplex-analog":
            return rebased,mass,response,-distance/temperature
        return rebased

    def forward(self,x,origins,context):
        h = self.horizon
        width = min(context.contiguous_observed,8*h)
        center = context.center[None,:,None]
        scale = context.scale[None,:,None]
        floor = .015*center.clamp_min(.001*center.mean())
        physical = (x[...,-width:]*scale+center).clamp_min(0.)
        reference, phase = self.phase_reference(physical,context)
        recent = physical[...,-h:]
        if self.chart in ("simplex-transport","simplex-field"):
            reference = self.transport_reference(x,origins,context,reference,recent,floor)
        if self.chart=="simplex-analog":
            reference,mass_atoms,shape_atoms,affinity = self.transport_reference(
                x,origins,context,reference,recent,floor)
        logarithm = (physical+floor).log()
        change = logarithm.diff(dim=-1)
        last = (recent[...,-1:]+floor).log()
        level = recent.mean(-1,keepdim=True)
        estimated = (reference+floor).mean(-1,keepdim=True)
        volatility = (change.square().mean(-1,keepdim=True)+1.e-6).sqrt()
        momentum = change[...,-min(8,width-1):].mean(-1,keepdim=True)
        daily = (recent+floor).log()-(level+floor).log()
        harmonic = daily@self.basis/h
        features = torch.cat((
            last-(center+floor).log(),
            (level+floor).log()-(center+floor).log(),
            (phase.mean(-1,keepdim=True)+floor).log()-(level+floor).log(),
            volatility.log(),
            momentum,
            (recent==0.).float().mean(-1,keepdim=True),
            context.period_strength.expand(len(x),len(context.scale),1),
            context.endpoint_reliability.expand(len(x),len(context.scale),1),
            harmonic,
            (estimated+floor).log()-(recent[...,-1:]+floor).log(),
        ),-1).clamp(-7.,7.)
        pooled = (features*context.weights[None,:,None]).sum(1)
        state = torch.cat((features,pooled[:,None].expand_as(features)),-1)
        control = self.control(state)
        mass_center = control[...,:1].tanh()*.8
        shape_center = control[...,1:4].tanh()*.8
        mass_scale = (.40+.85*control[...,4:5].sigmoid())
        shape_scale = (.24+.80*control[...,5:8].sigmoid())
        coupling = (.12+.68*control[...,8:9].sigmoid())
        cross = control[...,9:12].tanh()
        logits = self.probability(pooled)
        if self.chart=="simplex-analog":
            probability = (logits+affinity).softmax(-1)
            weights = probability[:,None,:,None]
            masses = mass_atoms.transpose(1,2).clamp(-.9,.9)
            directions = shape_atoms.transpose(1,2).clamp(-1.5,1.5)
            radial = mass_scale[:,:,None]*(masses-(masses*weights).sum(2,keepdim=True))
            shift = radial.clamp(-1.,1.).exp()
            shift = shift/(shift*weights).sum(2,keepdim=True).clamp_min(1.e-8)
            mass = reference.sum(-1,keepdim=True)[:,:,None]*mass_center[:,:,None].exp()*shift
            tangent = directions-(directions*weights).sum(2,keepdim=True)
            deterministic = (shape_center@self.basis.T)[:,:,None]
            coefficient = (.18+.67*shape_scale.mean(-1,keepdim=True))[:,:,None]
            density = reference[:,:,None]*(deterministic+coefficient*tangent).clamp(-2.,2.).exp()
            normalizer = density.sum(-1,keepdim=True)
            return mass*density/torch.where(normalizer>0.,normalizer,1.),probability
        probability = logits.softmax(-1)
        panel = (physical.sum(1,keepdim=True)+.015*context.level).log().diff(dim=-1)
        panel_noise = (panel.square().mean(-1,keepdim=True)+1.e-7).sqrt()
        radial_noise = (panel_noise*max(1.,h**.5*.75)).clamp(.004,.4)
        individual = (.27*volatility).clamp(.003,.4)
        radial = mass_scale*(
            radial_noise*self.shared[None,None,:,0]
            +coupling*individual*self.specific[None]
        )
        normalization = torch.logsumexp(
            radial+probability[:,None].clamp_min(1.e-12).log(),dim=-1,keepdim=True)
        mass = reference.sum(-1,keepdim=True)*(mass_center+radial-normalization).exp()
        observation = (.14+.5*volatility).clamp(.12,.5)
        shape_coefficients = (
            shape_center[:,:,None]+observation[:,:,None]*(
                self.shared[None,None,:,1:]*shape_scale[:,:,None]
                +self.shared[None,None,:,0:1]*cross[:,:,None]))
        displacement = shape_coefficients@self.basis.T
        if self.chart=="simplex-field":
            # A shared field acts in zero-mass log-ratio coordinates on
            # the time simplex. The same latent draw drives all series.
            log_reference = (reference+floor).log()
            log_reference = log_reference-log_reference.mean(-1,keepdim=True)
            log_phase = (phase+floor).log()
            log_phase = log_phase-log_phase.mean(-1,keepdim=True)
            difference = daily-log_reference
            coordinates = torch.stack((log_reference,daily,log_phase,difference),-2)
            trajectories = coordinates.flatten(0,1).clamp(-6.,6.)
            field = self.tangent(trajectories).unflatten(0,(len(x),len(context.scale))).tanh()
            mean_field = .75*field[...,0:1,:]
            noise_field = self.shared[None,None,:,2:]@field[...,1:,:]
            displacement = displacement+mean_field+.40*noise_field
        density = reference[:,:,None]*displacement.clamp(-2.,2.).exp()
        normalizer = density.sum(-1,keepdim=True)
        shape = density/torch.where(normalizer>0.,normalizer,1.)
        if self.chart=="simplex-bridge":
            total = reference.sum(-1,keepdim=True)[:,:,None]
            shape_gain = (torch.where(normalizer>0.,normalizer,1.)/
                          torch.where(total>0.,total,1.)).log()
            phase = ((mass_center+radial-normalization)[:,:,:,None]
                     + displacement.clamp(-2.,2.)-shape_gain)
            time = self.bridge_time[None,None,None]
            shared = self.shared@self.bridge.T
            bridge = shared[None,None]+coupling[:,:,None]*self.specific[None,:,:,None]*time
            deviation = (.68*panel_noise+.32*volatility).clamp(.001,.12)*h**.5*mass_scale
            diffusion = ((mass_center-.5*deviation.square())[:,:,None]*time
                         +deviation[:,:,None]*bridge)
            deformation = torch.lerp(diffusion,phase,context.period_strength)
            return reference[:,:,None]*deformation.clamp(-2.5,2.5).exp(),probability
        return mass[:,:,:,None]*shape,probability
