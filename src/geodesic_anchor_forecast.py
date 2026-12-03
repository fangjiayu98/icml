"""A single law transporting completed transitions between positive curve anchors."""

import torch
from torch import nn

from unified_curve_forecast import blend_head


class GeodesicAnchorForecast(nn.Module):
    """Forecast by advancing coordinates of one positive scenario distribution."""

    def __init__(self,channels,horizon,chart="anchor-geodesic"):
        super().__init__()
        self.chart = chart
        self.horizon = horizon
        self.state = blend_head(9,9,48)
        self.local = blend_head(2*horizon+3,horizon+1,40)
        self.selection = blend_head(6,1,32)
        self.register_buffer("leads", torch.arange(horizon))
        if chart=="anchor-diffusion":
            self.local_diffusion = nn.Parameter(torch.tensor(.3))

    def clock(self, history, period):
        h = self.horizon
        width = history.shape[-1]
        position = width-period+self.leads.remainder(period)
        older = position-period
        next_cycle = history[...,position]
        previous = history[...,older.clamp_min(0)]
        observed = (older>=0).to(history.dtype)
        return (next_cycle+.45*observed*previous)/(1.+.45*observed)

    def reference(self, endpoint, seasonal, strength):
        return torch.lerp(endpoint,seasonal,strength)

    def diffuse(self,paths,probability,panel,context):
        """Match local log-level variance without moving the mean forecast curve."""
        aggregate = paths.sum(2)/context.level
        geometry = (aggregate+.025).log()
        weight = probability[...,None]
        center = (geometry*weight).sum(1,keepdim=True)
        deviation = geometry-center
        measured = (deviation.square()*weight).sum(1,keepdim=True)
        increment = (panel+.025).log().diff(dim=-1)
        motion = increment-increment.median(-1,keepdim=True).values
        local_noise = 1.4826*motion.abs().median(-1,keepdim=True).values
        projected = (self.leads[None,None]+1.)*local_noise[:,None].square()
        evidence = (self.local_diffusion.sigmoid()*context.endpoint_reliability
                    *(1.-context.period_strength))
        scale = ((projected+1.e-6)/(measured+1.e-6)).sqrt().clamp(.50,2.)
        stretch = torch.lerp(torch.ones_like(scale),scale,evidence)
        factor = ((stretch-1.)*deviation).clamp(-1.2,1.2).exp()
        correction = (aggregate*weight).sum(1,keepdim=True)
        proposed = (aggregate*factor*weight).sum(1,keepdim=True)
        normalization = torch.where(proposed>0.,correction/proposed.clamp_min(1.e-8),1.)
        return paths*(factor*normalization)[:,:,None]

    def forward(self, x, origins, context):
        h,p = self.horizon,context.period
        width = min(8*h,context.contiguous_observed)
        scale = context.scale[None,:,None]
        mean = context.center[None,:,None]
        history = (x[...,-width:]*scale+mean).clamp_min(0.)
        recent = history[...,-h:]
        level = context.level
        floor = (.01*context.center.clamp_min((.01*context.center.mean()).clamp_min(1.e-5)))[None,None,:,None]
        panel = recent.sum(1)/level
        current_radius = panel.mean(-1)
        current_shape = ((panel+.02)/(panel+.02).sum(-1,keepdim=True)).sqrt()
        chart_shape = self.clock(history,p)
        phase = chart_shape.sum(1)/level
        phase_radius = phase.mean(-1)
        change = ((panel[:,-h//3:].mean(-1)+.03)/(panel[:,:h//3].mean(-1)+.03)).log()
        movement = (.001+panel.diff().square().mean(-1)).sqrt()
        week = (history.sum(1)/level).mean(-1)
        zeros = (panel<.06*panel.amax(-1,keepdim=True)).float().mean(-1)
        strength = context.period_strength.expand_as(change)
        terminal = context.endpoint_reliability.expand_as(change)
        local_mass = ((phase_radius+.03)/(current_radius+.03)).log()
        signature = torch.stack((current_radius,phase_radius,change,movement,week,
                                 zeros,strength,terminal,local_mass),-1)
        controls = self.state(signature.clamp(-6.,6.))
        recurrence = strength*(.70+.29*controls[:,0].sigmoid())
        recurrence = recurrence[:,None,None]
        endpoint = history[...,-3:].mean(-1,keepdim=True)
        anchor = self.reference(endpoint,chart_shape,recurrence)
        # Retrieve in positive mass and square-root shape coordinates. Every
        # transition must have completed before the forecast origin.
        offsets = self.leads-h
        moments = context.archive[:,None]+offsets
        old_panel = context.aggregate[moments].clamp_min(0.)
        old_radius = old_panel.mean(-1)
        old_shape = ((old_panel+.02)/(old_panel+.02).sum(-1,keepdim=True)).sqrt()
        angular = (current_shape[:,None]-old_shape[None]).square().sum(-1)
        radial = ((current_radius[:,None]+.03).log()-(old_radius[None]+.03).log()).square()
        age = origins[:,None]-context.archive[None]-h
        valid = age>=0
        if context.same_phase:
            valid = valid&((origins[:,None]-context.archive[None]).remainder(h)==0)
        cost = angular+.38*radial+.014*(age.clamp_min(0.)/h).log1p()
        selected = context.select_neighbors(cost,valid,panel[:,None],recurrence[:,0],origins)
        source = context.archive[selected]
        source_index = source[...,None]+self.leads
        y = context.data.T[source_index].transpose(-1,-2).clamp_min(0.)
        phase_times = source[...,None]+self.leads.remainder(p)-p
        same = context.data.T[phase_times].transpose(-1,-2).clamp_min(0.)
        older = context.data.T[(phase_times-p).clamp_min(0)].transpose(-1,-2).clamp_min(0.)
        known = (self.leads.remainder(p)-2*p>=-width).to(x.dtype)
        seasonal = (same+.45*known*older)/(1.+.45*known)
        endpoint_index = source[...,None]+torch.arange(-3,0,device=x.device)
        previous = context.data.T[endpoint_index].mean(-2)[...,None].clamp_min(0.)
        past = self.reference(previous,seasonal,recurrence[:,None])

        before = (past+floor).sum(-1)
        after = (y+floor).sum(-1)
        log_radius = (after/before).log().clamp(-3.,3.)
        tangent = ((y+floor)/(past+floor)).log().clamp(-4.,4.)-log_radius[...,None]
        selected_cost = cost.gather(1,selected)
        relative_age = (age.gather(1,selected).clamp_min(0.)/h).log1p()
        returned = ((y.sum(2).mean(-1)+.005*level)/(past.sum(2).mean(-1)+.005*level)).log()
        anomaly = ((old_radius[selected]+.03)/(current_radius[:,None]+.03)).log()
        continuity = (y[...,0].sum(-1)-past[...,-1].sum(-1))/level
        circular = (torch.pi*(source-origins[:,None]).remainder(p)/p).sin().square()
        features = torch.stack((selected_cost,relative_age,returned,anomaly,continuity,circular),-1)
        temperature = (.25+.8*controls[:,1].sigmoid())[:,None]
        weight = (-selected_cost/temperature+.65*self.selection(features.clamp(-6.,6.)).squeeze(-1)).softmax(-1)

        query = anchor[:,None]+floor
        query_mass = query.sum(-1)
        channel_level = query_mass[:,0]/h
        recent_coords = (recent+.01*context.center[None,:,None]).clamp_min(1.e-7)
        recent_coords = (recent_coords/recent_coords.mean(-1,keepdim=True)).log()
        anchor_coords = (query[:,0]/channel_level[...,None]).log()
        local = torch.cat((recent_coords,anchor_coords,
                           (channel_level/(context.center[None]+.001)).log()[...,None],
                           (context.scale/(context.center+.001)).log1p()[None,:,None].expand(len(x),-1,-1),
                           strength[:,None,None].expand(-1,recent.shape[1],-1)),-1)
        move = self.local(local.clamp(-7.,7.))
        radial_bias,angular_bias = move[...,0],move[...,1:]
        p_weight = weight[...,None]
        radial_mean = (p_weight*log_radius).sum(1,keepdim=True)
        shape_mean = (p_weight[...,None]*tangent).sum(1,keepdim=True)
        radius_factor = (.30+.75*controls[:,2].sigmoid())[:,None,None]
        radius_spread = (.40+1.15*controls[:,3].sigmoid())[:,None,None]
        radius_update = radius_factor*radial_mean+radius_spread*(log_radius-radial_mean)
        radius_update = radius_update+.34*radial_bias[:,None].tanh()+.18*controls[:,4,None,None].tanh()
        angle_factor = (.30+.82*controls[:,5].sigmoid())[:,None,None,None]
        angle_spread = (.42+1.06*controls[:,6].sigmoid())[:,None,None,None]
        angle_update = angle_factor*shape_mean+angle_spread*(tangent-shape_mean)
        angle_update = angle_update+.50*angular_bias[:,None].tanh()
        mass = query_mass*radius_update.clamp(-3.,3.).exp()
        direction = (query.log()+angle_update).softmax(-1)
        curves = mass[...,None]*direction
        # A symmetric split extends tail support while preserving every atom's mean.
        volatility = (.001+change.square()+movement.square()).sqrt()
        spread = ((.10+.38*controls[:,7].sigmoid())*volatility).clamp(max=.5)
        tail = .54*controls[:,8].sigmoid()
        lower = (-spread).exp()[:,None,None,None]
        paths = torch.cat((curves,curves*lower,curves*(2.-lower)),dim=1)
        probability = torch.cat((weight*(1.-tail[:,None]),
                                 .5*tail[:,None]*weight,.5*tail[:,None]*weight),-1)
        if self.chart=="anchor-diffusion":
            paths = self.diffuse(paths,probability,panel,context)
        return paths.transpose(1,2),probability
