"""Causal analog distributions with jointly learned residual transport."""
import argparse
import json
import math
import numpy as np
import pandas as pd
import torch
from torch import nn
from curve_clock import ROOT, SPEC, load_data


def weighted_crps(paths, truth, probs, per_origin=False):
    values, order = paths.sort(dim=-2)
    weights = probs[:,None,:,None].expand_as(paths).gather(-2,order)
    rank = weights.cumsum(-2)-.5*weights
    accuracy = (weights*(values-truth.unsqueeze(-2)).abs()).sum(-2)
    dispersion = (weights*values*(2*rank-1)).sum(-2)
    score = accuracy-dispersion
    return score.mean((1,2)) if per_origin else score.mean()


class Analog(nn.Module):
    def __init__(self, h, channels, mode):
        super().__init__()
        self.h, self.mode = h, mode
        self.embedding = nn.Embedding(channels,8)
        self.local = nn.Sequential(nn.Linear(3*h+10,80),nn.SiLU(),
                                   nn.Linear(80,64),nn.SiLU(),nn.Linear(64,4*h+4))
        self.metric = nn.Sequential(nn.Linear(3*h+3,64), nn.SiLU(),nn.Linear(64,1))
        self.boundary = nn.Sequential(nn.Linear(3*h+10,64),nn.SiLU(),nn.Linear(64,4))
        nn.init.zeros_(self.boundary[-1].weight)
        nn.init.zeros_(self.boundary[-1].bias)
        self.extension=nn.Sequential(nn.Linear(3*h+10,64),nn.SiLU(),nn.Linear(64,3*h+1))
        nn.init.zeros_(self.extension[-1].weight)
        nn.init.zeros_(self.extension[-1].bias)
        state=torch.zeros(7,8)
        state[:,0]=torch.tensor([.21,.17,.10,.06,.02,-.21,-.27])
        state[:,2]=torch.linspace(-.12,.12,7)
        self.phase_centers=nn.Parameter(state)
        self.phase_scales=nn.Parameter(torch.zeros(7,8))
        self.skip_logits=nn.Parameter(torch.tensor([2.4,-.6,-1.7]))
        self.phase_temperature=nn.Parameter(torch.tensor(-.7))
        self.phase_decoder=nn.Sequential(nn.Linear(2*h+8,64),nn.SiLU(),nn.Linear(64,2*h))
        nn.init.zeros_(self.phase_decoder[-1].weight)
        nn.init.zeros_(self.phase_decoder[-1].bias)
        self.geometry = nn.Sequential(nn.Linear(2*h+10,64),nn.SiLU(),nn.Linear(64,3*h))
        nn.init.zeros_(self.geometry[-1].weight)
        nn.init.zeros_(self.geometry[-1].bias)
        self.collective = nn.Sequential(nn.Linear(3*h,64),nn.SiLU(),nn.Linear(64,h+3))
        nn.init.zeros_(self.collective[-1].weight)
        nn.init.zeros_(self.collective[-1].bias)
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
        nn.init.zeros_(self.metric[-1].weight)
        nn.init.zeros_(self.metric[-1].bias)

    def reference(self, x):
        h = self.h
        now = x[...,-h:]
        day = x[...,-2*h:-h]
        week = x[...,-h-168:-168]
        return torch.stack((now,day,week),-2)

    def forward(self, x, memory, future, center, unit, weekday_distance, calendar):
        h = self.h
        views = self.reference(x)
        old = self.reference(memory)
        scaled_weight = unit/unit.sum()
        panel = (views*scaled_weight[None,:,None,None]).sum(1)
        old_panel = (old*scaled_weight[None,None,:,None,None]).sum(2)
        metric_input = old_panel-panel[:,None]
        distance = metric_input.square().mean((-1,-2))
        metric_x = torch.cat((metric_input.flatten(-2),weekday_distance[...,None],
                              (weekday_distance==0)[...,None],distance[...,None]),-1)
        prior = -3.*distance-.30*weekday_distance
        nll=x.new_zeros(())
        weights=x.new_full((len(x),7),1./7)
        reliability=x.new_zeros(len(x),1)
        if self.mode!="point":
            def emissions(z):
                level=z.mean(-1,keepdim=True)
                centered=z-level
                amplitude=(.001+centered.square().mean(-1,keepdim=True)).sqrt()
                chunks=(centered/(amplitude+.06)).unflatten(-1,(6,4)).mean(-1)
                feature=torch.cat((level,(amplitude+.02).log(),chunks),-1).clamp(-8.,8.)
                logwidth=.28*self.phase_scales.tanh()
                delta=(feature[...,None,:]-self.phase_centers)*(-logwidth).exp()
                return -.5*delta.square().sum(-1)-logwidth.sum(-1)
            hist=(x*scaled_weight[None,:,None]).sum(1)
            recent=hist[...,-21*h:].unflatten(-1,(21,h))
            e=emissions(recent)
            posterior=e[...,0,:].log_softmax(-1)
            kernel=self.skip_logits.log_softmax(0)
            log_likelihood=e[...,0,:].logsumexp(-1)-math.log(7.)
            def advance(log_weights):
                a=kernel[0]+log_weights.roll(1,-1)
                b=kernel[1]+log_weights.roll(2,-1)
                c=kernel[2]+log_weights.roll(3,-1)
                return torch.stack((a,b,c),-1).logsumexp(-1)
            for i in range(1,21):
                shifted=advance(posterior)+e[...,i,:]
                evidence=shifted.logsumexp(-1)
                posterior=shifted-evidence[...,None]
                log_likelihood=log_likelihood+evidence
            nll=-log_likelihood.mean()/21
            ahead=advance(posterior)
            weights=ahead.exp()
            reliability=1.+(weights*ahead).sum(-1,keepdim=True)/math.log(7.)
            remembered=(future*scaled_weight[None,None,:,None]).sum(2)
            support=emissions(remembered)
            advantage=(ahead[:,None]+support.log_softmax(-1)).logsumexp(-1)
            prior=prior+2.0*self.phase_temperature.sigmoid()*advantage
        probs = (prior+self.metric(metric_x).squeeze(-1)).softmax(1)
        ids = self.embedding.weight[None].expand(len(x),-1,-1)
        stats = torch.stack((center.log1p(),unit.log()),-1)[None].expand(len(x),-1,-1)
        local = self.local(torch.cat((views.flatten(-2),ids,stats),-1).clamp(-12,12))
        adjustment, stretch, offset, direction, blend, mix = local.split((h,h,h,h,3,1),-1)
        selector = (blend+blend.new_tensor([-.4,.2,1.2])).softmax(-1)
        now = torch.cat((views[...,:1,-1:].expand(-1,-1,-1,h),views[...,1:,:]),-2)
        past = torch.cat((old[...,:1,-1:].expand(-1,-1,-1,-1,h),old[...,1:,:]),-2)
        baseline = (now*selector[...,None]).sum(-2)
        old_baseline = (past*selector[:,None,:,:,None]).sum(-2)
        residual = future-old_baseline
        weighted = probs[...,None,None]
        residual_mean = (weighted*residual).sum(1)
        center_raw = (weighted*future).sum(1)
        global_adjustment, centers = self.collective(panel.flatten(-2)).split((h,3),-1)
        anchor = torch.stack((baseline+residual_mean,center_raw,baseline),-2)
        center_mix = (centers+centers.new_tensor([.6,.7,-.8])).softmax(-1)
        mid = (anchor*center_mix[:,None,:,None]).sum(-2)+.35*adjustment+.5*global_adjustment[:,None]
        raw_deviation = future-center_raw[:,None]
        residual_deviation = residual-residual_mean[:,None]
        pool = mix.sigmoid()[:,None]
        deviation = torch.lerp(raw_deviation,residual_deviation,pool)
        weekly = torch.stack([x[...,-h-gap:-gap] for gap in (168,336,504,672)],-2)
        workweek = weekly.mean(-2)
        weekly_panel = (weekly*scaled_weight[None,:,None,None]).sum(1)
        weekly_error = weekly_panel[:,0]-weekly_panel[:,1:].mean(1)
        weekly_spread = (.0001+weekly_panel.var(dim=1,unbiased=False)).sqrt()
        shift, slope, scale_adjustment = self.geometry(torch.cat((weekly_error,weekly_spread,calendar),-1)).chunk(3,-1)
        if self.mode != "direct":
            # Weekly windows define an empirical orbit under 7-day shifts.
            # Regress only the drift and the shape displaced from its centre.
            state = weekly[...,0,:]-workweek
            translation = state.mean(-1,keepdim=True)
            deformation = state-translation
            center_change = .35*shift[:,None].tanh()*translation+.60*slope[:,None].tanh()*deformation
        else:
            center_change = .35*slope[:,None].tanh()*(weekly[...,0,:]-workweek)
        mid = mid+center_change
        if self.mode!="point":
            signature=torch.cat((weights,reliability,panel[:,0]-panel[:,2],panel[:,0]-panel[:,1]),-1)
            shift,widen=self.phase_decoder(signature).chunk(2,-1)
            measure=scaled_weight/scaled_weight.square().sum()
            mid=mid+.15*shift[:,None]*measure[None,:,None]
            scale_adjustment=scale_adjustment+.60*widen.tanh()
        prediction = mid[:,None]+(stretch+.15*scale_adjustment[:,None].tanh())[:,None].clamp(-1.5,1.5).exp()*deviation
        if self.mode!="base":
            speed, size, influence, gate = self.boundary(torch.cat((panel.flatten(-2),calendar),-1)).unbind(-1)
            tau=1.0+10.*speed.sigmoid()
            step=torch.arange(1,h+1,device=x.device)
            kernel=(-step[None]/tau[:,None]).exp()
            reference=x[...,-3:].mean(-1,keepdim=True)
            origin=memory[...,-3:].mean(-1,keepdim=True)
            if self.mode=="center":
                origin=(weighted*origin).sum(1,keepdim=True)
            required=(reference[:,None]-origin).clamp(-2,2)
            correction=(.65*size.sigmoid())[:,None,None,None]*required*kernel[:,None,None,:]
            # An affine lift from the analog boundary anchors every path.
            prediction=prediction+correction
        stats=self.extension(torch.cat((panel.flatten(-2),calendar),-1))
        if self.mode=="ordinary":
            allocated=.55*stats[:,-1:].sigmoid()
            second=.5*(prediction+prediction.roll(1,dims=1))
            prediction=torch.cat((prediction,second),1)
            probs=torch.cat((probs*(1.-allocated),probs*allocated),1)
            prediction=(prediction.transpose(1,2)*unit[None,:,None,None]
                        +center[None,:,None,None]).clamp_min(0)
        else:
            physical=(prediction*unit[None,None,:,None]+center[None,None,:,None]).clamp_min(0)
            partner=physical.roll(1,dims=1)
            next_probability=probs.roll(1,dims=1)
            difference=(prediction-prediction.roll(1,dims=1))*scaled_weight[None,None,:,None]
            separation=difference.sum(-2).square().mean(-1)
            sensitivity=1.+10.*stats[:,h:2*h].mean(-1,keepdim=True).sigmoid()
            transfer=.47*stats[:,-1:].sigmoid()*torch.minimum(probs,next_probability)
            transfer=transfer*torch.exp(-sensitivity*separation)
            remainder=probs-transfer-transfer.roll(-1,dims=1)
            if self.mode=="conservative":
                paths=torch.cat((physical,.5*(physical+partner)),1)
                probs=torch.cat((remainder,2.*transfer),1)
            else:
                coordinate=.5+.46*stats[:,:h].tanh()[:,None,None,:]
                first=torch.lerp(physical,partner,coordinate)
                second=torch.lerp(physical,partner,1.-coordinate)
                paths=torch.cat((physical,first,second),1)
                probs=torch.cat((remainder,transfer,transfer),1)
            prediction=paths.transpose(1,2)
        return prediction,probs,nll


def run(dataset, mode, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    device = "cuda"
    h = SPEC[dataset][1]
    c = h+672
    raw, blocks, h, start, origins = load_data(dataset,c,True)
    data = torch.as_tensor(raw,device=device)
    end = data.shape[1]-h*14
    center = data[:,:end].mean(-1)
    floor = data[:,:end].mean().clamp_min(.001)*.02
    unit = data[:,:end].std(-1,unbiased=False).clamp_min(floor)
    normalized = (data-center[:,None])/unit[:,None]
    index = torch.arange(c+h,device=device)
    def calendar_features(dates):
        z = np.stack((dates.hour/24.,dates.dayofweek/7.,dates.day/31.,dates.dayofyear/366.,dates.month/12.),-1)
        return torch.as_tensor(np.concatenate((np.sin(2*np.pi*z),np.cos(2*np.pi*z)),axis=-1),
                               device=device,dtype=torch.float32)
    training_dates = pd.period_range(start=start,periods=data.shape[1],freq=start.freq)
    weekdays = torch.as_tensor(np.asarray(training_dates.dayofweek),device=device)
    known_calendar = calendar_features(training_dates)
    future_calendar = calendar_features(pd.PeriodIndex(origins))
    known_calendar.zero_()
    future_calendar.zero_()
    # Fit and scaling still stop before validation. The wider catalogue
    # can replay an observed successor only after it is in the past.
    reference_starts = torch.arange(data.shape[1]-c-h+1,device=device)
    latest_allowed_in_fit = reference_starts+c+h<=end

    def collect(starts):
        return normalized.T[starts[...,None]+index].transpose(-1,-2)
    weights = unit/unit.sum()
    panel = (normalized*weights[:,None]).sum(0)
    ref_panel = panel[reference_starts[:,None]+index[:c]]
    # The coarse search sees only observed causal history, and excludes any
    # analog whose target would extend beyond the query origin.
    taps = torch.cat([torch.arange(c-h-gap,c-gap,device=device) for gap in (0,24,48,72,96,120,144,168,336,504,672)])
    refs = ref_panel[:,taps]
    ref_weekday = weekdays[reference_starts+c]
    def select(hist, origin, query_weekday):
        panel = (hist*weights[None,:,None]).sum(1)[:,taps]
        dist = (panel[:,None]-refs[None]).square().mean(-1)
        weekday = (query_weekday[:,None]-ref_weekday).abs()
        weekday = torch.minimum(weekday,7-weekday)
        weekday=torch.zeros_like(weekday)
        same_hour = origin[:,None].sub(reference_starts[None]+c).remainder(24)==0
        right_edge=reference_starts[None]+c+h
        allowed = same_hour & (right_edge<=origin[:,None])
        if mode=="fit_only":
            allowed = allowed & latest_allowed_in_fit[None]
        else:
            within_context = right_edge >= origin[:,None]-c
            allowed = allowed & (latest_allowed_in_fit[None] | within_context)
        age = (origin[:,None]-right_edge).clamp_min(0.)/168.
        dist = dist+.006*(1.+age).log()

        cost = (dist+.04*weekday).masked_fill(~allowed,float("inf"))
        value, ids = cost.topk(12,largest=False)
        if not value.isfinite().all():
            raise ValueError("A query has insufficient eligible analogs")
        history, future = collect(ids).split((c,h),-1)
        return history, future, weekday.gather(1,ids).float()
    net = Analog(h,len(center),mode).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    level = center.sum().clamp_min(unit.sum()*.1)
    def cost(starts):
        origin = starts+c
        x, target = collect(starts).split((c,h),-1)
        mem, outcomes, wd = select(x,origin,weekdays[origin])
        forecast,prob,nll = net(x,mem,outcomes,center,unit,wd,known_calendar[origin])
        truth = target*unit[None,:,None]+center[None,:,None]
        a = weighted_crps(forecast.sum(1,keepdim=True)/level,truth.sum(1,keepdim=True)/level,prob)
        b = weighted_crps(forecast/unit[None,:,None,None],truth/unit[None,:,None],prob)
        return a+.30*b+(.012*nll)
    phase=raw.shape[1]%24
    usable=torch.arange(13*24,end-c-h+1,device=device)
    aligned=usable[(usable+c).remainder(24)==phase]
    if len(aligned)==0:
        raise RuntimeError("No training origins at designated phase")
    # Use the two-dimensional contrast chart of daily and weekly return
    # in the observed aggregate. Its strata are defined before any target.
    observed_t = torch.arange(h,device=device)
    current_day = panel[usable[:,None]+c-h+observed_t]
    prior_day = panel[usable[:,None]+c-2*h+observed_t]
    prior_week = panel[usable[:,None]+c-h-168+observed_t]
    daily = current_day-prior_day
    weekly = current_day-prior_week
    mean_difference = daily.mean(-1)-weekly.mean(-1)
    harmonic = torch.cos(torch.pi*(observed_t+.5)/h)
    shape_difference = ((daily-daily.mean(-1,keepdim=True))*harmonic).mean(-1)
    phase_aligned = (usable+c).remainder(h)==phase
    if mode=="recency":
        strata = (usable>usable.median()).long()
    elif mode=="shape":
        strata = (shape_difference>shape_difference.median()).long()
    else:
        first = (mean_difference>mean_difference.median()).long()
        second = (shape_difference>shape_difference.median()).long()
        strata = 2*first+second
    buckets=[]
    for j in range(int(strata.max().item())+1):
        general=usable[strata==j]
        phased=usable[(strata==j)&phase_aligned]
        if len(general)==0 or len(phased)==0:
            raise RuntimeError(f"Empty geometry stratum {j}")
        buckets.append((general,phased))
    def sample(pool,count):
        return pool[torch.randint(len(pool),(count,),device=device)]
    best, stale = float("inf"),0
    for epoch in range(50):
        net.train()
        for _ in range(24):
            cells=[torch.cat((sample(general,1),sample(phased,1)))
                   for general,phased in buckets]
            opt.zero_grad(set_to_none=True)
            loss=cost(torch.cat(cells[:2]))
            if len(cells)>2:
                loss=.5*(loss+cost(torch.cat(cells[2:])))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        with torch.no_grad():
            points = torch.arange(end-c,data.shape[1]-c-h+1,6,device=device)
            v = float(torch.stack([cost(s) for s in points.split(4)]).mean())
        if v<best-1.e-5:
            best, best_epoch, stale = v, epoch+1, 0
            cp = {k:t.detach().clone() for k,t in net.state_dict().items()}
        else:
            stale += 1
        if epoch%10==0:
            print(dataset,mode,seed,epoch+1,v,flush=True)
        if stale>=12:
            break
    net.load_state_dict(cp)
    net.eval()
    rows, marginals = [], []
    with torch.inference_mode():
        for i, (block,date) in enumerate(zip(blocks,origins)):
            block = torch.as_tensor(block,device=device)[None]
            x = (block[...,:c]-center[None,:,None])/unit[None,:,None]
            offset = torch.tensor([date.ordinal-start.ordinal],device=device)
            wd = torch.tensor([date.dayofweek],device=device)
            memory,future,weekday = select(x,offset,wd)
            paths,probabilities,_ = net(x,memory,future,center,unit,weekday,future_calendar[i:i+1])
            marginals.append(float(weighted_crps(paths/unit[None,:,None,None],
                block[...,c:]/unit[None,:,None],probabilities)))
            # Fixed midpoint probability samples reproduce the weighted mixture
            # with a deterministic sample size matching the comparison protocol.
            grid = (torch.arange(100,device=device)+.5)/100
            allocation = torch.searchsorted(probabilities[0].cumsum(-1),grid).clamp_max(paths.shape[2]-1)
            rows.append(paths[0].index_select(1,allocation).sum(0).cpu().numpy())
    target = blocks[...,c:].sum(1,dtype=np.float64)
    q = np.arange(1,10)/10
    p = np.sort(rows,axis=1)[:,np.round(99*q).astype(int)]
    d = target[:,None]-p
    score = float(2*np.maximum(q[None,:,None]*d,(q[None,:,None]-1)*d).sum((0,2)).mean()/np.abs(target).sum())
    result = dict(dataset=dataset,mode=mode,seed=seed,crps_sum=score,
                  implied_step_probabilities=net.skip_logits.softmax(0).detach().cpu().tolist(),
                  validation_loss=best,checkpoint_epoch=best_epoch,epochs=epoch+1,
                  train_scaled_marginal_crps=float(np.mean(marginals)))
    out = ROOT/"results/stratified_transport"/f"{dataset}-{mode}-{seed}"
    out.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    torch.save({k:v.cpu() for k,v in cp.items()},out.with_suffix(".pt"))
    print(result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",choices=("electricity","traffic","solar"))
    parser.add_argument("mode",choices=("ordinary","conservative","paired"))
    parser.add_argument("seed",type=int)
    run(**vars(parser.parse_args()))
