"""Train one forecaster to transport the future error law after a resolved innovation."""
import argparse
import json

import torch
from torch import nn

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_observed_innovation_transfer import correction, moments, past_innovation, rectify
from audit_interval_covariance_transport import forecast as interval_forecast, interval_frame
from audit_interval_quantile_projection import forecast as pair_forecast
from audit_crps_mean_orthogonal_law import forecast as atom_forecast
from audit_validation_shift_gain import validation_context
from evaluate_official_distribution_chart import backbone_for
from stratified_transport import weighted_crps
from replicated_forecast_evidence import likelihood_distance, replay_evidence
from score_constrained_path_law import compact_forecast
from train_distribution_chart import ChartForecaster, chart_state, evaluation, extract_forecast
from transition_transport import evaluate

ARMS=("innovation","shuffled","state","mean_only","shape_only","native")
REPLAY_ARMS=("innovation","shuffled","mean_only","shape_only","innovation_residualized")
PROJECTORS=("temporal","identity","center","shape","marginal","ranked-temporal",
            "mean-preserving","empirical-mean","mean-recenter","mean-quadratic","variance-only","variance-exact","mean-dual")
PARTITION=("partitioned","partition_mean","partition_shape","partition_mismatch","state","native")
UNCERTAIN=("uncertainty","uncertainty_mean","uncertainty_shape","uncertainty_mismatch","state","native")
UNCERTAINTY_CONTROLS=("uncertainty_zero","uncertainty_fixed","uncertainty_full","uncertainty_no_matching",
                      "uncertainty_detached")
INTERVAL=("interval","interval_mean","interval_shape","interval_diagonal","interval_wrong_time","interval_points","native")
INTERVAL_GUARD=("interval_guarded","interval_guarded_mean","interval_guarded_shape","interval_diagonal",
                "interval_wrong_time","native")
MODE_ATOMS={"atom_joint":"atoms","atom_location":"location_shift","atom_shape":"atoms_shape",
            "atom_meanscore":"atoms_mean","atom_translate":"translate","atom_cdf":"orthogonal",
            "atom_unconstrained":"atoms_unconstrained","atom_wrong":"atoms_wrong"}
ATOM=(*MODE_ATOMS,"native")
PAIR=("pair_joint","pair_location","pair_shape","pair_marginal","pair_adjacent","pair_permuted",
      "pair_points","native")
REPLICA=("replica","replica_mean","replica_shape","replica_mismatch","replica_constant","state","native")


class InnovationForecaster(ChartForecaster):
    def record(self,x,origin,ctx,raw):
        pathways,p=self.source(x,origin,ctx)
        a=pathways.sum(0,dtype=torch.float64)/ctx.level
        m,s=moments(a,p)
        st=chart_state(a,p,raw[:,-ctx.horizon:].sum(0,dtype=torch.float64)/ctx.level)
        recent=None
        if self.arm.startswith("replica"):
            recent=replay_evidence(self,x,raw,int(origin.item()),ctx)
        elif self.arm in REPLAY_ARMS or self.arm.startswith(("partition","interval","pair","atom")):
            recent=past_innovation(self,x,raw,int(origin.item()),ctx)
        return pathways,p,a,m,s,st,recent

    def scenarios(self,x,origin,ctx,observed,bank):
        raw=(x[0]*ctx.scale[:,None])+ctx.center[:,None]
        path,p,a,m,s,st,iv=self.record(x,origin,ctx,raw)
        if self.arm=="native":
            return path,p
        row=(a,p,None,m,s,st,iv)
        options=(self.temperature.double().exp(),.2+.4*self.reliability.double().sigmoid(),
                 self.trust.double().sigmoid())
        if self.arm in MODE_ATOMS:
            output=atom_forecast(row,bank,MODE_ATOMS[self.arm],.65*options[0],
                                 .55*options[2],.20+.65*self.reliability.double().sigmoid())
        elif self.arm.startswith("pair"):
            mode=("complementary" if self.arm in ("pair_joint","pair_points")
                  else "permuted_pairs" if self.arm=="pair_permuted" else self.arm.removeprefix("pair_"))
            output=pair_forecast(row,bank,mode,.65*options[0],options[1],options[2])
        elif self.arm.startswith("replica"):
            distance=likelihood_distance(iv,bank[1],self.arm)
            role={"replica_mean":"mean_only","replica_shape":"shape_only"}.get(self.arm,"innovation")
            output=correction(row,bank,role,*options,evidence_distance=distance)
        elif self.arm.startswith("interval"):
            coordinates=interval_frame(ctx.horizon,a.device,a.dtype)
            mode=self.arm.removeprefix("interval_") if self.arm not in ("interval","interval_points") else "joint"
            output=interval_forecast(row,bank,coordinates,mode,
                                     .75*options[0],.7*options[2],.7*self.reliability.double().sigmoid())
        elif self.arm.startswith("uncertainty"):
            residue=bank[1]
            units=residue.std(0,unbiased=False).clamp_min(.22)
            reference=residue.roll(len(residue)//2,0) if self.arm=="uncertainty_mismatch" else residue
            distance=((reference-iv[:6])/units).square().mean(1)
            shrink=1.+8.*(iv[-1]/(1.-iv[-1])).square()
            if getattr(self,"disable_loss_matching",False):
                shrink=1.
            current=(a,p,None,m,s,st,iv[:6])
            role={"uncertainty_mean":"mean_only","uncertainty_shape":"shape_only"}.get(
                self.arm,"innovation")
            output=correction(current,bank,role,*options,evidence_distance=distance/shrink)
        elif self.arm.startswith("partition"):
            before=correction(row,bank,"state",*options)
            after=correction(row,bank,"shuffled" if self.arm=="partition_mismatch" else "innovation",
                             *options)
            norm=bank[1].std(0,unbiased=False).clamp_min(.22)
            signed=(iv-bank[1].median(0).values)/norm
            surprise=(signed[[0,3]].abs().mean()/2.5).clamp(0.,1.)
            requested=(p@before).lerp(p@after,surprise)
            if self.arm=="partition_mean":
                proposal=a
            else:
                proposal=after
            if self.arm=="partition_shape":
                requested=p@a
            output=rectify(proposal,requested,p,requested-p@proposal)
        else:
            output=correction(row,bank,self.arm,*options)
        level=observed.double().clamp_min(0.).mean(1)
        total=level.sum()
        fallback=torch.where(total>0.,level/total.clamp_min(1.e-12),
                             torch.ones_like(level)/len(level))
        share=torch.where(a[None]>1.e-10,path.double()/ctx.level/a.clamp_min(1.e-10)[None],
                          fallback[:,None,None])
        return share*(output*ctx.level)[None],p


class ProjectedForecaster(InnovationForecaster):
    def __init__(self,base,arm,projection):
        super().__init__(base,arm,16)
        self.projection=projection

    def source(self,x,origin,ctx):
        return compact_forecast(self.base,x,origin,ctx,self.projection)

    def evidence_source(self,x,origin,ctx):
        return super().source(x,origin,ctx)


class UncertaintyForecaster(ProjectedForecaster):
    def __init__(self,base,arm,projection):
        super().__init__(base,arm,projection)
        self.projection_strength={"uncertainty_zero":0.,"uncertainty_fixed":.35,
                                  "uncertainty_full":1.}.get(arm)
        self.disable_loss_matching=arm=="uncertainty_no_matching"
        self.detach_loss=arm=="uncertainty_detached"

    def source(self,x,origin,ctx):
        path,p,_=compact_forecast(self.base,x,origin,ctx,self.projection,True)
        return path,p

    def record(self,x,origin,ctx,raw):
        path,p,lost=compact_forecast(self.base,x,origin,ctx,self.projection,True,
                                      self.projection_strength,self.detach_loss)
        values=path.sum(0,dtype=torch.float64)/ctx.level
        m,s=moments(values,p)
        states=chart_state(values,p,raw[:,-ctx.horizon:].sum(0,dtype=torch.float64)/ctx.level)
        evidence=None
        if self.arm.startswith("uncertainty") or self.arm in REPLAY_ARMS:
            signal=past_innovation(self,x,raw,int(origin.item()),ctx)
            evidence=torch.cat((signal,lost.reshape(1)))
        return path,p,values,m,s,states,evidence


def forecaster(base,arm,projection,uncertain):
    if uncertain:
        return UncertaintyForecaster(base,arm,projection)
    if projection is None:
        return InnovationForecaster(base,arm,16)
    return ProjectedForecaster(base,arm,projection)


class BoundForecast(nn.Module):
    def __init__(self,model,bank):
        super().__init__()
        self.model=model
        self.bank=bank

    def forward(self,x,origin,ctx):
        raw=x[0,:,-ctx.horizon:]*ctx.scale[:,None]+ctx.center[:,None]
        path,p=self.model.scenarios(x,origin,ctx,raw,self.bank)
        return path[None],p[None]


@torch.no_grad()
def read_archive(base,fit,data,dates,projection,uncertain,replicated=False):
    c,h=fit.context,fit.horizon
    model=forecaster(base,"replica" if replicated else "innovation",projection,uncertain).eval()
    out={}
    for i in dates:
        raw=data[:,i-c:i+h].to(fit.device)
        x=(raw[None,:,:c]-fit.center[:,None])/fit.scale[:,None]
        _,_,_,m,s,f,z=model.record(x,torch.tensor([i],device=fit.device),fit,raw[:,:c])
        truth=raw[:,c:].sum(0,dtype=torch.float64)/fit.level
        out[i]=(f,z[:6],((truth-m)/s).clamp(-5.,5.))
    return out


def bank(archive,dates):
    return tuple(torch.stack(k) for k in zip(*(archive[i] for i in dates),strict=True))


def run(dataset,seed,device,which,formal,projection,source_score,partitioned,uncertain,interval=False,replicated=False,interval_guard=False,pair=False,atoms=False):
    ctx=create_history(dataset,device,0 if formal else SPLITS[dataset],CHART,"timepre")
    h,c=ctx.horizon,ctx.context
    if source_score or uncertain:
        assert projection is not None
    designs=((partitioned,"partitioned",PARTITION),(uncertain,"uncertainty",UNCERTAIN+UNCERTAINTY_CONTROLS),
             (interval,"intervals",INTERVAL),(interval_guard,"interval-guard",INTERVAL_GUARD),
             (pair,"pair-quantiles",PAIR),(replicated,"replicas",REPLICA),
             (atoms,"mean-constrained-atoms",ATOM))
    enabled=[(name,modes) for selected,name,modes in designs if selected]
    assert len(enabled)<=1
    label,choices=enabled[0] if enabled else (None,ARMS)
    assert which=="matrix" or which in choices
    dates=validation_context(ctx).test_origins
    if formal:
        raw=ctx.data
        cuts={"test":ctx.test_origins}
        file=ROOT/f"warm-shift-calibration-{dataset}-{seed}-cuda-trust.pt"
    else:
        first,later=load_pair(dataset)
        dates=sorted(set(dates+first.test_origins))
        full=create_history(dataset,"cpu",0,CHART,"timepre")
        assert full.start==ctx.start
        raw=full.data
        stop=min(full.data.shape[-1],min(full.test_origins))
        cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,stop-h+1,h))}
        file=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
        if not file.exists():
            file=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    # The simulated origin also lies after the training cutoff.
    dates=[d for d in dates if d-max(3,h//3)>=ctx.end]
    assert len(dates)>=5 and int(ctx.archive[-1])+h<=min(dates)
    assert max(dates)+h<=min(cuts[next(iter(cuts))])
    state=torch.load(file,weights_only=True,map_location=device)
    stage_dates=[i for i in dates[len(dates)//2:] if min(dates)+h<=i]
    assert stage_dates
    if which=="native":
        stages=[(i,()) for i in stage_dates]
    else:
        source=backbone_for(ctx,state,"archive_shift_gain")
        source.load_state_dict(state)
        table=read_archive(source,ctx,raw,dates,projection,uncertain,replicated)
        stages=[(i,bank(table,[j for j in dates if j+h<=i])) for i in stage_dates]
        del source
    if which=="matrix" and uncertain and projection in ("mean-preserving","empirical-mean","mean-recenter","mean-quadratic","variance-only","variance-exact","mean-dual"):
        choices=tuple(arm for arm in choices if arm!="uncertainty_full")
    for arm in choices if which=="matrix" else (which,):
        stage="official" if formal else "development"
        prefix="archive-joint-observed-innovation" if projection is None else f"archive-score-path-{projection}"
        if source_score:
            prefix=f"{prefix}-source-proper"
        if label is not None:
            prefix=f"{prefix}-{label}"
        target=ROOT/f"{prefix}-{stage}-{dataset}-{seed}-{arm}"
        if target.with_suffix(".json").is_file() and target.with_suffix(".pt").is_file():
            continue
        torch.manual_seed(seed)
        base=backbone_for(ctx,state,"archive_shift_gain")
        base.load_state_dict(state)
        model=forecaster(base,arm,projection,uncertain).to(device)
        params=[model.trust,model.temperature,model.reliability]
        opt=torch.optim.AdamW([{"params":base.parameters(),"lr":4.e-5},
                               {"params":params,"lr":.015}])
        for _ in range(3):
            model.train()
            for i,ref in stages:
                opt.zero_grad(set_to_none=True)
                interval_weight=.22 if (interval or interval_guard) and arm!="interval_points" else 0.
                pair_weight=.22 if pair and arm!="pair_points" else 0.
                a,b=evaluation(model,ctx,raw,i,ref,interval_weight,pair_weight)
                penalty=.004*(model.temperature.square()+model.reliability.square())
                total=a+.025*b+penalty
                if source_score:
                    row=raw[:,i-c:i+h].to(device)
                    x=(row[None,:,:c]-ctx.center[:,None])/ctx.scale[:,None]
                    old,p=extract_forecast(base,x,torch.tensor([i],device=device),ctx)
                    teacher=old.sum(0,dtype=torch.float64)/ctx.level
                    truth=row[:,c:].sum(0,dtype=torch.float64)/ctx.level
                    raw_loss=weighted_crps(teacher[None,None],truth[None,None],p[None])
                    total=total+.25*raw_loss
                total.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        reference=(() if arm=="native" else
                   bank(read_archive(base,ctx,raw,dates,projection,uncertain,replicated),dates))
        model.eval()
        with torch.inference_mode():
            score={}
            if formal:
                import numpy as np
                crps=evaluate(BoundForecast(model,reference),ctx,seed,np.arange(1,20)/20.,1000)
            for cut,origins in cuts.items():
                score[cut]=[]
                for i in origins:
                    assert max(dates)+h<=i
                    if formal:
                        block=ctx.blocks[origins.index(i)]
                        inputs=(block[None,:,:c]-ctx.center[:,None])/ctx.scale[:,None]
                        v,p=model.scenarios(inputs,torch.tensor([i],device=device),
                                            ctx,block[:,c-h:c],reference)
                        y=block[:,c:].sum(0,dtype=torch.float64)/ctx.level
                        a=weighted_crps((v.sum(0)/ctx.level)[None,None],y[None,None],p[None])
                    else:
                        a,_=evaluation(model,ctx,raw,i,reference)
                    score[cut].append(dict(origin=i,score=float(a)))
        torch.save(dict(arm=arm,bank=tuple(q.detach().cpu() for q in reference),calibration=dates,
                      state={k:v.detach().cpu() for k,v in model.state_dict().items()}),
                   target.with_suffix(".pt"))
        report=dict(cuts=score,calibration=dates)
        if formal:
            report["released_metric"]=crps
        temporary=target.with_suffix(".tmp")
        temporary.write_text(json.dumps(report,indent=2)+"\n")
        temporary.replace(target.with_suffix(".json"))
        print(dataset,seed,arm,{k:sum(x["score"] for x in v)/len(v) for k,v in score.items()},
              flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("which",choices=("matrix",*ARMS,*PARTITION[:4],*UNCERTAIN[:4],*UNCERTAINTY_CONTROLS,*INTERVAL[:-1],*INTERVAL_GUARD[:3],*PAIR[:-1],*ATOM[:-1],*REPLICA[:-2]))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--formal",action="store_true")
    parser.add_argument("--projection",choices=PROJECTORS)
    parser.add_argument("--source-score",action="store_true")
    parser.add_argument("--partitioned",action="store_true")
    parser.add_argument("--uncertain",action="store_true")
    torch.set_num_threads(1)
    parser.add_argument("--interval",action="store_true")
    parser.add_argument("--interval-guard",action="store_true")
    parser.add_argument("--replicated",action="store_true")
    parser.add_argument("--pair",action="store_true")
    parser.add_argument("--atoms",action="store_true")
    run(**vars(parser.parse_args()))
