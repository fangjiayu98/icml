"""Train one forecaster using distribution-coordinate transport of its own scenarios."""
import argparse
import json

import torch
from torch import nn

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_distribution_chart import charts, interp
from audit_validation_shift_gain import validation_context
from stratified_transport import weighted_crps
from fixed_mass_quantile_projection import barycentric_quantiles
from fixed_path_budget import transport_budget

ARMS=("shape","linear","absolute","observed_width","shape_shifted","shape_shuffled",
      "shape_uniform","native")
EXTENDED=("linear_barycenter","linear_barycenter_shifted","linear_barycenter_shuffled",
          "linear_barycenter_uniform","linear_shifted","linear_shuffled","linear_uniform",
          "linear_center","linear_shape")


def extract_forecast(base,x,origin,ctx):
    paths,prob=base(x,origin,ctx)
    mask=prob[0]>1.e-9
    paths=paths[0][:,mask]
    p=prob[0,mask].double()
    return paths,p/p.sum()


def chart_state(series,p,observed):
    horizon=series.shape[-1]
    width=(p[:,None]*(series-(p[:,None]*series).sum(0)).square()).sum(0).mean()
    native_center=(p[:,None]*series).sum(0)
    swing=observed.diff().square().mean()
    return torch.stack((width.clamp_min(1.e-10).log(),swing.clamp_min(1.e-10).log(),
                        native_center.mean().clamp_min(1.e-8).log(),
                        (native_center[-1]-native_center[0])/(horizon*width.clamp_min(1.e-8).sqrt())))


def basis_name(arm):
    if arm.startswith("shape") or arm=="native":
        return "shape"
    return "linear" if arm.startswith("linear") else arm


def summarize(base,path,ctx,dates,arm,budget=None):
    key=basis_name(arm)
    c,h=ctx.context,ctx.horizon
    bank={}
    base.eval()
    with torch.no_grad():
        for d in dates:
            row=path[:,d-c:d+h].to(ctx.device)
            pos=torch.tensor([d],device=ctx.device)
            x=(row[None,:,:c]-ctx.center[:,None])/ctx.scale[:,None]
            forecast,p=extract_forecast(base,x,pos,ctx)
            if budget is not None:
                forecast,p=transport_budget(forecast,p,budget)
            v=forecast.sum(0,dtype=torch.float64)/ctx.level
            past=row[:,c-h:c].sum(0,dtype=torch.float64)/ctx.level
            actual=row[:,c:].sum(0,dtype=torch.float64)/ctx.level
            prob,coordinates=charts(v,p,past)
            residual=interp(coordinates[key],prob,actual[:,None]).squeeze(1)
            if key!="absolute":
                residual=residual.clamp(-5.,5.)
            bank[d]=(chart_state(v,p,past).cpu(),residual.cpu())
    return bank


def pack(table,dates,device):
    return tuple(torch.stack(field).to(device) for field in zip(*(table[d] for d in dates),strict=True))


class ChartForecaster(nn.Module):
    """Transform the existing scenario paths, keeping their weights and native ranks."""
    def __init__(self,base,arm,budget=None):
        super().__init__()
        self.base=base
        self.arm=arm
        self.budget=budget
        self.trust=nn.Parameter(torch.tensor(1.4))
        self.temperature=nn.Parameter(torch.zeros(()))
        self.reliability=nn.Parameter(torch.zeros(()))

    def source(self,x,origin,ctx):
        forecast,p=extract_forecast(self.base,x,origin,ctx)
        if self.budget is not None:
            forecast,p=transport_budget(forecast,p,self.budget)
        return forecast,p

    def scenarios(self,x,origin,ctx,observed,bank):
        forecast,p=self.source(x,origin,ctx)
        return self.transport(forecast,p,ctx,observed,bank)

    def transport(self,forecast,p,ctx,observed,bank):
        if self.arm=="native":
            return forecast,p
        v=forecast.sum(0,dtype=torch.float64)/ctx.level
        past=observed.sum(0,dtype=torch.float64)/ctx.level
        state=chart_state(v,p,past)
        archive,code=bank
        scales=archive.std(0,unbiased=False).clamp_min(.025)
        gap=((archive-state)/scales).square().mean(1)
        local=(-.5*gap*self.temperature.exp()).softmax(0)
        prob=.5*local+.5/len(local)
        if self.arm.endswith("_uniform"):
            prob=torch.full_like(prob,1./len(prob))
        if self.arm.endswith("_shuffled"):
            prob=prob.roll(len(prob)//2)
        if self.arm.endswith("_shifted"):
            code=code.roll(code.shape[-1]//2,1)
        normal,coordinates=charts(v,p,past)
        targets=interp(normal,coordinates[basis_name(self.arm)],code.T).T.clamp_min(0.)
        mass=(.2+.4*self.reliability.sigmoid()).double()
        offset=(prob[:,None]*targets).sum(0)-(p[:,None]*v).sum(0)
        if self.arm=="linear_shape":
            targets=(targets-offset).clamp_min(0.)
        values=torch.cat((v,targets)).T
        weights=torch.cat(((1.-mass)*p,mass*prob))
        supported,order=values.sort(1)
        weights=weights[order]
        native,indices=v.T.sort(1)
        old=p[indices]
        native_u=old.cumsum(1)-.5*old
        reference=weights.cumsum(1)-.5*weights
        if self.arm.startswith("linear_barycenter"):
            target_q=barycentric_quantiles(supported,weights,old).clamp(supported[:,:1],supported[:,-1:])
        else:
            target_q=interp(reference,supported,native_u).clamp(supported[:,:1],supported[:,-1:])
        moved=torch.lerp(native,target_q,self.trust.sigmoid().double())
        projected=v.T.new_empty(v.T.shape).scatter(1,indices,moved).T
        if self.arm=="linear_center":
            projected=(v+mass*self.trust.sigmoid().double()*offset).clamp_min(0.)
        observed_share=observed.double().clamp_min(0.).mean(1)
        total=observed_share.sum()
        fallback=torch.where(total>0.,observed_share/total.clamp_min(1.e-12),
                             torch.ones_like(observed_share)/len(observed_share))
        share=torch.where(v[None]>1.e-10,forecast.double()/ctx.level/v.clamp_min(1.e-10)[None],
                          fallback[:,None,None])
        paths=share*(projected*ctx.level)[None]
        return paths,p

    @torch.inference_mode()
    def sample(self,x,origin,ctx,observed,bank,draws,generator=None):
        scenarios,p=self.scenarios(x,origin,ctx,observed,bank)
        return scenarios[:,torch.multinomial(p,draws,replacement=True,generator=generator)]


def evaluation(model,ctx,raw,date,bank,interval_weight=0.,pair_weight=0.):
    c,h=ctx.context,ctx.horizon
    row=raw[:,date-c:date+h].to(ctx.device)
    x=(row[None,:,:c]-ctx.center[:,None])/ctx.scale[:,None]
    pos=torch.tensor([date],device=ctx.device)
    values,p=model.scenarios(x,pos,ctx,row[:,c-h:c],bank)
    target=row[:,c:].double()
    aggregate=weighted_crps((values.sum(0,dtype=torch.float64)/ctx.level)[None,None],
                            (target.sum(0)/ctx.level)[None,None],p[None])
    marginal=weighted_crps((values/ctx.scale[:,None,None])[None],
                           (target/ctx.scale[:,None])[None],p[None])
    if interval_weight or pair_weight:
        series=values.sum(0,dtype=torch.float64)/ctx.level
        truth=target.sum(0)/ctx.level
        terms=[]
        for width in sorted({h//4,h//2,3*h//4}) if interval_weight else ():
            if width>1:
                atoms=series.unfold(1,width,max(1,width//2)).mean(-1)
                total=truth.unfold(0,width,max(1,width//2)).mean(-1)
                terms.append(weighted_crps(atoms[None,None],total[None,None],p[None]))
        if terms and interval_weight:
            aggregate=aggregate+interval_weight*torch.stack(terms).mean()
        if pair_weight:
            pair=[]
            for weight in (.25,.75):
                atoms=series[:,:-1]*weight+series[:,1:]*(1.-weight)
                y=truth[:-1]*weight+truth[1:]*(1.-weight)
                pair.append(weighted_crps(atoms[None,None],y[None,None],p[None]))
            aggregate=aggregate+pair_weight*torch.stack(pair).mean()
    return aggregate,marginal


def run(dataset,seed,device,option,budget):
    first,later=load_pair(dataset)
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    h=first.horizon
    assert first.start==full.start
    calibration=sorted(set(validation_context(first).test_origins+first.test_origins))
    final=min(full.data.shape[-1],min(full.test_origins))
    cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,final-h+1,h))}
    assert int(first.archive[-1])+h<=min(calibration)
    assert max(calibration)+h<=min(later.test_origins)
    raw=full.data
    fit=create_history(dataset,device,SPLITS[dataset],CHART,"timepre")
    checkpoint=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not checkpoint.is_file():
        checkpoint=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    initial=torch.load(checkpoint,map_location=device,weights_only=True)
    old={}
    variants=ARMS if budget is None else ("linear","linear_center","linear_shape","native")
    suffix="" if budget is None else f"-budget{budget}"
    for arm in variants if option=="matrix" else (option,):
        dest=ROOT/f"archive-joint-distribution-chart{suffix}-{dataset}-{seed}-{arm}"
        if dest.with_suffix(".json").is_file() and dest.with_suffix(".pt").is_file():
            continue
        torch.manual_seed(seed)
        base=create_model(len(fit.scale),h,CHART).to(device)
        base.configure_transport("archive-translate")
        base.load_state_dict(initial)
        model=ChartForecaster(base,arm,budget).to(device)
        key=basis_name(arm)
        if key not in old:
            old[key]=summarize(base,raw,fit,calibration,arm,budget)
        rows=[(i,pack(old[key],[j for j in calibration if j+h<=i],device))
              for i in calibration[len(calibration)//2:] if min(calibration)+h<=i]
        assert len(rows)>1
        coefficient=[model.trust,model.temperature,model.reliability]
        opt=torch.optim.AdamW([{"params":base.parameters(),"lr":4.e-5},
                               {"params":coefficient,"lr":.015}])
        for _ in range(3):
            model.train()
            for i,ref in rows:
                opt.zero_grad(set_to_none=True)
                aim,marginal=evaluation(model,fit,raw,i,ref)
                penalty=.004*(model.temperature.square()+model.reliability.square())
                (aim+.025*marginal+penalty).backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        current=pack(summarize(base,raw,fit,calibration,arm,budget),calibration,device)
        results={}
        model.eval()
        with torch.inference_mode():
            for name,dates in cuts.items():
                values=[]
                for i in dates:
                    assert max(calibration)+h<=i and i+h<=final
                    score,_=evaluation(model,fit,raw,i,current)
                    values.append(dict(origin=i,score=float(score)))
                results[name]=values
        torch.save(dict(arm=arm,state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                        bank=tuple(t.cpu() for t in current),calibration=calibration,budget=budget),dest.with_suffix(".pt"))
        dest.with_suffix(".json").write_text(json.dumps(dict(cuts=results,calibration=calibration,
                     parameters=[float(z.detach()) for z in coefficient]),indent=2)+"\n")
        print(dataset,seed,arm,{k:sum(r["score"] for r in data)/len(data)
                                for k,data in results.items() if data},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("option",choices=("matrix",*ARMS,*EXTENDED))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--budget",type=int,choices=(16,))
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
