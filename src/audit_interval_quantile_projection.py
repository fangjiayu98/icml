"""Complete compatible forecast trajectories from directional quantile targets."""
import argparse
import json
from statistics import fmean

import torch

from audit_interval_covariance_transport import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_interval_score_transport import projections
from audit_observed_innovation_transfer import rectify
from audit_quantile_cone_field import incoming
from audit_validation_shift_gain import validation_context
from fixed_mass_quantile_projection import barycentric_quantiles
from stratified_transport import weighted_crps
from train_distribution_chart import ChartForecaster

ARMS = ("complementary", "separated", "adjacent", "complete", "native", "location", "shape", "marginal", "permuted", "uniform")


def positive_mean(points, mean):
    ordered = points.sort(dim=0, descending=True).values
    n = len(points)
    rank = torch.arange(1, n+1, device=points.device, dtype=points.dtype)[:, None]
    shift = ((ordered.cumsum(0) - n*mean) / rank).amax(0)
    return (points - shift).clamp_min(0.)


def adjacent_frame(paths, adaptive):
    n, h = paths.shape
    basis = torch.eye(h, device=paths.device, dtype=paths.dtype)
    coefficient = paths.new_full((h - 1,), .5)
    if adaptive:
        with torch.no_grad():
            std = paths.std(0, unbiased=False).clamp_min(.1*paths.std(0, unbiased=False).mean()+1.e-8)
            values = (paths / std).T
            left, right = values[:-1,None,:,None], values[1:,None,None,:]
            offsets = torch.linspace(.2,.8,9,device=paths.device,dtype=paths.dtype)
            joined = (left*offsets[None,:,None,None] + right*(1.-offsets[None,:,None,None]))
            gaps = joined.reshape(h-1,-1,n*n).sort(dim=-1).values.diff(dim=-1)
            # A lower quantile remains informative when some centers coincide.
            robust = gaps.kthvalue(max(1, (n*n-1)//5),dim=-1).values
            weighted = offsets[robust.argmax(dim=1)]
            first, second = weighted/std[:-1], (1.-weighted)/std[1:]
            coefficient = first/(first+second)
    adjacent = coefficient[:,None]*basis[:-1]+(1.-coefficient[:,None])*basis[1:]
    weights = torch.cat((paths.new_full((h,),.65/h),paths.new_full((h-1,),.35/(h-1))))
    return torch.cat((basis,adjacent)), weights


def complete(paths, target, weights, mean, mode, history=None):
    n, h = paths.shape
    if mode in ("complementary","permuted_pairs"):
        base = torch.eye(h,device=paths.device,dtype=paths.dtype)
        temporal = (torch.cat((base[::2],base[1::2]))
                    if mode=="permuted_pairs" else base)
        earlier = .25*temporal[:-1]+.75*temporal[1:]
        later = .75*temporal[:-1]+.25*temporal[1:]
        direction = torch.cat((base,earlier,later))
        loss_weight = torch.cat((paths.new_full((h,),.65/h),
                                 paths.new_full((2*(h-1),),.35/(2*(h-1)))))
    elif mode in ("adjacent", "separated"):
        direction, loss_weight = adjacent_frame(paths, mode=="separated")
    else:
        direction, loss_weight = projections(h, weights, mode)
    support, ids = (target @ direction.T).T.sort(1)
    q = barycentric_quantiles(support, weights[ids], support.new_full((len(direction),n),1./n)).T
    anchor = positive_mean(paths,mean)
    value = anchor
    penalty = .13/h
    root_weight = loss_weight.sqrt()
    frame = root_weight[:,None]*direction
    step = 1. / ((frame.T@frame).abs().sum(1).amax() + penalty)
    for _ in range(7):
        slots = (value@direction.T).argsort(dim=0,stable=True)
        labels = torch.empty_like(q).scatter(0,slots,q)
        for _ in range(4):
            gradient = (((value@direction.T) - labels) * loss_weight) @ direction + penalty*(value-anchor)
            value = positive_mean(value-step*gradient,mean)
        if history is not None:
            fidelity = (((value@direction.T).sort(dim=0).values-q).square()*loss_weight).sum()
            history.append(float((fidelity+penalty*(value-anchor).square().sum()).detach()))
    return value


def forecast(query, archive, arm, temperature=.65, mass=.43, trust=.75):
    paths,p,_,m,s,state,context = query
    if arm == "native":
        return paths
    assert torch.allclose(p,torch.full_like(p,1./len(p)))
    states, observed, residuals = archive
    features = torch.cat((states, .6*observed),1)
    given = torch.cat((state,.6*context))
    distance = ((features-given) / features.std(0,unbiased=False).clamp_min(.15)).square().mean(1)
    w = .65*(-temperature*distance).softmax(0)+.35/len(distance)
    if arm == "uniform":
        w = torch.full_like(w,1./len(w))
    plausible = (m+s*residuals).clamp_min(0.)
    target_mean = m if arm == "shape" else torch.lerp(m,w@plausible,mass*trust)
    aligned = rectify(paths,target_mean,p,target_mean-m)
    if arm == "location":
        return aligned
    shifted = rectify(plausible,target_mean,w,target_mean-w@plausible)
    weights = torch.cat(((1.-mass)*p,mass*w))
    rounded = complete(aligned,torch.cat((aligned,shifted)),weights,target_mean,arm)
    return torch.lerp(aligned,rounded,trust)


@torch.inference_mode()
def run(dataset, seed, device):
    first, later = load_pair(dataset)
    fit = create_history(dataset,device,SPLITS[dataset],CHART,"timepre")
    full = create_history(dataset,"cpu",0,CHART,"timepre")
    c,h = fit.context,fit.horizon
    end = min(full.data.shape[1],min(full.test_origins))
    dates = sorted(set(validation_context(first).test_origins + first.test_origins))
    assert fit.start==full.start and int(fit.archive[-1])+h<=min(dates)
    assert max(dates)+h<=min(later.test_origins)
    cuts = {"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,end-h+1,h))}
    path = ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not path.exists():
        path = ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    base = create_model(len(fit.scale),h,CHART).to(device).eval()
    base.configure_transport("archive-translate")
    base.load_state_dict(torch.load(path,weights_only=True,map_location=device))
    model = ChartForecaster(base,"native",16).eval()
    def make(date):
        return incoming(model,fit,full.data[:,date-c:date+h].to(device),date)
    def represent(row):
        _,_,target,m,s,st,ev = row
        return st,ev,((target-m)/s).clamp(-5.,5.)
    bank=tuple(torch.stack(v) for v in zip(*(represent(make(date)) for date in dates),strict=True))
    all_rows={}
    for cut,origins in cuts.items():
        rows=[]
        for date in origins:
            item=make(date)
            p,y=item[1:3]
            score={mode:float(weighted_crps(forecast(item,bank,mode)[None,None],y[None,None],p[None]))
                   for mode in ARMS}
            rows.append(dict(origin=date,scores=score))
        means={a:fmean(row["scores"][a] for row in rows) for a in ARMS}
        all_rows[cut]=dict(rows=rows,means=means)
    file=ROOT/f"archive-complementary-quantile-projection-{dataset}-{seed}.json"
    file.write_text(json.dumps(dict(cuts=all_rows,archive=dates),indent=2)+"\n")
    print(dataset,{c:{a:round(100*(1.-x["means"]["complementary"]/x["means"][a]),3)
                       for a in ARMS[1:]} for c,x in all_rows.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--device",default="cpu")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
