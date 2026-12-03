"""Compute which of the phase calibration gains survive a conserved donor budget."""
import argparse
import json
import warnings
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import OptimizeWarning, linprog

from audit_archive_law_gap import CHART, ROOT, SPLITS, create_model, load_pair
from innovation_transport import create_history

WIDE = dict(traffic=48,electricity=48,solar=56,exchange=48)


def optimum(x, p, y, groups):
    count, atoms = len(groups), len(p)
    fraction = np.array([len(v)/len(y) for v in groups])
    dist = np.stack([np.abs(x[:,None,k]-x[None,:,k]).mean(-1) for k in groups])
    error = np.stack([np.abs(x[:,k]-y[k]).mean(-1) for k in groups])
    optimum = fraction[:,None]*p
    targets = np.r_[fraction, p[:-1]]
    rows = np.kron(np.eye(count), np.ones((1,atoms)))
    columns = np.tile(np.eye(atoms)[:-1], (1,count))
    constraint = np.concatenate((rows,columns))

    def value(plan):
        q = plan / fraction[:,None]
        quadratic = np.einsum("bi,bij,bj->b", q,dist,q,optimize=True)
        return float(fraction @ (np.sum(q*error,axis=-1)-.5*quadratic))

    initial = value(optimum)
    gap = float("inf")
    for _ in range(96):
        q = optimum / fraction[:,None]
        gradient = error - np.einsum("bij,bj->bi",dist,q,optimize=True)
        vertex = linprog(gradient.ravel(), A_eq=constraint, b_eq=targets,
                         bounds=(0,None), method="highs",options={"threads":1,"primal_feasibility_tolerance":1.e-9, "dual_feasibility_tolerance":1.e-9})
        if not vertex.success:
            raise RuntimeError(vertex.message)
        direction = vertex.x.reshape(count,atoms)-optimum
        gap = float(-(gradient*direction).sum())
        if gap<max(1.e-9,initial*.001):
            break
        curvature = -np.einsum("bi,bij,bj,b->",direction,dist,direction,1./fraction,optimize=True)
        optimum = optimum + direction*np.clip(gap/max(1.e-12,curvature),0.,1.)
    np.testing.assert_allclose(optimum.sum(0),p,atol=1.e-8)
    np.testing.assert_allclose(optimum.sum(1),fraction,atol=1.e-8)
    return dict(baseline=initial,balanced=value(optimum),gap=gap)


@torch.inference_mode()
def run(dataset,seed,wide):
    fit,later=load_pair(dataset)
    offset=SPLITS[dataset]
    prefix="archive-balanced-oracle"
    periods=(("first",fit),("later",later))
    if wide:
        offset=WIDE[dataset]
        baseline=fit
        fit=create_history(dataset,"cpu",offset,CHART,"timepre")
        full=create_history(dataset,"cpu",0,CHART,"timepre")
        assert fit.start==baseline.start==full.start
        h,c=fit.horizon,fit.context
        left=min(fit.test_origins)
        right=min(baseline.test_origins)
        origins=torch.arange(left,right-h+1,h)
        assert len(origins)>=24 and origins[-1]+h<=right<=min(full.test_origins)
        blocks=full.data.T[origins[:,None]-c+torch.arange(c+h)].transpose(1,2)
        split=len(origins)//2
        periods=(("first",SimpleNamespace(test_origins=origins[:split].tolist(),blocks=blocks[:split])),
                 ("later",SimpleNamespace(test_origins=origins[split:].tolist(),blocks=blocks[split:])))
        prefix="archive-balanced-oracle-wide"
    assert max(periods[0][1].test_origins)+fit.horizon<=min(periods[1][1].test_origins)
    assert int(fit.archive[-1])+fit.horizon<=min(periods[0][1].test_origins)
    model=create_model(len(fit.scale),fit.horizon,CHART).eval()
    model.configure_transport("archive-translate")
    checkpoint=ROOT/f"{CHART}-{dataset}-{seed}-offset-{offset}-timepre-rule-archive-translate.pt"
    if not checkpoint.exists() and not wide:
        checkpoint=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"))
    result={}
    leads=np.arange(fit.horizon)
    groups={"contiguous":np.array_split(leads,4),"interleaved":[leads[i::4] for i in range(4)]}
    for label,part in periods:
        rows=[]
        for origin,block in zip(part.test_origins,part.blocks,strict=True):
            seen=(block[None,:,:fit.context]-fit.center[:,None])/fit.scale[:,None]
            paths,w=model(seen,torch.tensor([origin]),fit)
            use=w[0]>1.e-9
            p=w[0,use].double()
            x=paths[0].sum(0,dtype=torch.float64)[use]
            target=block[:,fit.context:].sum(0,dtype=torch.float64)
            x,p,target=x.numpy(),(p/p.sum()).numpy(),target.numpy()
            units=max(1.e-12,float(np.mean(np.abs(target))))
            row={name:optimum(x/units,p,target/units,idx) for name,idx in groups.items()}
            rows.append(dict(origin=origin, **row))
        result[label]=rows
        print(dataset,seed,label,len(rows),flush=True)
    (ROOT/f"{prefix}-{dataset}-{seed}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=tuple(SPLITS))
    p.add_argument("--seed",type=int,default=8011)
    p.add_argument("--wide",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*")
    toy=optimum(np.array([[0.,1.],[1.,0.]]),np.array([.5,.5]),np.zeros(2),[np.array([0]),np.array([1])])
    assert abs(toy["baseline"]-.25)<1.e-12 and toy["balanced"]<1.e-12
    run(**vars(args))
