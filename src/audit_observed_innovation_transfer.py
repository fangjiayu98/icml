"""Use resolved probability innovations to condition one future error law."""
import argparse
import json
from statistics import fmean

import torch

from audit_balanced_phase_oracle import CHART, ROOT, SPLITS, create_history, create_model, load_pair
from audit_validation_shift_gain import validation_context
from fixed_mass_quantile_projection import barycentric_quantiles
from stratified_transport import weighted_crps
from train_distribution_chart import ChartForecaster, chart_state

ARMS=("native","state","uniform","innovation","shuffled","mean_only","shape_only",
      "no_phase","innovation_residualized")


def moments(a,p):
    mean=p@a
    std=(p[:,None]*(a-mean).square()).sum(0).clamp_min(1.e-16).sqrt()
    return mean,std.clamp_min((.3*std.mean()).clamp_min(1.e-4))


def past_innovation(model,x,raw,origin,ctx):
    c,h=ctx.context,ctx.horizon
    visible=ctx.observation_mask
    if visible is None:
        visible=torch.ones(c,device=x.device,dtype=torch.bool)
    x=x*visible
    obs=raw.sum(0,dtype=torch.float64)/ctx.level
    result=[]
    for lag in (max(2,h//6),max(3,h//3)):
        # Every value read was visible for the current benchmark origin and
        # precedes the earlier forecast's issue time.
        earlier=x.new_zeros(x.shape)
        earlier[...,lag:]=x[...,:-lag]
        evidence_source=getattr(model,"evidence_source",model.source)
        a,p=evidence_source(earlier,torch.tensor([origin-lag],device=x.device),ctx)
        a=a[:,:,:lag].sum(0,dtype=torch.float64)/ctx.level
        m,s=moments(a,p)
        target=obs[-lag:]
        pit= (p[:,None]*((target-a)/(.3*s)).sigmoid()).sum(0)
        z=torch.special.ndtri(pit.clamp(.02,.98))
        trend=torch.linspace(-1.,1.,lag,dtype=z.dtype,device=z.device)
        result.extend((z.mean(),(trend*z).mean(),(z.square().mean()+1.e-6).sqrt()))
    return torch.stack(result)


def rectify(x,m,p,movement):
    # Retain the requested aggregate mean when positivity constrains a deformation.
    x=(x+movement).clamp_min(0.)
    avg=p@x
    return torch.where(avg[None]>1.e-10,x*(m/avg.clamp_min(1.e-10)),m.expand_as(x))


def correction(row,bank,arm,temperature=1.,mass=.4,trust=.8,evidence_distance=None,reference_prior=None):
    a,p,y,m,s,state,innov=row
    sm,iv,res=bank
    unit=sm.std(0,unbiased=False).clamp_min(.025)
    sc=((sm-state)/unit).clamp(-5.,5.)
    reference_prior=(torch.full_like(sc[:,0],1./len(sc)) if reference_prior is None
                     else reference_prior)
    baseline=(-.5*temperature*sc.square().mean(1)+reference_prior.log()).softmax(0)
    if arm=="uniform":
        baseline=reference_prior
    w=.5*baseline+.5*reference_prior
    if arm not in ("state","uniform","state_mean","state_shape"):
        if arm=="shuffled":
            iv=iv.roll(len(iv)//2,0)
        if arm=="innovation_residualized":
            c=(sm-sm.mean(0))/unit
            centered=iv-iv.mean(0)
            ridge=torch.eye(c.shape[1],dtype=iv.dtype,device=iv.device)
            slope=torch.linalg.solve(c.T@c+ridge,c.T@centered)
            iv=iv-c@slope
            innov=innov-(state-sm.mean(0))/unit@slope
        distance=((iv-innov)/iv.std(0,unbiased=False).clamp_min(.22)).square().mean(1)
        if evidence_distance is not None:
            distance=evidence_distance
        # The likelihood of a completed incoming innovation tilts one forecast law.
        conditional=(w.log()-.65*distance.clamp_max(12.)).softmax(0)
        w=.70*conditional+.30*w
    if arm=="no_phase":
        res=res.roll(res.shape[-1]//2,1)
    target=(m+s*res).clamp_min(0.)
    if arm in ("mean_only","state_mean"):
        return (a+trust*mass*(w@target-m)).clamp_min(0.)
    if arm in ("shape_only","state_shape"):
        target=rectify(target,m,w,m-w@target)
    atoms,order=torch.cat((a,target)).T.sort(1)
    weight=torch.cat(((1.-mass)*p,mass*w))[order]
    source,ids=a.T.sort(1)
    proposal=barycentric_quantiles(atoms,weight,p[ids])
    values=torch.lerp(source,proposal,trust).clamp_min(0.)
    return a.T.new_empty(a.T.shape).scatter(1,ids,values).T


@torch.inference_mode()
def orthogonal_transfer(row,bank,mode):
    a,p,y,m,s,state,innov=row
    sm,iv,res=bank
    normalize=lambda x:(x-x.mean(0))/x.std(0,unbiased=False).clamp_min(.15)
    sx=normalize(sm)
    query=(state-sm.mean(0))/sm.std(0,unbiased=False).clamp_min(.15)
    style=(-.5*(sx-query).square().mean(1)).softmax(0)
    w=.5*style+.5/len(style)
    if mode=="shuffled":
        iv=iv.roll(len(iv)//2,0)
    if mode=="time_scrambled":
        res=res.roll(res.shape[1]//2,1)
    ix=normalize(iv)
    today=(innov-iv.mean(0))/iv.std(0,unbiased=False).clamp_min(.15)
    n=len(ix)
    def project(x,y,penalty):
        eye=torch.eye(x.shape[1],device=x.device,dtype=x.dtype)
        return torch.linalg.solve(x.T@x+n*penalty*eye,x.T@y)
    overlap=project(sx,ix,.4)
    if mode!="unadjusted":
        ix=ix-sx@overlap
        today=today-query@overlap
    effect=project(ix,res-res.mean(0),1.2)
    gradient=(today[None]-ix).clamp(-3.,3.)@effect
    changed=res+.5*gradient
    if mode=="variance":
        remaining=res-ix@effect
        noise=remaining.square().mean(1).add(.20).log()
        conditional=project(ix,(noise-noise.mean())[:,None],1.2)
        ratio=(.20*((today[None]-ix)@conditional)).clamp(-.35,.35).exp()
        changed=(changed-w@changed)*ratio+w@changed
    target=(m+s*changed.clamp(-5.,5.)).clamp_min(0.)
    native,i=a.T.sort(1)
    values,ids=torch.cat((a,target)).T.sort(1)
    mass=torch.cat((.6*p,.4*w))[ids]
    moved=torch.lerp(native,barycentric_quantiles(values,mass,p[i]),.8)
    return a.T.new_empty(a.T.shape).scatter(1,i,moved.clamp_min(0.)).T


def isotonic(values,weights):
    # Weighted max-min formula for projection onto the monotone cone.
    cumulative=torch.nn.functional.pad(weights.cumsum(-1),(1,0))
    integral=torch.nn.functional.pad((weights*values).cumsum(-1),(1,0))
    contained=(integral[:,None,1:]-integral[:,:-1,None])
    mass=cumulative[:,None,1:]-cumulative[:,:-1,None]
    center=contained/mass.clamp_min(1.e-12)
    j=torch.arange(values.shape[-1],device=values.device)
    lower=j[:,None,None]<=j[None,:,None]
    upper=j[None,:,None]<=j[None,None,:]
    interval=center[:, :, None, :].masked_fill(~upper[None],float("inf")).amin(-1)
    return interval.masked_fill(~lower[:,:,0][None],float("-inf")).amax(1).clamp_min(0.)


def null_transfer(item,bank,mode):
    a,p,y,m,s,state,innov=item
    neutral=innov.new_tensor((0.,0.,1.,0.,0.,1.))
    reference=(a,p,y,m,s,state,neutral)
    arm="shuffled" if mode=="anchor_shuffle" else "innovation"
    moved=correction(item,bank,arm)
    without=correction(reference,bank,arm)
    v,i=a.T.sort(1)
    difference=(moved-without).T.gather(1,i)
    if mode=="anchor_mean":
        difference=(difference*p[i]).sum(1,keepdim=True).expand_as(difference)
    if mode=="anchor_shape":
        difference=difference-(difference*p[i]).sum(1,keepdim=True)
    if mode=="anchor_hybrid":
        v=torch.lerp(v,without.T.gather(1,i),.5)
    value=isotonic(v+difference,p[i])
    return a.T.new_empty(a.T.shape).scatter(1,i,value).T


def conserved_transfer(item,bank,mode):
    from audit_counterfactual_tree import balance_rect
    a,p,y,m,s,state,observed=item
    states,innovations,errors=bank
    step=states.std(0,unbiased=False).clamp_min(.025)
    distance=((states-state)/step).square().mean(1).clamp_max(25.)
    root=.5*(-.5*distance).softmax(0)+.5/len(states)
    prior=correction(item,bank,"state")
    if mode=="conserved_prior":
        return prior,p
    tomorrow=(prior-m)/s
    cost=(errors[:,None,:]-tomorrow[None,:,:]).square().mean(2)
    if mode=="conserved_shuffle":
        innovations=innovations.roll(len(innovations)//2,0)
    if mode=="conserved_time":
        cost=(errors.roll(errors.shape[1]//2,1)[:,None,:]-tomorrow[None,:,:]).square().mean(2)
    if mode=="conserved_unbalanced":
        conditional=(-.75*cost+p.log()).softmax(1)
    else:
        joint=balance_rect(-.75*cost+root.log()[:,None]+p.log(),root,p)
        conditional=joint/root[:,None]
        torch.testing.assert_close(root@conditional,p,rtol=1.e-6,atol=1.e-8)
    scale=innovations.std(0,unbiased=False).clamp_min(.22)
    dist=((innovations-observed)/scale).square().mean(1)
    evidence=(root.log()-.65*dist).softmax(0)
    confidence=.65*dist.min().div(-6.).exp() if mode=="conserved_guard" else .65
    weight=root.lerp(evidence,confidence)@conditional
    delta=weight@prior-p@prior
    if mode=="conserved_mean":
        return (prior+delta).clamp_min(0.),p
    if mode=="conserved_shape":
        return rectify(prior,p@prior,weight,-delta),weight
    return prior,weight


def conditional_geometry(item,bank,mode):
    states,u,residual=bank
    observed=item[-1]
    if mode=="canonical_shuffled":
        residual=residual.roll(len(residual)//2,0)
    loc=lambda z:torch.stack(tuple(chunk.mean(1) for chunk in z.tensor_split(3,dim=1)),1)
    target=torch.cat((loc(residual),loc(residual.abs())),1) if mode!="canonical_center" else loc(residual)
    us=u-u.mean(0)
    rs=target-target.mean(0)
    def whiten(x):
        cov=x.T@x/len(x)
        diagonal=cov.diagonal().mean().clamp_min(1.e-5)
        eigen,vec=torch.linalg.eigh(cov)
        return (vec*(eigen+.2*diagonal).rsqrt())@vec.T
    u_metric=whiten(us)
    a=us@u_metric
    b=rs@whiten(rs)
    cross=a.T@b/len(a)
    left,singular,_=torch.linalg.svd(cross,full_matrices=False)
    null=torch.stack([torch.linalg.svdvals(a.T@b.roll(j,0)/len(a))
                       for j in range(2,len(a)-1)])
    critical=null.median(0).values
    strength=singular if mode=="canonical_no_null" else (singular-critical).clamp_min(0.)
    response=(((u-observed)@u_metric)@left).square()
    difference=(response*strength.square()).sum(1)/len(strength) if len(strength) else response.sum(1)
    limit=.25+strength.square().sum()
    distance=difference/limit
    return correction(item,bank,"innovation",evidence_distance=distance)


def separate_transfer(item,bank,mode):
    a,p,y,m,s,state,observed=item
    static=correction(item,bank,"state")
    rev=correction(item,bank,"shuffled" if mode=="partition_shuffle" else "innovation")
    empirical_weight=bank[1].std(0,unbiased=False).clamp_min(.22)
    signed=(observed-bank[1].median(0).values)/empirical_weight
    dynamicity=(signed[[0,3]].abs().mean()/2.5).clamp(0.,1.)
    if mode=="partition_location":
        return rectify(static,p@rev,p,p@rev-p@static)
    if mode=="partition":
        return rectify(rev,p@static,p,p@static-p@rev)
    if mode=="partition_shape":
        return rectify(rev,p@a,p,p@a-p@rev)
    if mode=="partition_conditioned":
        fixed=(p@static).lerp(p@rev,dynamicity)
        return rectify(rev,fixed,p,fixed-p@rev)
    return rectify(rev,p@static,p,p@static-p@rev)


def run(dataset,seed,device,geometry,anchor,conserved,canonical,partition):
    fit,later=load_pair(dataset)
    full=create_history(dataset,"cpu",0,CHART,"timepre")
    c,h=fit.context,fit.horizon
    end=min(full.data.shape[-1],min(full.test_origins))
    dates=sorted(set(validation_context(fit).test_origins+fit.test_origins))
    assert fit.start==full.start and int(fit.archive[-1])+h<=min(dates)
    assert max(dates)+h<=min(later.test_origins)
    ctx=create_history(dataset,device,SPLITS[dataset],CHART,"timepre")
    cuts={"later":later.test_origins,"fresh":list(range(max(later.test_origins)+h,end-h+1,h))}
    base=create_model(len(fit.scale),h,CHART).to(device).eval()
    base.configure_transport("archive-translate")
    ckpt=ROOT/f"{CHART}-{dataset}-{seed}-offset-{SPLITS[dataset]}-timepre-rule-archive-translate.pt"
    if not ckpt.exists():
        ckpt=ROOT/f"archive-deletion-{dataset}-{seed}-untreated.pt"
    base.load_state_dict(torch.load(ckpt,weights_only=True,map_location=device))
    model=ChartForecaster(base,"linear",16).eval()
    table={}
    for i in sorted(set(dates).union(*cuts.values())):
        block=full.data[:,i-c:i+h].to(device)
        observed=block[:,:c]
        normalized=(observed[None]-ctx.center[:,None])/ctx.scale[:,None]
        paths,p=model.source(normalized,torch.tensor([i],device=device),ctx)
        aggregate=paths.sum(0,dtype=torch.float64)/ctx.level
        m,s=moments(aggregate,p)
        state=chart_state(aggregate,p,observed[:,-h:].sum(0,dtype=torch.float64)/ctx.level)
        iv=past_innovation(model,normalized,observed,i,ctx)
        y=block[:,c:].sum(0,dtype=torch.float64)/ctx.level
        table[i]=aggregate,p,y,m,s,state,iv
    archive=[table[i] for i in dates]
    bank=(torch.stack([k[5] for k in archive]),torch.stack([k[6] for k in archive]),
          torch.stack([((k[2]-k[3])/k[4]).clamp(-5.,5.) for k in archive]))
    variants=("native","state","innovation","orthogonal","shuffled","time_scrambled",
              "unadjusted","variance") if geometry else ARMS
    if anchor:
        variants=("native","state","innovation","anchor","anchor_shuffle","anchor_mean",
                  "anchor_shape","anchor_hybrid")
    if conserved:
        variants=("native","state","innovation","conserved_prior","conserved",
                  "conserved_shuffle","conserved_time","conserved_unbalanced",
                  "conserved_mean","conserved_shape","conserved_guard")
    if canonical:
        variants=("native","state","innovation","canonical","canonical_no_null",
                  "canonical_shuffled","canonical_center")
    if partition:
        variants=("native","state","innovation","partition","partition_location",
                  "partition_shape","partition_conditioned","partition_shuffle")
    out={}
    for cut,origins in cuts.items():
        rows=[]
        for i in origins:
            item=table[i]
            a,p,y,*_=item
            scores={}
            for arm in variants:
                output=p
                if arm=="native":
                    sample=a
                elif partition and arm.startswith("partition"):
                    sample=separate_transfer(item,bank,arm)
                elif canonical and arm.startswith("canonical"):
                    sample=conditional_geometry(item,bank,arm)
                elif conserved and arm.startswith("conserved"):
                    sample,output=conserved_transfer(item,bank,arm)
                elif anchor and arm.startswith("anchor"):
                    sample=null_transfer(item,bank,arm)
                elif geometry and arm not in ("state","innovation"):
                    sample=orthogonal_transfer(item,bank,arm)
                else:
                    sample=correction(item,bank,arm)
                scores[arm]=float(weighted_crps(sample[None,None],y[None,None],output[None]))
            rows.append(dict(origin=i,innovation=item[-1].tolist(),scores=scores))
        base_score=fmean(k["scores"]["native"] for k in rows)
        out[cut]=dict(rows=rows,gain={arm:100.*(1.-fmean(r["scores"][arm] for r in rows)/base_score)
                                     for arm in variants})
    stem="archive-orthogonal-innovation-transport" if geometry else "archive-observed-innovation-transport"
    if anchor:
        stem="archive-null-anchored-innovation"
    if conserved:
        stem="archive-conserved-innovation"
    if canonical:
        stem="archive-canonical-innovation"
    if partition:
        stem="archive-partitioned-innovation"
    (ROOT/f"{stem}-{dataset}-{seed}.json").write_text(
        json.dumps(dict(calibration=dates,cuts=out),indent=2)+"\n")
    print(dataset,seed,{c:r["gain"] for c,r in out.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=tuple(SPLITS))
    parser.add_argument("--seed",type=int,default=8011)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--geometry",action="store_true")
    parser.add_argument("--anchor",action="store_true")
    parser.add_argument("--conserved",action="store_true")
    parser.add_argument("--canonical",action="store_true")
    parser.add_argument("--partition",action="store_true")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
