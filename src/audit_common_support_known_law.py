"""Test the fixed latent operator when the conditional disturbance law is known."""
import json
import math
from types import SimpleNamespace

import torch

from common_support_law import CommonSupportLaw
from common_support_validation import SupportControl
from independent_innovation_law import HERE


def prior_and_archive(horizon,seed,regime):
    rng=torch.Generator().manual_seed(seed)
    time=2.*math.pi*torch.arange(horizon,dtype=torch.float64)/horizon
    shared=time.sin()
    query_only=(3.*time).cos()
    donor_only=(5.*time).sin()
    other=(7.*time).cos()
    b,k,c=32,16,1
    history=(shared+.8*query_only).expand(b,c,horizon).clone()
    previous=(shared+.8*donor_only).expand(b,k,c,horizon).clone()
    if regime=="no_shared_dynamics":
        previous=(donor_only+.8*other).expand_as(previous).clone()
    grid=torch.linspace(-1.,1.,k,dtype=torch.double)
    base=.16*grid[None,:,None,None].expand(b,k,c,horizon)
    coeff=.7+.15*torch.randn((b,1,1,1),generator=rng,dtype=torch.double)
    valid_motion=coeff*(1.+.25*grid[None,:,None,None])*shared
    false_motion=.85*(1.+.25*grid[None,:,None,None])*(donor_only+query_only)
    historical=base+valid_motion+false_motion
    if regime=="shared_dynamics":
        expected=base+.65*valid_motion
    elif regime=="no_shared_dynamics":
        historical=base+false_motion
        expected=base
    else:
        expected=base-.65*valid_motion
    sample=torch.randint(0,k,(b,256,1,1),generator=rng).expand(-1,-1,c,horizon)
    future=expected.gather(1,sample)
    future=future+.10*torch.randn(future.shape,generator=rng,dtype=torch.double)
    return history,previous,base,historical,future


def metrics(forecast,y):
    first=(forecast[:,:,None]-y[:,None]).abs().mean()
    pair=(forecast[:,:,None]-forecast[:,None]).abs().mean()
    samples=forecast.flatten(2)
    truth=y.flatten(2)
    h=samples.shape[-1]
    es=(torch.cdist(samples,truth).mean()-.5*torch.cdist(samples,samples).mean())/math.sqrt(h)
    return {"crps":float(first-.5*pair),"energy":float(es)}


@torch.inference_mode()
def evaluate():
    result={}
    context=SimpleNamespace(weights=torch.ones(1,dtype=torch.double))
    for h in (24,30,42):
        variants={"full":CommonSupportLaw(1,h,None,"full")}
        variants.update({a:SupportControl(1,h,None,a) for a in ("query_only","isotropic","local_only")})
        result[h]={}
        for regime in ("shared_dynamics","no_shared_dynamics","reversed_future"):
            history,old,reference,donor,truth=prior_and_archive(h,7612+h,regime)
            probability=torch.full((len(history),16),1./16.,dtype=torch.double)
            result[h][regime]={}
            for arm,model in variants.items():
                law=model.combine_latent(reference,donor,probability,history,old,None,context)
                result[h][regime][arm]=metrics(law,truth)
            print(h,regime,result[h][regime],flush=True)
    (HERE/"common-support-known-law.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    evaluate()

