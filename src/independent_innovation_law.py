"""An end-to-end conditional generator in causal innovation coordinates."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'rank-shape-strict-context'))
from strict import spec,streamed,CHART
from replay_locked_rank_forecast import pair_scores
from transition_transport import evaluate
import innovation_transport as benchmark


def encode_innovations(path,endpoint,level,memory,scale):
    previous=torch.cat((endpoint[...,None],path[..., :-1]),-1)
    return (path-memory*previous-(1.-memory)*level)/scale


def decode_innovations(shock,endpoint,level,memory,scale):
    value=endpoint
    paths=[]
    for a,b,c,e in zip(level.unbind(-1),memory.unbind(-1),scale.unbind(-1),shock.unbind(-1),strict=True):
        value=b*value+(1.-b)*a+c*e
        paths.append(value)
    return torch.stack(paths,-1)


class CausalInnovationLaw(nn.Module):
    def __init__(self,channels,horizon,chart,arm):
        super().__init__()
        self.chart=chart
        self.horizon=horizon
        self.arm=arm
        self.spectral_frame=SimpleNamespace(bind_geometry=lambda _:None)
        hidden=40
        self.channel=nn.Embedding(channels,6)
        self.state=nn.Sequential(nn.Linear(horizon*2+6,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.transition=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Linear(hidden,horizon*4))
        self.metric=nn.Sequential(nn.Linear(2*hidden+2,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(self.transition[-1].weight)
        nn.init.zeros_(self.transition[-1].bias)
        nn.init.zeros_(self.metric[-1].weight)
        nn.init.zeros_(self.metric[-1].bias)

    def configure_transport(self,rule):
        self.transport_rule=rule

    def candidates(self,observed,origins,context):
        h=self.horizon
        history=context.archive
        if history.numel()==0:
            past=observed[:,None].expand(-1,16,-1,-1)
            cost=observed.new_zeros((len(observed),16))
            return past,past,cost,cost,torch.ones_like(cost,dtype=torch.bool)
        lag=(origins[:,None]-history[None]-h)
        eligible=lag>=getattr(context,"archive_delay",0)
        if context.same_phase:
            eligible=eligible & ((origins[:,None]-history[None]).remainder(h)==0)
        panel=(observed*context.weights[None,:,None]).sum(1)
        reference=context.archive_panel[:,0]
        displacement=panel[:,None]-reference[None]
        amplitude=displacement.square().mean(-1)
        aligned=(displacement-displacement.mean(-1,keepdim=True)).square().mean(-1)
        nearest=(.65*amplitude+.35*aligned+.008*(lag.clamp_min(0)/h).log1p())
        count=min(16,len(history))
        ranked=nearest.masked_fill(~eligible,torch.inf).argsort(dim=-1,stable=True)[:,:count]
        if count<16:
            ranked=ranked[:,torch.arange(16,device=observed.device)%count]
        valid=eligible.gather(1,ranked)
        active=valid.any(1,keepdim=True)
        replacement=ranked[:,:1].expand_as(ranked)
        ranked=torch.where(valid,ranked,replacement)
        date=torch.where(active,history[ranked],origins[:,None]-h)
        assert bool((date+h<=origins[:,None]).all())
        half=torch.arange(h,device=observed.device)[None,None,:]
        raw=context.normalized.T
        past=raw[(date[...,None]-h+half).clamp_min(0)].transpose(-1,-2)
        future=raw[(date[...,None]+half).clamp_min(0)].transpose(-1,-2)
        past=torch.where(active[...,None,None],past,observed[:,None])
        future=torch.where(active[...,None,None],future,observed[:,None])
        cost=nearest.gather(1,ranked).masked_fill(~active,0.)
        age=(lag.gather(1,ranked).clamp_min(0)/h).log1p()
        return past,future,cost,age,torch.where(active,valid,torch.ones_like(valid))

    def parameters_for(self,x,context):
        b,j,c,h=x.shape
        delta=torch.nn.functional.pad(x.diff(dim=-1),(1,0))
        identity=self.channel.weight[None,None].expand(b,j,c,-1)
        features=torch.cat((x.clamp(-12.,12.),delta.clamp(-8.,8.),identity),-1)
        local=self.state(features)
        global_state=(local*context.weights[None,None,:,None]).sum(2)
        joined=torch.cat((local,global_state[:,:,None].expand_as(local)),-1)
        shape,residual,raw_memory,log_sigma=self.transition(joined).unflatten(-1,(4,h)).unbind(-2)
        endpoint=x[..., -1]
        path_variance=(x-x.mean(-1,keepdim=True)).square().mean(-1)
        roughness=delta.square().mean(-1)
        ratio=roughness/(path_variance+.02)
        intro=(1.15-4.0*ratio).clamp(-2.,2.)
        mix=(intro[...,None]+shape).sigmoid()
        center=torch.lerp(x,endpoint[...,None],mix)
        center=center+.5*(.05+path_variance).sqrt()[...,None]*residual.tanh()
        dynamic=(.93*(raw_memory-1.7).sigmoid())
        scale=(.65*log_sigma.tanh()).exp()
        return endpoint,center,dynamic,scale,global_state

    def forward(self,x,origins,context):
        if context.observation_mask is not None:
            x=x*context.observation_mask
        observed=x[..., -self.horizon:]
        archive,future,cost,age,active=self.candidates(observed,origins,context)
        all_states=torch.cat((observed[:,None],archive),1)
        endpoint,center,dynamic,scale,latent=self.parameters_for(all_states,context)
        if self.arm=="innovation_memoryless":
            dynamic=0.*dynamic
        if self.arm=="innovation_shared_response":
            dynamic=dynamic[:,:1].expand_as(dynamic)
            scale=scale[:,:1].expand_as(scale)
        e=encode_innovations(future,endpoint[:,1:],center[:,1:],dynamic[:,1:],scale[:,1:])
        result=decode_innovations(e,endpoint[:,:1],center[:,:1],dynamic[:,:1],scale[:,:1])
        morphology=torch.cat((latent[:,:1].expand_as(latent[:,1:]),latent[:,1:],
                              cost[...,None],age[...,None]),-1)
        logits=-3.*cost-.05*age+1.5*self.metric(morphology).squeeze(-1).tanh()
        probability=logits.masked_fill(~active,-torch.inf).softmax(1)
        physical=(result*context.scale[None,None,:,None]+context.center[None,None,:,None]).clamp_min(0.)
        return physical.transpose(1,2),probability


def fit(dataset,seed,arm,epochs):
    def create(channels,horizon,chart):
        return CausalInnovationLaw(channels,horizon,chart,arm)
    with patch.object(benchmark,'create_model',create),patch.object(benchmark,'timepre_protocol',side_effect=spec), \
            patch('extended_transport_protocol.load_data',side_effect=streamed):
        model,ctx,selected,validation=benchmark.train(
            dataset,seed,0,CHART,epochs,microbatch=2,observation='timepre',
            device='cuda',transport_rule='archive-translate',ablation='calendar')
    model.eval()
    meter=[]
    with torch.inference_mode():
        for origin,block in zip(ctx.test_origins,ctx.blocks,strict=True):
            x=(block[None,:,:ctx.context]-ctx.center[:,None])/ctx.scale[:,None]
            distribution,p=model(x,torch.as_tensor([origin],device=ctx.device),ctx)
            assert distribution.shape[2]==16 and torch.isfinite(distribution).all()
            meter.append(pair_scores(distribution,block[:,ctx.context:],p.double(),ctx.scale,ctx.level))
        report=evaluate(model,ctx,seed,np.arange(1,20)/20.,1000)
    norm=float(ctx.blocks[:,:,ctx.context:].sum(1,dtype=torch.double).abs().mean()/ctx.level)
    result={'selected_epoch':selected,'validation':validation,'budgets':epochs,
            'params':sum(x.numel() for x in model.parameters()),
            'exact':float(np.mean([r[0] for r in meter])/norm),
            'marginal':float(np.mean([r[1] for r in meter])),
            'test_origins':ctx.test_origins,'per_origin_exact':[r[0] for r in meter],
            'official':report['iid1000']}
    output=HERE/'independent-innovation-law'
    output.mkdir(exist_ok=True)
    where=output/f'{dataset}-{arm}-{seed}'
    where.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},where.with_suffix('.pt'))
    print(dataset,seed,arm,result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('arm',choices=('innovation_flow','innovation_memoryless','innovation_shared_response'))
    p.add_argument('seed',type=int)
    p.add_argument('--epochs',type=int,default=12)
    args=p.parse_args()
    torch.set_num_threads(1)
    fit(args.dataset,args.seed,args.arm,args.epochs)

