"""Direct conditional path law with independent endpoint and bridge coordinates."""
import math
from types import SimpleNamespace

import torch
from torch import nn


def normal_scores(d,seed):
    u=torch.quasirandom.SobolEngine(d,scramble=True,seed=seed).draw(8,dtype=torch.float64)
    z=torch.erfinv(2.*u.clamp(1.e-4,1.-1.e-4)-1.)*math.sqrt(2.)
    z=torch.cat((z,-z),0)
    return z/z.square().mean(0,keepdim=True).sqrt()


def orthogonal_columns(x):
    q,r=torch.linalg.qr(x,mode='reduced')
    sign=r.diagonal(dim1=-2,dim2=-1).sign()
    return q*sign.unsqueeze(-2)*math.sqrt(x.shape[-2])


def scenario_coordinates(h,arm):
    noise=normal_scores(4*(h+1),73620).reshape(16,4,h+1)
    terminal=orthogonal_columns(noise[...,-1])
    series=noise[...,:-1]
    progress=(torch.arange(h,dtype=series.dtype)+1.)/h
    integrated=series.cumsum(-1)/math.sqrt(h)
    if arm=='boundary_bridge':
        series=integrated-progress*integrated[...,-1:]
    elif arm=='boundary_walk':
        series=integrated
    intermediate=series[...,:-1].permute(2,0,1)
    # Identical terminal and interior second moments in all three controls.
    intermediate=intermediate-terminal@(terminal.T@intermediate)/len(terminal)
    intermediate=orthogonal_columns(intermediate).permute(1,2,0)
    interior=torch.nn.functional.pad(intermediate,(0,1))
    interior=interior*(progress*(1.-progress)).sqrt()
    return interior.float(),terminal.float()


class BoundaryPathLaw(nn.Module):
    def __init__(self,channels,horizon,chart,arm):
        super().__init__()
        self.horizon=horizon
        self.chart=chart
        self.arm=arm
        self.spectral_frame=SimpleNamespace(bind_geometry=lambda _:None)
        width=24
        self.channel=nn.Embedding(channels,4)
        self.encoder=nn.Sequential(nn.Conv1d(8,width,5,padding=2),nn.SiLU(),
                                   nn.Conv1d(width,width,3,padding=1),nn.SiLU())
        self.transition=nn.Sequential(nn.Linear(2*width+3,32),nn.SiLU(),nn.Linear(32,8))
        nn.init.zeros_(self.transition[-1].weight)
        nn.init.zeros_(self.transition[-1].bias)
        interior,terminal=scenario_coordinates(horizon,arm)
        self.register_buffer('interior',interior)
        self.register_buffer('terminal',terminal)

    def configure_transport(self,rule):
        self.transport_rule=rule

    def forward(self,x,origins,context):
        trajectory,uniform=self.coordinates(x,context)
        physical=trajectory*context.scale[None,:,None,None]+context.center[None,:,None,None]
        return physical.clamp_min(0.),uniform

    def coordinates(self,x,context,return_fields=False):
        if context.observation_mask is not None:
            x=x*context.observation_mask
        x=x[...,-self.horizon:]
        d=torch.nn.functional.pad(x.diff(dim=-1),(1,0))
        endpoint=x[...,-1:]
        average=x.mean(-1,keepdim=True)
        v=(x-average).square().mean(-1,keepdim=True)
        rough=d.square().mean(-1,keepdim=True)
        identity=self.channel.weight[None,:,:,None].expand(len(x),-1,-1,self.horizon)
        local=torch.stack((x,x-average,x-endpoint,d),-2).clamp(-12.,12.)
        data=torch.cat((local,identity),-2)
        emb=self.encoder(data.flatten(0,1)).unflatten(0,x.shape[:2])
        panel=(emb*context.weights[None,:,None,None]).sum(1)
        progress=(torch.arange(self.horizon,device=x.device,dtype=x.dtype)+1.)/self.horizon
        time=torch.stack((progress,(2.*torch.pi*progress).cos(),(2.*torch.pi*progress).sin()),-2)
        state=torch.cat((emb,panel[:,None].expand_as(emb),time.expand(*x.shape[:2],-1,-1)),-2)
        raw=self.transition(state.transpose(-1,-2))
        center_logit,trend,modulation,bridge_global,bridge_local,end_diff,persistence,skew=raw.unbind(-1)
        smooth=(1.2-4.*rough/(v+.02)).clamp(-2.,2.)
        mix=(smooth+center_logit).sigmoid()
        restorer=(persistence+.0).sigmoid()
        baseline=torch.lerp(torch.lerp(x,average,.35*(1.-restorer)),endpoint,mix)
        change=(.015+v+rough).sqrt().clamp_max(4.)
        deterministic=baseline+change*.9*trend.tanh()
        global_factor=(.8*bridge_global.tanh()).exp()
        local_factor=.35+.4*bridge_local.sigmoid()
        variation=change*(.12+.35*(end_diff+.3).sigmoid())
        terminal_scale=(.7*modulation[...,-1:].tanh()).exp()
        load=self.channel.weight[:,:3].tanh()
        load=load/load.norm(dim=-1,keepdim=True).clamp_min(1.e-6)
        local=torch.einsum('cd,kdh->ckh',load,self.interior[:,1:])
        terminal_local=torch.einsum('cd,kd->ck',load,self.terminal[:,1:])
        common=self.interior[:,0]
        terminal_common=self.terminal[:,0]
        interior_noise=global_factor[:,:,None,:]*common[None,None]+local_factor[:,:,None,:]*local[None]
        terminal_noise=(global_factor[:,:,-1,None]*terminal_common[None,None]
                        +local_factor[:,:,-1,None]*terminal_local[None])
        noise=interior_noise+terminal_scale[:,:,None,:]*terminal_noise[...,None]*progress
        if return_fields:
            return deterministic,variation,noise,skew
        a=(noise.square()-noise.square().mean(2,keepdim=True))
        trajectory=deterministic[:,:,None]+variation[:,:,None]*(noise+.25*skew[:,:,None].tanh()*a)
        uniform=torch.full((len(x),16),1./16.,device=x.device,dtype=x.dtype)
        return trajectory,uniform

