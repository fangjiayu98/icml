"""Compress a weighted path law to a fixed number of equally weighted whole paths."""
import torch


def transport_budget(paths,weights,count):
    if len(weights)<=count:
        return paths,weights
    # A common ordering for the whole horizon avoids independent per-lead splicing.
    integrated=paths.double().sum(0).mean(-1)
    order=integrated.argsort(stable=True)
    mass=weights[order]
    right=mass.cumsum(0)
    left=right-mass
    grid=torch.arange(count+1,dtype=mass.dtype,device=mass.device)/count
    overlap=(torch.minimum(right[:,None],grid[None,1:])-
             torch.maximum(left[:,None],grid[None,:-1])).clamp_min(0.)
    projected=torch.einsum("ij,cih->cjh",overlap,paths[:,order].to(overlap.dtype))*count
    return projected,weights.new_full((count,),1./count)


def self_test():
    rng=torch.Generator().manual_seed(38571)
    all_rows=0
    for count in (3,7,16):
        for _ in range(30):
            destination=torch.rand((5,29,11),generator=rng,dtype=torch.float64)
            data=(torch.rand((29,),generator=rng,dtype=torch.float64)+.01).requires_grad_()
            p=data/data.sum()
            moved,q=transport_budget(destination,p,count)
            assert moved.shape==(5,count,11) and (moved>=0).all()
            torch.testing.assert_close((moved*q[None,:,None]).sum(1),
                                       (destination*p[None,:,None]).sum(1),
                                       rtol=1.e-9,atol=1.e-10)
            assert abs(q.sum()-1.)<1.e-12
            derivative,=torch.autograd.grad(moved.square().sum(),data)
            assert derivative.isfinite().all() and derivative.abs().sum()>0.
            all_rows+=1
    print(f"{all_rows} weighted path projections preserve means, normalization and gradients")

if __name__=="__main__":
    self_test()
