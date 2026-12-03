"""The exact fixed-mass Wasserstein projection on a row of sorted atoms."""
import torch


def barycentric_quantiles(values,weights,source_weights):
    ends=weights.cumsum(1)
    integrals=(weights*values).cumsum(1)
    prefixes=source_weights.cumsum(1).clamp(0.,1.)
    index=torch.searchsorted(ends.contiguous(),prefixes.contiguous(),right=False)
    index=index.clamp_max(ends.shape[1]-1)
    left=torch.cat((torch.zeros_like(ends[:,:1]),ends[:,:-1]),dim=1)
    integral_left=torch.cat((torch.zeros_like(integrals[:,:1]),integrals[:,:-1]),dim=1)
    area=integral_left.gather(1,index)+(prefixes-left.gather(1,index))*values.gather(1,index)
    return torch.cat((area[:,:1],area.diff(dim=1)),dim=1)/source_weights


def self_test():
    rng=torch.Generator().manual_seed(7273)
    for _ in range(100):
        rows,old,new=7,8,19
        x=torch.rand(rows,new,generator=rng,dtype=torch.float64).sort(dim=1).values
        p=torch.rand(rows,new,generator=rng,dtype=x.dtype)
        q=torch.rand(rows,old,generator=rng,dtype=x.dtype)
        p=p/p.sum(1,keepdim=True)
        q=q/q.sum(1,keepdim=True)
        x=x.requires_grad_()
        out=barycentric_quantiles(x,p,q)
        po,qo=p.cumsum(1),q.cumsum(1)
        pl,ql=po-p,qo-q
        cross=(torch.minimum(po[:,:,None],qo[:,None,:])-
               torch.maximum(pl[:,:,None],ql[:,None,:])).clamp_min(0.)
        exact=torch.einsum("rij,ri->rj",cross,x)/q
        torch.testing.assert_close(out,exact,atol=1.e-9,rtol=1.e-8)
        torch.testing.assert_close((out*q).sum(1),(x*p).sum(1),atol=1.e-10,rtol=1.e-8)
        assert (out.diff(dim=1)>=-1.e-7).all()
        grad,=torch.autograd.grad(out.square().sum(),x)
        assert grad.isfinite().all()
    print("700 randomly weighted rows matched exact bin intersections, monotonicity and means")


if __name__=="__main__":
    self_test()
