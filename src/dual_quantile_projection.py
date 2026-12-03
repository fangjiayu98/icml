"""Mean-constrained CRPS compression of a positive predictive law."""
import torch


def mean_constrained_knots(values, source_mass, atom_mass, grids=257):
    values = values.T.contiguous()
    mean = values @ source_mass
    width = ((values-mean[:,None]).square() @ source_mass).clamp_min(1.e-14).sqrt()
    bandwidth = (.09*width).clamp_min(.01*width.mean().clamp_min(.001))
    rank = atom_mass.cumsum(0)-.5*atom_mass
    upper = values.amax(1)+12.*bandwidth
    with torch.no_grad():
        grid = upper[:,None]*torch.linspace(0.,1.,grids,dtype=values.dtype,device=values.device)
        cdf = (((grid[:,:,None]-values[:,None,:])/bandwidth[:,None,None]).sigmoid()
               @ source_mass).contiguous()
        def inverse(level):
            idx = torch.searchsorted(cdf,level.contiguous()).clamp(1,grids-1)
            lo,hi = idx-1,idx
            a,b = cdf.gather(1,lo),cdf.gather(1,hi)
            x,y = grid.gather(1,lo),grid.gather(1,hi)
            frac = ((level-a)/(b-a).clamp_min(1.e-14)).clamp(0.,1.)
            return torch.lerp(x,y,frac)
        low,high = -torch.ones_like(mean), torch.ones_like(mean)
        for _ in range(30):
            update = .5*(low+high)
            roots = inverse(rank[None]+update[:,None])
            low = torch.where(roots@atom_mass < mean,update,low)
            high = torch.where(roots@atom_mass >= mean,update,high)
        root = inverse(rank[None]+.5*(low+high)[:,None])
        # The exact constraint also holds at numerically saturated roots.
        root = root*(mean/(root@atom_mass).clamp_min(1.e-14))[:,None]
        root = torch.where(mean[:,None]>1.e-14,root,torch.zeros_like(root))
        active = (root>1.e-14)&(root<upper[:,None])
    sigma = ((root[:,:,None]-values[:,None])/bandwidth[:,None,None]).sigmoid()
    density = ((sigma*(1.-sigma) @ source_mass)/bandwidth[:,None]).detach().clamp_min(1.e-8)
    inverse_density = active/density
    slope = (rank[None]-sigma @ source_mass)
    differential = (slope-slope.detach())*inverse_density
    constraint = mean-root @ atom_mass
    common = ((constraint-constraint.detach()-differential @ atom_mass)
              /(inverse_density @ atom_mass).detach().clamp_min(1.e-12))
    return root + differential + common[:,None]*inverse_density


if __name__ == "__main__":
    torch.manual_seed(31)
    for sparse in (False,True):
        z = torch.rand(27,8,dtype=torch.float64)
        if sparse:
            z[:,0] = 0.
            z[z<.65]=0.
        z.requires_grad_()
        w = torch.rand(len(z),dtype=z.dtype)
        w /= w.sum()
        p = torch.ones(16,dtype=z.dtype)/16
        out = mean_constrained_knots(z,w,p)
        torch.testing.assert_close(out@p,w@z,atol=3.e-8,rtol=1.e-7)
        assert (out.diff(dim=1)>=0.).all()
        assert (out>=0.).all()
        out.square().sum().backward()
        assert torch.isfinite(z.grad).all()
    print("Mean, ordering, nonnegativity and gradients verified.")
