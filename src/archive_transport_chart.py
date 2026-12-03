"""Use a common finite-dimensional displacement chart in retrieval and decoding."""

import torch


def displacement_basis(reference):
    t=torch.linspace(-1.,1.,reference.shape[-1],device=reference.device,dtype=reference.dtype)
    modes=torch.stack((torch.ones_like(t),t,.5*(3.*t.square()-1.)),dim=-1)
    return torch.linalg.qr(modes).Q


def projected(values, visible=None):
    basis=displacement_basis(values)
    if visible is None:
        return (values@basis)@basis.T
    basis=basis*visible[...,None]
    gram=basis.transpose(-1,-2)@basis
    regularizer=1.e-5*torch.eye(gram.shape[-1],device=gram.device,dtype=gram.dtype)
    dual=torch.linalg.solve(gram+regularizer,basis.transpose(-1,-2))
    coefficients=torch.einsum("bknh,ndh->bknd",values,dual)
    return torch.einsum("bknd,nhd->bknh",coefficients,basis)


def quotient_difference(difference, visible):
    return difference-.30*projected(difference,visible)


def transport_in_chart(displacement):
    return .70*displacement+.30*projected(displacement)
