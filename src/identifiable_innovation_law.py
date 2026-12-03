"""Transport only innovation directions identifiable in both observed windows."""
import torch

from regularized_innovation_law import equal_mass_paths
from replay_posterior_law import ReplayPosteriorLaw


def tangent_filter(path):
    """Regularized projector onto the local span of temporal shifts."""
    n=path.shape[-1]
    z=path-path.mean(-1,keepdim=True)
    z=z/(z.square().mean(-1,keepdim=True)+1.e-5).sqrt()
    shift=max(1,n//12)
    dictionary=torch.stack((z, z.roll(shift,-1), z.roll(-shift,-1),
                            z.roll(2*shift,-1), z.roll(-2*shift,-1)),-1)
    increments=z.diff(dim=-1)
    rough=(increments.square().mean(-1)/2.).clamp(0.,2.)
    # An approximately recurrent window supports transfer of its slowly
    # evolving level as well as the observed shape modes.
    support=(1.-rough).clamp(0.,1.)
    constant=support[...,None,None]*torch.ones_like(dictionary[...,:1])
    dictionary=torch.cat((dictionary,constant),-1)/n**.5
    gram=dictionary.transpose(-1,-2)@dictionary
    regularizer=(.18+.55*rough)[...,None,None]
    eye=torch.eye(gram.shape[-1],device=path.device,dtype=path.dtype)
    return dictionary,torch.linalg.solve(gram+regularizer*eye,dictionary.transpose(-1,-2))


def project(innov,frame):
    dictionary,dual=frame
    return (innov@dual.transpose(-1,-2))@dictionary.transpose(-1,-2)


class IdentifiableInnovationLaw(ReplayPosteriorLaw):
    """Use principal-angle attenuation on the same path generator at every origin."""

    def combine_latent(self,reference,donor,p,query,old,origins,context):
        key=(reference*context.weights[None,None,:,None]).mean((-1,-2)).argsort(dim=1)
        order=key.argsort(dim=1)[:,:,None,None]
        reference_sorted=reference.gather(1,key[:,:,None,None].expand_as(reference))
        donor_coordinate=(donor*context.weights[None,None,:,None]).mean((-1,-2))
        source_panel=(old*context.weights[None,None,:,None]).sum(2)
        receiver_panel=(query*context.weights[None,:,None]).sum(1)
        source=project(donor,tangent_filter(source_panel))
        source=equal_mass_paths(source,p,donor_coordinate)
        receive_frame=tuple(v[:,None] for v in tangent_filter(receiver_panel))
        perturbation=project(source-reference_sorted,receive_frame)
        return (reference_sorted+perturbation).gather(1,order.expand_as(reference))

