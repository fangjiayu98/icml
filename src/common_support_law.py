"""Bilateral transport of innovations with a positive common-support operator."""
import torch

from identifiable_innovation_law import tangent_filter
from fragment_innovation_law import uniform_assignment
from replay_posterior_law import ReplayPosteriorLaw


def symmetric_sqrt(matrix):
    value, axes=torch.linalg.eigh((matrix+matrix.transpose(-1,-2))*.5)
    return (axes*value.clamp(0.,1.).sqrt()[...,None,:])@axes.transpose(-1,-2)


def reduced_filter(path):
    dictionary,dual=tangent_filter(path)
    q,r=torch.linalg.qr(dictionary,mode='reduced')
    matrix=r@(dual@q)
    return q,(matrix+matrix.transpose(-1,-2))*.5


def common_support(receiver,donors):
    # The positive product is calculated in the receiver's small orthonormal
    # frame. Each generalized principal angle acts on the displacement between
    # the source innovation and the nominal particle.
    q,receiver_filter=reduced_filter(receiver)
    r,source_filter=reduced_filter(donors)
    cross=q.transpose(-1,-2)[:,None]@r
    receiver_root=symmetric_sqrt(receiver_filter)[:,None]
    support=receiver_root@cross@source_filter@cross.transpose(-1,-2)@receiver_root
    return q,symmetric_sqrt(support)


class CommonSupportLaw(ReplayPosteriorLaw):
    def transport_filter(self,receiver,donors):
        return common_support(receiver,donors)

    def combine_latent(self,reference,donor,p,query,old,origins,context):
        w=context.weights
        query_panel=(query*w[None,:,None]).sum(1)
        donor_panel=(old*w[None,None,:,None]).sum(2)
        q,operator=self.transport_filter(query_panel,donor_panel)
        score=lambda paths:(paths*w[None,None,:,None]).mean((-1,-2))
        index=score(reference).argsort(dim=1,stable=True)
        sorted_reference=reference.gather(1,index[...,None,None].expand_as(reference))
        ranking=score(donor).argsort(dim=1,stable=True)
        assignment=uniform_assignment(p,ranking)
        native=sorted_reference@q[:,None]
        source=donor@q[:,None]
        shifted=torch.einsum('bki,bicd->bkcd',assignment,source@operator)
        total=torch.einsum('bki,bide->bkde',assignment,operator)
        update=(shifted-native@total)@q.transpose(-1,-2)[:,None]
        particles=sorted_reference+update
        return particles.gather(1,index.argsort(dim=1)[...,None,None].expand_as(particles))

