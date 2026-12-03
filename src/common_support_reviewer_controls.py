"""Equal-budget controls requested by the common-support review."""
import torch

from common_support_law import (
    CommonSupportLaw,
    common_support,
    reduced_filter,
    symmetric_sqrt,
)
from fragment_innovation_law import uniform_assignment


class ReviewerControlLaw(CommonSupportLaw):
    """Controls that match transport energy or preserve operator spectrum."""

    def __init__(self, channels, horizon, chart, arm):
        super().__init__(channels, horizon, chart, arm)
        self.control = arm
        generator = torch.Generator().manual_seed(734921)
        rotation = torch.linalg.qr(torch.randn(6, 6, generator=generator)).Q
        self.register_buffer("review_rotation", rotation)

    def transport_filter(self, receiver, donors):
        q, actual = common_support(receiver, donors)
        width = actual.size(-1)
        energy = actual.square().sum((-1, -2)).sqrt()

        if self.control == "energy_isotropic":
            identity = torch.eye(width, device=actual.device, dtype=actual.dtype)
            return q, (energy / width**0.5)[..., None, None] * identity

        if self.control == "energy_query":
            _, query_filter = reduced_filter(receiver)
            query_root = symmetric_sqrt(query_filter)
            query_energy = query_root.square().sum((-1, -2)).sqrt()
            scale = energy / query_energy[:, None].clamp_min(1.e-8)
            return q, query_root[:, None] * scale[..., None, None]

        if self.control == "spectrum_rotated":
            rotation = self.review_rotation.to(actual)
            return q, rotation @ actual @ rotation.T

        if self.control == "square_overlap":
            q, query_filter = reduced_filter(receiver)
            donor_frame, donor_filter = reduced_filter(donors)
            cross = q.transpose(-1, -2)[:, None] @ donor_frame
            query_root = symmetric_sqrt(query_filter)[:, None]
            overlap = query_root @ cross @ donor_filter @ cross.transpose(-1, -2) @ query_root
            return q, (overlap + overlap.transpose(-1, -2)) * 0.5

        if self.control == "donor_only":
            q, _ = reduced_filter(receiver)
            donor_frame, donor_filter = reduced_filter(donors)
            cross = q.transpose(-1, -2)[:, None] @ donor_frame
            overlap = cross @ donor_filter @ cross.transpose(-1, -2)
            return q, symmetric_sqrt(overlap)

        return super().transport_filter(receiver, donors)

    def combine_latent(self, reference, donor, p, query, old, origins, context):
        if self.control != "direct_analog":
            return super().combine_latent(reference, donor, p, query, old, origins, context)

        weights = context.weights
        score = lambda paths: (paths * weights[None, None, :, None]).mean((-1, -2))
        reference_order = score(reference).argsort(dim=1, stable=True)
        donor_order = score(donor).argsort(dim=1, stable=True)
        assignment = uniform_assignment(p, donor_order)
        particles = torch.einsum("bki,bicd->bkcd", assignment, donor)
        inverse = reference_order.argsort(dim=1)[..., None, None].expand_as(particles)
        return particles.gather(1, inverse)

