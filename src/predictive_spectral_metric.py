"""Score historical continuations in a learned phase-difference spectrum."""
import torch
from torch import nn

from spectral_shape_geometry import SpectralFrame, transverse


class PhaseSpectrum:
    """Two blocks of DCT coefficients in aggregate and transverse directions."""

    def __init__(self, context, frame, transport=False):
        self.period = context.period
        self.length = context.spectral_geometry.length
        self.horizon = context.horizon
        _, basis, _ = frame
        units = context.scale
        normal = units / units.norm().clamp_min(1.e-8)
        self.projection = torch.cat((normal[:, None], transverse(basis.T, units).T), dim=1)
        time = (torch.arange(self.length, device=units.device, dtype=units.dtype) + .5) / self.length
        order = torch.arange(3, device=units.device, dtype=units.dtype)
        self.cosine = (torch.pi * time[:, None] * order).cos() / self.length**.5
        self.cosine[:, self.length:] = 0.
        # Project channels before materializing all causal historical windows.
        coordinates = context.normalized[:, :context.end].T @ self.projection
        offsets = torch.arange(-self.length, 0, device=units.device)
        indices = context.archive[:, None] + offsets
        archived = self.transform(coordinates[indices] - coordinates[indices - self.period])
        self.spread = archived.square().mean(0).sqrt().clamp_min(.04)
        self.archive = archived / self.spread
        self.transport = None
        if transport:
            self.transport = self.fit_transport(coordinates, context.archive)
            self.archive = self.archive @ self.transport

    def fit_transport(self, coordinates, origins):
        # Estimate future spectral changes with completed transitions only.
        stride = max(1, self.horizon // 3)
        origins = origins[::stride]
        lead = torch.arange(self.horizon, device=coordinates.device)
        latest = origins[:, None] + lead.remainder(self.period) - self.period
        future = origins[:, None] + lead
        differences = coordinates[future] - coordinates[latest]
        time = (lead[:, None] + .5) / self.horizon
        order = torch.arange(3, device=coordinates.device, dtype=coordinates.dtype)
        basis = (torch.pi * time * order).cos() / self.horizon**.5
        outcome = (differences.transpose(-2,-1) @ basis).flatten(-2)
        x = self.archive[::stride]
        x = x - x.mean(0)
        residual = outcome - outcome.mean(0)
        eye = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
        operator = torch.linalg.solve(x.T @ x + .5 * len(x) * eye, x.T @ residual)
        errors = residual - x @ operator
        units = errors.square().mean(0).sqrt().clamp_min(.04)
        return operator / units

    def transform(self, differences):
        return (differences.transpose(-2, -1) @ self.cosine).flatten(-2)

    def query(self, curves):
        blocks = (self.length + self.period + self.horizon - 1) // self.horizon
        history = curves[:, :, :blocks].flip(-2).flatten(-2)
        stop = -self.period
        reference = history[..., stop-self.length:stop]
        change = (history[..., -self.length:] - reference).transpose(-2, -1)
        coordinate = self.transform(change @ self.projection) / self.spread
        if self.transport is not None:
            coordinate = coordinate @ self.transport
        return coordinate


class PredictiveSpectralMetric(SpectralFrame):
    """Positive, origin-specific weights calibrated by the forecast loss."""

    def __init__(self, channels, rank=4, local=False):
        super().__init__(channels,rank)
        self.local = local
        self.width = 3 * (rank + 1)
        self.weight = nn.Linear(self.width, self.width + 1)
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)

    def forward(self, spectrum, curves, neighbors):
        query = spectrum.query(curves)
        archive = spectrum.archive[neighbors]
        delta = (query[:, None] - archive).square()
        if self.local:
            delta = delta / neighborhood_scale(archive)[:, None]
        # Logarithmic compression limits the influence of exceptional periods.
        weights = self.weight(query.clamp(-5., 5.))
        metric = .02 / self.width + .98 * weights[:, :self.width].softmax(-1)
        distance = (delta.log1p() * metric[:, None]).sum(-1)
        strength = .08 + 1.44 * weights[:, self.width:].sigmoid()
        return strength * (distance - distance.mean(-1, keepdim=True))


def predictive_frame(context, orthogonal_to=None):
    """Estimate directions associated with future errors after controlling for level."""
    h = context.horizon
    period = context.period
    extent = context.spectral_geometry.length
    data = context.normalized[:, :context.end]
    device = data.device
    origins = context.archive[::max(1, h // 3)]
    recent = origins[:, None] + torch.arange(-extent, 0, device=device)
    delta = (data[:, recent] - data[:, recent-period]).mean(-1).T
    covariates = transverse(delta, context.scale)
    panel = context.aggregate[:context.end]
    before = panel[origins[:, None] + torch.arange(-h, 0, device=device)]
    after = panel[origins[:, None] + torch.arange(h, device=device)]
    expected = panel[origins[:, None] + torch.arange(h, device=device) % period - period]
    time = (torch.arange(h, dtype=data.dtype, device=device) + .5) / h
    frequency = torch.arange(4, dtype=data.dtype, device=device)
    basis = (torch.pi * time[:, None] * frequency).cos() / h**.5
    level = torch.cat((before @ basis, expected @ basis), dim=-1)
    target = ((after + .04) / (expected + .04)).log() @ basis

    level = (level - level.mean(0)) / level.std(0, unbiased=False).clamp_min(.08)
    ridge = .4 * len(level) * torch.eye(level.shape[-1], device=device, dtype=data.dtype)
    centered = torch.cat((covariates, target), dim=-1)
    centered = centered - centered.mean(0)
    residual = centered - level @ torch.linalg.solve(level.T @ level + ridge, level.T @ centered)
    residual_x, residual_y = residual.split((data.shape[0], 4), dim=-1)
    residual_y = residual_y / residual_y.std(0, unbiased=False).clamp_min(.08)
    cross = residual_x.T @ residual_y / max(len(level), 1)
    if orthogonal_to is not None:
        cross = cross - orthogonal_to @ (orthogonal_to.T @ cross)
    directions, singular, _ = torch.linalg.svd(cross, full_matrices=False)
    if orthogonal_to is not None:
        directions = directions * (singular > .0001 * singular.max().clamp_min(1.e-8))
    return nn.functional.pad(directions, (0, 4-directions.shape[-1]))


class LowRankSpectralMetric(PredictiveSpectralMetric):
    """Allow a single spectral direction to span several variables and lags."""

    def __init__(self, channels, rank=8):
        super().__init__(channels, rank)
        self.rotation = nn.Linear(self.width, 4, bias=False)
        nn.init.orthogonal_(self.rotation.weight)
        self.direction_weight = nn.Linear(self.width, 4)
        nn.init.zeros_(self.direction_weight.weight)
        nn.init.zeros_(self.direction_weight.bias)

    def forward(self, spectrum, curves, neighbors):
        query = spectrum.query(curves)
        difference = query[:, None] - spectrum.archive[neighbors]
        rotated = self.rotation(difference.clamp(-8., 8.))
        local = self.direction_weight(query.clamp(-5., 5.)).softmax(-1)
        cross = (rotated.square().log1p() * local[:, None]).sum(-1)
        diagonal = super().forward(spectrum, curves, neighbors)
        return .70 * diagonal + .30 * (cross - cross.mean(-1, keepdim=True))


def spectral_energy(paths, probability, target, context):
    """Proper energy score on whole-trajectory frequency coordinates."""
    frame = context.phase_spectrum
    h = paths.shape[-1]
    time = (torch.arange(h, device=paths.device, dtype=paths.dtype) + .5) / h
    bands = torch.arange(3, device=paths.device, dtype=paths.dtype)
    basis = (torch.pi * time[:, None] * bands).cos() / h**.5
    projection = frame.projection / context.scale[:, None]
    path_coordinates = torch.einsum('bckh,cd->bkdh', paths, projection)
    target_coordinates = torch.einsum('bch,cd->bdh', target, projection)
    z = ((path_coordinates - target_coordinates[:, None]) @ basis).flatten(-2)
    z = z / frame.spread.clamp_min(.15)
    count = z.shape[-1]**.5
    truth_distance = (z.square().sum(-1) + 1.e-8).sqrt() / count
    # The stable epsilon also gives finite gradients for coincident atoms.
    distance = ((z[:, :, None]-z[:, None, :]).square().sum(-1) + 1.e-8).sqrt() / count
    attraction = (probability * truth_distance).sum(-1)
    repulsion = (probability[:, :, None] * probability[:, None, :] * distance).sum((-1,-2))
    return (attraction - .5 * repulsion).mean()



def neighborhood_scale(cases, available=None):
    """Shrink local coordinate dispersion toward the fitted global scale."""
    if available is None:
        variance = cases.var(dim=1, unbiased=False)
    else:
        count = available.sum(1, keepdim=True).clamp_min(1)
        mask = available[..., None]
        center = (cases * mask).sum(1) / count
        variance = ((cases - center[:, None]).square() * mask).sum(1) / count
    return (.4 + .6 * variance).clamp(.4, 3.)
