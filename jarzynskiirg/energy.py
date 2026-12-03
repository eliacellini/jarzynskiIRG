"""Learned coarse action ``E_phi(y) ~ -log p_c(y)`` (up to a constant).

Every coarse site gets features from the traceless projector
``P_r = z_r z_r^dagger - 1/N``.  A shared real KxK kernel produces ``C``
filtered matrices per site, ``M_{r,c} = sum_p K_{c,p} P_{r+p}``, whose
invariants ``Tr M^2``, ``Re Tr M^3``, ``Re Tr M^4`` are exactly U(N) and
gauge invariant.  A residual MLP maps them to one energy density per site and
the action is the sum over sites.

For O(3) (CP^1), ``P = X . sigma / 2`` is 2x2 and traceless, so
``Tr M^3 = 0`` and ``Tr M^4 = (Tr M^2)^2 / 2``: only ``Tr M^2`` is used.
"""
import torch
from torch import nn

from .flow import ResidualMLP
from .manifold import hmc_update, project


class O3ProjectorLoops(nn.Module):
    """``Tr M_c^2`` for O(3), using ``P = (X^1 sigma^1 + X^2 sigma^2 + X^3 sigma^3) / 2``."""

    def __init__(self, kernel_size, channels):
        super().__init__()
        self.kernel = nn.Conv2d(1, channels, kernel_size, padding_mode="circular",
                                padding=kernel_size // 2, bias=False)

    @staticmethod
    def projector(y):
        s1, s2, s3 = y.unbind(dim=1)
        zero = torch.zeros_like(s1)
        real = torch.stack((torch.stack((0.5 * s3, 0.5 * s1), dim=1),
                            torch.stack((0.5 * s1, -0.5 * s3), dim=1)), dim=1)
        imag = torch.stack((torch.stack((zero, -0.5 * s2), dim=1),
                            torch.stack((0.5 * s2, zero), dim=1)), dim=1)
        return real, imag

    def filter(self, Q):
        """``(B, n, n, H, W) -> (B, C, n, n, H, W)``, the same kernel on every entry."""
        B, n, _, H, W = Q.shape
        out = self.kernel(Q.reshape(B * n * n, 1, H, W))
        return out.reshape(B, n, n, -1, H, W).permute(0, 3, 1, 2, 4, 5)

    def forward(self, y):
        real, imag = map(self.filter, self.projector(y))
        return (real.square() + imag.square()).sum(dim=(2, 3)).moveaxis(1, -1)


class CPProjectorLoops(O3ProjectorLoops):
    """``Tr M_c^2``, ``Re Tr M_c^3``, ``Re Tr M_c^4`` for CP^{N-1}, in real arithmetic."""

    @staticmethod
    def projector(y):
        n = y.shape[1] // 2
        re, im = y[:, :n], y[:, n:]
        real = torch.einsum("bihw,bjhw->bijhw", re, re)
        real = real + torch.einsum("bihw,bjhw->bijhw", im, im)
        imag = torch.einsum("bihw,bjhw->bijhw", im, re)
        imag = imag - torch.einsum("bihw,bjhw->bijhw", re, im)
        identity = torch.eye(n, device=y.device, dtype=y.dtype).view(1, n, n, 1, 1)
        return real - identity / n, imag

    def forward(self, y):
        real, imag = map(self.filter, self.projector(y))
        mm = lambda a, b: torch.einsum("bcijhw,bcjkhw->bcikhw", a, b)
        tr = lambda a, b: torch.einsum("bcijhw,bcjihw->bchw", a, b)
        loop2 = (real.square() + imag.square()).sum(dim=(2, 3))
        sq_real = mm(real, real) - mm(imag, imag)  # (R + iI)^2
        sq_imag = mm(real, imag) + mm(imag, real)
        loop3 = tr(sq_real, real) - tr(sq_imag, imag)
        loop4 = tr(sq_real, sq_real) - tr(sq_imag, sq_imag)
        return torch.cat((loop2, loop3, loop4), dim=1).moveaxis(1, -1)


class ContextNetEnergyMLP(nn.Module):
    def __init__(self, n_block, d_in, d_hidden):
        super().__init__()
        self.net_y = ResidualMLP(1, d_in, d_hidden)
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_in),
            ResidualMLP(n_block, d_in, d_hidden))

    def forward(self, y):
        return self.net(self.net_y(y))


class OutputHeadEnergyMLP(nn.Module):
    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.SiLU(),
            nn.Linear(d_hidden, d_hidden), nn.SiLU(),
            nn.Linear(d_hidden, d_hidden), nn.SiLU(),
            nn.Linear(d_hidden, 1))

    def forward(self, ctx):
        return self.net(ctx)[..., 0]


class ProjectorLoopEnergy(nn.Module):
    """``E(y) = sum_r MLP(invariants_r) + b``; returns one value per configuration."""

    def __init__(self, process, n_features, n_layers):
        super().__init__()
        self.process = process
        self.ctx_net = ContextNetEnergyMLP(n_layers, n_features, 2 * n_features)
        self.out_head = OutputHeadEnergyMLP(n_features, 2 * n_features)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, y):
        site_energy = self.out_head(self.ctx_net(self.process(y)))
        return site_energy.flatten(1).sum(dim=1) + self.bias


def build_energy(theory, *, kernel_size=3, channels=8, n_layers=3):
    """Production architecture: K=3, C=8 kernels, three residual blocks."""
    if theory.name == "o3":
        return ProjectorLoopEnergy(O3ProjectorLoops(kernel_size, channels), channels, n_layers)
    return ProjectorLoopEnergy(CPProjectorLoops(kernel_size, channels), 3 * channels, n_layers)


def energy_and_score(model, y, *, create_graph=False):
    """``E(y)`` and the model score ``-grad_y E`` projected on the tangent space."""
    y = y.detach().requires_grad_(True)
    with torch.enable_grad():
        energy = model(y)
        grad = torch.autograd.grad(energy.sum(), y, create_graph=create_graph)[0]
    return energy, -project(y, grad)


def coarse_hmc_update(y, model, *, tau=1.0, n_leap=20):
    """One HMC step for the learned coarse distribution ``exp(-E(y))``."""
    def force(z):
        with torch.enable_grad():
            grad = torch.func.grad(lambda field: model(field).sum())(z)
        return -project(z, grad)

    with torch.no_grad():
        return hmc_update(y, action=model, force=force, n_leap=n_leap, dtau=tau / n_leap)
