"""Observables of the paper's Sec. 4 for O(3) and CP^{N-1} fields.

For CP^{N-1} every observable is built from the traceless projector
``P_r - 1/N`` with ``P_r = z_r z_r^dagger``, written as a real vector of
``N^2 - 1`` components normalized so that it has unit length (for N = 2 this
reduces to the O(3) spin).
"""
import math

import torch

from .theory import O3


def observable_field(x, theory):
    if isinstance(theory, O3):
        return x
    n = x.shape[-3] // 2
    z = torch.complex(x[..., :n, :, :], x[..., n:, :, :])
    z = z / z.abs().square().sum(dim=-3, keepdim=True).sqrt().clamp_min(torch.finfo(x.dtype).eps)
    diagonal = z.abs().square() - 1.0 / n
    upper = torch.triu_indices(n, n, offset=1, device=x.device)
    off = z[..., upper[0], :, :] * z[..., upper[1], :, :].conj()
    field = torch.cat([diagonal.real, math.sqrt(2.0) * off.real, math.sqrt(2.0) * off.imag], dim=-3)
    return field / math.sqrt(1.0 - 1.0 / n)


def measure(x, theory):
    """Per-configuration ``M = |m|``, ``M2``, ``chi = V M2`` and the lowest
    non-zero momentum structure factor ``sk_min = G~(2 pi / L)``."""
    field = observable_field(x, theory)
    L = field.shape[-1]
    m2 = field.mean(dim=(-1, -2)).square().sum(dim=-1)
    coords = torch.arange(L, device=field.device, dtype=field.dtype)
    phase = torch.polar(torch.ones_like(coords), -2.0 * math.pi * coords / L)
    cfield = field.to(torch.complex64 if field.dtype == torch.float32 else torch.complex128)
    mode_x = (cfield * phase.reshape(1, 1, L, 1)).sum(dim=(-1, -2))
    mode_y = (cfield * phase.reshape(1, 1, 1, L)).sum(dim=(-1, -2))
    power_x = mode_x.abs().square().sum(dim=1) / L**2
    power_y = mode_y.abs().square().sum(dim=1) / L**2
    return dict(M=m2.sqrt(), M2=m2, chi=m2 * L**2, sk_min=(power_x + power_y) * 0.5)


def xi_2nd(chi, sk_min, L):
    """Second-moment correlation length from ensemble means (paper eq. 4.4)."""
    return math.sqrt(chi / sk_min - 1.0) / (2.0 * math.sin(math.pi / L))


def topological_charge(x, theory):
    """Geometric charge: O(3) solid angles of two triangles per plaquette;
    CP^{N-1} phases of the plaquette loop of ``z_r^dagger z_s``."""
    if isinstance(theory, O3):
        def solid_angle(a, b, c):
            cross = torch.stack([b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1],
                                 b[:, 2] * c[:, 0] - b[:, 0] * c[:, 2],
                                 b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]], dim=1)
            numer = (a * cross).sum(dim=1)
            denom = 1 + (a * b).sum(1) + (b * c).sum(1) + (a * c).sum(1)
            return 2 * torch.atan2(numer, denom)

        n00 = x
        n10 = torch.roll(x, -1, dims=3)
        n01 = torch.roll(x, -1, dims=2)
        n11 = torch.roll(torch.roll(x, -1, dims=3), -1, dims=2)
        q = solid_angle(n00, n10, n01) + solid_angle(n10, n11, n01)
        return q.sum(dim=(-1, -2)) / (4 * torch.pi)
    n = x.shape[1] // 2
    z = torch.complex(x[:, :n], x[:, n:])
    z = z / z.abs().square().sum(1, keepdim=True).sqrt().clamp_min(torch.finfo(x.dtype).eps)
    ux = (z.conj() * torch.roll(z, -1, dims=2)).sum(1)
    uy = (z.conj() * torch.roll(z, -1, dims=3)).sum(1)
    plaquette = ux * torch.roll(uy, -1, dims=1) * torch.roll(ux, -1, dims=2).conj() * uy.conj()
    return torch.angle(plaquette).sum(dim=(-2, -1)) / (2 * math.pi)


def cooled_charges(x, theory, sweeps=(0, 1, 2, 5, 10, 20)):
    """``Q`` after each number of cooling sweeps in ``sweeps``: ``(batch, len(sweeps))``."""
    x, done, charges = x.to(torch.float64), 0, []
    for n in sweeps:
        while done < n:
            x = theory.cooling_sweep(x)
            done += 1
        charges.append(topological_charge(x, theory))
    return torch.stack(charges, dim=1)


def reweighted_mean(values, logw):
    """Self-normalized importance-sampling mean ``sum w O / sum w``."""
    w = torch.softmax(logw.to(torch.float64), dim=0)
    return (w * values.to(torch.float64)).sum()
