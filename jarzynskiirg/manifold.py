"""Geometry on a product of unit spheres.

Every field has shape ``(batch, Nc, L, L)`` and carries a unit vector in
``R^Nc`` at each site: a 3-vector for O(3), or the real and imaginary parts of
``z`` in ``C^N`` (``Nc = 2N``) for CP^{N-1}.  This module provides the exact
rotations used by the leapfrog integrator, parallel transport for the RK4 flow
integrator, and the HMC update.
"""
import math

import torch


def expand_n(x, n):
    """Append ``n`` singleton dimensions to ``x``."""
    return x[(slice(None),) * x.ndim + (None,) * n]


def project(x, v):
    """Project ``v`` on the tangent space of the sphere at ``x``."""
    return v - x * (v * x).sum(1, keepdim=True)


def normalize(x):
    """Put every site back on its unit sphere (removes round-off drift)."""
    return x / x.square().sum(1, keepdim=True).sqrt().clamp_min(torch.finfo(x.dtype).tiny)


def rotate(x, dx, *, dim=1):
    """Geodesic step ``(x, dx) -> (x', dx')`` with ``dx`` tangent at ``x``.

    The step is reversible: ``(x', -dx') -> (x, -dx)``.  Small angles use a
    Taylor expansion so that gradients never see ``0/0``.
    """
    alpha_sq = (dx * dx).sum(dim, keepdim=True)
    eps = 1e-8
    alpha = alpha_sq.clamp(min=0.1 * eps).sqrt()
    small = alpha_sq <= eps
    cos_a = torch.where(small, 1 - alpha_sq / 2 + alpha_sq**2 / 24, torch.cos(alpha))
    a_sin_a = torch.where(small, alpha_sq - alpha_sq**2 / 6, alpha * torch.sin(alpha))
    sinc_a = torch.where(small, 1 - alpha_sq / 6 + alpha_sq**2 / 120, torch.sinc(alpha / math.pi))
    return cos_a * x + sinc_a * dx, cos_a * dx - a_sin_a * x


def transport(v, x, dx, *, dim=1):
    """Parallel transport of ``v`` along the geodesic from ``x`` with velocity ``dx``."""
    alpha_sq = (dx * dx).sum(dim, keepdim=True)
    vx = (v * x).sum(dim, keepdim=True)
    vdx = (v * dx).sum(dim, keepdim=True)
    v_perp = v - vx * x - vdx * dx / alpha_sq
    xp, dxp = rotate(x, dx, dim=dim)
    return v_perp + (vx * xp + vdx * dxp / alpha_sq)


def leapfrog(x, pi, *, force, n_leap, dtau):
    """Leapfrog on the sphere: exact geodesic drifts, tangent momentum kicks."""
    def drift(x, pi, dt):
        x, dt_pi = rotate(x, dt * pi, dim=1)
        return x, dt_pi / dt

    x, pi = drift(x, pi, dtau / 2)
    for _ in range(n_leap - 1):
        pi += dtau * force(x)
        x, pi = drift(x, pi, dtau)
    pi += dtau * force(x)
    x, pi = drift(x, pi, dtau / 2)
    return x, pi


def hmc_update(x, *, action, force, n_leap, dtau):
    """One HMC step for ``exp(-action(x))``; ``force`` is ``-grad action``, tangent.

    Momenta and the accept/reject draw use the global torch RNG (as in
    production, where the update was ``torch.compile``-d).  Returns the new
    field, re-normalized site by site, and the per-chain acceptance.
    """
    pi = project(x, torch.randn_like(x))
    H = 0.5 * (pi**2).flatten(1).sum(1) + action(x)
    xp, pi = leapfrog(x, pi, force=force, n_leap=n_leap, dtau=dtau)
    Hp = 0.5 * (pi**2).flatten(1).sum(1) + action(xp)
    acc = torch.rand(x.shape[0], device=x.device) < (H - Hp).exp()
    acc_exp = expand_n(acc, x.ndim - 1)
    return normalize(acc_exp * xp + (~acc_exp) * x), acc


def integrate_flow(x, ti, tf, *, flow, n_step):
    """RK4 integration of ``dx/dt = F(x, t)`` on the spheres, from ``ti`` to ``tf``.

    ``flow(x, t)`` returns the tangent drift ``F`` and its divergence; the
    second output is ``log det`` of the map, the time integral of ``div F``.
    Intermediate slopes are parallel-transported back to ``x`` before being
    combined.
    """
    dt = (tf - ti) / n_step
    dt_exp = expand_n(dt, x.ndim - 1)
    dt_half_exp = expand_n(dt / 2, x.ndim - 1)
    logJ = torch.zeros(x.shape[0], device=x.device)
    for i in range(n_step):
        t = ti + i * dt
        k1, d1 = flow(x, t)
        x1, k1p = rotate(x, k1 * dt_half_exp)
        k2, d2 = flow(x1, t + dt / 2)
        k2 = transport(k2, x1, -k1p)
        x2, k2p = rotate(x, k2 * dt_half_exp)
        k3, d3 = flow(x2, t + dt / 2)
        k3 = transport(k3, x2, -k2p)
        x3, k3p = rotate(x, k3 * dt_exp)
        k4, d4 = flow(x3, t + dt)
        k4 = transport(k4, x3, -k3p)
        x, _ = rotate(x, dt_exp * (k1 + 2 * k2 + 2 * k3 + k4) / 6)
        logJ += dt * (d1 + 2 * d2 + 2 * d3 + d4) / 6
    return x, logJ
