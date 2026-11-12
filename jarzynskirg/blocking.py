"""Stochastic 2x2 blocking kernel ``T(y|x)`` and the joint ``p(x, y) = p(x) T(y|x)``.

For every 2x2 block ``B_r`` of the fine lattice the coarse variable is drawn
from

    T(y_r | x) ~ exp(P sum_{s in B_r} |y_r^dagger x_s|^2),   P = kappa N beta,

which for O(3) reads ``exp(P y_r . Y_r)`` with ``Y_r = sum_{s in B_r} X_s`` and
``P = kappa beta``: a von Mises-Fisher distribution on S^2.  For CP^{N-1} it is
a complex Bingham distribution whose normalization is a divided difference
of ``exp`` over the eigenvalues of ``P sum_s x_s x_s^dagger`` (paper App. A).
"""
import math

import torch
import torch.nn.functional as F

from .manifold import project
from .theory import O3


class _Blocking:
    def __init__(self, P):
        self.P = P
        log_prob_single = lambda y, x: self.log_prob(y[None], x[None])[0]
        self._grad_y = torch.func.vmap(torch.func.grad(log_prob_single, argnums=0))
        self._grad_x = torch.func.vmap(torch.func.grad(log_prob_single, argnums=1))

    def score_x(self, y, x):
        return project(x, self._grad_x(y, x))

    def score_y(self, y, x):
        return project(y, self._grad_y(y, x))


class BlockingO3(_Blocking):
    """von Mises-Fisher blocking for O(3) unit 3-vectors."""

    @staticmethod
    def block_sum(x):
        return 4 * F.avg_pool2d(x, 2)

    def log_prob(self, y, x):
        Y = self.block_sum(x)
        z = self.P * (Y**2).sum(1).sqrt()
        log_norm = torch.log(2 * torch.sinh(z) / (math.pi * z)).flatten(1).sum(1)
        return self.P * (y * Y).flatten(1).sum(1) - log_norm

    def sample(self, x, *, rng):
        """Exact draw of ``y ~ T(y|x)``."""
        Y = self.block_sum(x)
        eta = self.P * Y
        kappa = (eta**2).sum(1, keepdim=True).sqrt()
        eps = 1e-6
        kappa_safe = kappa.clamp_min(eps)
        mu = eta / kappa_safe
        # cosine of the polar angle around mu, by inverting its CDF
        u = torch.rand(kappa.shape, generator=rng, device=x.device)
        t = 1 + torch.log(u + (1 - u) * torch.exp(-2 * kappa_safe)) / kappa_safe
        v = torch.randn(Y.shape, generator=rng, device=x.device)
        v = v - mu * (v * mu).sum(1, keepdim=True)
        v = v / (v**2).sum(1, keepdim=True).sqrt()
        y = t * mu + (1 - t**2).clamp_min(0).sqrt() * v
        uniform = torch.randn(Y.shape, generator=rng, device=x.device)
        uniform = uniform / (uniform**2).sum(1, keepdim=True).sqrt()
        return torch.where(kappa > eps, y, uniform)


class BlockingCPN(_Blocking):
    """Complex Bingham blocking for CP^{N-1}, fields stored as ``(Re z, Im z)``."""

    @staticmethod
    def blocks(x):
        """``(B, 2N, 2L, 2L) -> (B, L, L, 2N, 4)``: the four fine sites of each block."""
        B, two_N, two_L1, two_L2 = x.shape
        X = x.view(B, two_N, two_L1 // 2, 2, two_L2 // 2, 2).permute(0, 2, 4, 1, 3, 5)
        return X.reshape(B, two_L1 // 2, two_L2 // 2, two_N, 4).contiguous()

    def log_norm(self, X):
        """log of the Bingham normalization for every block, up to a constant."""
        N = X.shape[-2] // 2
        if N == 3:
            return _log_divided_difference_n3(X, self.P)
        return _log_divided_difference(X, self.P, N)

    def log_prob(self, y, x):
        N = x.shape[1] // 2
        X = self.blocks(x)
        iy = torch.cat([-y[:, N:], y[:, :N]], dim=1)
        imag = torch.einsum("axjk, ajkxy -> ayjk", iy, X)
        real = torch.einsum("axjk, ajkxy -> ayjk", y, X)
        log_norm = self.log_norm(X).flatten(1).sum(1)
        return self.P * (imag**2 + real**2).flatten(1).sum(1) - log_norm

    @torch.no_grad()
    def sample(self, x, *, rng, n_sweeps=1):
        """Spectral Gibbs sampler for ``T(y|x)``.

        In the eigenbasis of ``P sum_s x_s x_s^dagger`` (eigenvalues
        ``theta_i``) the squared amplitudes ``w_i`` live on the simplex with
        density ``exp(sum_i theta_i w_i)``.  A sweep resamples every pair
        ``(w_i, w_j)`` exactly at fixed ``w_i + w_j``; phases are uniform.  A
        finite number of sweeps is an invariant Markov kernel started from a
        uniform ``y``; production used one sweep.
        """
        batch, two_n, two_l1, two_l2 = x.shape
        n, l1, l2 = two_n // 2, two_l1 // 2, two_l2 // 2
        blocks = self.blocks(x)
        fine_z = torch.complex(blocks[..., :n, :], blocks[..., n:, :])
        matrix = (fine_z @ fine_z.mH).reshape(-1, n, n)
        chunk = max(1, 16384 // (n * n))  # bounded batches avoid cuSOLVER failures
        values, vectors = zip(*(torch.linalg.eigh(matrix[i:i + chunk])
                                for i in range(0, len(matrix), chunk)))
        eigenvalues = torch.cat(values).reshape(batch, l1, l2, n)
        eigenvectors = torch.cat(vectors).reshape(batch, l1, l2, n, n)
        theta = eigenvalues * torch.as_tensor(self.P, device=x.device, dtype=x.dtype)

        def rand(shape):
            return torch.rand(shape, generator=rng, device=x.device, dtype=x.dtype)

        coeff = torch.complex(
            torch.randn((batch, l1, l2, n), generator=rng, device=x.device, dtype=x.dtype),
            torch.randn((batch, l1, l2, n), generator=rng, device=x.device, dtype=x.dtype))
        weights = coeff.abs().square()
        weights /= weights.sum(-1, keepdim=True)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for _ in range(n_sweeps):
            for i, j in pairs:
                pair_sum = weights[..., i] + weights[..., j]
                a = pair_sum * (theta[..., i] - theta[..., j])
                u = rand(a.shape)
                small = a.abs() < 1e-6
                safe_a = torch.where(small, torch.ones_like(a), a)
                # stable inverse CDF of the density exp(a f) on 0 <= f <= 1
                positive = 1.0 + torch.log(u + (1.0 - u) * torch.exp(-safe_a.clamp_min(0))) / safe_a
                negative = torch.log1p(u * torch.expm1(safe_a.clamp_max(0))) / safe_a
                fraction = torch.where(small, u, torch.where(a > 0, positive, negative)).clamp(0.0, 1.0)
                weights[..., i] = pair_sum * fraction
                weights[..., j] = pair_sum * (1.0 - fraction)
        phases = 2.0 * math.pi * rand(weights.shape)
        coeff = torch.polar(weights.clamp_min(0).sqrt(), phases)
        coarse_z = torch.einsum("...ij,...j->...i", eigenvectors, coeff).permute(0, 3, 1, 2)
        return torch.cat((coarse_z.real, coarse_z.imag), dim=1)


def make_blocking(theory, kappa):
    """Blocking kernel with strength ``P = kappa * coupling`` (``kappa N beta`` for CP)."""
    P = theory.coupling * kappa
    return BlockingO3(P) if isinstance(theory, O3) else BlockingCPN(P)


class JointCoarseFine:
    """``log p(x, y) = log p(x) + log T(y|x)`` and its tangent scores."""

    def __init__(self, theory, kappa):
        self.theory = theory
        self.kappa = kappa
        self.blocking = make_blocking(theory, kappa)

    def log_prob(self, x, y):
        return self.theory.log_prob(x) + self.blocking.log_prob(y, x)

    def score_x(self, x, y):
        return self.blocking.score_x(y, x) + self.theory.score(x)

    def score_y(self, x, y):
        return self.blocking.score_y(y, x)


def cooled_coarse_fields(theory, batch_size, L, *, rng, max_cool=4):
    """Synthetic coarse fields used for training: hot fields cooled by a random
    number (0 to ``max_cool``) of checkerboard half-sweeps."""
    y = theory.random(batch_size, L, rng=rng)
    n_cool = torch.randint(max_cool + 1, (batch_size,), generator=rng, device=y.device)
    for i in range(max_cool):
        mask = (n_cool > i).reshape((batch_size,) + (1,) * (y.ndim - 1))
        y = torch.where(mask, theory.cool(y, parity=i % 2), y)
    return y


# ---------------------------------------------------------------------------
# Bingham normalization: divided differences of exp over block eigenvalues.
# ---------------------------------------------------------------------------

def _log_divided_difference_n3(X, P, eps=1e-7):
    """Closed form for N = 3 with analytic eigenvalues of the 3x3 block matrix."""
    scaled = P * _eigenvalues_n3(X)
    lam = [scaled[..., i] for i in range(3)]
    total = 0.0
    for j in range(3):
        den = 1.0
        for k in range(3):
            if k != j:
                diff = lam[j] - lam[k]
                diff = torch.where(torch.abs(diff) < eps, torch.sign(diff) * eps + eps, diff)
                den = den * diff
        total = total + torch.exp(lam[j]) / den
    return torch.log(total)


def _eigenvalues_n3(X):
    """Sorted eigenvalues of ``sum_s z_s z_s^dagger`` (3x3 Hermitian), via the
    trigonometric solution of the characteristic cubic, with guards that keep
    gradients finite at degenerate points."""
    G = X @ X.transpose(-1, -2)
    H_RR = G[..., :3, :3] + G[..., 3:, 3:]
    H_RI = G[..., 3:, :3] - G[..., :3, 3:]
    a11, a22, a33 = H_RR[..., 0, 0], H_RR[..., 1, 1], H_RR[..., 2, 2]
    a12_r, a12_i = H_RR[..., 0, 1], H_RI[..., 0, 1]
    a13_r, a13_i = H_RR[..., 0, 2], H_RI[..., 0, 2]
    a23_r, a23_i = H_RR[..., 1, 2], H_RI[..., 1, 2]
    a12_sq = a12_r**2 + a12_i**2
    a13_sq = a13_r**2 + a13_i**2
    a23_sq = a23_r**2 + a23_i**2
    prod_r = a12_r * a23_r - a12_i * a23_i
    prod_i = a12_r * a23_i + a12_i * a23_r
    off_diag_prod = 2.0 * (prod_r * a13_r + prod_i * a13_i)
    q = (a11 + a22 + a33) / 3.0
    p1 = (a11 - q)**2 + (a22 - q)**2 + (a33 - q)**2 + 2.0 * (a12_sq + a13_sq + a23_sq)
    p = torch.sqrt(torch.clamp(p1, min=1e-12) / 6.0)
    is_identity = p1 < 1e-12
    b11, b22, b33 = (a11 - q) / p, (a22 - q) / p, (a33 - q) / p
    det_B = (b11 * (b22 * b33 - a23_sq / p**2) - (a12_sq / p**2) * b33
             + off_diag_prod / p**3 - (a13_sq / p**2) * b22)
    phi = torch.acos(torch.clamp(det_B / 2.0, min=-1.0 + 1e-7, max=1.0 - 1e-7)) / 3.0
    eigs = [q + 2.0 * p * torch.cos(phi),
            q + 2.0 * p * torch.cos(phi + (2.0 * torch.pi / 3.0)),
            q + 2.0 * p * torch.cos(phi + (4.0 * torch.pi / 3.0))]
    eigs = torch.stack([torch.where(is_identity, q, e) for e in eigs], dim=-1)
    return torch.sort(eigs, dim=-1)[0]


def _log_divided_difference(X, P, N, K=96):
    """``log exp[lambda_1..lambda_N]`` for any N via complete symmetric polynomials.

    The block matrix has rank <= 4, so only four power sums are needed; the
    elementary symmetric polynomials (Newton identities) give a four-term
    recurrence for ``h_m`` and ``exp[...] = sum_m h_m / (m + N - 1)!``.
    Eigenvalues are rescaled by their sum for stability.  No eigendecomposition
    is needed, which keeps the function differentiable and compilable.
    """
    batch_shape = X.shape[:-2]
    X = X.reshape(-1, 2 * N, 4)
    B = X.shape[0]
    y_R, y_I = X[:, :N, :], X[:, N:, :]
    y_R_T, y_I_T = y_R.transpose(-1, -2), y_I.transpose(-1, -2)
    G_RR, G_II = y_R_T @ y_R, y_I_T @ y_I
    G_RI, G_IR = y_R_T @ y_I, y_I_T @ y_R
    H_RR, H_RI = G_RR + G_II, G_IR - G_RI
    A = P * torch.cat([torch.cat([H_RR, -H_RI], dim=-1),
                       torch.cat([H_RI, H_RR], dim=-1)], dim=-2)  # real form of the 4x4 dual Gram
    device, dtype = A.device, A.dtype
    # the real form doubles the spectrum, hence the factors 1/2
    scale = (0.5 * torch.diagonal(A, dim1=-2, dim2=-1).sum(dim=-1)).clamp_min(1.0)
    A_scaled = A / scale[:, None, None]

    power_sums = []
    A_pow = torch.eye(8, device=device, dtype=dtype).expand(B, 8, 8).clone()
    for _ in range(4):
        A_pow = A_pow @ A_scaled
        power_sums.append(0.5 * torch.diagonal(A_pow, dim1=-2, dim2=-1).sum(dim=-1))

    e = [torch.ones((B,), device=device, dtype=dtype)]
    for m in range(1, 5):
        e_m = torch.zeros((B,), device=device, dtype=dtype)
        for j in range(1, m + 1):
            e_m = e_m + (1.0 if j % 2 else -1.0) * power_sums[j - 1] * e[m - j]
        e.append(e_m / float(m))

    h = [torch.ones((B,), device=device, dtype=dtype)]
    for m in range(1, K):
        h_m = torch.zeros((B,), device=device, dtype=dtype)
        for j in range(1, min(m, 4) + 1):
            h_m = h_m + (1.0 if j % 2 else -1.0) * e[j] * h[m - j]
        h.append(h_m)

    log_scale = torch.log(scale)
    tiny = torch.finfo(dtype).tiny
    log_terms = [torch.log(h[m].clamp_min(tiny)) + m * log_scale
                 - torch.lgamma(torch.tensor(float(N + m), device=device, dtype=dtype))
                 for m in range(K)]
    return torch.logsumexp(torch.stack(log_terms, dim=-1), dim=-1).reshape(batch_shape)
