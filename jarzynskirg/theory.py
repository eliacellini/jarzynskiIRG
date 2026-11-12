"""Lattice actions for the O(3) and CP^{N-1} sigma models in two dimensions.

Couplings follow the paper: the CP^{N-1} action is

    S(z) = -beta N sum_<rs> |z_r^dagger z_s|^2,

and for N = 2 it coincides (up to a constant) with the O(3) action
``S(X) = -beta sum_<rs> X_r . X_s`` written in terms of the real 3-vector
``X^a = z^dagger sigma^a z``.  O(3) is simulated directly in the 3-vector
representation; CP^{N-1} fields store ``(Re z, Im z)`` as ``Nc = 2N`` real
components.  Internally ``coupling`` is the prefactor of the code's energy
(``beta`` for O(3), ``N beta`` for CP^{N-1}).
"""
import numpy as np
import scipy as sp
import torch

from .manifold import project


class _SphereTheory:
    """Shared interface; subclasses define ``_energy_single`` and ``cool``."""

    def energy(self, x):
        return torch.func.vmap(self._energy_single)(x)

    def action(self, x):
        return self.coupling * self.energy(x)

    def log_prob(self, x):
        return -self.action(x)

    def score(self, x):
        """Tangent gradient of ``log_prob``, i.e. the HMC force."""
        g = torch.func.vmap(torch.func.grad(self._energy_single))(x)
        return -self.coupling * project(x, g)

    def random(self, batch_size, L, *, rng):
        """Hot start: independent uniform unit vectors at every site."""
        x = torch.randn((batch_size, self.Nc, L, L), generator=rng, device=rng.device)
        return x / (x**2).sum(1, keepdim=True).sqrt()

    def cooling_sweep(self, x):
        """One zero-temperature sweep (both checkerboard parities)."""
        return self.cool(self.cool(x, parity=0), parity=1)


class O3(_SphereTheory):
    """O(3) model, ``S = -beta sum_<rs> X_r . X_s``."""

    name = "o3"
    tag = "o3"
    N = 2
    Nc = 3

    def __init__(self, beta):
        self.beta = float(beta)
        self.coupling = self.beta

    def _energy_single(self, x):
        E = 0
        for mu in range(x.ndim - 1):
            E = E - (torch.roll(x, -1, dims=mu + 1) * x).sum()
        return E

    def cool(self, x, *, parity):
        """Replace the sites of one parity by their normalized neighbour sum."""
        neighbor_sum = torch.zeros_like(x)
        for dim in range(2, x.ndim):
            neighbor_sum += torch.roll(x, 1, dims=dim)
            neighbor_sum += torch.roll(x, -1, dims=dim)
        norm = (neighbor_sum**2).sum(1, keepdim=True).sqrt()
        proposal = neighbor_sum / norm.clamp_min(torch.finfo(x.dtype).tiny)
        proposal = torch.where(norm > 0, proposal, x)
        return torch.where(_checkerboard(x, parity), proposal, x)

    def __repr__(self):
        return f"O3(beta={self.beta})"


class CPN(_SphereTheory):
    """CP^{N-1} model with quartic action, ``S = -beta N sum_<rs> |z_r^dagger z_s|^2``."""

    name = "cp"

    def __init__(self, N, beta):
        if N < 3:
            raise ValueError("use O3 for CP^1; CPN expects N >= 3")
        self.N = int(N)
        self.Nc = 2 * self.N
        self.tag = f"cp{self.N - 1}"
        self.beta = float(beta)
        self.coupling = self.N * self.beta

    def _energy_single(self, x):
        E = 0
        n = x.shape[0] // 2
        ix = torch.cat([x[n:], -x[:n]], dim=0)  # components of i*z
        for mu in range(x.ndim - 1):
            x_fwd = torch.roll(x, -1, dims=mu + 1)
            E = E - (x_fwd * x).sum(0)**2 - (x_fwd * ix).sum(0)**2
        return E.sum()

    def cool(self, x, *, parity):
        """Power-iteration step towards the leading eigenvector of
        ``M_r = sum_<s> z_s z_s^dagger``, keeping the U(1) phase of ``z_r``."""
        n = x.shape[1] // 2
        tiny = torch.finfo(x.dtype).tiny
        proposal = x.clone()
        neighbor_sum = torch.zeros_like(proposal)
        for dim in range(2, x.ndim):
            for shift in (-1, 1):
                y = torch.roll(x, shifts=shift, dims=dim)
                iy = torch.cat([-y[:, n:], y[:, :n]], dim=1)
                proj_real = torch.sum(y * proposal, dim=1, keepdim=True)
                proj_imag = torch.sum(iy * proposal, dim=1, keepdim=True)
                neighbor_sum += y * proj_real + iy * proj_imag
        norm = (neighbor_sum**2).sum(dim=1, keepdim=True).sqrt()
        proposal = neighbor_sum / norm.clamp_min(tiny)
        # rotate the phase of the proposal onto the phase of the old z_r
        i_prop = torch.cat([-proposal[:, n:], proposal[:, :n]], dim=1)
        real_phase = torch.sum(x * proposal, dim=1, keepdim=True)
        imag_phase = torch.sum(x * i_prop, dim=1, keepdim=True)
        phase_norm = (real_phase**2 + imag_phase**2).sqrt().clamp_min(tiny)
        proposal = proposal * (real_phase / phase_norm) + i_prop * (imag_phase / phase_norm)
        return torch.where(_checkerboard(x, parity), proposal, x)

    def __repr__(self):
        return f"CPN(N={self.N}, beta={self.beta})"


def make_theory(tag, beta):
    """``tag`` is ``"o3"`` or ``"cp<N-1>"`` (e.g. ``"cp2"``, ``"cp3"``)."""
    if tag == "o3":
        return O3(beta)
    if tag.startswith("cp"):
        return CPN(int(tag[2:]) + 1, beta)
    raise ValueError(f"unknown theory {tag!r}")


def _checkerboard(x, parity):
    shape = x.shape[2:]
    coords = torch.meshgrid(*(torch.arange(L, device=x.device) for L in shape), indexing="ij")
    mask = (sum(coords) % 2) == parity
    return mask.reshape((1, 1) + mask.shape)


# ---------------------------------------------------------------------------
# Cluster algorithm for the O(3) ground truth (numpy, one configuration).
# ---------------------------------------------------------------------------

def swendsen_wang_update(spins, *, beta, rng):
    """Embedded-Ising Swendsen-Wang update of one O(3) field ``(3, L, L)``, in place.

    A random direction ``r`` is drawn, bonds are activated with probability
    ``1 - exp(-2 beta (r.s_x)(r.s_y))`` and every cluster is reflected
    ``s -> s - 2 (r.s) r`` with probability 1/2.
    """
    latt_shape = spins.shape[1:]
    Nd = len(latt_shape)
    r = rng.normal(size=spins.shape[0])
    r /= np.linalg.norm(r)
    ell = np.tensordot(spins, r, axes=([0], [0]))
    bonds = np.zeros(latt_shape + (Nd,), dtype=np.uint8)
    for mu in range(Nd):
        p = 1.0 - np.exp(-2.0 * beta * ell * np.roll(ell, -1, axis=mu))
        bonds[..., mu] = rng.random(latt_shape) < p
    n_cluster, labels = _clusters(bonds)
    flip = rng.integers(2, size=n_cluster, dtype=np.uint8)
    mask = flip[labels].astype(bool)
    spins[np.broadcast_to(mask, spins.shape)] -= 2.0 * (ell[mask] * r[:, None]).flatten()


def _clusters(bonds):
    Nd = bonds.shape[-1]
    V = bonds[..., 0].size
    inds = np.arange(V).reshape(bonds.shape[:-1])
    neighbors = np.stack([np.roll(inds, -1, axis=mu) for mu in range(Nd)], axis=-1)
    indices = neighbors[bonds == 1].flatten()
    indptr = np.insert(np.cumsum(np.sum(bonds, axis=-1).flatten()), 0, 0)
    graph = sp.sparse.csr_array((np.ones(indices.shape), indices, indptr), shape=(V, V))
    n_cluster, labels = sp.sparse.csgraph.connected_components(graph, directed=False)
    return n_cluster, labels.reshape(bonds.shape[:-1])
