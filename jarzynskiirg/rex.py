"""Training of the upscaling flow: path-gradient loss on a replica-exchange ladder.

For ``S_t(x|y) = -t log p(x, y)`` a drift ``G`` that transports ``p_t(x|y)``
exactly makes the work rate

    zeta(x) = dS_t/dt - div G + G . grad S_t

independent of ``x`` (equal to ``-d_t log Z_t(y)``).  The loss is the
infinitesimal path gradient ``E[G_theta . grad zeta_{theta frozen}] / V``, whose
gradient flows only through the first factor.  Training samples come
from a persistent ladder of chains at fixed ``t_i = i / (n - 1)``, updated by
HMC at fixed ``y`` and by swaps of full ``(x, y)`` states between neighbours.
"""
import torch

from .blocking import cooled_coarse_fields
from .manifold import expand_n, hmc_update


def residual(x, y, t, flow, joint, *, volume):
    """Work rate per site, ``zeta(x, y, t) / V``."""
    dSdt = -joint.log_prob(x, y)
    gradS = -expand_n(t, x.ndim - 1) * joint.score_x(x, y)
    F, divF = flow(x, y, t)
    return (dSdt - divF + (F * gradS).flatten(1).sum(1)) / volume


def path_gradient_loss(flow, joint, *, volume):
    """Returns ``loss_fn(x, y, t) -> (loss, zeta / V)``, both of shape ``(batch,)``."""
    def frozen(x, y, t):
        state = {name: p.detach() for name, p in flow.named_parameters()}
        state.update(dict(flow.named_buffers()))
        return torch.func.functional_call(flow, state, (x, y, t))

    def loss_fn(x, y, t):
        F = flow.drift(x, y, t)
        zeta, loss = torch.func.jvp(
            lambda x: residual(x, y, t, frozen, joint, volume=volume), (x,), (F,))
        return loss, zeta

    return loss_fn


class ReplicaLadder:
    """Persistent chains ``(x_i, y_i)`` at times ``t_i = linspace(0, 1, n_anneal)``.

    Rung 0 is refreshed from ``rho(y) x uniform(x)``, with ``rho`` the synthetic
    cooled coarse distribution.  Swapping full states with log acceptance
    ``(t_j - t_i)(log p(x_i, y_i) - log p(x_j, y_j))`` leaves invariant the product
    of ``rho(y) p(x, y)^{t_i}``; the coarse marginal therefore differs between
    rungs, which only reweights the training data of the conditional flow.
    """

    def __init__(self, joint, *, n_anneal, L, rng):
        self.joint = joint
        self.theory = joint.theory
        self.L = L
        self.t = torch.linspace(0.0, 1.0, n_anneal, device=rng.device)
        self.y = cooled_coarse_fields(self.theory, n_anneal, L // 2, rng=rng)
        self.x = torch.zeros((n_anneal, self.theory.Nc, L, L), device=rng.device)
        self.x[:, 0] = 1.0  # cold start helps HMC get started
        self.parity = 0

    def refresh(self, *, rng):
        self.y[:1] = cooled_coarse_fields(self.theory, 1, self.L // 2, rng=rng)
        self.x[:1] = self.theory.random(1, self.L, rng=rng)

    @torch.no_grad()
    def hmc(self, *, tau, n_leap):
        t, y, joint = self.t, self.y, self.joint
        self.x, acc = hmc_update(
            self.x, action=lambda x: -t * joint.log_prob(x, y),
            force=lambda x: expand_n(t, x.ndim - 1) * joint.score_x(x, y),
            n_leap=n_leap, dtau=tau / n_leap)
        return acc

    @torch.no_grad()
    def swap(self, *, rng):
        """Propose swaps between neighbours (2k, 2k+1) or (2k+1, 2k+2), alternating."""
        n = self.x.shape[0]
        i = torch.arange(self.parity, n - 1, 2, device=self.x.device)
        self.parity = 1 - self.parity
        if len(i) == 0:
            return torch.zeros(0, dtype=torch.bool)
        j = i + 1
        lp = self.joint.log_prob(self.x, self.y)
        log_acc = (self.t[j] - self.t[i]) * (lp[i] - lp[j])
        accept = torch.rand(log_acc.shape, generator=rng, device=rng.device) < log_acc.exp()
        a, b = i[accept], j[accept]
        self.x[a], self.x[b] = self.x[b].clone(), self.x[a].clone()
        self.y[a], self.y[b] = self.y[b].clone(), self.y[a].clone()
        return accept

    def conditional_variance(self, flow, *, n_sweeps, tau, n_leap):
        """Validation metric (PINN loss): ``Var_x(zeta) / V`` per rung over
        ``n_sweeps`` HMC sweeps at fixed ``y`` (zero for a perfect flow).
        Advances the chains."""
        volume = self.L**2
        values = []
        for _ in range(n_sweeps):
            self.hmc(tau=tau, n_leap=n_leap)
            with torch.no_grad():
                values.append(residual(self.x, self.y, self.t, flow, self.joint, volume=volume))
        return volume * torch.stack(values).var(dim=0, correction=0)
