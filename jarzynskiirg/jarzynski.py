"""Flow-improved annealing at fixed coarse field and the Jarzynski estimators.

At fixed ``y`` the fine field is moved along ``p_t(x|y) ~ p(x, y)^t``,
``t_k = k / n_anneal``, starting from the uniform (hot) distribution at
``t = 0``.  Every step is a flow map ``t_k -> t_{k+1}`` followed by ``n_mcmc``
HMC updates at ``t_{k+1}``.  The log-weight accumulates

    log w += log det J_k + t_{k+1} log p(x_flow, y) - t_k log p(x_pre, y),

and by the Jarzynski equality ``E[w] = p_c(y)`` up to a ``y``-independent
constant.
"""
import math

import torch

from .manifold import expand_n, hmc_update, integrate_flow, project


def annealed_trajectory(x, y, *, joint, flow, n_anneal, n_flow_step=5, n_mcmc=1,
                        hmc_tau=0.5, hmc_n_leap=10, keep_path=False):
    """Run one annealed path per batch element.

    Returns the final ``x``, the float64 log-weights ``log w`` (on the CPU if
    ``x`` lives on MPS, which has no float64), the mean HMC acceptance and,
    with ``keep_path``, the list of ``(x_pre, x_flow)`` pairs needed by
    :func:`pathwise_score`.
    """
    batch = x.shape[0]
    logw_device = "cpu" if x.device.type == "mps" else x.device
    logw = torch.zeros(batch, device=logw_device, dtype=torch.float64)
    acc = torch.zeros(batch, device=x.device, dtype=x.dtype)
    path = []
    with torch.no_grad():
        for step in range(n_anneal):
            ti, tf = step / n_anneal, (step + 1) / n_anneal
            t_i = torch.full((batch,), ti, device=x.device, dtype=x.dtype)
            t_f = torch.full((batch,), tf, device=x.device, dtype=x.dtype)
            x_pre = x
            lp_pre = joint.log_prob(x_pre, y)
            if n_flow_step > 0:
                x_flow, dlogJ = integrate_flow(
                    x_pre, t_i, t_f, flow=lambda z, t: flow(z, y, t), n_step=n_flow_step)
            else:
                x_flow, dlogJ = x_pre, torch.zeros(batch, device=x.device, dtype=x.dtype)
            lp_flow = joint.log_prob(x_flow, y)
            logw = logw + (dlogJ + tf * lp_flow - ti * lp_pre).to(logw_device).to(torch.float64)
            if keep_path:
                path.append((x_pre, x_flow))
            x = x_flow
            for _ in range(n_mcmc):
                x, accepted = hmc_update(
                    x, action=lambda z: -t_f * joint.log_prob(z, y),
                    force=lambda z: expand_n(t_f, z.ndim - 1) * joint.score_x(z, y),
                    n_leap=hmc_n_leap, dtau=hmc_tau / hmc_n_leap)
                acc += accepted.to(x.dtype)
    return x, logw, acc / max(1, n_anneal * n_mcmc), path


def pathwise_score(y, path, *, joint, flow, n_flow_step=5):
    """Gradient of ``log w`` with respect to ``y`` along one trajectory.

    Each block ``k`` is differentiated at fixed ``x_pre`` (HMC is treated as a
    stop-gradient): through ``t_{k+1} log p(x_flow, y)``, through
    ``-t_k log p(x_pre, y)``, and through the flow map ``x_pre -> x_flow`` and
    its log-Jacobian, via a vector-Jacobian product.  Averaged over
    trajectories with weights ``softmax(log w)`` it estimates
    ``grad_y log p_c(y)``: for ``n_anneal = 1`` this is the stepwise score
    estimator of the paper (its covariance term vanishes at ``t = 0``); for
    more steps it is its gradient term, with every step weighted by the final
    ``log w``.
    """
    n_anneal = len(path)
    batch = y.shape[0]
    y = y.detach()

    def block(x_pre, x_flow, ti, tf):
        gx_f, gy_f = torch.func.grad(
            lambda x, y: (tf * joint.log_prob(x, y)).sum(), argnums=(0, 1))(x_flow, y)
        gy_i = torch.func.grad(
            lambda x, y: (-ti * joint.log_prob(x, y)).sum(), argnums=1)(x_pre, y)

        def flow_map(x, y):
            return integrate_flow(x, ti, tf, flow=lambda z, t: flow(z, y, t), n_step=n_flow_step)

        _, vjp = torch.func.vjp(flow_map, x_pre, y)
        _, gy_flow = vjp((gx_f, torch.ones_like(ti)))
        return gy_f + gy_i + gy_flow

    grad = torch.zeros_like(y)
    for step in reversed(range(n_anneal)):
        x_pre, x_flow = path[step]
        ti = torch.full((batch,), step / n_anneal, device=y.device, dtype=y.dtype)
        tf = torch.full((batch,), (step + 1) / n_anneal, device=y.device, dtype=y.dtype)
        grad = grad + block(x_pre.detach(), x_flow.detach(), ti, tf).detach()
    return project(y, grad)


def jarzynski_estimates(y, *, joint, flow, n_x_per_y, n_anneal, n_flow_step=5,
                        n_mcmc=1, hmc_tau=0.5, hmc_n_leap=10, rng, score=True):
    """Jarzynski estimates of ``log p_c(y)`` and (optionally) of its score.

    ``n_x_per_y`` independent trajectories start from hot fine fields drawn
    with ``rng``.  Returns a dict with ``logw`` ``(n_x_per_y, batch)``,
    ``log_p`` (log-mean-exp of ``logw``), ``ess`` (normalized effective sample
    size per ``y``) and ``score`` (the softmax(logw)-weighted pathwise score).
    """
    L = 2 * y.shape[-1]
    logws, scores = [], []
    for _ in range(n_x_per_y):
        x0 = joint.theory.random(y.shape[0], L, rng=rng)
        _, logw, _, path = annealed_trajectory(
            x0, y, joint=joint, flow=flow, n_anneal=n_anneal, n_flow_step=n_flow_step,
            n_mcmc=n_mcmc, hmc_tau=hmc_tau, hmc_n_leap=hmc_n_leap, keep_path=score)
        logws.append(logw)
        if score:
            scores.append(pathwise_score(y, path, joint=joint, flow=flow, n_flow_step=n_flow_step))
    logw = torch.stack(logws)
    out = dict(logw=logw, log_p=log_mean_exp(logw), ess=ess(logw))
    if score:
        weights = torch.softmax(logw.to(y.dtype).to(y.device), dim=0)
        out["score"] = (weights[:, :, None, None, None] * torch.stack(scores)).sum(dim=0)
    return out


def log_mean_exp(logw, dim=0):
    return torch.logsumexp(logw, dim) - math.log(logw.shape[dim])


def ess(logw, dim=0):
    """Normalized effective sample size ``(sum w)^2 / (n sum w^2)`` in [1/n, 1]."""
    return torch.exp(2 * torch.logsumexp(logw, dim) - torch.logsumexp(2 * logw, dim)) / logw.shape[dim]
