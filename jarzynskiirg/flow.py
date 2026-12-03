"""Conditional drift ``G_theta(x, y, t)`` of the upscaling stochastic normalizing flow.

The network is ultra-local and site-factorized:

1. ``PreProcess*`` builds a context for every fine site from a KxK patch of
   the fine field ``x`` (masked convolution: the site itself is excluded) and
   from the coarse field ``y`` (convolution + 2x transposed convolution).
   For CP^{N-1} the inputs are first mapped to the U(1)-invariant entries of
   ``z z^dagger``.
2. ``ContextNetMLP`` mixes the x, y and t encodings with a residual MLP.
3. ``OutputHeadDriftMLP`` maps ``(x_r, context_r, t)`` to an ambient vector and
   projects it on the tangent space at ``x_r``.

Because the context never depends on ``x_r``, the divergence of the drift is
the sum of single-site divergences, computed exactly with ``Nc`` VJPs per site
(O(V) instead of O(V^2)).
"""
import torch

from .manifold import expand_n


class MaskedConv(torch.nn.Module):
    """Convolution with the central tap of the kernel set to zero."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        mask = torch.ones_like(conv.weight[0, 0])
        mask[tuple(L // 2 for L in mask.shape)] = 0.0
        self.register_buffer("mask", mask)
        with torch.no_grad():
            conv.weight.mul_(self.mask)

    def forward(self, x):
        return self.conv._conv_forward(x, self.conv.weight * self.mask, self.conv.bias)


class LayerNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.bias = torch.nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean)**2).mean(dim=-1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class ResidualMLP(torch.nn.Module):
    def __init__(self, n_block, d_in, d_hidden):
        super().__init__()
        self.blocks = torch.nn.ModuleList([
            torch.nn.Sequential(
                LayerNorm(d_in),
                torch.nn.Linear(d_in, d_hidden), torch.nn.SiLU(),
                torch.nn.Linear(d_hidden, d_hidden), torch.nn.SiLU(),
                torch.nn.Linear(d_hidden, d_in),
            ) for _ in range(n_block)])

    def forward(self, x):
        for block in self.blocks:
            x = x + block(x)
        return x


def _time_encoder(d_hidden, d_out):
    return torch.nn.Sequential(
        torch.nn.Linear(1, d_hidden), torch.nn.SiLU(),
        torch.nn.Linear(d_hidden, d_hidden), torch.nn.SiLU(),
        torch.nn.Linear(d_hidden, d_out), LayerNorm(d_out))


class PreProcessO3(torch.nn.Module):
    """Patch features from the raw 3-vectors."""

    def __init__(self, ctx_K, ctx_H, *, Nc):
        super().__init__()
        assert ctx_K % 2 == 1, "kernel size must be odd"
        conv = lambda: torch.nn.Conv2d(Nc, ctx_H, ctx_K, padding_mode="circular", padding=ctx_K // 2)
        self.conv1 = MaskedConv(conv())
        self.conv2 = torch.nn.Sequential(conv(), torch.nn.ConvTranspose2d(ctx_H, ctx_H, 2, stride=2))

    def features(self, x):
        return x

    def forward(self, x, y):
        ctx_x = self.conv1(self.features(x)).moveaxis(1, -1)
        ctx_y = self.conv2(self.features(y)).moveaxis(1, -1)
        return ctx_x, ctx_y


class PreProcessCP(PreProcessO3):
    """Patch features from the N^2 real U(1) invariants of ``z z^dagger``."""

    def __init__(self, ctx_K, ctx_H, *, Nc):
        super().__init__(ctx_K, ctx_H, Nc=(Nc // 2)**2)
        self.register_buffer("upper_idx", torch.triu_indices(Nc // 2, Nc // 2, offset=1),
                             persistent=False)

    def _outer(self, x):
        z = x.view(2, x.shape[0] // 2, *x.shape[1:])  # (re/im, N, L, L)
        diag = torch.sum(z**2, dim=0)
        z_a, z_b = z[:, self.upper_idx[0]], z[:, self.upper_idx[1]]
        off_real = torch.sum(z_a * z_b, dim=0)
        off_imag = z_a[1] * z_b[0] - z_a[0] * z_b[1]
        return torch.cat([diag, off_real, off_imag], dim=0)

    def features(self, x):
        return torch.func.vmap(self._outer)(x)


class ContextNetMLP(torch.nn.Module):
    def __init__(self, n_block, d_in, d_hidden):
        super().__init__()
        self.net_x = ResidualMLP(1, d_in, d_hidden)
        self.net_y = ResidualMLP(1, d_in, d_hidden)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3 * d_in, d_hidden), torch.nn.SiLU(),
            torch.nn.Linear(d_hidden, d_in),
            ResidualMLP(n_block, d_in, d_hidden))
        self.enc_net = _time_encoder(d_hidden, d_in)

    def forward(self, x, y, t):
        x_enc = self.net_x(x)
        y_enc = self.net_y(y)
        t_enc = self.enc_net(expand_n(t, x.ndim - 1)) * torch.ones_like(x_enc)
        return self.net(torch.cat([x_enc, y_enc, t_enc], dim=-1))


class OutputHeadDriftMLP(torch.nn.Module):
    """Single-site drift, projected on the tangent space, and its exact divergence."""

    def __init__(self, d_in, d_hidden, *, Nc):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 * d_in + Nc, d_hidden), torch.nn.SiLU(),
            torch.nn.Linear(d_hidden, d_hidden), torch.nn.SiLU(),
            torch.nn.Linear(d_hidden, d_hidden), torch.nn.SiLU(),
            torch.nn.Linear(d_hidden, Nc))
        self.enc_net = _time_encoder(d_hidden, d_in)

    def _drift_single(self, x, ctx, t):
        F = self.net(torch.cat([x, ctx, self.enc_net(t[..., None])], dim=-1))
        return F - x * (x * F).sum(-1, keepdim=True)

    def _div_single(self, x, ctx, t):
        """Manifold divergence: trace of dF against the projected basis
        ``v_a = e_a - x (x.e_a)``, a tight frame of the tangent space."""
        _, vjp = torch.func.vjp(lambda x: self._drift_single(x, ctx, t), x)
        out = torch.tensor(0.0, device=x.device)
        for v in torch.eye(x.shape[-1], device=x.device):
            v = v - x * (x * v).sum(-1, keepdim=True)
            out = out + (vjp(v)[0] * v).sum()
        return out

    def forward(self, x, ctx, t):
        """``x``: (batch, sites, Nc), ``ctx``: (batch, sites, d_in), ``t``: (batch,)."""
        per_site = torch.func.vmap(self._drift_single, in_dims=(0, 0, None))
        return torch.func.vmap(per_site)(x, ctx, t)

    def div(self, x, ctx, t):
        per_site = torch.func.vmap(self._div_single, in_dims=(0, 0, None))
        return torch.func.vmap(lambda x, ctx, t: per_site(x, ctx, t).sum())(x, ctx, t)


class SiteConditionalDrift(torch.nn.Module):
    """``G_theta(x, y, t)``: returns the drift ``(B, Nc, 2L, 2L)`` and ``div G`` ``(B,)``."""

    def __init__(self, process, ctx_net, out_head):
        super().__init__()
        self.process = process
        self.ctx_net = ctx_net
        self.out_head = out_head

    def context(self, x, y, t):
        ctx_x, ctx_y = self.process(x, y)
        return self.ctx_net(ctx_x, ctx_y, t).flatten(1, 2)

    @staticmethod
    def _sites(x):
        return x.moveaxis(1, -1).flatten(1, 2)

    def drift(self, x, y, t):
        ctx = self.context(x, y, t)
        return self.out_head(self._sites(x), ctx, t).moveaxis(-1, 1).reshape(x.shape)

    def forward(self, x, y, t):
        ctx = self.context(x, y, t)
        F = self.out_head(self._sites(x), ctx, t).moveaxis(-1, 1).reshape(x.shape)
        return F, self.out_head.div(self._sites(x), ctx, t)


def build_flow(theory, *, ctx_K=7, ctx_H=64, ctx_n_block=2, rng=None):
    """Production architecture: K=7, H=64, two residual blocks (~0.3M parameters)."""
    Process = PreProcessO3 if theory.name == "o3" else PreProcessCP
    model = SiteConditionalDrift(
        Process(ctx_K, ctx_H, Nc=theory.Nc),
        ContextNetMLP(ctx_n_block, ctx_H, 2 * ctx_H),
        OutputHeadDriftMLP(ctx_H, 2 * ctx_H, Nc=theory.Nc))
    if rng is not None:
        for m in model.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_uniform_(m.weight.data, generator=rng)
                m.bias.data.fill_(0.0)
    return model
