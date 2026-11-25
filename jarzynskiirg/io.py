"""Checkpoints: ``{"kind", "theory", "beta", "kappa", "architecture", "training",
"state_dict"}``, loadable with ``torch.load(..., weights_only=True)``."""
from pathlib import Path

import torch

from .energy import build_energy
from .flow import build_flow
from .theory import make_theory

WEIGHTS = Path(__file__).resolve().parent.parent / "weights"


def save_model(path, model, *, kind, theory, kappa, architecture, training=None, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(kind=kind, theory=theory.tag, beta=theory.beta, kappa=kappa,
                   architecture=dict(architecture), training=dict(training or {}), **extra,
                   state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_model(path, *, device="cpu", dtype=torch.float32, freeze=True):
    """Rebuild a flow or energy network.  Returns ``(model, theory, checkpoint)``.

    ``freeze`` turns off ``requires_grad``.  Note that on CPU this can change
    which convolution kernel PyTorch picks, and hence the last bits of the
    output: production froze the networks for sampling but not the flow
    used to train the coarse action, and the scripts do the same.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    theory = make_theory(ckpt["theory"], ckpt["beta"])
    build = {"flow": build_flow, "energy": build_energy}[ckpt["kind"]]
    model = build(theory, **ckpt["architecture"])
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device=device, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(not freeze)
    return model, theory, ckpt


def load_pretrained(tag, beta, *, device="cpu", dtype=torch.float32, root=WEIGHTS):
    """Production networks of the paper, e.g. ``load_pretrained("cp2", 1.5)``.

    Returns ``(flow, energy, theory, kappa)``.
    """
    folder = Path(root) / f"{tag}_beta{beta:.1f}"
    flow, theory, flow_ckpt = load_model(folder / "flow.pt", device=device, dtype=dtype)
    energy, _, _ = load_model(folder / "energy.pt", device=device, dtype=dtype)
    return flow, energy, theory, flow_ckpt["kappa"]
