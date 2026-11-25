"""Tests: run with ``pytest tests``.  CPU only, about a minute."""
import math
from pathlib import Path

import pytest
import torch

import jarzynskiirg as jirg
from jarzynskiirg.io import WEIGHTS
from jarzynskiirg.manifold import leapfrog, normalize, project, rotate
from jarzynskiirg.rex import ReplicaLadder

REFERENCE = Path(__file__).parent / "data" / "production_reference.pt"
TAGS = sorted(p.name for p in WEIGHTS.iterdir() if p.is_dir())


def gen(seed):
    return torch.Generator().manual_seed(seed)


@pytest.fixture(autouse=True)
def float64():
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


# ---------------------------------------------------------------- production reference
@pytest.mark.parametrize("name", ["o3_beta1.4", "cp2_beta1.5", "cp3_beta1.3"])
def test_matches_production_code(name):
    """Outputs of the production code (annealing-work, float64) on fixed inputs."""
    ref = torch.load(REFERENCE, weights_only=True)[name]
    flow, theory, _ = jirg.load_model(WEIGHTS / name / "flow.pt", dtype=torch.float64)
    energy, _, _ = jirg.load_model(WEIGHTS / name / "energy.pt", dtype=torch.float64)
    joint = jirg.JointCoarseFine(theory, 2.0)
    x, y, t = ref["x"], ref["y"], ref["t"]
    close = lambda a, b: torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
    close(joint.log_prob(x, y), ref["log_p_xy"])
    close(joint.score_x(x, y), ref["score_x"])
    close(joint.blocking.log_prob(y, x), ref["log_T"])
    F, div = flow(x, y, t)
    close(F, ref["flow_F"])
    close(div, ref["flow_div"])
    E, s = jirg.energy_and_score(energy, y)
    close(E, ref["energy"])
    close(s, ref["energy_score"])
    torch.manual_seed(99)
    x_traj, logw, _, _ = jirg.annealed_trajectory(x, y, joint=joint, flow=flow, n_anneal=3)
    close(x_traj, ref["traj_x"])
    close(logw, ref["traj_logw"])
    torch.manual_seed(7)
    _, logw1, _, path = jirg.annealed_trajectory(x, y, joint=joint, flow=flow, n_anneal=1, keep_path=True)
    close(logw1, ref["pathwise_logw"])
    close(jirg.pathwise_score(y, path, joint=joint, flow=flow), ref["pathwise_score"])


# ---------------------------------------------------------------- weights
@pytest.mark.parametrize("tag", TAGS)
def test_pretrained_weights(tag):
    name, beta = tag.split("_beta")
    flow, energy, theory, kappa = jirg.load_pretrained(name, float(beta), dtype=torch.float64)
    assert theory.tag == name and math.isclose(theory.beta, float(beta)) and kappa == 2.0
    x, y = theory.random(2, 8, rng=gen(0)).double(), theory.random(2, 4, rng=gen(1)).double()
    F, div = flow(x, y, torch.full((2,), 0.5))
    assert torch.isfinite(F).all() and torch.isfinite(div).all() and torch.isfinite(energy(y)).all()
    assert (F * x).sum(1).abs().max() < 1e-12  # the drift is tangent


# ---------------------------------------------------------------- theory and blocking
def test_cp1_is_o3():
    o3 = jirg.make_theory("o3", 1.3)
    z = torch.randn(3, 4, 6, 6, generator=gen(2))
    z = z / z.norm(dim=1, keepdim=True)
    z1, z2 = torch.complex(z[:, 0], z[:, 2]), torch.complex(z[:, 1], z[:, 3])
    X = torch.stack([2 * (z1.conj() * z2).real, 2 * (z1.conj() * z2).imag, z1.abs()**2 - z2.abs()**2], 1)
    zc = torch.complex(z[:, :2], z[:, 2:])
    S_cp1 = sum(-2 * 1.3 * (zc.conj() * torch.roll(zc, -1, d)).sum(1).abs().square().sum((1, 2)) for d in (2, 3))
    torch.testing.assert_close(S_cp1 - o3.action(X), torch.full((3,), -1.3 * 2 * 36))


@pytest.mark.parametrize("tag,factorial", [("cp2", 2), ("cp3", 6)])
def test_bingham_normalization(tag, factorial):
    """int dmu(y) exp(P sum_s |y^dagger z_s|^2) = (N-1)! exp[lambda_1..lambda_N]  (App. A)."""
    theory = jirg.make_theory(tag, 0.2)
    N, blocking = theory.N, jirg.make_blocking(theory, 2.0)
    X = blocking.blocks(theory.random(4, 2, rng=gen(3)).double())
    y = theory.random(200_000, 1, rng=gen(4)).double()[..., 0, 0]
    zy, zx = torch.complex(y[:, :N], y[:, N:]), torch.complex(X[..., :N, :], X[..., N:, :]).reshape(4, N, 4)
    overlap = torch.einsum("mi,bis->bms", zy.conj(), zx).abs().square().sum(-1)
    ratio = torch.exp(blocking.P * overlap).mean(1) / blocking.log_norm(X).flatten().exp()
    torch.testing.assert_close(ratio, torch.full((4,), float(factorial)), rtol=0.02, atol=0)


def test_blocking_samplers_follow_kernel():
    """The mean of y ~ T(y|x) matches a self-normalized importance estimate under T.
    (For CP, several Gibbs sweeps; production used one sweep from a uniform start.)"""
    for tag in ("o3", "cp2"):
        theory = jirg.make_theory(tag, 0.5)
        blocking = jirg.make_blocking(theory, 2.0)
        x = theory.random(1, 2, rng=gen(5)).double().expand(20_000, -1, -1, -1)
        kwargs = {} if tag == "o3" else {"n_sweeps": 20}
        samples = blocking.sample(x, rng=gen(6), **kwargs).double()
        n = theory.N
        if tag == "o3":
            stat = lambda y: y[:, 2, 0, 0]
        else:
            stat = lambda y: (y[:, 0, 0, 0]**2 + y[:, n, 0, 0]**2)
        uniform = theory.random(20_000, 1, rng=gen(7)).double()
        w = torch.softmax(blocking.log_prob(uniform, x), 0)
        assert abs(float(stat(samples).mean() - (w * stat(uniform)).sum())) < 0.03


def test_hmc_leapfrog_is_reversible():
    theory = jirg.make_theory("cp2", 1.3)
    x = normalize(theory.random(2, 6, rng=gen(8)).double())
    pi = project(x, torch.randn(x.shape, generator=gen(9)))
    x1, pi1 = leapfrog(x, pi, force=theory.score, n_leap=10, dtau=0.05)
    x2, _ = leapfrog(x1, -pi1, force=theory.score, n_leap=10, dtau=0.05)
    torch.testing.assert_close(x2, x, rtol=0, atol=1e-11)


# ---------------------------------------------------------------- networks
def test_flow_divergence_is_exact():
    flow, theory, _ = jirg.load_model(WEIGHTS / "o3_beta1.4" / "flow.pt", dtype=torch.float64)
    x = normalize(theory.random(1, 8, rng=gen(10)).double())
    y = normalize(theory.random(1, 4, rng=gen(11)).double())
    t = torch.tensor([0.3])
    _, div = flow(x, y, t)
    J = torch.autograd.functional.jacobian(lambda v: flow.drift(v.view_as(x), y, t).flatten(), x.flatten())
    xs = x[0].reshape(3, 64)
    Pi = torch.eye(192) - torch.einsum("as,bs,st->asbt", xs, xs, torch.eye(64)).reshape(192, 192)
    torch.testing.assert_close(div[0], torch.trace(J @ Pi), rtol=1e-10, atol=1e-10)


def test_energy_invariances():
    o3_energy, o3, _ = jirg.load_model(WEIGHTS / "o3_beta1.4" / "energy.pt", dtype=torch.float64)
    y = o3.random(2, 6, rng=gen(12)).double()
    R, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen(13)))
    torch.testing.assert_close(o3_energy(torch.einsum("ab,nbij->naij", R, y)), o3_energy(y))
    cp_energy, cp, _ = jirg.load_model(WEIGHTS / "cp3_beta1.3" / "energy.pt", dtype=torch.float64)
    y = cp.random(2, 6, rng=gen(14)).double()
    z = torch.complex(y[:, :4], y[:, 4:])
    U, _ = torch.linalg.qr(torch.complex(torch.randn(4, 4, generator=gen(15)), torch.randn(4, 4, generator=gen(16))))
    z = torch.exp(2j * math.pi * torch.rand(2, 1, 6, 6, generator=gen(17))) * torch.einsum("ab,nbij->naij", U, z)
    torch.testing.assert_close(cp_energy(torch.cat([z.real, z.imag], 1)), cp_energy(y))


def test_pathwise_score_is_gradient_of_logw():
    """With n_anneal = 1 and a fixed start, log w(y) is a smooth function of y and the
    pathwise score is its tangent gradient."""
    flow, theory, _ = jirg.load_model(WEIGHTS / "cp2_beta1.5" / "flow.pt", dtype=torch.float64)
    joint = jirg.JointCoarseFine(theory, 2.0)
    x0 = normalize(theory.random(1, 8, rng=gen(18)).double())
    y = normalize(theory.random(1, 4, rng=gen(19)).double())
    v = project(y, torch.randn(y.shape, generator=gen(20)))

    def logw(y):
        return jirg.annealed_trajectory(x0, y, joint=joint, flow=flow, n_anneal=1, n_mcmc=0)[1]

    _, _, _, path = jirg.annealed_trajectory(x0, y, joint=joint, flow=flow, n_anneal=1, n_mcmc=0, keep_path=True)
    score = jirg.pathwise_score(y, path, joint=joint, flow=flow)
    eps = 1e-5
    finite_diff = (logw(rotate(y, eps * v)[0]) - logw(rotate(y, -eps * v)[0])) / (2 * eps)
    torch.testing.assert_close(finite_diff, (score * v).sum((1, 2, 3)), rtol=1e-6, atol=1e-6)


def test_rex_swap_acceptance_is_symmetric():
    """Two identical rungs always swap; the ladder keeps the multiset of states."""
    theory = jirg.make_theory("o3", 1.4)
    ladder = ReplicaLadder(jirg.JointCoarseFine(theory, 2.0), n_anneal=6, L=8, rng=gen(21))
    ladder.t = torch.zeros(6)
    before = ladder.y.clone()
    accepted = ladder.swap(rng=gen(22))
    assert accepted.all()
    torch.testing.assert_close(ladder.y.sum(0), before.sum(0))
