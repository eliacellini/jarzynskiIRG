"""Multilevel sampling with the trained networks (paper Sec. 4).

coarse        HMC on the learned coarse action E(y)
upscale       fine fields x for every saved coarse y, either
                --method unbiased     annealed flow + HMC from a hot start;
                                      log w = log w_traj(x, y) + E(y) reweights to p(x)
                --method conditional  short annealed flow, then HMC on p(x|y)
                                      (biased by the residual mismatch of E)
ground-truth  direct fine-lattice sampling: Swendsen-Wang for O(3), HMC for CP

Every command writes one ``.pt`` file with per-configuration observables
(M, M2, chi, sk_min and Q after cooling) and prints ensemble means.

    python scripts/sample.py coarse --energy weights/cp2_beta1.5/energy.pt --L 18 \\
        --n-chains 128 --n-therm 1000 --n-meas 8 --n-skip 80 --hmc-n-leap 100 --out coarse.pt
    python scripts/sample.py upscale --coarse coarse.pt --flow weights/cp2_beta1.5/flow.pt \\
        --method unbiased --n-anneal 400 --n-x-per-y 10 --out fine.pt
    python scripts/sample.py ground-truth --theory cp2 --beta 1.5 --L 36 --out gt.pt
"""
import argparse
import math
import time

import numpy as np
import torch

import jarzynskiirg as jirg
from jarzynskiirg.energy import coarse_hmc_update
from jarzynskiirg.manifold import hmc_update
from jarzynskiirg.observables import cooled_charges, measure, xi_2nd
from jarzynskiirg.theory import swendsen_wang_update

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest="command", required=True)
common = argparse.ArgumentParser(add_help=False)
common.add_argument("--out", required=True)
common.add_argument("--seed", type=int, default=201236)
common.add_argument("--dtype", default="float64", choices=["float32", "float64"])
common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
common.add_argument("--cooling", default="0,1,2,5,10,20", help="cooling sweeps at which Q is measured")
common.add_argument("--batch-size", type=int, default=128)

c = sub.add_parser("coarse", parents=[common])
c.add_argument("--energy", required=True)
c.add_argument("--L", type=int, required=True, help="coarse lattice size")
c.add_argument("--n-chains", type=int, default=128)
c.add_argument("--n-therm", type=int, default=1000)
c.add_argument("--n-meas", type=int, default=8)
c.add_argument("--n-skip", type=int, default=100)
c.add_argument("--hmc-tau", type=float, default=1.0)
c.add_argument("--hmc-n-leap", type=int, default=20)

u = sub.add_parser("upscale", parents=[common])
u.add_argument("--coarse", required=True, help="output of the coarse command")
u.add_argument("--flow", required=True)
u.add_argument("--kappa", type=float, default=2.0)
u.add_argument("--method", choices=["unbiased", "conditional"], required=True)
u.add_argument("--n-x-per-y", type=int, default=10, help="unbiased: trajectories per y")
u.add_argument("--n-anneal", type=int, default=150, help="annealing steps (conditional: warm start)")
u.add_argument("--n-mcmc", type=int, default=1)
u.add_argument("--n-flow-step", type=int, default=5)
u.add_argument("--hmc-tau", type=float, default=0.5, help="HMC along the annealing path")
u.add_argument("--hmc-n-leap", type=int, default=10)
u.add_argument("--cond-therm", type=int, default=250, help="conditional: HMC steps before measuring")
u.add_argument("--cond-meas", type=int, default=10, help="conditional: measurements per y")
u.add_argument("--cond-skip", type=int, default=10)
u.add_argument("--cond-tau", type=float, default=0.5)
u.add_argument("--cond-n-leap", type=int, default=25)

g = sub.add_parser("ground-truth", parents=[common])
g.add_argument("--theory", required=True)
g.add_argument("--beta", type=float, required=True)
g.add_argument("--L", type=int, required=True, help="fine lattice size")
g.add_argument("--n-chains", type=int, default=1)
g.add_argument("--n-therm", type=int, default=1000)
g.add_argument("--n-meas", type=int, default=1024)
g.add_argument("--n-skip", type=int, default=300, help="cluster updates or HMC steps between measurements")
g.add_argument("--hmc-tau", type=float, default=1.0)
g.add_argument("--hmc-n-leap", type=int, default=375)
args = p.parse_args()

dtype = getattr(torch, args.dtype)
device = torch.device(args.device)
torch.set_default_device(device)
torch.set_default_dtype(dtype)
rng = torch.Generator(device=device).manual_seed(args.seed)
torch.manual_seed(args.seed)
sweeps = tuple(int(s) for s in args.cooling.split(",")) if args.cooling else ()


def observe(x, theory):
    if x.device.type == "mps":  # no float64 / complex128 on MPS
        x = x.cpu()
    obs = {k: v.cpu() for k, v in measure(x, theory).items()}
    if sweeps:
        obs["Q"] = cooled_charges(x, theory, sweeps).cpu()
    return obs


def stack(rows):
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def report(obs, theory, L, logw=None):
    w = torch.ones(len(obs["chi"]), dtype=torch.float64) if logw is None else \
        torch.softmax(logw.double(), 0) * len(logw)
    mean = lambda v: float((w * v.double()).mean())
    chi, sk = mean(obs["chi"]), mean(obs["sk_min"])
    line = f"{theory} L={L}: M={mean(obs['M']):.5f} M2={mean(obs['M2']):.5f} chi={chi:.3f}"
    line += f" xi_2nd={xi_2nd(chi, sk, L):.3f}" if chi > sk else ""
    if "Q" in obs:
        line += f" chi_t(Q after {sweeps[-1]} cooling)={mean(obs['Q'][:, -1]**2) / L**2:.3e}"
    if logw is not None:
        line += f" ESS/N={float(jirg.ess(logw.double())):.3f}"
    print(line, flush=True)


t0 = time.time()
if args.command == "coarse":
    energy, theory, ckpt = jirg.load_model(args.energy, device=device, dtype=dtype)
    y = theory.random(args.n_chains, args.L, rng=rng)
    for _ in range(args.n_therm):
        y, _ = coarse_hmc_update(y, energy, tau=args.hmc_tau, n_leap=args.hmc_n_leap)
    configs, rows, acc = [], [], []
    for _ in range(args.n_meas):
        for _ in range(args.n_skip):
            y, a = coarse_hmc_update(y, energy, tau=args.hmc_tau, n_leap=args.hmc_n_leap)
            acc.append(float(a.double().mean()))
        configs.append(y.cpu())
        rows.append(observe(y, theory))
    obs = stack(rows)
    with torch.no_grad():
        energy_y = torch.cat([energy(c.to(device)).cpu() for c in configs])
    torch.save(dict(command="coarse", energy=args.energy, theory=theory.tag, beta=theory.beta,
                    L=args.L, y=torch.cat(configs), energy_y=energy_y,
                    observables=obs, acceptance=float(np.mean(acc)), args=vars(args)), args.out)
    print(f"HMC acceptance {np.mean(acc):.3f}")
    report(obs, theory, args.L)

elif args.command == "upscale":
    coarse = torch.load(args.coarse, map_location="cpu", weights_only=True)
    flow, theory, _ = jirg.load_model(args.flow, device=device, dtype=dtype)
    joint = jirg.JointCoarseFine(theory, args.kappa)
    ys, E_y = coarse["y"].to(device, dtype), coarse["energy_y"].to(device, dtype)
    L = 2 * ys.shape[-1]
    rows, logws, index = [], [], []
    if args.method == "unbiased":
        pairs = torch.arange(len(ys)).repeat_interleave(args.n_x_per_y)
        for chunk in pairs.split(args.batch_size):
            y = ys[chunk.to(device)]
            x0 = theory.random(len(chunk), L, rng=rng)
            x, logw_traj, _, _ = jirg.annealed_trajectory(
                x0, y, joint=joint, flow=flow, n_anneal=args.n_anneal, n_flow_step=args.n_flow_step,
                n_mcmc=args.n_mcmc, hmc_tau=args.hmc_tau, hmc_n_leap=args.hmc_n_leap)
            # q(y) ~ exp(-E(y)) sampled y; the trajectory weight estimates p_c(y)
            logws.append(logw_traj.cpu() + E_y[chunk.to(device)].to("cpu", torch.float64))
            rows.append(observe(x, theory))
            index.append(chunk)
    else:
        for chunk in torch.arange(len(ys)).split(args.batch_size):
            y = ys[chunk.to(device)]
            x0 = theory.random(len(chunk), L, rng=rng)
            x, _, _, _ = jirg.annealed_trajectory(
                x0, y, joint=joint, flow=flow, n_anneal=args.n_anneal, n_flow_step=args.n_flow_step,
                n_mcmc=args.n_mcmc, hmc_tau=args.hmc_tau, hmc_n_leap=args.hmc_n_leap)
            step = lambda x: hmc_update(x, action=lambda z: -joint.log_prob(z, y),
                                        force=lambda z: joint.score_x(z, y),
                                        n_leap=args.cond_n_leap, dtau=args.cond_tau / args.cond_n_leap)[0]
            with torch.no_grad():
                for _ in range(args.cond_therm):
                    x = step(x)
                for _ in range(args.cond_meas):
                    for _ in range(args.cond_skip):
                        x = step(x)
                    rows.append(observe(x, theory))
                    index.append(chunk)
    obs = stack(rows)
    logw = torch.cat(logws) if logws else None
    torch.save(dict(command="upscale", method=args.method, flow=args.flow, coarse=args.coarse,
                    theory=theory.tag, beta=theory.beta, L=L, coarse_index=torch.cat(index),
                    observables=obs, logw=logw, args=vars(args)), args.out)
    report(obs, theory, L, logw)

else:
    theory = jirg.make_theory(args.theory, args.beta)
    rows = []
    if theory.name == "o3":
        np_rng = np.random.default_rng(args.seed)
        fields = [theory.random(1, args.L, rng=rng)[0].cpu().double().numpy() for _ in range(args.n_chains)]
        for f in fields:
            for _ in range(args.n_therm):
                swendsen_wang_update(f, beta=theory.beta, rng=np_rng)
        for _ in range(args.n_meas):
            for f in fields:
                for _ in range(args.n_skip):
                    swendsen_wang_update(f, beta=theory.beta, rng=np_rng)
            rows.append(observe(torch.tensor(np.stack(fields), dtype=dtype), theory))
    else:
        x = theory.random(args.n_chains, args.L, rng=rng)
        step = lambda x: hmc_update(x, action=theory.action, force=theory.score,
                                    n_leap=args.hmc_n_leap, dtau=args.hmc_tau / args.hmc_n_leap)[0]
        with torch.no_grad():
            for _ in range(args.n_therm):
                x = step(x)
            for _ in range(args.n_meas):
                for _ in range(args.n_skip):
                    x = step(x)
                rows.append(observe(x, theory))
    obs = stack(rows)
    torch.save(dict(command="ground-truth", theory=theory.tag, beta=theory.beta, L=args.L,
                    observables=obs, args=vars(args)), args.out)
    report(obs, theory, args.L)
print(f"done in {time.time() - t0:.0f} s -> {args.out}")
