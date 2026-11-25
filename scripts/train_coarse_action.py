"""Learn the coarse action by score matching on Jarzynski targets (paper Sec. 3.4).

For every batch of synthetic (cooled) coarse fields ``y`` the trained flow runs
``n_x_per_y`` annealed trajectories per ``y``; the pathwise estimator gives
``grad_y log p_c(y)`` and the energy network is fitted with

    loss = mean |(-grad_y E(y))_tangent - score_target(y)|^2.

Production: 1 annealing step and 4 trajectories per y for training, 32 y per
batch, 10^4 AdamW steps (lr 6e-4 for O(3), 7e-4 for CP; gradient clipping
1e4 / 1e2); validation targets from 100 annealing steps and 256 trajectories.

    python scripts/train_coarse_action.py --flow weights/cp2_beta1.5/flow.pt --out runs/energy_cp2_b1.5
"""
import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import jarzynskiirg as jirg

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--flow", required=True, help="trained flow checkpoint")
p.add_argument("--kappa", type=float, default=2.0)
p.add_argument("--L", type=int, default=32, help="fine lattice size used for training")
p.add_argument("--kernel-size", type=int, default=3)
p.add_argument("--channels", type=int, default=8)
p.add_argument("--n-layers", type=int, default=3)
p.add_argument("--y-batch", type=int, default=32)
p.add_argument("--n-x-per-y", type=int, default=4)
p.add_argument("--n-anneal", type=int, default=1)
p.add_argument("--n-mcmc", type=int, default=1)
p.add_argument("--n-flow-step", type=int, default=5)
p.add_argument("--hmc-tau", type=float, default=0.5)
p.add_argument("--hmc-n-leap", type=int, default=10)
p.add_argument("--steps", type=int, default=10_000)
p.add_argument("--lr", type=float, help="default: 6e-4 for O(3), 7e-4 for CP")
p.add_argument("--grad-clip", type=float, help="default: 1e4 for O(3), 1e2 for CP")
p.add_argument("--val-every", type=int, default=20)
p.add_argument("--val-n-y", type=int, default=16)
p.add_argument("--val-n-anneal", type=int, default=100)
p.add_argument("--val-n-x-per-y", type=int, default=256)
p.add_argument("--save-every", type=int, default=100)
p.add_argument("--seed", type=int, default=201234)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--out", required=True)
args = p.parse_args()

device = torch.device(args.device)
torch.set_default_device(device)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rng = torch.Generator(device=device).manual_seed(args.seed)
torch.manual_seed(args.seed)

# Production trained the coarse action with a flow whose parameters kept requires_grad.
flow, theory, _ = jirg.load_model(args.flow, device=device, freeze=False)
joint = jirg.JointCoarseFine(theory, args.kappa)
arch = dict(kernel_size=args.kernel_size, channels=args.channels, n_layers=args.n_layers)
energy = jirg.build_energy(theory, **arch).to(device)
is_o3 = theory.name == "o3"
lr = args.lr or (6e-4 if is_o3 else 7e-4)
grad_clip = args.grad_clip or (1e4 if is_o3 else 1e2)
optimizer = torch.optim.AdamW(energy.parameters(), lr=lr, weight_decay=0.0)
traj = dict(joint=joint, flow=flow, n_flow_step=args.n_flow_step, n_mcmc=args.n_mcmc,
            hmc_tau=args.hmc_tau, hmc_n_leap=args.hmc_n_leap)


def coarse_batch(n, generator):
    return jirg.cooled_coarse_fields(theory, n, args.L // 2, rng=generator)


# ---- validation set: fixed y, high-precision targets (computed once) ----
val_rng = torch.Generator(device=device).manual_seed(917263)
y_val = coarse_batch(args.val_n_y, val_rng)
val = jirg.jarzynski_estimates(y_val, n_x_per_y=args.val_n_x_per_y, n_anneal=args.val_n_anneal,
                              rng=val_rng, **traj) if args.val_every else None


def save(step):
    training = dict(score_estimator="pathwise", L=args.L, coarse_sampler="cooled",
                    n_anneal=args.n_anneal, n_x_per_y=args.n_x_per_y, n_mcmc=args.n_mcmc,
                    flow_n_step=args.n_flow_step, hmc_tau=args.hmc_tau, hmc_n_leap=args.hmc_n_leap,
                    y_batch_size=args.y_batch, steps=step, optimizer="AdamW", lr=lr,
                    weight_decay=0.0, grad_clip=grad_clip, validation_n_anneal=args.val_n_anneal,
                    validation_n_x_per_y=args.val_n_x_per_y)
    jirg.save_model(out / "energy.pt", energy, kind="energy", theory=theory, kappa=args.kappa,
                   architecture=arch, training=training, flow_checkpoint=str(args.flow))


log = open(out / "log.csv", "w", newline="")
writer = csv.writer(log)
writer.writerow(["step", "score_mse", "mean_ess", "val_score_mse", "seconds"])
t0 = time.time()
for step in range(1, args.steps + 1):
    y = coarse_batch(args.y_batch, rng)
    target = jirg.jarzynski_estimates(y, n_x_per_y=args.n_x_per_y, n_anneal=args.n_anneal,
                                     rng=rng, **traj)
    energy.train()
    _, pred = jirg.energy_and_score(energy, y, create_graph=True)
    loss = F.mse_loss(pred, target["score"])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(energy.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    val_mse = ""
    if val is not None and step % args.val_every == 0:
        energy.eval()
        val_mse = float(F.mse_loss(jirg.energy_and_score(energy, y_val)[1], val["score"]))
    row = [step, float(loss), float(target["ess"].mean()), val_mse, round(time.time() - t0, 1)]
    writer.writerow(row)
    log.flush()
    if val_mse != "" or step % 100 == 0:
        print(" ".join(f"{k}={v}" for k, v in zip(["step", "mse", "ess", "val_mse", "s"], row)), flush=True)
    if step % args.save_every == 0:
        save(step)
save(args.steps)
