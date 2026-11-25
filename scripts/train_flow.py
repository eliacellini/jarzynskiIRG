"""Train the upscaling flow on a replica-exchange ladder (paper Sec. 3.3).

Production settings are the defaults: L=32, kappa=2, 200 rungs, 2 HMC+swap
cycles per gradient evaluation, HMC with tau=0.5 and 10 leapfrog steps, Adam
with lr=3e-4.  Gradients were accumulated over 8 ladder updates for O(3) and 1
for CP^{N-1}; runs used 4-8 GPUs and lasted 0.2M (O(3)) to 8M (CP) steps.

    python scripts/train_flow.py --theory cp2 --beta 1.5 --out runs/flow_cp2_b1.5
    torchrun --nproc_per_node=4 scripts/train_flow.py --theory o3 --beta 1.4 --grad-accumulation 8 ...

With torchrun every rank owns a full ladder; gradients are averaged over ranks.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

import jarzynskiirg as jirg
from jarzynskiirg.rex import ReplicaLadder, path_gradient_loss

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--theory", required=True, help="o3, cp2, cp3, ...")
p.add_argument("--beta", type=float, required=True)
p.add_argument("--kappa", type=float, default=2.0)
p.add_argument("--L", type=int, default=32, help="fine lattice size used for training")
p.add_argument("--ctx-K", type=int, default=7)
p.add_argument("--ctx-H", type=int, default=64)
p.add_argument("--ctx-n-block", type=int, default=2)
p.add_argument("--n-anneal", type=int, default=200, help="number of rungs of the ladder")
p.add_argument("--n-mcmc", type=int, default=2, help="HMC + swap cycles per ladder update")
p.add_argument("--hmc-tau", type=float, default=0.5)
p.add_argument("--hmc-n-leap", type=int, default=10)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--grad-accumulation", type=int, default=1)
p.add_argument("--n-warmup", type=int, default=100, help="ladder updates before training")
p.add_argument("--n-steps", type=int, default=1_000_000)
p.add_argument("--eval-every", type=int, default=50)
p.add_argument("--eval-sweeps", type=int, default=100)
p.add_argument("--log-every", type=int, default=10)
p.add_argument("--save-every", type=int, default=100)
p.add_argument("--init-from", help="flow checkpoint to start from (transfer learning)")
p.add_argument("--resume", action="store_true", help="continue from OUT/checkpoint.pt")
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--out", required=True)
args = p.parse_args()

# ---- distributed setup (optional) ----
distributed = "RANK" in os.environ
rank, world = 0, 1
device = torch.device(args.device)
if distributed:
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
torch.set_default_device(device)
out = Path(args.out)
if rank == 0:
    out.mkdir(parents=True, exist_ok=True)

rng = torch.Generator(device=device).manual_seed(args.seed + rank)
torch.manual_seed(10000 * args.seed + rank)  # global RNG: HMC momenta and accept/reject

theory = jirg.make_theory(args.theory, args.beta)
joint = jirg.JointCoarseFine(theory, args.kappa)
arch = dict(ctx_K=args.ctx_K, ctx_H=args.ctx_H, ctx_n_block=args.ctx_n_block)
flow = jirg.build_flow(theory, rng=rng, **arch)
optimizer = torch.optim.Adam(flow.parameters(), lr=args.lr)
start = 0
if args.init_from:
    flow.load_state_dict(torch.load(args.init_from, map_location=device, weights_only=True)["state_dict"])
if args.resume:
    ckpt = torch.load(out / "checkpoint.pt", map_location=device, weights_only=True)
    flow.load_state_dict(ckpt["state_dict"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start = ckpt["step"]
if distributed:
    for tensor in list(flow.parameters()) + list(flow.buffers()):
        dist.broadcast(tensor.data, src=0)
flow.train()

volume = args.L**2
ladder = ReplicaLadder(joint, n_anneal=args.n_anneal, L=args.L, rng=rng)
loss_fn = path_gradient_loss(flow, joint, volume=volume)


def update_ladder():
    ladder.refresh(rng=rng)
    acc, swaps = [], []
    for _ in range(args.n_mcmc):
        acc.append(ladder.hmc(tau=args.hmc_tau, n_leap=args.hmc_n_leap)[1:].float().mean())
        swaps.append(ladder.swap(rng=rng).float().mean())
    return float(torch.stack(acc).mean()), float(torch.stack(swaps).mean())


def save(step):
    training = dict(method="rex", L=args.L, n_anneal=args.n_anneal, n_mcmc=args.n_mcmc,
                    hmc_tau=args.hmc_tau, hmc_n_leap=args.hmc_n_leap, lr=args.lr,
                    grad_accumulation=args.grad_accumulation, coarse_sampler="cooled",
                    steps=step, flow_n_step=5, world_size=world)
    jirg.save_model(out / "checkpoint.pt", flow, kind="flow", theory=theory, kappa=args.kappa,
                   architecture=arch, training=training, step=step,
                   optimizer=optimizer.state_dict())


for _ in range(args.n_warmup):
    with torch.no_grad():
        update_ladder()

log = open(out / "log.csv", "a", newline="") if rank == 0 else None
writer = csv.writer(log) if log else None
if writer and start == 0:
    writer.writerow(["step", "loss", "hmc_acc", "swap_acc", "cond_var", "seconds"])
t0 = time.time()
for step in range(start + 1, args.n_steps + 1):
    optimizer.zero_grad()
    losses, accs, swaps = [], [], []
    for _ in range(args.grad_accumulation):
        with torch.no_grad():
            acc, swap = update_ladder()
        loss, _ = loss_fn(ladder.x, ladder.y, ladder.t)
        (loss.mean() / args.grad_accumulation).backward()
        losses.append(float(loss.mean()))
        accs.append(acc)
        swaps.append(swap)
    if distributed:
        for q in flow.parameters():
            dist.all_reduce(q.grad, op=dist.ReduceOp.SUM)
            q.grad /= world
    optimizer.step()

    cond_var = ""
    if args.eval_every and step % args.eval_every == 0:
        # V Var_x(xi) per rung at fixed y; zero for a perfect flow (paper Fig. 3)
        cv = ladder.conditional_variance(flow, n_sweeps=args.eval_sweeps,
                                         tau=args.hmc_tau, n_leap=args.hmc_n_leap).mean()
        if distributed:
            dist.all_reduce(cv, op=dist.ReduceOp.SUM)
            cv /= world
        cond_var = float(cv)
    if writer and (step % args.log_every == 0 or cond_var != ""):
        row = [step, sum(losses) / len(losses), sum(accs) / len(accs), sum(swaps) / len(swaps),
               cond_var, round(time.time() - t0, 1)]
        writer.writerow(row)
        log.flush()
        print(" ".join(f"{k}={v}" for k, v in zip(
            ["step", "loss", "hmc_acc", "swap_acc", "cond_var", "s"], row)), flush=True)
    if rank == 0 and step % args.save_every == 0:
        save(step)

if rank == 0:
    save(args.n_steps)
if distributed:
    dist.destroy_process_group()
