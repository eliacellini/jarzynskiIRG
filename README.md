# jarzynskiRG

Code and trained networks for

> E. Cellini, G. Kanwar, S. Widyanto,
> *Learning the real-space renormalization group via the flow-improved Jarzynski equality*
> (arXiv:XXXX.XXXXX)

A stochastic 2x2 blocking kernel `T(y|x)` defines an RG step from a fine field `x` to a coarse field `y`.
A conditional stochastic normalizing flow upscales `y` back to `x` along an annealing path. The
Jarzynski equality turns its log-weights into unbiased estimates of the coarse density `p_c(y)`, and a
local coarse action `E(y)` is fitted to their score. Coarse HMC on `E` plus flow upscaling then samples
the fine theory, exactly once the Jarzynski weights are included. Everything here is implemented for
O(3) and CP^{N-1} in two dimensions.

> [!IMPORTANT]
> **This is not the code that produced the results of the paper.**
>
> It is a polished, minimal re-implementation of our production code, written with the help of AI
> coding agents and cross-checked against the production code bit by bit:
>
> - **Inputs:** identical inputs and random-number states were fed to every production function and to
>   its counterpart here.
> - **What was compared:** actions, blocking kernels and samplers, HMC, the RK4 flow integrator, all 14
>   production networks (drift, divergence, coarse action and its score), annealed trajectories and
>   Jarzynski weights, the pathwise score estimator, the replica-exchange loss, its gradient and swaps,
>   cooling, the cluster update and the observables.
> - **Result:** 179 checks; in float64, 168 outputs are bitwise identical. The other 11 differ by at
>   most 4e-14 (relative):
>   - `log p_c(y)`, which production evaluated with numpy instead of torch;
>   - multi-step trajectories of the coarse-action *validation*, where production did not
>     re-normalize the spins after HMC. The production samplers did, and so does this code; those
>     trajectories are bitwise identical.
>
> `tests/test_jarzynskirg.py::test_matches_production_code` replays part of this comparison against
> reference outputs generated with the production code (`tests/data/production_reference.pt`).
>
> The networks in `weights/` *are* the production networks used in the paper, converted to a clean
> format; their parameters are unchanged.

## Installation

```bash
pip install -e .            # torch >= 2.0, numpy, scipy
pip install -e ".[notebooks,test]"
pytest tests                # ~10 s on a CPU
```

## Quick start

```python
import torch
import jarzynskirg as jrg

flow, energy, theory, kappa = jrg.load_pretrained("cp2", 1.5)    # CP^2 at beta = 1.5
joint = jrg.JointCoarseFine(theory, kappa)                       # log p(x, y) = log p(x) + log T(y|x)
rng = torch.Generator().manual_seed(0)

y = theory.random(4, 18, rng=rng)                                # coarse fields (use HMC on `energy` in practice)
x0 = theory.random(4, 36, rng=rng)                               # hot fine fields
x, logw, acc, _ = jrg.annealed_trajectory(x0, y, joint=joint, flow=flow, n_anneal=100)
# x ~ F(x|y) up to the weights w; E[w] = p_c(y) up to a constant (Jarzynski)
```

## Notebooks

They run on a laptop and are the best place to start. The Apple-silicon (MPS) or CUDA GPU is used when
available.

| notebook | content | time (Apple M-series GPU / CPU, approx.) |
|---|---|---|
| [01_blocking_and_inverse_rg](notebooks/01_blocking_and_inverse_rg.ipynb) | Fields and conventions, CP^1 = O(3), the blocking kernel and its exact normalization, locality of `F(x\|y)` | 0.5 / 0.5 min |
| [02_upscaling_flow_and_jarzynski](notebooks/02_upscaling_flow_and_jarzynski.ipynb) | The flow network and its exact O(V) divergence, Var(log w) and ESS vs annealing steps with and without the flow, replica-exchange training | 1.5 / 8 min |
| [03_coarse_action](notebooks/03_coarse_action.ipynb) | Invariant coarse action, Jarzynski free energies and pathwise scores vs the learned action, score-matching training | 4 / 15 min |
| [04_multilevel_sampling](notebooks/04_multilevel_sampling.ipynb) | Coarse HMC, unbiased (reweighted) and conditional upscaling vs ground truth at the paper's O(3) point, variance decomposition | 4-7 / 25 min |

## Repository layout

```text
jarzynskirg/
  manifold.py     geodesic rotations, parallel transport, HMC, RK4 flow integration on spheres
  theory.py       O(3) and CP^{N-1} actions, cooling, Swendsen-Wang cluster update (O(3))
  blocking.py     T(y|x): von Mises-Fisher (O(3)), complex Bingham + spectral Gibbs (CP); p(x,y);
                  synthetic "cooled" coarse fields used for training
  flow.py         SiteConditionalDrift: the upscaling flow F(x, y, t) and its exact divergence
  energy.py       ProjectorLoopEnergy: the learned coarse action E(y); coarse HMC
  jarzynski.py    annealed trajectories, Jarzynski weights, pathwise score estimator, ESS
  rex.py          path-gradient loss and replica-exchange ladder for training the flow
  observables.py  M, chi, xi_2nd, topological charge after cooling
  io.py           checkpoints and pretrained weights
scripts/
  train_flow.py           replica-exchange training of the flow (torchrun for several GPUs)
  train_coarse_action.py  score matching of the coarse action with the pathwise estimator
  sample.py               coarse | upscale (unbiased / conditional) | ground-truth
notebooks/                four tutorial notebooks
weights/                  production networks of the paper (19 MB)
tests/                    unit tests and comparison with the production code
```

## Pretrained networks

`weights/<theory>_beta<beta>/{flow.pt, energy.pt}` hold the networks behind every result in the paper.
`jrg.load_pretrained(theory, beta)` loads both. Each file stores the architecture, the training
settings and the production run it comes from, and loads with `torch.load(..., weights_only=True)`.

| theory | beta | xi (paper Table 1) | fine lattice | flow training steps | coarse-action steps |
|---|---|---|---|---|---|
| O(3) | 1.4 | 6.9 | 28^2 | 554k x 8 | 10k |
| O(3) | 1.5 | 11.1 | 44^2 | 224k x 8 | 10k |
| O(3) | 1.6 | 19.1 | 76^2 | 223k x 8 | 10k |
| O(3) | 1.7 | 34.6 | 140^2 | 225k x 8 | 10k |
| O(3) | 1.8 | 64.8 | 256^2 | 225k x 8 | 10k |
| O(3) | 1.9 | 121 | 512^2 | 227k x 8 | 10k |
| CP^2 | 1.3 | 5.15 | 20^2 | 5.2M | 10k |
| CP^2 | 1.4 | 9.07 | 36^2 | 6.4M | 10k |
| CP^2 | 1.5 | 17.69 | 72^2 | 7.7M | 10k |
| CP^2 | 1.6 | 35.28 | 140^2 | 7.7M | 10k |
| CP^3 | 1.2 | 3.50 | 14^2 | 4.1M | 10k |
| CP^3 | 1.3 | 6.42 | 26^2 | 4.1M + 0.33M | 10k |
| CP^3 | 1.4 | 13.13 | 52^2 | 4.1M + 0.33M | 10k |
| CP^3 | 1.5 | 27.4 | 110^2 | 4.1M + 0.33M | 10k |

- **Flow training:** all flows were trained on a 32^2 lattice. "x 8" means gradients accumulated
  over 8 ladder updates. CP^3 at beta >= 1.3 was transfer-learned from beta = 1.2 (paper Sec. 3.3.4).
- **Networks:**
  - flow: K=7, 64 channels, two residual blocks (0.30M parameters for O(3), 0.34M for CP^2, 0.38M
    for CP^3);
  - coarse action: K=3, 8 kernels, three residual blocks (3.3k parameters for O(3), 27.5k for CP).

## Production settings

The script defaults reproduce the production runs.

- **Flow** (`scripts/train_flow.py`):
  - kappa = 2, a 200-rung ladder on 32^2;
  - two HMC + swap cycles per update, HMC with tau = 0.5 and 10 leapfrog steps;
  - Adam with lr = 3e-4.
- **Coarse action** (`scripts/train_coarse_action.py`):
  - synthetic cooled coarse fields, 32 per batch;
  - 1 annealing step and 4 trajectories per field for the targets;
  - 10k AdamW steps (lr 6e-4 for O(3), 7e-4 for CP);
  - validation on targets from 100 steps and 256 trajectories.
- **Sampling** (`scripts/sample.py`): the paper's Tables 2 and 3 list the coarse HMC, upscaling and
  ground-truth parameters for every theory. Fine sampling was done in float64.

```bash
python scripts/train_flow.py --theory cp2 --beta 1.5 --out runs/flow             # or torchrun --nproc_per_node=4 ...
python scripts/train_coarse_action.py --flow runs/flow/checkpoint.pt --out runs/energy
python scripts/sample.py coarse  --energy weights/cp2_beta1.5/energy.pt --L 36 --hmc-n-leap 100 --out coarse.pt
python scripts/sample.py upscale --coarse coarse.pt --flow weights/cp2_beta1.5/flow.pt --method unbiased \
       --n-anneal 400 --out fine.pt
```

## Conventions

- **Couplings** are those of the paper: `S = -beta N sum |z_r^dagger z_s|^2` for CP^{N-1}, and
  `S = -beta sum X_r . X_s` for O(3), which equals CP^1 at the same beta.
- **Fields** are real tensors `(batch, Nc, L, L)`. For CP^{N-1} the `Nc = 2N` components are
  `(Re z, Im z)`.
- **Blocking:** `T(y|x) ~ exp(P sum_{s in block} |y^dagger z_s|^2)` with `P = kappa N beta`; for O(3)
  this is `exp(kappa beta y . sum_s X_s)`. Production used kappa = 2.

## Citation

```bibtex
@article{Cellini:2026jarzynskiRG,
  author  = {Cellini, Elia and Kanwar, Gurtej and Widyanto, Satria},
  title   = {Learning the real-space renormalization group via the flow-improved Jarzynski equality},
  year    = {2026},
  eprint  = {XXXX.XXXXX},
  archivePrefix = {arXiv},
}
```
