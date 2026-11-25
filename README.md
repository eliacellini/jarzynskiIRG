# jarzynskiIRG

Code and trained networks for

> E. Cellini, G. Kanwar, S. Widyanto,
> *Learning the real-space renormalization group via the flow-improved Jarzynski equality*
> (arXiv:XXXX.XXXXX)

A stochastic blocking kernel `T(y|x)` defines an RG step from a fine field `x` to a coarse field `y`.
A conditional normalizing flow upscales `y` back to `x`, and the Jarzynski equality turns its weights
into estimates of the coarse density, from which a local coarse action `E(y)` is learned. Coarse
sampling with `E` followed by flow upscaling then samples the fine theory, exactly once the Jarzynski
weights are included. Implemented for O(3) and CP^{N-1} in two dimensions.

> [!NOTE]
> This is a clean re-implementation of the code used for the paper, written with the help of AI coding
> agents and validated against the original code: on identical inputs the outputs agree up to float64
> round-off, and are bitwise identical in most cases. `tests/test_jarzynskiirg.py::test_matches_production_code` repeats part of this check.
> The networks in `weights/` are the ones used in the paper.

## Installation

```bash
pip install -e ".[notebooks,test]"   # torch >= 2.0, numpy, scipy
pytest tests                         # ~10 s on a CPU
```

## Quick start

```python
import torch
import jarzynskiirg as jirg

flow, energy, theory, kappa = jirg.load_pretrained("cp2", 1.5)   # CP^2 at beta = 1.5
joint = jirg.JointCoarseFine(theory, kappa)
rng = torch.Generator().manual_seed(0)

y = theory.random(4, 18, rng=rng)    # coarse fields (in practice, sampled with HMC on `energy`)
x0 = theory.random(4, 36, rng=rng)   # initial fine fields
x, logw, acc, _ = jirg.annealed_trajectory(x0, y, joint=joint, flow=flow, n_anneal=100)
# x: upscaled fine fields, logw: their Jarzynski log-weights
```

## Notebooks

The notebooks are the best place to start. They run on a laptop and use a GPU (CUDA or Apple MPS)
when available.

| notebook | content | time (GPU / CPU) |
|---|---|---|
| [01_blocking_and_inverse_rg](notebooks/01_blocking_and_inverse_rg.ipynb) | Fields, the blocking kernel and the inverse RG problem | < 1 min |
| [02_upscaling_flow_and_jarzynski](notebooks/02_upscaling_flow_and_jarzynski.ipynb) | The upscaling flow, Jarzynski weights and flow training | 1.5 / 8 min |
| [03_coarse_action](notebooks/03_coarse_action.ipynb) | Learning the coarse action | 4 / 15 min |
| [04_multilevel_sampling](notebooks/04_multilevel_sampling.ipynb) | Coarse sampling + upscaling vs ground truth | 4-7 / 25 min |

## Repository layout

```text
jarzynskiirg/    the library (theories, blocking, flow, coarse action, Jarzynski, observables)
scripts/         training and sampling scripts
notebooks/       tutorial notebooks
weights/         trained networks used in the paper
tests/           unit tests and comparison with the original code
```

## Pretrained networks

`weights/<theory>_beta<beta>/` contains the flow (`flow.pt`) and the coarse action (`energy.pt`) for

| theory | beta |
|---|---|
| O(3) | 1.4, 1.5, 1.6, 1.7, 1.8, 1.9 |
| CP^2 | 1.3, 1.4, 1.5, 1.6 |
| CP^3 | 1.2, 1.3, 1.4, 1.5 |

and `jirg.load_pretrained(theory, beta)` loads both. Each checkpoint also stores its architecture and
training settings.

## Training and sampling

The script defaults reproduce the runs of the paper; sampling parameters are listed in its Tables 2
and 3.

```bash
python scripts/train_flow.py --theory cp2 --beta 1.5 --out runs/flow
python scripts/train_coarse_action.py --flow runs/flow/checkpoint.pt --out runs/energy
python scripts/sample.py coarse  --energy weights/cp2_beta1.5/energy.pt --L 36 --hmc-n-leap 100 --out coarse.pt
python scripts/sample.py upscale --coarse coarse.pt --flow weights/cp2_beta1.5/flow.pt --method unbiased \
       --n-anneal 400 --out fine.pt
```

`train_flow.py` also runs on several GPUs with `torchrun --nproc_per_node=<n>`.

## Conventions

- Actions as in the paper: `S = -beta N sum |z_r^dagger z_s|^2` for CP^{N-1} and
  `S = -beta sum X_r . X_s` for O(3), which equals CP^1 at the same beta.
- Fields are real tensors of shape `(batch, Nc, L, L)`; for CP^{N-1} the `Nc = 2N` components are
  `(Re z, Im z)`.

## Citation

```bibtex
@article{Cellini:2026jarzynskiIRG,
  author  = {Cellini, Elia and Kanwar, Gurtej and Widyanto, Satria},
  title   = {Learning the real-space renormalization group via the flow-improved Jarzynski equality},
  year    = {2026},
  eprint  = {XXXX.XXXXX},
  archivePrefix = {arXiv},
}
```
