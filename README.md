# squad1 — PRANA-G Squad 1 (Generative & Inverse Core + Conditioning)

[![ci](https://github.com/Pankaj837/squad1-pinn/actions/workflows/ci.yml/badge.svg)](https://github.com/Pankaj837/squad1-pinn/actions/workflows/ci.yml)

One installable, tested Python package that replaces the scattered Squad 1 code (chemistry inverse, token encoder,
generators, PCFM projection, cooling-plate POC, topology/lattice, PINN training) with a single set of **contracts**,
**physics that is actually verified**, and a **hard-constraint projection** that drives the discrete physics residual to
zero and reports, per design, whether it got there (residual RMS ≤ 1e-8 in float64, every channel in its registered range).

```
 chemistry ──┐                          boundary spec ──rasterize──► cond_field (B,Cc,H,W)
 inferred    ├─► CondSpec ─► cond_vec (B,Dv) ─┐
 params ─────┤   (named schema, versioned)    │
 targets ────┘                                ▼
                                    ┌──────────────────────┐   CandidateDesign (model space, (B,C,H,W))
                                    │  DiT + DDIM sampler  │ ─────────────────────────────────────────┐
                                    └──────────────────────┘                                          ▼
                                                              quality_check ─► PCFMPipeline (Gauss–Newton hard projection,
                                                                               active-set bounds, LM damping, exact-solve fallback)
                                                                                         │
                                                              ProjectionResult ◄─────────┘  (per-sample: converged / rejected + reason)
                                                                    │
                                                                    ▼
                                          DesignPackage (JSON + .npy + provenance) ──► Squad B / Squad D / cooling-plate application
```

## Install

```bash
pip install -e ".[dev]"                      # torch, numpy, scipy + pandas/sklearn/pyarrow/trimesh/pytest/ruff/mypy
squad1 selftest                              # 6 fast sanity checks, no data needed
python scripts/generate_synthetic_data.py    # writes data/chemistry, data/materials (synthetic — see data/README.md)
python scripts/verify_end_to_end.py          # runs the real pipeline against that data -> reports/
squad1 demo --out demo_out                   # trains a toy generator, samples, projects, writes a design package
python -m pytest                             # full suite (≈ 4–6 min on CPU, 97 % line coverage)
```
Python ≥ 3.10. Verified here on Python 3.12 / torch 2.15 (CPU). The test suite and all eight
`squad1 gpu-suite` experiments also ran on one GPU, an RTX 3050 Laptop (6 GB); results in `docs/VERIFICATION.md`.

## Repository layout

```
squad1_repo/
├─ src/squad1/       source code, organised by module (contracts, physics, projection, generation,
│                    conditioning, encoding, applications, geometry, pinn, pipeline, utils)
├─ tests/            pytest suite: unit/ (per-module) + integration/ (end-to-end, CLI, docs, synthetic data)
├─ data/             synthetic chemistry + materials datasets and how they were generated (data/README.md)
├─ reports/          generated verification run output (reports/README.md)
├─ scripts/          generate_synthetic_data.py, verify_end_to_end.py, collect_evidence.py, run_gpu_suite.py
├─ docs/             INTERFACES / INTEGRATION / DECISIONS / VERIFICATION / LITERATURE
├─ archive/          nothing orphaned in this repo (clean rewrite); points to where the superseded
│                    original code is kept for traceability (archive/README.md)
├─ .github/workflows/ci.yml   lint + mypy + tests (3.10-3.13) + optional self-hosted GPU job
└─ README.md / CHANGELOG.md / CONTRIBUTING.md / pyproject.toml / .pre-commit-config.yaml
```

## What is inside

| Package | What it provides | Replaces |
|---|---|---|
| `squad1.contracts` | `ChannelSpec`/`DomainSpec` registry, `ChannelNormalizer` (channel dim 1, log scales, dtype/autograd-safe), `CandidateDesign`, `ProjectionResult`, `CondSpec` | scattered shape/units conventions |
| `squad1.physics` | Darcy (finite-volume, harmonic-mean faces, dense + CG solvers), Biot poroelasticity (verified by manufactured solution), domain library (Laplace, stress equilibrium, KPP, diffusion-decay, advection-diffusion, Navier–Stokes/Kovasznay) with **on-manifold** data generators | `pcfm/physics/*`, `generative_models.py` |
| `squad1.projection` | `PCFMPipeline`, Gauss–Newton (dense & matrix-free), solve, gradient and residual-weighted projectors, model-space projection, rejection path | `pcfm/projection`, `pipeline.py` |
| `squad1.generation` | Reference DiT (adaLN-Zero, cond_vec + cond_field + CFG), cosine DDIM scheduler, sampler with optional physics guidance, training loop with EMA, quality gate | missing `common/dit`, `common/diffusion` |
| `squad1.conditioning` | `ChemistryInverse` (surrogate error including out-of-bag variance, feasibility flags), `InferredParameters` provider interface, boundary rasteriser (`cond_field`, Cc = 8) | `chemistry_inverse.py`, Shrot/Data-team interfaces |
| `squad1.encoding` | strict `SmilesTokenizer` and `FormulaTokenizer`, `ConditioningToTokens` (non-degenerate cross-attention, 768-D) | Afnan's encoder + tokenizer |
| `squad1.applications` | cooling plate on **solved** flow + heat physics, differentiable layout optimiser, watertight STL export | `physics_l.py`, `projector_cl.py`, `run_cl.py` |
| `squad1.geometry` | graph-canonical lattices, voxel-union density, closed mesh + STL I/O, 2-D SIMP topology optimiser, material loader | Topology/Lattice report code |
| `squad1.pinn` | MLP (Fourier features), problems with exact solutions, Adam→L-BFGS trainer (resampling, RAD, gradient-norm balancing), injection-safe rule compiler | `training/pinn_trainer.py`, `sympy_loss_generator.py` |
| `squad1.pipeline` | end-to-end pipeline + `DesignPackage`, toy generator, benchmark suite G1–G8 | Week-4 integration scaffold |

## Quick example

```python
import torch
from squad1.contracts import CandidateDesign
from squad1.physics.darcy import solve_pressure
from squad1.projection import PCFMPipeline

k = torch.exp(0.5 * torch.randn(2, 16, 16, dtype=torch.float64))
p = solve_pressure(k, 1 / 15) + 0.05 * torch.randn(2, 16, 16, dtype=torch.float64)  # imperfect "generated" field
cand = CandidateDesign("darcy", torch.stack([k, p], 1).float(), "physical", h=1 / 15).to_model()

result = PCFMPipeline().project(cand)  # returned in model space, float32, like the input
print(result.residual_rms_before, result.residual_rms_after, result.converged, result.reject_reason)
```

## Guarantees enforced by tests
* **Physics is not zero**: every domain has a negative control (white noise must give a large residual). Darcy, Biot, Laplace, stress equilibrium and Navier–Stokes are tested against analytic or manufactured solutions; reaction–diffusion, diffusion–decay and thermal advection against fields solved with the same discrete equations, which is a self-consistency check. Navier–Stokes and stress use central differences on one grid, so a checkerboard pressure or stress pattern gives zero residual, and the library domains do not constrain boundary values. Finite-difference gradient checks cover Darcy and the cooling plate.
* **Projection is hard**: Gauss–Newton reaches a residual of 1e-8 or less (its stopping tolerance), where gradient descent is still near 1e-3 after hundreds of steps; `converged` also requires every channel inside its registered range; rejected samples return **bit-identical input**.
* **Interfaces fail loudly**: NaN/Inf, wrong shapes, wrong channel counts, un-normalised values, mismatched `Dv`/`Cc`, unknown tokens, unsafe expressions — each raises a typed error (`squad1.errors`).
* **Reproducible**: explicit seeds, config hash + versions in every output JSON.

## Known limitations (read before integrating)
* The DiT here is a **reference implementation** with the project's constructor signature; swap in the team's trained DiT (see `docs/INTEGRATION.md`). Quality of *real* generated samples is untested.
* PIRF / sCM-PINN have no formal definition in the project documents → not implemented under those names (`residual_weighted` is an explicit residual-feedback variant; see `docs/DECISIONS.md`).
* Physics-inverse (Shrot) and the boundary parser (Data team) are **interfaces + validators**, not solvers.
* Cooling-plate constants are illustrative (reduced-order model), not validated CFD.
* Dense solves cap the differentiable cooling model at ≈ 5000 cells; matrix-free projection has no preconditioner, so on large grids (roughly 48×48 and up, depending on the permeability contrast) the inner CG solve can run out of iterations. Darcy designs then fall back to the exact flow solve (`metadata["fallback_solve"]`, CG above 64×64; if that fails too, `metadata["fallback_skipped"]` says why); other domains are returned unconverged.
* Darcy projection handles one boundary problem per batch: constant pressure on the two `x` sides, no-flow `y` walls, no sources. Anything else raises `ConditioningError`.
* Biology (Turing) and Maxwell domains are not included: no steady formulation is specified.

See `docs/`: [`INTERFACES.md`](docs/INTERFACES.md) (contracts), [`INTEGRATION.md`](docs/INTEGRATION.md) (plug in real components),
[`DECISIONS.md`](docs/DECISIONS.md) (assumptions/open items), [`VERIFICATION.md`](docs/VERIFICATION.md) (reproducible evidence),
[`LITERATURE.md`](docs/LITERATURE.md) (design choices vs. published methods).
