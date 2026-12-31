# Changelog

## Unreleased

**Fixed**
* The truncation-error test of the analytic domains accepted wrong equations: the residual is scaled by h², so it falls 4 times per halving even for a wrong PDE. The test now needs a factor of 8 (the right equations give 14–15).
* The cooling-plate pressure drop at a fixed flow rate depended on the plate length. It no longer does; `dp_scale_kpa` is now 1.4e5, so results for the default plate are unchanged.
* Inputs that were silently ignored now raise: a grid spacing that does not fit the plate (it gave wrong temperatures), a candidate boundary the plate was not built with, a boundary that neither model nor physics uses, overlapping boundary segments with different values, and `--train-steps 0`.
* `converged` / `accepted` could be true for designs outside their registered ranges. Both now require in-range channels, Gauss–Newton starts from the clamped candidate, and the exact-solve fallback is range-checked.
* A batch with different boundary specs was projected onto the first spec's pressures, and boundaries Darcy cannot represent were ignored. Both raise `ConditioningError`.
* `max_residual_rms_gate` did not affect `accepted`.
* Running out of CG iterations raised `ConvergenceError` and aborted the batch before the fallback could run (seen at 48×48). Each sample is now flagged on its own (`metadata["cg_unconverged"]`), keeps its usable steps, and is handed to the fallback if needed; the rest of the batch is unaffected.
* The exact-solve fallback solved the whole batch at once, for the unclamped permeability. It now solves one sample at a time for the in-range permeability.
* `gradient` and `residual_weighted` clamped pinned channels.
* Non-positive permeability was hidden by the log-scaled model space; it raises `PhysicsError`.
* `compile_rule("9**9**9**9", ...)` hung; it raises `UnsafeExpressionError`, as do infinite constants, division by zero and complex results.
* `sample(seed=None)` returned the same batch every time; it now follows the global RNG.
* Navier–Stokes data generation failed on about 2 % of samples (pressure below the registered range; now −4.5).
* `optimize_layout` mixed CPU and GPU tensors with its default config.
* `linear_solver="auto"` chose CG for Darcy grids above about 41×41, where it is slow and often does not converge. It now stays with the dense solver up to 64×64 (`dense_max_elems` 6 → 36 million) and solves large batches in groups to bound memory.
* The synthetic chemistry data put some injected duplicate rows in a different split from their source (4 val and 9 test rows repeated a train row, 1 test row a val row). The split now keeps each copy with its source; split sizes are unchanged (2828 / 606 / 606), 37 rows changed split, and `reports/phase3_verification.*` was regenerated.
* Classifier-free guidance jumped at `cfg_scale` 0: 0 sampled the conditional model, 0.01 an almost unconditional one and 1 the conditional one again. Guidance is now `eps_c + cfg_scale * (eps_c - eps_u)`, so 0 is still off and the strength grows smoothly from there.
* `load_material(formula=...)` silently returned the first of several rows with that formula (the synthetic table has 8 formulas drawn twice with unrelated properties). It now warns. The generator draws each material composition once and splits the materials by formula; the committed files were not regenerated (see `data/README.md`).
* The Darcy exact-solve fallback always built the dense matrix (about 2 GB per sample at 128×128) and hid any error, out of memory included. `DarcyPhysics` now uses CG above 64×64 (`solver="auto"`), and `metadata["fallback_skipped"]` says why a tried fallback was not used.
* `build_toy_generator(cond_dim > 0)` never trained the conditioning. It takes `cond_vec` and raises without it.

**Added**: first GPU run of `squad1 gpu-suite` (`reports/gpu_suite.json`, summary in `docs/VERIFICATION.md`).

**Changed**: benchmarks G2, G3, G7 and `collect_evidence.py` are seeded; documentation claims corrected to match the evidence.

**Compatibility**: a Navier–Stokes generator trained with the old pressure range must be retrained or use the old `ChannelSpec`. An old `cfg_scale` of `s` above 1 is now `s - 1` (2.0 → 1.0); old values between 0 and 1 weakened the condition and have no equivalent. `DarcyPhysics()` defaults to `solver="auto"`, which is the old dense solve up to 64×64.

## 1.0.0 — first integrated release

Consolidates the Squad 1 components into one package (see README for the module map). Compared with the code it replaces:

**Fixed (defects found while auditing the uploaded code)**
* Darcy residual was multiplied by `0.0`; evaluator crashed for N > 2 and rejected the generator's `(B,C,H,W)` layout → new finite-volume physics verified against analytic/manufactured solutions.
* PIRF / sCM-PINN were copies of the baseline step; benchmarks compared identical algorithms on a zero residual → removed; hard Gauss–Newton projection added.
* Normaliser scaled the last axis, ignored named channels, returned numpy float64, and the pipeline never converted results back to model space → `ChannelNormalizer` + model-space projection.
* PINN trainer certified a network with 97 % error (no IC/BC for plain inputs; validation = residual ≤ 1) → explicit IC/BC, exact-solution validation, seeding, resampling.
* `sympify` + `exec` on rule strings (arbitrary code execution) → allow-list compiler.
* Tokenizer silently dropped `Hf/Ti/Zr/Mo/Ta/W`, lost `<EOS>` on truncation → strict tokenizers.
* Cross-attention over a single context token (softmax ≡ 1) → per-scalar context tokens.
* Chemistry: reported error 38× optimistic, NaN and raw-scale values passed through → scoring with out-of-bag error, guards.
* Cooling-plate metrics depended only on channel area fraction; flow residual worsened after "projection"; STL had inverted normals → solved-physics model, exact-flow projection, closed positively-oriented meshes.
* Lattice: duplicated struts (up to 2.25×), 160 disconnected bodies, density +54 %; MBB BCs non-standard → graph-canonical lattice, voxel-union density, standard BCs.
* Generators' synthetic data violated their own PDE residuals → on-manifold data (analytic or Newton-solved).

**Added**: contracts, `DesignPackage`, boundary rasteriser, `CondSpec`, generator checkpoints, SIMP optimiser, benchmark suite G1–G8, CLI, CI configuration.

**Not included / open**: see `docs/DECISIONS.md`.
