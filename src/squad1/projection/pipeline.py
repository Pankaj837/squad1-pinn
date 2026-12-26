"""PCFM pipeline: generator-space candidate -> physical space -> hard-constraint projection -> generator space."""

from __future__ import annotations

import time
from typing import Any

import torch

from squad1.contracts.candidate import CandidateDesign, ProjectionResult
from squad1.contracts.channels import MODEL_HI, MODEL_LO, ChannelNormalizer
from squad1.errors import ContractError, NonFiniteError
from squad1.physics import BiotPhysics, DarcyBC, DarcyPhysics, get_physics
from squad1.physics.base import Physics
from squad1.projection.projectors import Projector, get_projector, in_registered_range, rms_correction


def physics_for(candidate: CandidateDesign) -> Physics:
    """Build the physics evaluator for a candidate from its ``boundary`` / ``physics`` metadata."""
    name = candidate.domain
    bc = candidate.boundary
    if name in ("darcy", "cooling_plate"):
        return DarcyPhysics(DarcyBC(float(bc.get("p_left", 1.0)), float(bc.get("p_right", 0.0))), **candidate.physics)
    if name == "darcy_biot":
        return BiotPhysics(bc=DarcyBC(float(bc.get("p_left", 1.0)), float(bc.get("p_right", 0.0))), **candidate.physics)
    return get_physics(name, **candidate.physics)


class ModelSpacePhysics(Physics):
    """Wrap a physics evaluator so the projector works in **generator (model) space** ``[-1, 1]``.

    The constraint is ``c(to_physical(z))``; Jacobians follow the chain rule automatically, so the minimum-norm
    Gauss-Newton step is the minimum change *in generator units*, log-scaled channels (permeability) are treated
    multiplicatively, positivity is automatic and the admissible box is uniform (``[-1, 1]``).
    """

    def __init__(self, inner: Physics):
        self.inner = inner
        self.domain_name = inner.domain_name
        self.norm = ChannelNormalizer(inner.spec.channels)

    def check(self, x: torch.Tensor) -> None:
        if x.ndim != 4 or x.shape[1] != self.spec.n_channels:
            raise ContractError(f"expected (B, {self.spec.n_channels}, H, W), got {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise NonFiniteError("model-space tensor contains NaN/Inf")

    def constraint_vector(self, x: torch.Tensor, h: float) -> torch.Tensor:
        return self.inner.constraint_vector(self.norm.to_physical(x), h)

    def bounds(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.full_like(x, MODEL_LO), torch.full_like(x, MODEL_HI)

    def clamp_feasible(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(MODEL_LO, MODEL_HI)

    def solve_dependent(self, x: torch.Tensor, h: float) -> torch.Tensor | None:
        out = self.inner.solve_dependent(self.norm.to_physical(x), h)
        return None if out is None else self.norm.to_model(out)


class PCFMPipeline:
    """Project batches of candidates onto ``c(x) = 0``.

    * the result is returned in the representation and dtype of the input;
    * projection runs **in model space** (see :class:`ModelSpacePhysics`): ``max_correction_rms`` is RMS per element in
      ``[-1, 1]`` units, so the threshold means the same for every channel and grid size;
    * rejected samples are returned unchanged (bit-identical) with a reason;
    * ``converged`` means residual RMS <= ``tol`` **and** every channel inside its registered range. It describes the
      ``compute_dtype`` (float64) result; casting back to a float32 input dtype adds its own rounding.
    """

    def __init__(
        self,
        method: str = "gauss_newton",
        max_correction_rms: float | None = None,
        compute_dtype: torch.dtype = torch.float64,
        fallback_solve: bool = True,
        physics: Physics | None = None,
        projector: Projector | None = None,
        **projector_config: Any,
    ):
        self.method = method
        self.compute_dtype = compute_dtype
        self.physics = physics
        cfg = dict(projector_config)
        if max_correction_rms is not None:
            cfg["max_correction_rms"] = max_correction_rms
        self.projector = projector or get_projector(method, **cfg)
        # the exact partial solve rewrites dependent channels, so it is off when the caller pinned channels
        self.fallback_solve = fallback_solve and method != "solve" and not self.projector.config.fixed_channels

    def _fallback(
        self, x: torch.Tensor, x0: torch.Tensor, info: dict[str, Any], physics: Physics, h: float
    ) -> tuple[list[bool], list[str | None]]:
        """Samples the projector could not bring to the manifold get the physics' exact partial solve (Darcy: re-solve
        ``p`` for the given ``k``) when one exists; reported per sample in ``metadata['fallback_solve']``, and why a
        tried fallback was not used in ``metadata['fallback_skipped']``."""
        used = [False] * x.shape[0]
        skipped: list[str | None] = [None] * x.shape[0]
        if not self.fallback_solve:
            return used, skipped
        cap, tol = self.projector.config.max_correction_rms, self.projector.config.tol
        # one sample at a time: the dense solve is large, and one singular sample must not cost the others their rescue
        for b in torch.nonzero(~info["converged"] & ~info["rejected"]).flatten().tolist():
            x0b = x0[b : b + 1]
            try:
                dep = physics.solve_dependent(physics.clamp_feasible(x0b), h)  # solve for an admissible k
            except Exception as exc:  # e.g. CG out of iterations, or out of memory
                skipped[b] = f"solve_failed: {type(exc).__name__}: {exc}"
                continue
            if dep is None:
                return used, skipped
            dep = dep.to(x.dtype)
            with torch.no_grad():
                loss = physics.loss(dep, h)[0]
                corr = rms_correction(dep, x0b)[0]
            solved = bool(torch.isfinite(loss)) and bool(loss.sqrt() <= tol) and bool(loss < info["loss_after"][b])
            if not solved:
                skipped[b] = "not_solved"
                continue
            if not bool(in_registered_range(dep, physics)[0]):
                skipped[b] = "out_of_range"
                continue
            used[b] = True
            if cap is not None and float(corr) > cap:
                info["rejected"][b] = True
                info["reject_reason"][b] = "excessive_correction"
                x[b] = x0[b]
                info["loss_after"][b] = info["loss_before"][b]
                info["correction"][b] = 0.0
                info["in_range"][b] = in_registered_range(x0b, physics)[0]
            else:
                x[b] = dep[0]
                info["loss_after"][b] = loss
                info["correction"][b] = corr
                info["in_range"][b] = True
                info["converged"][b] = True
        return used, skipped

    def project(self, candidate: CandidateDesign) -> ProjectionResult:
        if not isinstance(candidate, CandidateDesign):
            raise ContractError(f"expected CandidateDesign, got {type(candidate).__name__}")
        t0 = time.perf_counter()
        in_dtype = candidate.tensor.dtype
        inner = self.physics or physics_for(candidate)
        if candidate.representation == "physical":
            inner.check(candidate.tensor)  # e.g. k <= 0: the log-scaled model space would hide it
        physics = ModelSpacePhysics(inner)
        x0 = candidate.to_model().tensor.to(self.compute_dtype)
        x, info = self.projector.project(x0, physics, candidate.h, rms_correction)
        fallback, fallback_skipped = self._fallback(x, x0, info, physics, candidate.h)
        out_model = candidate.to_model().replace(tensor=x.to(in_dtype))
        out = out_model if candidate.representation == "model" else out_model.to_physical()
        # untouched (rejected) samples must come back bit-identical, not via a round trip
        rej = info["rejected"].view(-1, 1, 1, 1)
        out = out.replace(tensor=torch.where(rej, candidate.tensor, out.tensor))
        out = out.replace(
            boundary=dict(candidate.boundary),
            physics=dict(candidate.physics),
            generation={**candidate.generation, "projected_with": info["method"]},
        )
        return ProjectionResult(
            projected=out,
            loss_before=info["loss_before"],
            loss_after=info["loss_after"],
            residual_rms_before=info["loss_before"].sqrt(),
            residual_rms_after=info["loss_after"].sqrt(),
            correction_rms=info["correction"],
            iterations=int(info.get("iterations", 0)),
            converged=info["converged"],
            rejected=info["rejected"],
            reject_reason=info["reject_reason"],
            method=info["method"],
            runtime_s=time.perf_counter() - t0,
            metadata={
                **{k: v for k, v in info.items() if k == "linear_solver"},
                **({"cg_unconverged": info["cg_unconverged"].tolist()} if "cg_unconverged" in info else {}),
                "fallback_solve": fallback,
                "fallback_skipped": fallback_skipped,
                "in_range": info["in_range"].tolist(),
            },
        )
