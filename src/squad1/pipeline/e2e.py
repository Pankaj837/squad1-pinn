"""End-to-end Squad 1 flow:  conditioning -> generator -> quality gate -> PCFM projection -> design package.

cond items (chemistry + inferred params + targets) --CondSpec--> cond_vec (B, Dv)
boundary spec --rasterize--> cond_field (B, Cc, H, W)
DiT.sample(cond_vec, cond_field)  -> CandidateDesign (model space)
quality_check                     -> per-sample gate
PCFMPipeline.project              -> physics-valid candidate | rejected (unchanged)
DesignPackage                     -> JSON contract + .npy tensors + provenance
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from squad1 import __version__
from squad1.conditioning.boundary import COND_FIELD_CHANNELS, BoundarySpec, cond_field_batch
from squad1.contracts.candidate import CandidateDesign, ProjectionResult
from squad1.contracts.channels import ChannelNormalizer, get_domain
from squad1.contracts.cond import CondSpec
from squad1.errors import ConditioningError, ContractError
from squad1.generation.data import make_dataset
from squad1.generation.diffusion import DiffusionScheduler
from squad1.generation.dit import DiT
from squad1.generation.quality import quality_check
from squad1.generation.sampler import generate_candidates
from squad1.generation.train import TrainConfig, train_diffusion
from squad1.projection.pipeline import PCFMPipeline, physics_for
from squad1.utils.seed import provenance, seed_everything


@dataclass
class E2EConfig:
    domain: str = "darcy"
    n: int = 4
    steps: int = 20  # DDIM steps
    cfg_scale: float = 0.0
    physics_scale: float = 0.0
    method: str = "gauss_newton"
    max_correction_rms: float | None = None
    projector_config: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    # quality gate on the *raw* generator output: samples that fail it are not accepted; None = report only
    max_residual_rms_gate: float | None = None


@dataclass
class DesignPackage:
    config: E2EConfig
    candidate_raw: CandidateDesign
    result: ProjectionResult
    quality: dict[str, Any]
    cond_spec: CondSpec | None
    provenance: dict[str, Any]

    @property
    def final(self) -> CandidateDesign:
        return self.result.projected

    @property
    def accepted(self) -> list[bool]:
        """Converged, not rejected and, when ``max_residual_rms_gate`` is set, past the raw quality gate."""
        n = self.final.batch_size
        gate = self.quality["ok"] if self.config.max_residual_rms_gate is not None else [True] * n
        ok = (self.result.converged & ~self.result.rejected).tolist()
        return [bool(a and g) for a, g in zip(ok, gate)]

    def to_dict(self) -> dict[str, Any]:
        r = self.result.to_dict()
        return {
            "schema_version": "squad1_design_package_v1",
            "squad1_version": __version__,
            "domain": self.final.domain,
            "representation": self.final.representation,
            "tensor_shape": list(self.final.tensor.shape),
            "channels": list(self.final.spec.names),
            "h": self.final.h,
            "config": asdict(self.config),
            "quality_gate_raw": self.quality,
            "projection": r,
            "accepted": self.accepted,
            "cond_spec": None if self.cond_spec is None else self.cond_spec.to_dict(),
            "provenance": self.provenance,
        }

    def save(self, out_dir: str | Path) -> Path:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "candidate_raw.npy", self.candidate_raw.tensor.numpy())
        np.save(d / "design_final.npy", self.final.tensor.numpy())
        (d / "package.json").write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        return d / "package.json"


def darcy_bc_from_boundary(spec: BoundarySpec | None) -> dict[str, float]:
    """Extract ``p_left`` / ``p_right`` from full-side Dirichlet segments on ``x_min`` / ``x_max`` (defaults 1 / 0).

    The Darcy evaluator solves exactly one problem: constant pressure on the two ``x`` sides, no flow through the ``y``
    sides, no sources. Anything else raises :class:`ConditioningError`: projecting onto a different problem than the
    requested one and reporting success would be worse than stopping.
    """
    bc: dict[str, float] = {}
    if spec is None:
        return bc
    if any(src.value != 0 for src in spec.sources):
        raise ConditioningError("Darcy physics has no source term: source regions cannot be projected")
    p = next(c for c in get_domain("darcy").channels if c.name == "p")
    for seg in spec.segments:
        value = float(seg.value[0] if isinstance(seg.value, tuple) else seg.value)
        if seg.side in ("y_min", "y_max"):
            if seg.kind == "neumann" and value == 0.0:
                continue  # no-flow wall: what the physics already enforces
            raise ConditioningError(f"Darcy physics has no-flow walls on {seg.side}; got {seg.kind} = {seg.value}")
        if seg.kind != "dirichlet" or seg.start != 0.0 or seg.end != 1.0:
            raise ConditioningError(
                f"Darcy physics needs a full-side Dirichlet pressure on {seg.side}; "
                f"got {seg.kind} on [{seg.start}, {seg.end}]"
            )
        if not p.lo <= value <= p.hi:
            raise ConditioningError(f"pressure {value} on {seg.side} is outside the registered range [{p.lo}, {p.hi}]")
        bc["p_left" if seg.side == "x_min" else "p_right"] = value
    return bc


def _shared_darcy_bc(boundary: BoundarySpec | Sequence[BoundarySpec] | None) -> dict[str, float]:
    """The one Darcy boundary problem shared by a batch; a batch that mixes problems is an error."""
    if boundary is None or isinstance(boundary, BoundarySpec):
        return darcy_bc_from_boundary(boundary)
    bcs = [{"p_left": 1.0, "p_right": 0.0, **darcy_bc_from_boundary(b)} for b in boundary]  # physics_for defaults
    if any(bc != bcs[0] for bc in bcs):
        raise ConditioningError("all boundaries in a batch must share p_left / p_right: run one batch per problem")
    return bcs[0] if bcs else {}


class Squad1Pipeline:
    def __init__(
        self,
        model: DiT,
        scheduler: DiffusionScheduler,
        cond_spec: CondSpec | None = None,
        config: E2EConfig | None = None,
    ):
        self.model, self.scheduler, self.cond_spec = model, scheduler, cond_spec
        self.cfg = config or E2EConfig()
        spec = get_domain(self.cfg.domain)
        if spec.n_channels != model.in_channels:
            raise ContractError(
                f"domain {self.cfg.domain!r} has {spec.n_channels} channels; model has {model.in_channels}"
            )
        if cond_spec is not None and model.cond_dim != cond_spec.dv:
            raise ConditioningError(
                f"model cond_dim {model.cond_dim} != CondSpec.dv {cond_spec.dv} (frozen interface mismatch)"
            )
        if cond_spec is None and model.cond_dim:
            raise ConditioningError("model expects conditioning but no CondSpec was given")
        if model.field_channels not in (0, len(COND_FIELD_CHANNELS)):
            raise ConditioningError(
                f"model field_channels={model.field_channels}; the boundary contract has Cc={len(COND_FIELD_CHANNELS)}"
            )

    def run(
        self,
        cond_items: Sequence[Mapping[str, Mapping[str, float]]] | torch.Tensor | None = None,
        boundary: BoundarySpec | Sequence[BoundarySpec] | None = None,
    ) -> DesignPackage:
        cfg, model = self.cfg, self.model
        seed_everything(cfg.seed)
        cond_vec = None
        if not model.cond_dim and cond_items is not None:
            raise ConditioningError("model was built with cond_dim=0: the given conditioning would be ignored")
        if model.cond_dim:
            if cond_items is None:
                raise ConditioningError("this model needs conditioning: pass cond_items (dicts) or a (B, Dv) tensor")
            if isinstance(cond_items, torch.Tensor):
                cond_vec = self.cond_spec.check_tensor(cond_items) if self.cond_spec else cond_items
            else:
                cond_vec = self.cond_spec.encode_batch(cond_items)  # type: ignore[union-attr]
            n = cond_vec.shape[0]
        else:
            n = cfg.n
        cond_field = None
        if model.field_channels:
            if boundary is None:
                raise ConditioningError("this model needs a cond_field: pass a BoundarySpec")
            cond_field = cond_field_batch(boundary, model.img_size, n if isinstance(boundary, BoundarySpec) else None)
            if cond_field.shape[0] != n:
                raise ConditioningError(f"boundary batch {cond_field.shape[0]} != n {n}")
        is_darcy = cfg.domain in ("darcy", "cooling_plate", "darcy_biot")
        if boundary is not None and not model.field_channels and not is_darcy:
            raise ConditioningError(
                f"neither the model nor the {cfg.domain!r} physics uses a boundary: it would be ignored"
            )
        bc_meta = _shared_darcy_bc(boundary) if is_darcy else {}
        h = 1.0 / (model.img_size - 1)
        spec = get_domain(cfg.domain)
        physics = physics_for(
            CandidateDesign(
                cfg.domain,
                torch.zeros(1, spec.n_channels, model.img_size, model.img_size),
                "model",
                h,
                boundary=bc_meta,
            )
        )
        guided = cfg.physics_scale > 0
        cand = generate_candidates(
            model,
            self.scheduler,
            cfg.domain,
            n,
            h,
            boundary=bc_meta,
            seed=cfg.seed,
            steps=cfg.steps,
            cond_vec=cond_vec,
            cond_field=cond_field,
            cfg_scale=cfg.cfg_scale,
            physics=physics if guided else None,
            normalizer=ChannelNormalizer(spec.channels) if guided else None,
            physics_scale=cfg.physics_scale,
        )
        gate = quality_check(cand, physics, max_residual_rms=cfg.max_residual_rms_gate)
        pipe = PCFMPipeline(cfg.method, cfg.max_correction_rms, physics=physics, **cfg.projector_config)
        res = pipe.project(cand)
        prov = provenance(
            {"e2e": asdict(cfg), "cond": None if self.cond_spec is None else self.cond_spec.to_dict()},
            cfg.seed,
        )
        return DesignPackage(cfg, cand, res, gate, self.cond_spec, prov)


def build_toy_generator(
    domain: str = "darcy",
    size: int = 16,
    train_steps: int = 300,
    n_train: int = 128,
    seed: int = 0,
    cond_dim: int = 0,
    hidden: int = 64,
    depth: int = 3,
    cond_vec: torch.Tensor | None = None,
) -> tuple[DiT, DiffusionScheduler, dict[str, list[float]]]:
    """Train a small DiT on on-manifold synthetic data (CPU-friendly demo/CI generator; replace with the real DiT).

    ``cond_dim > 0`` needs ``cond_vec (n_train, cond_dim)``, one row per sample of
    ``make_dataset(domain, n_train, size, seed=seed)``: without it the conditioning would never be trained.
    """
    if bool(cond_dim) != (cond_vec is not None):
        raise ContractError("cond_dim > 0 needs cond_vec (n_train, cond_dim), and cond_vec needs cond_dim > 0")
    data, _ = make_dataset(domain, n_train, size, seed=seed)
    scheduler = DiffusionScheduler(100)
    seed_everything(seed)
    model = DiT(size, 2, data.shape[1], hidden_size=hidden, depth=depth, num_heads=4, cond_dim=cond_dim)
    ema, hist = train_diffusion(
        model,
        scheduler,
        data,
        TrainConfig(steps=train_steps, batch_size=32, lr=2e-3, seed=seed, log_every=max(train_steps // 6, 1)),
        cond_vec=cond_vec,
    )
    return ema, scheduler, hist


def summarize(pkg: DesignPackage) -> dict[str, Any]:
    r = pkg.result
    return {
        "domain": pkg.final.domain,
        "n": pkg.final.batch_size,
        "raw_residual_rms_mean": float(r.residual_rms_before.mean()),
        "projected_residual_rms_max": float(r.residual_rms_after.max()),
        "converged": int(r.converged.sum()),
        "rejected": int(r.rejected.sum()),
        "correction_rms_mean": float(r.correction_rms.mean()),
        "method": r.method,
        "runtime_s": r.runtime_s,
    }
