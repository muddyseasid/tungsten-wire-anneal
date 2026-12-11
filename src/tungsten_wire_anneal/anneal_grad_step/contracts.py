"""Contracts for momentum + cosine-decay tensile elongation gradient stepping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class VersionFenceError(RuntimeError):
    """Raised when a staged gradient or optimizer step targets a stale version."""


@dataclass(frozen=True)
class GradConfig:
    """Hyperparameters for momentum, cosine LR decay, and L2 gradient clipping."""

    lr_max: float = 0.08
    lr_min: float = 0.005
    momentum: float = 0.85
    max_steps: int = 64
    max_grad_norm: float = 2.5
    l2_decay: float = 0.0005
    decimal_prec: int = 30
    term_quant: str = "1e-18"
    output_quant: str = "1e-12"


@dataclass(frozen=True)
class StagedGradBuffer:
    """Order-invariant Decimal micro-batch gradient accumulation buffer."""

    version_id: int
    spool_count: int
    total_weight_dec: str
    grad_sums_dec: tuple[str, str, str, str, str]
    loss_sum_dec: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "spool_count": self.spool_count,
            "total_weight_dec": self.total_weight_dec,
            "grad_sums_dec": list(self.grad_sums_dec),
            "loss_sum_dec": self.loss_sum_dec,
        }


@dataclass(frozen=True)
class WeightCheckpoint:
    """Snapshot of optimizer parameters, velocity, and version fence."""

    version_id: int
    step_index: int
    weights: tuple[float, float, float, float, float]
    velocity: tuple[float, float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "velocity": list(self.velocity),
        }


@dataclass(frozen=True)
class StepResult:
    """Result of applying a clipped momentum + cosine-decay gradient step."""

    version_id: int
    step_index: int
    learning_rate: float
    mean_loss: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    gradient: tuple[float, float, float, float, float]
    updated_weights: tuple[float, float, float, float, float]
    updated_velocity: tuple[float, float, float, float, float]
    spool_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "step_index": self.step_index,
            "learning_rate": self.learning_rate,
            "mean_loss": self.mean_loss,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "gradient": list(self.gradient),
            "updated_weights": list(self.updated_weights),
            "updated_velocity": list(self.updated_velocity),
            "spool_count": self.spool_count,
        }
