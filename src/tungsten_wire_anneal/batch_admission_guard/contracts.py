"""Contracts for deterministic large-batch admission control with audit evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class AdmissionRejectedError(RuntimeError):
    """Raised when an annealing batch exceeds configured time or memory budgets."""


@dataclass(frozen=True)
class AdmissionConfig:
    """Hard resource budgets that an admitted batch must satisfy."""

    max_batch_spools: int = 512
    max_estimated_elapsed_ms: float = 4000.0
    max_estimated_peak_memory_kib: float = 51200.0
    # Linear cost model: estimated_ms = intercept_ms + per_spool_ms * n
    intercept_ms: float = 2.0
    per_spool_ms: float = 1.25
    # Linear memory model: estimated_kib = intercept_kib + per_spool_kib * n
    intercept_kib: float = 256.0
    per_spool_kib: float = 18.0

    def __post_init__(self) -> None:
        if self.max_batch_spools < 1:
            raise ValueError("max_batch_spools must be >= 1")
        for name, val in (
            ("max_estimated_elapsed_ms", self.max_estimated_elapsed_ms),
            ("max_estimated_peak_memory_kib", self.max_estimated_peak_memory_kib),
            ("intercept_ms", self.intercept_ms),
            ("per_spool_ms", self.per_spool_ms),
            ("intercept_kib", self.intercept_kib),
            ("per_spool_kib", self.per_spool_kib),
        ):
            if val <= 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class RejectionEvidence:
    """Single budget violation fact captured for audit traceability."""

    limit_name: str
    observed_value: float
    configured_limit: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdmissionDecision:
    """Deterministic admission verdict including the full decision basis."""

    admitted: bool
    batch_key: str
    candidate_spool_count: int
    estimated_elapsed_ms: float
    estimated_peak_memory_kib: float
    config_limits: dict[str, float]
    rejection_reasons: tuple[str, ...]
    evidence: tuple[RejectionEvidence, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "batch_key": self.batch_key,
            "candidate_spool_count": self.candidate_spool_count,
            "estimated_elapsed_ms": self.estimated_elapsed_ms,
            "estimated_peak_memory_kib": self.estimated_peak_memory_kib,
            "config_limits": dict(sorted(self.config_limits.items())),
            "rejection_reasons": list(self.rejection_reasons),
            "evidence": [e.to_dict() for e in self.evidence],
        }
