"""Contracts for six-mode execution parity, fault-replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ParityModeResult:
    """Captured numerical signature for a single execution mode."""

    mode: str
    spool_count: int
    aggregate_digest: str
    mean_elongation_pct: float
    updated_weights: tuple[float, ...]
    gradient: tuple[float, ...]
    bell_risk_weights: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["updated_weights"] = list(self.updated_weights)
        d["gradient"] = list(self.gradient)
        d["bell_risk_weights"] = dict(sorted(self.bell_risk_weights.items()))
        return d


@dataclass(frozen=True)
class ParityAuditReport:
    """Comparison report across single, micro, full, shuffled, sharded, and padded modes."""

    passed: bool
    baseline_mode: str
    max_weight_diff: float
    max_grad_diff: float
    max_risk_diff: float
    digest_match: bool
    mode_results: dict[str, ParityModeResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "baseline_mode": self.baseline_mode,
            "max_weight_diff": self.max_weight_diff,
            "max_grad_diff": self.max_grad_diff,
            "max_risk_diff": self.max_risk_diff,
            "digest_match": self.digest_match,
            "mode_results": {m: self.mode_results[m].to_dict() for m in sorted(self.mode_results)},
        }


@dataclass(frozen=True)
class FaultCheckOutcome:
    """Result of one deterministic fault-injection verification scenario."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated outcome of parity and transactional fault-replay checks."""

    all_passed: bool
    parity_report: ParityAuditReport
    checks: tuple[FaultCheckOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "parity_report": self.parity_report.to_dict(),
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, tail latency, and tracemalloc memory metrics for micro-batch runs."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    current_memory_kib: float
    active_version: int
    generation: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
