"""Contracts for cross-batch recrystallization embrittlement drift monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ThermalFenceError(RuntimeError):
    """Raised when drift evaluation targets a mismatched thermal profile version."""


@dataclass(frozen=True)
class DriftConfig:
    """Thresholds for bell risk weighting, quarantine, and embrittlement drift."""

    quarantine_z_threshold: float = 3.5
    dewpoint_alarm_c: float = -35.0
    softmax_temperature: float = 1.0
    drift_alert_threshold: float = 0.45
    baseline_ema_alpha: float = 0.25
    exp_floor: float = -700.0
    # Spool-level brittle-fracture screening (per-spool z-scores inside a bell cohort).
    spool_elongation_drop_z: float = 2.5
    spool_dewpoint_excursion_z: float = 2.5
    spool_tension_spike_z: float = 3.0
    # Minimum healthy spools retained before a gradient step is permitted.
    min_healthy_spools: int = 2


@dataclass(frozen=True)
class SpoolQuarantineRecord:
    """Evidence for one brittle spool held back from formal model updates."""

    furnace_bell: str
    spool_id: str
    pass_seq: int
    reason: str
    elongation_pct: float
    z_elongation: float
    z_dewpoint: float
    z_tension: float

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.furnace_bell, self.spool_id, self.pass_seq)

    def to_dict(self) -> dict[str, Any]:
        return {
            "furnace_bell": self.furnace_bell,
            "spool_id": self.spool_id,
            "pass_seq": self.pass_seq,
            "reason": self.reason,
            "elongation_pct": self.elongation_pct,
            "z_elongation": self.z_elongation,
            "z_dewpoint": self.z_dewpoint,
            "z_tension": self.z_tension,
        }


@dataclass(frozen=True)
class BellRiskScore:
    """Computed embrittlement risk and quarantine status for one bell furnace."""

    furnace_bell: str
    raw_logit: float
    normalized_weight: float
    mean_dewpoint_c: float
    rms_norm_l2: float
    drift_delta: float
    quarantined: bool
    quarantine_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "furnace_bell": self.furnace_bell,
            "raw_logit": self.raw_logit,
            "normalized_weight": self.normalized_weight,
            "mean_dewpoint_c": self.mean_dewpoint_c,
            "rms_norm_l2": self.rms_norm_l2,
            "drift_delta": self.drift_delta,
            "quarantined": self.quarantined,
            "quarantine_reason": self.quarantine_reason,
        }


@dataclass(frozen=True)
class DriftGateDecision:
    """Batch-level embrittlement drift audit outcome."""

    version_id: int
    thermal_profile: str
    drift_score: float
    alert_triggered: bool
    quarantined_bells: tuple[str, ...]
    healthy_bells: tuple[str, ...]
    bell_scores: dict[str, BellRiskScore]
    updated_baseline: dict[str, float]
    quarantined_spools: tuple[SpoolQuarantineRecord, ...] = ()
    healthy_spool_count: int = 0
    quarantined_spool_count: int = 0
    sparse_sample_guard_triggered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "thermal_profile": self.thermal_profile,
            "drift_score": self.drift_score,
            "alert_triggered": self.alert_triggered,
            "quarantined_bells": list(self.quarantined_bells),
            "healthy_bells": list(self.healthy_bells),
            "bell_scores": {
                bell: self.bell_scores[bell].to_dict() for bell in sorted(self.bell_scores.keys())
            },
            "updated_baseline": dict(sorted(self.updated_baseline.items())),
            "quarantined_spools": [s.to_dict() for s in self.quarantined_spools],
            "healthy_spool_count": self.healthy_spool_count,
            "quarantined_spool_count": self.quarantined_spool_count,
            "sparse_sample_guard_triggered": self.sparse_sample_guard_triggered,
        }


@dataclass(frozen=True)
class DriftSnapshot:
    """Exportable drift gate state for observability and rollback inspection."""

    active_version: int
    thermal_profile: str
    baseline_by_bell: dict[str, float]
    quarantined_bells: tuple[str, ...]
    evaluation_count: int
    quarantined_spool_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_version": self.active_version,
            "thermal_profile": self.thermal_profile,
            "baseline_by_bell": dict(sorted(self.baseline_by_bell.items())),
            "quarantined_bells": list(self.quarantined_bells),
            "evaluation_count": self.evaluation_count,
            "quarantined_spool_keys": list(self.quarantined_spool_keys),
        }
