"""Contracts for extended-precision compensated bell-furnace reduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FoldConfig:
    """Precision and quantization settings for canonical bell-furnace folding."""

    decimal_prec: int = 30
    term_quant: str = "1e-18"
    output_quant: str = "1e-12"


@dataclass(frozen=True)
class CompensatedSlot:
    """Immutable compensated running total in exact string-encoded Decimal."""

    total_dec: str = "0"
    comp_dec: str = "0"

    def to_dict(self) -> dict[str, str]:
        return {"total_dec": self.total_dec, "comp_dec": self.comp_dec}


@dataclass(frozen=True)
class BellFoldState:
    """Mergeable per-bell compensated accumulator state."""

    furnace_bell: str
    count: int
    weight_sum: CompensatedSlot
    feat_sums: tuple[CompensatedSlot, CompensatedSlot, CompensatedSlot, CompensatedSlot]
    feat_sq_sums: tuple[CompensatedSlot, CompensatedSlot, CompensatedSlot, CompensatedSlot]
    raw_temp_sum: CompensatedSlot
    raw_dewpoint_sum: CompensatedSlot
    elong_sum: CompensatedSlot
    elong_sq_sum: CompensatedSlot
    cross_sums: tuple[CompensatedSlot, CompensatedSlot, CompensatedSlot, CompensatedSlot]


@dataclass(frozen=True)
class BellSummary:
    """Finalized deterministic statistics for a single bell furnace."""

    furnace_bell: str
    spool_count: int
    total_weight: float
    mean_norm_features: tuple[float, float, float, float]
    rms_norm_features: tuple[float, float, float, float]
    mean_temp_c: float
    mean_dewpoint_c: float
    mean_elongation_pct: float
    elongation_std: float
    feature_target_cov: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("mean_norm_features", "rms_norm_features", "feature_target_cov"):
            d[k] = list(d[k])
        return d


@dataclass(frozen=True)
class FurnaceAggregate:
    """Global and per-bell finalized fold output."""

    total_spools: int
    total_weight: float
    global_summary: BellSummary
    bell_summaries: dict[str, BellSummary]
    bell_states: dict[str, BellFoldState]
    canonical_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_spools": self.total_spools,
            "total_weight": self.total_weight,
            "global_summary": self.global_summary.to_dict(),
            "bell_summaries": {b: self.bell_summaries[b].to_dict() for b in sorted(self.bell_summaries)},
            "canonical_digest": self.canonical_digest,
        }


@dataclass(frozen=True)
class RetractionDelta:
    """Exact numerical difference produced by retracting a late spool subset."""

    retracted_count: int
    retracted_weight: float
    delta_elongation_sum: float
    delta_feature_sums: tuple[float, float, float, float]
    affected_bells: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["delta_feature_sums"] = list(self.delta_feature_sums)
        d["affected_bells"] = list(self.affected_bells)
        return d
