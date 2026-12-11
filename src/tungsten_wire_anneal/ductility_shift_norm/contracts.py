"""Contracts for trimmed midpoint-anchored tungsten ductility feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tungsten_wire_anneal.swaging_spool_intake.contracts import SpoolKey


@dataclass(frozen=True)
class NormConfig:
    """Configuration for IQR-trimmed midpoint centering and variance guards."""

    trim_fraction: float = 0.25
    min_scale_eps: float = 1e-9
    decimal_prec: int = 30
    quantize_exp: str = "1e-12"


@dataclass(frozen=True)
class FeatureAnchor:
    """Shift anchor and scale statistics for a single telemetry feature."""

    feature_name: str
    midpoint_dec: str
    scale_dec: str
    zero_variance: bool
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "midpoint_dec": self.midpoint_dec,
            "scale_dec": self.scale_dec,
            "zero_variance": self.zero_variance,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class ShiftAnchorSet:
    """Complete feature anchor set for a bell furnace or global cohort."""

    cohort_id: str
    version_id: int
    is_empty: bool
    record_count: int
    anchors: tuple[FeatureAnchor, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "version_id": self.version_id,
            "is_empty": self.is_empty,
            "record_count": self.record_count,
            "anchors": [anchor.to_dict() for anchor in self.anchors],
        }


@dataclass(frozen=True)
class NormalizedSpool:
    """Spool telemetry record with shift-anchored standardized features."""

    furnace_bell: str
    spool_id: str
    pass_seq: int
    cycle_ts: int
    raw_features: tuple[float, float, float, float]
    norm_features: tuple[float, float, float, float]
    norm_features_dec: tuple[str, str, str, str]
    elongation_pct: float
    weight: float
    shard_id: int
    version_id: int

    def canonical_key(self) -> SpoolKey:
        return (self.furnace_bell, self.spool_id, self.pass_seq)

    def to_dict(self) -> dict[str, Any]:
        return {
            "furnace_bell": self.furnace_bell,
            "spool_id": self.spool_id,
            "pass_seq": self.pass_seq,
            "cycle_ts": self.cycle_ts,
            "raw_features": list(self.raw_features),
            "norm_features": list(self.norm_features),
            "norm_features_dec": list(self.norm_features_dec),
            "elongation_pct": self.elongation_pct,
            "weight": self.weight,
            "shard_id": self.shard_id,
            "version_id": self.version_id,
        }


@dataclass(frozen=True)
class NormBatchOutput:
    """Bundled normalization result including global and per-bell anchor sets."""

    anchor_set: ShiftAnchorSet
    spools: tuple[NormalizedSpool, ...]
    bell_anchors: dict[str, ShiftAnchorSet]
