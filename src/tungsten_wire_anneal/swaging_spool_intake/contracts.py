"""Contracts for tungsten wire swaging, drawing, and bell-furnace telemetry intake."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FEATURE_NAMES: tuple[str, str, str, str] = (
    "anneal_temp_c",
    "h2_dewpoint_c",
    "draw_reduction_pct",
    "spool_tension_n",
)
SpoolKey = tuple[str, str, int]


@dataclass(frozen=True)
class IntakeConfig:
    """Validation and sharding parameters for spool telemetry intake."""

    num_shards: int = 4
    min_weight: float = 1e-6
    min_temp_c: float = 200.0
    max_temp_c: float = 2600.0
    enforce_temp_bounds: bool = False


@dataclass(frozen=True)
class RawSpoolTelemetry:
    """Single wire spool telemetry reading from a bell annealing line."""

    furnace_bell: str
    spool_id: str
    pass_seq: int
    cycle_ts: int
    anneal_temp_c: float
    h2_dewpoint_c: float
    draw_reduction_pct: float
    spool_tension_n: float
    elongation_pct: float
    is_leader_wire: bool = False
    weight: float = 1.0

    def canonical_key(self) -> SpoolKey:
        return (self.furnace_bell, self.spool_id, self.pass_seq)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RawSpoolTelemetry:
        return cls(
            furnace_bell=str(payload["furnace_bell"]),
            spool_id=str(payload["spool_id"]),
            pass_seq=int(payload["pass_seq"]),
            cycle_ts=int(payload["cycle_ts"]),
            anneal_temp_c=float(payload["anneal_temp_c"]),
            h2_dewpoint_c=float(payload["h2_dewpoint_c"]),
            draw_reduction_pct=float(payload["draw_reduction_pct"]),
            spool_tension_n=float(payload["spool_tension_n"]),
            elongation_pct=float(payload["elongation_pct"]),
            is_leader_wire=bool(payload.get("is_leader_wire", False)),
            weight=float(payload.get("weight", 1.0)),
        )


@dataclass(frozen=True)
class CleanedSpoolRecord:
    """Validated, causal-checked, and shard-assigned spool record."""

    furnace_bell: str
    spool_id: str
    pass_seq: int
    cycle_ts: int
    features: tuple[float, float, float, float]
    elongation_pct: float
    weight: float
    shard_id: int

    def canonical_key(self) -> SpoolKey:
        return (self.furnace_bell, self.spool_id, self.pass_seq)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["features"] = list(self.features)
        return data


@dataclass(frozen=True)
class IntakeRejection:
    """Diagnostic record describing a filtered or rejected telemetry row."""

    key_hint: str
    reason: str


@dataclass(frozen=True)
class IntakeBatchResult:
    """Deterministic output of an intake pass over raw spool telemetry."""

    accepted: tuple[CleanedSpoolRecord, ...]
    rejected: tuple[IntakeRejection, ...]
    cutoff_ts: int
    leader_masked_count: int
    future_dropped_count: int
    non_finite_dropped_count: int
    duplicate_dropped_count: int
    payload_digest: str


@dataclass(frozen=True)
class ShardPlan:
    """Canonical shard partition across furnace bells."""

    num_shards: int
    shards: dict[int, tuple[CleanedSpoolRecord, ...]]
    bell_counts: dict[str, int]
