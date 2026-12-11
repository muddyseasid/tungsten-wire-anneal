"""Intake validation, causal cutoff, masking, and canonical sharding service."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence

from tungsten_wire_anneal.swaging_spool_intake.contracts import (
    CleanedSpoolRecord,
    IntakeBatchResult,
    IntakeConfig,
    IntakeRejection,
    RawSpoolTelemetry,
    ShardPlan,
    SpoolKey,
)


class SpoolIntakeService:
    """Filters, canonically orders, and shards tungsten wire spool telemetry."""

    def __init__(self, config: IntakeConfig | None = None) -> None:
        self._config = config or IntakeConfig()
        if self._config.num_shards < 1:
            raise ValueError("num_shards must be >= 1")

    @property
    def config(self) -> IntakeConfig:
        return self._config

    def assign_shard(self, key: SpoolKey, num_shards: int | None = None) -> int:
        """Deterministically maps a canonical spool key to a shard index."""
        shards = self._config.num_shards if num_shards is None else num_shards
        if shards < 1:
            raise ValueError("num_shards must be >= 1")
        digest = hashlib.blake2b(f"{key[0]}|{key[1]}|{key[2]}".encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big") % shards

    def validate_record(self, raw: RawSpoolTelemetry, cutoff_ts: int) -> tuple[CleanedSpoolRecord | None, str | None]:
        """Validates a single telemetry row against causal, mask, and finite guards."""
        if raw.is_leader_wire:
            return None, "leader_wire_masked"
        if not raw.furnace_bell.strip() or not raw.spool_id.strip():
            return None, "missing_identifier"
        if raw.pass_seq < 0:
            return None, "negative_pass_seq"
        if raw.cycle_ts > cutoff_ts:
            return None, "future_cycle_cutoff"
        vals = (
            raw.anneal_temp_c, raw.h2_dewpoint_c, raw.draw_reduction_pct,
            raw.spool_tension_n, raw.elongation_pct, raw.weight,
        )
        if any(isinstance(v, bool) or not math.isfinite(v) for v in vals):
            return None, "non_finite_value"
        if raw.weight < self._config.min_weight:
            return None, "non_positive_weight"
        if self._config.enforce_temp_bounds and not (
            self._config.min_temp_c <= raw.anneal_temp_c <= self._config.max_temp_c
        ):
            return None, "temp_out_of_bounds"

        bell, spool = raw.furnace_bell.strip(), raw.spool_id.strip()
        seq = int(raw.pass_seq)
        return CleanedSpoolRecord(
            furnace_bell=bell,
            spool_id=spool,
            pass_seq=seq,
            cycle_ts=int(raw.cycle_ts),
            features=(float(raw.anneal_temp_c), float(raw.h2_dewpoint_c), float(raw.draw_reduction_pct), float(raw.spool_tension_n)),
            elongation_pct=float(raw.elongation_pct),
            weight=float(raw.weight),
            shard_id=self.assign_shard((bell, spool, seq)),
        ), None

    def ingest(self, records: Sequence[RawSpoolTelemetry], cutoff_ts: int) -> IntakeBatchResult:
        """Cleans, deduplicates, and canonically sorts raw spool records."""
        rejections: list[IntakeRejection] = []
        valid: list[CleanedSpoolRecord] = []
        leader_cnt = future_cnt = non_finite_cnt = dup_cnt = 0

        for raw in records:
            hint = f"{raw.furnace_bell}:{raw.spool_id}:{raw.pass_seq}"
            cleaned, reason = self.validate_record(raw, cutoff_ts=cutoff_ts)
            if cleaned is None:
                err = reason or "invalid_record"
                rejections.append(IntakeRejection(key_hint=hint, reason=err))
                if err == "leader_wire_masked":
                    leader_cnt += 1
                elif err == "future_cycle_cutoff":
                    future_cnt += 1
                elif err in ("non_finite_value", "non_positive_weight"):
                    non_finite_cnt += 1
            else:
                valid.append(cleaned)

        valid.sort(key=lambda r: (r.furnace_bell, r.spool_id, r.pass_seq, r.cycle_ts, r.features, r.elongation_pct, r.weight))
        deduped: list[CleanedSpoolRecord] = []
        seen: set[SpoolKey] = set()
        for rec in valid:
            key = rec.canonical_key()
            if key in seen:
                dup_cnt += 1
                rejections.append(IntakeRejection(f"{rec.furnace_bell}:{rec.spool_id}:{rec.pass_seq}", "duplicate_spool_key"))
                continue
            seen.add(key)
            deduped.append(rec)

        rejections.sort(key=lambda r: (r.key_hint, r.reason))
        return IntakeBatchResult(
            accepted=tuple(deduped),
            rejected=tuple(rejections),
            cutoff_ts=cutoff_ts,
            leader_masked_count=leader_cnt,
            future_dropped_count=future_cnt,
            non_finite_dropped_count=non_finite_cnt,
            duplicate_dropped_count=dup_cnt,
            payload_digest=self.compute_canonical_digest(deduped),
        )

    def compute_canonical_digest(self, records: Sequence[CleanedSpoolRecord]) -> str:
        """Computes a stable SHA-256 digest over canonically ordered cleaned records."""
        rows = [
            [r.furnace_bell, r.spool_id, r.pass_seq, r.cycle_ts, [repr(v) for v in r.features], repr(r.elongation_pct), repr(r.weight)]
            for r in sorted(records, key=lambda r: r.canonical_key())
        ]
        return hashlib.sha256(json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()

    def partition_shards(self, records: Sequence[CleanedSpoolRecord], num_shards: int | None = None) -> ShardPlan:
        """Partitions cleaned records into deterministic bell-consistent shards."""
        n = self._config.num_shards if num_shards is None else num_shards
        if n < 1:
            raise ValueError("num_shards must be >= 1")
        buckets: dict[int, list[CleanedSpoolRecord]] = {i: [] for i in range(n)}
        bells: dict[str, int] = {}
        for rec in sorted(records, key=lambda r: r.canonical_key()):
            buckets[self.assign_shard(rec.canonical_key(), num_shards=n)].append(rec)
            bells[rec.furnace_bell] = bells.get(rec.furnace_bell, 0) + 1
        return ShardPlan(num_shards=n, shards={i: tuple(v) for i, v in buckets.items()}, bell_counts=dict(sorted(bells.items())))

    def parse_payload_records(self, items: Sequence[dict[str, Any]]) -> list[RawSpoolTelemetry]:
        """Deserializes JSON dictionaries into RawSpoolTelemetry instances."""
        return [RawSpoolTelemetry.from_dict(item) for item in items]

    def inject_leader_padding(self, records: Sequence[RawSpoolTelemetry], cutoff_ts: int) -> list[RawSpoolTelemetry]:
        """Interleaves leader-wire padding, non-finite sentinels, and future rows."""
        padded: list[RawSpoolTelemetry] = []
        for idx, rec in enumerate(records):
            padded.append(RawSpoolTelemetry(rec.furnace_bell, f"LEADER-{idx:04d}", 0, cutoff_ts - 5, 1450.0, -50.0, 15.0, 35.0, 2.0, True, 1.0))
            padded.append(rec)
            if idx % 3 == 0:
                padded.append(RawSpoolTelemetry(rec.furnace_bell, f"SENTINEL-{idx:04d}", 99, cutoff_ts - 1, float("nan"), float("inf"), 12.0, 40.0, 1.5, False, 1.0))
            if idx % 4 == 0:
                padded.append(RawSpoolTelemetry(rec.furnace_bell, f"FUTURE-{idx:04d}", 1, cutoff_ts + 120, 1495.0, -44.0, 22.0, 48.0, 4.5, False, 1.0))
        return padded
