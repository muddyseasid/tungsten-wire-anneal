"""Trimmed midpoint-anchored standardization for high-offset annealing telemetry."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Any, Sequence

from tungsten_wire_anneal.ductility_shift_norm.contracts import (
    FeatureAnchor,
    NormBatchOutput,
    NormConfig,
    NormalizedSpool,
    ShiftAnchorSet,
)
from tungsten_wire_anneal.swaging_spool_intake.contracts import (
    FEATURE_NAMES,
    CleanedSpoolRecord,
)


class DuctilityShiftNormalizer:
    """Standardizes high-offset thermal features with trimmed midpoint anchoring."""

    def __init__(self, config: NormConfig | None = None, initial_version: int = 0) -> None:
        self._config = config or NormConfig()
        if not (0.0 <= self._config.trim_fraction < 0.5):
            raise ValueError("trim_fraction must be in [0.0, 0.5)")
        if self._config.min_scale_eps <= 0.0:
            raise ValueError("min_scale_eps must be positive")
        self._active_version = initial_version
        self._cached_anchors: dict[str, ShiftAnchorSet] = {}

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def cached_cohorts(self) -> tuple[str, ...]:
        return tuple(sorted(self._cached_anchors.keys()))

    def reset_for_version(self, target_version: int) -> None:
        """Clears cached anchors and re-anchors the version fence after rollback."""
        self._cached_anchors.clear()
        self._active_version = target_version

    def _to_decimal(self, value: float) -> Decimal:
        return Decimal(repr(float(value)))

    def _compute_trimmed_midpoint(self, sorted_values: list[Decimal]) -> Decimal:
        count = len(sorted_values)
        if count == 0:
            return Decimal("0")
        trim_count = int(count * self._config.trim_fraction)
        if trim_count * 2 >= count:
            trim_count = max(0, (count - 1) // 2)
        low_val = sorted_values[trim_count]
        high_val = sorted_values[count - 1 - trim_count]
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            return (low_val + high_val) / Decimal("2")

    def _compute_shifted_scale(
        self,
        sorted_values: list[Decimal],
        midpoint: Decimal,
    ) -> tuple[Decimal, bool]:
        count = len(sorted_values)
        if count == 0:
            return Decimal("1"), True
        eps = Decimal(repr(self._config.min_scale_eps))
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            sum_sq = Decimal("0")
            comp = Decimal("0")
            for val in sorted_values:
                delta = val - midpoint
                term = delta * delta
                candidate = sum_sq + term
                if abs(sum_sq) >= abs(term):
                    comp += (sum_sq - candidate) + term
                else:
                    comp += (term - candidate) + sum_sq
                sum_sq = candidate
            total_sq = sum_sq + comp
            if total_sq <= Decimal("0"):
                return Decimal("1"), True
            rms = (total_sq / Decimal(count)).sqrt()
            if rms < eps:
                return Decimal("1"), True
            return rms, False

    def fit_anchors(
        self,
        records: Sequence[CleanedSpoolRecord],
        cohort_id: str = "global",
        version_id: int | None = None,
    ) -> ShiftAnchorSet:
        """Fits order-invariant trimmed midpoint anchors for each feature dimension."""
        ver = self._active_version if version_id is None else version_id
        ordered = sorted(records, key=lambda r: r.canonical_key())
        count = len(ordered)
        quant = Decimal(self._config.quantize_exp)

        if count == 0:
            neutral = tuple(
                FeatureAnchor(
                    feature_name=name,
                    midpoint_dec="0",
                    scale_dec="1",
                    zero_variance=True,
                    sample_count=0,
                )
                for name in FEATURE_NAMES
            )
            anchor_set = ShiftAnchorSet(
                cohort_id=cohort_id,
                version_id=ver,
                is_empty=True,
                record_count=0,
                anchors=neutral,
            )
            self._cached_anchors[cohort_id] = anchor_set
            return anchor_set

        anchors: list[FeatureAnchor] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            for dim_idx, feature_name in enumerate(FEATURE_NAMES):
                col_values = sorted(self._to_decimal(rec.features[dim_idx]) for rec in ordered)
                midpoint = self._compute_trimmed_midpoint(col_values)
                scale, zero_var = self._compute_shifted_scale(col_values, midpoint)
                anchors.append(
                    FeatureAnchor(
                        feature_name=feature_name,
                        midpoint_dec=str(midpoint.quantize(quant)),
                        scale_dec=str(scale.quantize(quant)),
                        zero_variance=zero_var,
                        sample_count=count,
                    )
                )

        anchor_set = ShiftAnchorSet(
            cohort_id=cohort_id,
            version_id=ver,
            is_empty=False,
            record_count=count,
            anchors=tuple(anchors),
        )
        self._cached_anchors[cohort_id] = anchor_set
        return anchor_set

    def transform(
        self,
        records: Sequence[CleanedSpoolRecord],
        anchor_set: ShiftAnchorSet,
    ) -> tuple[NormalizedSpool, ...]:
        """Applies a ShiftAnchorSet to records in canonical key order."""
        ordered = sorted(records, key=lambda r: r.canonical_key())
        quant = Decimal(self._config.quantize_exp)
        midpoints = [Decimal(a.midpoint_dec) for a in anchor_set.anchors]
        scales = [Decimal(a.scale_dec) for a in anchor_set.anchors]
        zero_flags = [a.zero_variance for a in anchor_set.anchors]

        normalized: list[NormalizedSpool] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            for rec in ordered:
                dec_coords: list[str] = []
                flt_coords: list[float] = []
                for dim_idx in range(len(FEATURE_NAMES)):
                    if anchor_set.is_empty or zero_flags[dim_idx]:
                        z_dec = Decimal("0").quantize(quant)
                    else:
                        raw_dec = self._to_decimal(rec.features[dim_idx])
                        z_dec = ((raw_dec - midpoints[dim_idx]) / scales[dim_idx]).quantize(quant)
                    dec_coords.append(str(z_dec))
                    flt_coords.append(float(z_dec))

                normalized.append(
                    NormalizedSpool(
                        furnace_bell=rec.furnace_bell,
                        spool_id=rec.spool_id,
                        pass_seq=rec.pass_seq,
                        cycle_ts=rec.cycle_ts,
                        raw_features=rec.features,
                        norm_features=(flt_coords[0], flt_coords[1], flt_coords[2], flt_coords[3]),
                        norm_features_dec=(
                            dec_coords[0],
                            dec_coords[1],
                            dec_coords[2],
                            dec_coords[3],
                        ),
                        elongation_pct=rec.elongation_pct,
                        weight=rec.weight,
                        shard_id=rec.shard_id,
                        version_id=anchor_set.version_id,
                    )
                )
        return tuple(normalized)

    def fit_and_transform(
        self,
        records: Sequence[CleanedSpoolRecord],
        version_id: int | None = None,
        cohort_id: str = "global",
    ) -> NormBatchOutput:
        """Fits global and per-bell anchors and normalizes records canonically."""
        ver = self._active_version if version_id is None else version_id
        self._active_version = ver
        global_anchors = self.fit_anchors(records, cohort_id=cohort_id, version_id=ver)
        spools = self.transform(records, global_anchors)

        grouped: dict[str, list[CleanedSpoolRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.furnace_bell, []).append(rec)

        bell_anchors: dict[str, ShiftAnchorSet] = {}
        for bell_id in sorted(grouped.keys()):
            bell_anchors[bell_id] = self.fit_anchors(
                grouped[bell_id],
                cohort_id=f"bell:{bell_id}",
                version_id=ver,
            )

        return NormBatchOutput(
            anchor_set=global_anchors,
            spools=spools,
            bell_anchors=bell_anchors,
        )

    def get_cached_summary(self) -> dict[str, Any]:
        """Returns a deterministic dictionary of cached anchor metadata."""
        return {
            "active_version": self._active_version,
            "cohorts": {
                cid: self._cached_anchors[cid].to_dict()
                for cid in sorted(self._cached_anchors.keys())
            },
        }
