"""Recrystallization embrittlement drift monitor, bounded weighting, and quarantine."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Mapping, Sequence

from tungsten_wire_anneal.bell_furnace_sum.contracts import BellSummary, FurnaceAggregate
from tungsten_wire_anneal.brittle_drift_gate.contracts import (
    BellRiskScore,
    DriftConfig,
    DriftGateDecision,
    DriftSnapshot,
    ThermalFenceError,
)
from tungsten_wire_anneal.ductility_shift_norm.contracts import NormalizedSpool


class BrittleDriftGateService:
    """Monitors cross-batch embrittlement drift with bell quarantine and version fencing."""

    def __init__(
        self,
        config: DriftConfig | None = None,
        initial_version: int = 0,
        thermal_profile: str = "bell-h2-1450c",
    ) -> None:
        self._config = config or DriftConfig()
        if self._config.softmax_temperature <= 0.0:
            raise ValueError("softmax_temperature must be positive")
        self._active_version = initial_version
        self._thermal_profile = thermal_profile
        self._baseline_by_bell: dict[str, float] = {}
        self._quarantined_bells: set[str] = set()
        self._evaluation_count = 0

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def thermal_profile(self) -> str:
        return self._thermal_profile

    def snapshot(self) -> DriftSnapshot:
        return DriftSnapshot(
            active_version=self._active_version,
            thermal_profile=self._thermal_profile,
            baseline_by_bell=dict(sorted(self._baseline_by_bell.items())),
            quarantined_bells=tuple(sorted(self._quarantined_bells)),
            evaluation_count=self._evaluation_count,
        )

    def compute_shifted_bell_weights(self, raw_logits: Mapping[str, float]) -> dict[str, float]:
        """Normalizes bell risk logits without exponential overflow or underflow."""
        if not raw_logits:
            return {}
        ordered_keys = sorted(raw_logits.keys())
        finite_logits: dict[str, float] = {}
        for key in ordered_keys:
            val = float(raw_logits[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite logit for bell '{key}'")
            finite_logits[key] = val

        max_logit = max(finite_logits.values())
        temp = self._config.softmax_temperature
        exp_floor = self._config.exp_floor

        with localcontext() as ctx:
            ctx.prec = 30
            quant = Decimal("1e-12")
            exps: dict[str, Decimal] = {}
            denom = Decimal("0")
            for key in ordered_keys:
                shifted = (finite_logits[key] - max_logit) / temp
                clamped = max(shifted, exp_floor)
                weight_raw = Decimal(repr(math.exp(clamped)))
                exps[key] = weight_raw
                denom += weight_raw

            if denom <= Decimal("0"):
                uniform = float((Decimal("1") / Decimal(len(ordered_keys))).quantize(quant))
                return {key: uniform for key in ordered_keys}

            weights = {
                key: float((exps[key] / denom).quantize(quant))
                for key in ordered_keys
            }
        return weights

    def _compute_bell_logit(self, summary: BellSummary, baseline_elong: float | None) -> tuple[float, float, float]:
        rms_l2 = math.sqrt(sum(v * v for v in summary.rms_norm_features))
        dew_excess = max(0.0, summary.mean_dewpoint_c - self._config.dewpoint_alarm_c)
        drift_delta = 0.0 if baseline_elong is None else abs(summary.mean_elongation_pct - baseline_elong)
        raw_logit = round(0.65 * rms_l2 + 0.35 * dew_excess + 0.50 * drift_delta, 12)
        return raw_logit, round(rms_l2, 12), round(drift_delta, 12)

    def evaluate_aggregate(
        self,
        aggregate: FurnaceAggregate,
        version_id: int | None = None,
        next_version: int | None = None,
        thermal_profile: str | None = None,
    ) -> DriftGateDecision:
        """Evaluates bell embrittlement drift, quarantines outliers, and updates baseline."""
        ver = self._active_version if version_id is None else version_id
        if ver != self._active_version:
            raise ThermalFenceError(
                f"Drift evaluation version {ver} does not match active fence {self._active_version}"
            )
        profile = self._thermal_profile if thermal_profile is None else thermal_profile
        ordered_bells = sorted(aggregate.bell_summaries.keys())

        if not ordered_bells:
            if next_version is not None:
                self._active_version = next_version
            self._thermal_profile = profile
            self._evaluation_count += 1
            return DriftGateDecision(
                version_id=self._active_version,
                thermal_profile=self._thermal_profile,
                drift_score=0.0,
                alert_triggered=False,
                quarantined_bells=(),
                healthy_bells=(),
                bell_scores={},
                updated_baseline=dict(sorted(self._baseline_by_bell.items())),
            )

        raw_logits: dict[str, float] = {}
        metrics_by_bell: dict[str, tuple[float, float]] = {}
        for bell in ordered_bells:
            summary = aggregate.bell_summaries[bell]
            baseline_elong = self._baseline_by_bell.get(bell)
            logit, rms_l2, drift_delta = self._compute_bell_logit(summary, baseline_elong)
            raw_logits[bell] = logit
            metrics_by_bell[bell] = (rms_l2, drift_delta)

        norm_weights = self.compute_shifted_bell_weights(raw_logits)
        bell_scores: dict[str, BellRiskScore] = {}
        quarantined: list[str] = []
        healthy: list[str] = []
        weighted_drift = Decimal("0")
        healthy_weight_sum = Decimal("0")

        with localcontext() as ctx:
            ctx.prec = 30
            alpha = Decimal(repr(self._config.baseline_ema_alpha))
            one_minus = Decimal("1") - alpha
            quant = Decimal("1e-12")

            for bell in ordered_bells:
                summary = aggregate.bell_summaries[bell]
                rms_l2, drift_delta = metrics_by_bell[bell]
                reason: str | None = None
                if summary.mean_dewpoint_c > self._config.dewpoint_alarm_c:
                    reason = "dewpoint_moisture_excursion"
                elif rms_l2 > self._config.quarantine_z_threshold:
                    reason = "extreme_feature_dispersion"
                elif drift_delta > self._config.quarantine_z_threshold:
                    reason = "severe_elongation_drop"

                is_quarantined = reason is not None
                if is_quarantined:
                    quarantined.append(bell)
                    self._quarantined_bells.add(bell)
                else:
                    healthy.append(bell)
                    w_dec = Decimal(repr(norm_weights[bell]))
                    weighted_drift += w_dec * Decimal(repr(drift_delta))
                    healthy_weight_sum += w_dec
                    prev = self._baseline_by_bell.get(bell)
                    cur_elong = Decimal(repr(summary.mean_elongation_pct))
                    if prev is None:
                        updated_val = cur_elong
                    else:
                        updated_val = alpha * cur_elong + one_minus * Decimal(repr(prev))
                    self._baseline_by_bell[bell] = float(updated_val.quantize(quant))

                bell_scores[bell] = BellRiskScore(
                    furnace_bell=bell,
                    raw_logit=raw_logits[bell],
                    normalized_weight=norm_weights[bell],
                    mean_dewpoint_c=summary.mean_dewpoint_c,
                    rms_norm_l2=rms_l2,
                    drift_delta=drift_delta,
                    quarantined=is_quarantined,
                    quarantine_reason=reason,
                )

            if healthy_weight_sum > Decimal("0"):
                drift_score = float((weighted_drift / healthy_weight_sum).quantize(quant))
            else:
                drift_score = float(Decimal(repr(max(raw_logits.values()))).quantize(quant))

        alert_triggered = bool(quarantined) or drift_score >= self._config.drift_alert_threshold
        if next_version is not None:
            self._active_version = next_version
        self._thermal_profile = profile
        self._evaluation_count += 1

        return DriftGateDecision(
            version_id=self._active_version,
            thermal_profile=self._thermal_profile,
            drift_score=drift_score,
            alert_triggered=alert_triggered,
            quarantined_bells=tuple(sorted(quarantined)),
            healthy_bells=tuple(sorted(healthy)),
            bell_scores=bell_scores,
            updated_baseline=dict(sorted(self._baseline_by_bell.items())),
        )

    def filter_healthy_spools(
        self,
        spools: Sequence[NormalizedSpool],
        decision: DriftGateDecision,
    ) -> tuple[NormalizedSpool, ...]:
        """Excludes spools originating from quarantined bell furnaces."""
        blocked = set(decision.quarantined_bells)
        return tuple(s for s in spools if s.furnace_bell not in blocked)

    def reset_to_version(
        self,
        target_version: int,
        restored_baseline: Mapping[str, float],
        thermal_profile: str,
    ) -> DriftSnapshot:
        """Atomically restores drift baseline and clears post-rollback quarantines."""
        self._active_version = target_version
        self._thermal_profile = thermal_profile
        self._baseline_by_bell = {
            str(k): float(v) for k, v in sorted(restored_baseline.items())
        }
        self._quarantined_bells.clear()
        return self.snapshot()
