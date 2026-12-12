"""Deterministic admission guard rejecting over-budget annealing batches with evidence."""

from __future__ import annotations

from typing import Mapping

from tungsten_wire_anneal.batch_admission_guard.contracts import (
    AdmissionConfig,
    AdmissionDecision,
    AdmissionRejectedError,
    RejectionEvidence,
)


class BatchAdmissionGuard:
    """Adjudicates batch size / time / memory budgets and records the verdict basis."""

    def __init__(self, config: AdmissionConfig | None = None) -> None:
        self._config = config or AdmissionConfig()
        self._audit_log: list[AdmissionDecision] = []

    @property
    def config(self) -> AdmissionConfig:
        return self._config

    @property
    def audit_log(self) -> tuple[AdmissionDecision, ...]:
        return tuple(self._audit_log)

    def estimate_resources(self, spool_count: int) -> tuple[float, float]:
        """Applies the deterministic linear cost and memory model to a batch size."""
        n = max(0, int(spool_count))
        elapsed_ms = self._config.intercept_ms + self._config.per_spool_ms * n
        peak_kib = self._config.intercept_kib + self._config.per_spool_kib * n
        return round(elapsed_ms, 6), round(peak_kib, 6)

    def evaluate(
        self,
        batch_key: str,
        spool_count: int,
        measured: Mapping[str, float] | None = None,
    ) -> AdmissionDecision:
        """Returns an admit/reject verdict with every violated budget documented."""
        count = max(0, int(spool_count))
        est_elapsed, est_memory = self.estimate_resources(count)
        if measured is not None:
            est_elapsed = round(float(measured.get("elapsed_ms", est_elapsed)), 6)
            est_memory = round(float(measured.get("peak_memory_kib", est_memory)), 6)

        evidence: list[RejectionEvidence] = []
        reasons: list[str] = []
        if count > self._config.max_batch_spools:
            reasons.append("spool_count_exceeds_limit")
            evidence.append(
                RejectionEvidence(
                    limit_name="max_batch_spools",
                    observed_value=float(count),
                    configured_limit=float(self._config.max_batch_spools),
                )
            )
        if est_elapsed > self._config.max_estimated_elapsed_ms:
            reasons.append("elapsed_time_budget_exceeded")
            evidence.append(
                RejectionEvidence(
                    limit_name="max_estimated_elapsed_ms",
                    observed_value=est_elapsed,
                    configured_limit=self._config.max_estimated_elapsed_ms,
                )
            )
        if est_memory > self._config.max_estimated_peak_memory_kib:
            reasons.append("peak_memory_budget_exceeded")
            evidence.append(
                RejectionEvidence(
                    limit_name="max_estimated_peak_memory_kib",
                    observed_value=est_memory,
                    configured_limit=self._config.max_estimated_peak_memory_kib,
                )
            )

        decision = AdmissionDecision(
            admitted=not reasons,
            batch_key=str(batch_key),
            candidate_spool_count=count,
            estimated_elapsed_ms=est_elapsed,
            estimated_peak_memory_kib=est_memory,
            config_limits={
                "max_batch_spools": float(self._config.max_batch_spools),
                "max_estimated_elapsed_ms": self._config.max_estimated_elapsed_ms,
                "max_estimated_peak_memory_kib": self._config.max_estimated_peak_memory_kib,
            },
            rejection_reasons=tuple(reasons),
            evidence=tuple(evidence),
        )
        self._audit_log.append(decision)
        return decision

    def enforce(
        self,
        batch_key: str,
        spool_count: int,
        measured: Mapping[str, float] | None = None,
    ) -> AdmissionDecision:
        """Same as evaluate but raises AdmissionRejectedError when the batch is rejected."""
        decision = self.evaluate(batch_key, spool_count, measured=measured)
        if not decision.admitted:
            raise AdmissionRejectedError(
                f"Batch '{batch_key}' rejected: {', '.join(decision.rejection_reasons)}"
            )
        return decision

    def audit_trail(self) -> tuple[dict, ...]:
        """Exports every recorded verdict as JSON-serializable evidence dictionaries."""
        return tuple(d.to_dict() for d in self._audit_log)

    def clear_audit_log(self) -> None:
        self._audit_log.clear()
