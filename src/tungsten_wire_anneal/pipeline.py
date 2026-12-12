"""End-to-end tungsten wire bell-furnace annealing orchestration pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Sequence

from tungsten_wire_anneal.anneal_grad_step.contracts import GradConfig
from tungsten_wire_anneal.anneal_grad_step.service import AnnealGradientStepper
from tungsten_wire_anneal.batch_admission_guard.contracts import AdmissionConfig
from tungsten_wire_anneal.batch_admission_guard.service import BatchAdmissionGuard
from tungsten_wire_anneal.bell_furnace_sum.contracts import BellFoldState, FoldConfig
from tungsten_wire_anneal.bell_furnace_sum.service import BellFurnaceReducer
from tungsten_wire_anneal.brittle_drift_gate.contracts import DriftConfig
from tungsten_wire_anneal.brittle_drift_gate.service import BrittleDriftGateService
from tungsten_wire_anneal.ductility_shift_norm.contracts import NormConfig, NormalizedSpool
from tungsten_wire_anneal.ductility_shift_norm.service import DuctilityShiftNormalizer
from tungsten_wire_anneal.filament_ckpt_db.contracts import (
    BatchNotFoundError,
    BatchPayloadConflictError,
    CommitRequest,
    QuarantinedSpoolRecord,
)
from tungsten_wire_anneal.filament_ckpt_db.service import FilamentCheckpointDB
from tungsten_wire_anneal.swaging_spool_intake.contracts import IntakeConfig, RawSpoolTelemetry
from tungsten_wire_anneal.swaging_spool_intake.service import SpoolIntakeService
from tungsten_wire_anneal.wire_parity_bench.contracts import ParityAuditReport
from tungsten_wire_anneal.wire_parity_bench.service import WireParityBenchService


@dataclass(frozen=True)
class PipelineConfig:
    """Unified configuration for all annealing pipeline subpackages."""

    db_path: str = ":memory:"
    thermal_profile: str = "bell-h2-1450c"
    intake: IntakeConfig = IntakeConfig()
    norm: NormConfig = NormConfig()
    fold: FoldConfig = FoldConfig()
    grad: GradConfig = GradConfig()
    drift: DriftConfig = DriftConfig()
    admission: AdmissionConfig = AdmissionConfig()

    @classmethod
    def from_json_file(cls, path: Path, db_path_override: str | None = None) -> PipelineConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        svc, ik, nm, op, dr = (raw.get(k, {}) for k in ("service", "intake", "normalization", "optimization", "drift_gate"))
        adm = raw.get("admission", {})
        return cls(
            db_path=db_path_override or str(svc.get("db_path", ":memory:")),
            thermal_profile=str(svc.get("thermal_profile", "bell-h2-1450c")),
            intake=IntakeConfig(int(ik.get("num_shards", 4)), float(ik.get("min_weight", 1e-6)), float(ik.get("min_temp_c", 200.0)), float(ik.get("max_temp_c", 2600.0))),
            norm=NormConfig(float(nm.get("trim_fraction", 0.25)), float(nm.get("min_scale_eps", 1e-9))),
            grad=GradConfig(float(op.get("lr_max", 0.08)), float(op.get("lr_min", 0.005)), float(op.get("momentum", 0.85)), int(op.get("max_steps", 64)), float(op.get("max_grad_norm", 2.5)), float(op.get("l2_decay", 0.0005))),
            drift=DriftConfig(
                float(dr.get("quarantine_z_threshold", 3.5)), float(dr.get("dewpoint_alarm_c", -35.0)),
                float(dr.get("softmax_temperature", 1.0)), float(dr.get("drift_alert_threshold", 0.45)),
                spool_elongation_drop_z=float(dr.get("spool_elongation_drop_z", 2.5)),
                spool_dewpoint_excursion_z=float(dr.get("spool_dewpoint_excursion_z", 2.5)),
                spool_tension_spike_z=float(dr.get("spool_tension_spike_z", 3.0)),
                min_healthy_spools=int(dr.get("min_healthy_spools", 2)),
            ),
            admission=AdmissionConfig(
                max_batch_spools=int(adm.get("max_batch_spools", 512)),
                max_estimated_elapsed_ms=float(adm.get("max_estimated_elapsed_ms", 4000.0)),
                max_estimated_peak_memory_kib=float(adm.get("max_estimated_peak_memory_kib", 51200.0)),
                intercept_ms=float(adm.get("intercept_ms", 2.0)),
                per_spool_ms=float(adm.get("per_spool_ms", 1.25)),
                intercept_kib=float(adm.get("intercept_kib", 256.0)),
                per_spool_kib=float(adm.get("per_spool_kib", 18.0)),
            ),
        )


class AnnealOrchestrator:
    """Coordinates intake, normalization, folding, gradient step, drift gate, and WAL DB."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self._db = FilamentCheckpointDB(self._config.db_path, thermal_profile=self._config.thermal_profile)
        active = self._db.get_active_version()
        self._intake = SpoolIntakeService(self._config.intake)
        self._norm = DuctilityShiftNormalizer(self._config.norm, initial_version=active.version_id)
        self._reducer = BellFurnaceReducer(self._config.fold)
        self._stepper = AnnealGradientStepper(self._config.grad, active.weights, active.velocity, active.version_id, active.step_index)
        self._drift = BrittleDriftGateService(self._config.drift, active.version_id, active.thermal_profile)
        self._drift.reset_to_version(active.version_id, active.drift_baseline, active.thermal_profile)
        self._admission = BatchAdmissionGuard(self._config.admission)
        self._bench = WireParityBenchService(num_shards=self._config.intake.num_shards)
        self._committed_spools: dict[str, tuple[NormalizedSpool, ...]] = {}
        self._committed_healthy_spools: dict[str, tuple[NormalizedSpool, ...]] = {}
        self._live_fold_states: dict[str, BellFoldState] = {}

    @property
    def db(self) -> FilamentCheckpointDB:
        return self._db

    @property
    def normalizer(self) -> DuctilityShiftNormalizer:
        return self._norm

    @property
    def stepper(self) -> AnnealGradientStepper:
        return self._stepper

    @property
    def drift_gate(self) -> BrittleDriftGateService:
        return self._drift

    @property
    def admission_guard(self) -> BatchAdmissionGuard:
        return self._admission

    def evaluate_admission(self, batch_key: str, raw_records: Sequence[RawSpoolTelemetry], cutoff_ts: int) -> dict[str, Any]:
        """Pre-screens a batch against time, memory, and size budgets with audit evidence."""
        intake_res = self._intake.ingest(raw_records, cutoff_ts=cutoff_ts)
        decision = self._admission.evaluate(batch_key, len(intake_res.accepted))
        return decision.to_dict()

    def commit_batch(
        self, batch_key: str, raw_records: Sequence[RawSpoolTelemetry], cutoff_ts: int,
        expected_generation: int | None = None, thermal_profile: str | None = None,
    ) -> dict[str, Any]:
        """Executes intake -> admission -> norm -> fold -> drift -> spool screen -> grad -> WAL commit."""
        intake_res = self._intake.ingest(raw_records, cutoff_ts=cutoff_ts)
        existing = self._db.get_commit(batch_key)
        if existing is not None:
            if str(existing["payload_digest"]) != intake_res.payload_digest:
                raise BatchPayloadConflictError(f"batch_key '{batch_key}' already committed with different payload")
            snap = self._db.get_snapshot(limit=5)
            return {
                "receipt": {"batch_key": str(existing["batch_key"]), "version_id": int(existing["version_id"]), "generation": int(existing["generation"]), "status": str(existing["status"]), "replayed": True, "spool_count": int(existing["spool_count"]), "payload_digest": str(existing["payload_digest"])},
                "intake": {"accepted_count": len(intake_res.accepted), "rejected_count": len(intake_res.rejected), "leader_masked_count": intake_res.leader_masked_count, "future_dropped_count": intake_res.future_dropped_count},
                "active_version": snap.active_version.to_dict(),
            }

        # Deterministic admission adjudication: over-budget batches never touch model state.
        admission = self._admission.evaluate(batch_key, len(intake_res.accepted))
        if not admission.admitted:
            return {
                "admitted": False,
                "admission": admission.to_dict(),
                "intake": {"accepted_count": len(intake_res.accepted), "rejected_count": len(intake_res.rejected), "leader_masked_count": intake_res.leader_masked_count, "future_dropped_count": intake_res.future_dropped_count, "non_finite_dropped_count": intake_res.non_finite_dropped_count},
            }

        active = self._db.get_active_version()
        profile = thermal_profile or active.thermal_profile

        # Bell-level drift evaluation on the full cohort (observability / furnace alarms).
        full_norm = self._norm.fit_and_transform(intake_res.accepted, version_id=active.version_id)
        full_aggregate = self._reducer.fold(full_norm.spools)
        drift_dec = self._drift.evaluate_aggregate(
            full_aggregate, version_id=active.version_id, thermal_profile=profile
        )

        # Spool-level robust screening happens BEFORE re-normalization so a brittle
        # spool can never move anchors, fold totals, baseline, or formal weights.
        healthy_cleaned, spool_quarantine = self._drift.screen_cleaned_records(
            intake_res.accepted, blocked_bells=drift_dec.quarantined_bells
        )
        norm_out = self._norm.fit_and_transform(healthy_cleaned, version_id=active.version_id)
        healthy = norm_out.spools
        aggregate = self._reducer.fold(healthy)

        # Re-evaluate drift on the trustworthy-only aggregate so the baseline and
        # drift score are computed from the same spools that train the model.
        drift_dec = self._drift.evaluate_aggregate(
            aggregate, version_id=active.version_id, thermal_profile=profile
        )
        sparse = len(healthy) < self._config.drift.min_healthy_spools
        drift_dec = replace(
            drift_dec,
            quarantined_spools=tuple(
                sorted(spool_quarantine, key=lambda r: r.canonical_key())
            ),
            healthy_spool_count=len(healthy),
            quarantined_spool_count=len(spool_quarantine),
            sparse_sample_guard_triggered=sparse,
        )
        quarantined_records = tuple(
            QuarantinedSpoolRecord(
                furnace_bell=rec.furnace_bell,
                spool_id=rec.spool_id,
                pass_seq=rec.pass_seq,
                reason=rec.reason,
                detail={
                    "elongation_pct": rec.elongation_pct,
                    "z_elongation": rec.z_elongation,
                    "z_dewpoint": rec.z_dewpoint,
                    "z_tension": rec.z_tension,
                },
            )
            for rec in drift_dec.quarantined_spools
        )

        # Sparse-sample guard: never update weights on too few trustworthy spools.
        if drift_dec.sparse_sample_guard_triggered:
            step_res = None
            ckpt = self._stepper.checkpoint()
            new_weights, new_velocity = ckpt.weights, ckpt.velocity
            new_step = ckpt.step_index
        else:
            self._stepper.stage_micro_batch(healthy, version_id=active.version_id)
            step_res = self._stepper.apply_staged_step(version_id=active.version_id)
            new_weights, new_velocity = step_res.updated_weights, step_res.updated_velocity
            new_step = step_res.step_index

        req = CommitRequest(
            batch_key=batch_key, payload_digest=intake_res.payload_digest, spool_count=len(intake_res.accepted),
            aggregate_json=json.dumps(aggregate.to_dict()),
            record_keys=tuple(f"{s.furnace_bell}:{s.spool_id}:{s.pass_seq}" for s in full_norm.spools),
            new_weights=new_weights, new_velocity=new_velocity,
            new_step_index=new_step, new_drift_baseline=drift_dec.updated_baseline,
            thermal_profile=profile, expected_generation=expected_generation,
            healthy_spool_count=len(healthy), quarantined_spool_count=len(quarantined_records),
            quarantined_records=quarantined_records,
            sparse_sample_guard_triggered=drift_dec.sparse_sample_guard_triggered,
        )
        try:
            receipt = self._db.commit_batch(req)
        except Exception:
            self._sync_modules_to_version(active.version_id)
            raise

        self._sync_modules_to_version(receipt.version_id, keep_norm_cache=True)
        # Re-apply quarantine fences on the new version so rollback snapshots stay aligned.
        self._drift.restore_quarantined_spool_keys(
            tuple(rec.canonical_key() for rec in drift_dec.quarantined_spools)
        )
        self._committed_spools[batch_key] = full_norm.spools
        self._committed_healthy_spools[batch_key] = healthy
        # Live fold reflects only trustworthy (healthy) spools: brittle axes never bias formal weights.
        healthy_states = self._reducer.fold_to_states(healthy)
        self._live_fold_states = self._reducer.merge_state_maps([self._live_fold_states, healthy_states])
        return {
            "admitted": True,
            "admission": admission.to_dict(),
            "receipt": receipt.to_dict(),
            "intake": {"accepted_count": len(intake_res.accepted), "rejected_count": len(intake_res.rejected), "leader_masked_count": intake_res.leader_masked_count, "future_dropped_count": intake_res.future_dropped_count, "non_finite_dropped_count": intake_res.non_finite_dropped_count},
            "aggregate": aggregate.to_dict(),
            "full_cohort_aggregate": full_aggregate.to_dict(),
            "step": None if step_res is None else step_res.to_dict(),
            "drift": drift_dec.to_dict(),
            "quarantined_spools": [rec.to_dict() for rec in quarantined_records],
            "sparse_sample_guard_triggered": drift_dec.sparse_sample_guard_triggered,
        }

    def _sync_modules_to_version(self, version_id: int, keep_norm_cache: bool = False) -> None:
        ver = self._db.get_version(version_id)
        if not keep_norm_cache:
            self._norm.reset_for_version(ver.version_id)
        self._stepper.rollback_to_version(ver.version_id, ver.weights, ver.velocity, ver.step_index)
        self._drift.reset_to_version(ver.version_id, ver.drift_baseline, ver.thermal_profile)

    def retract_batch(self, batch_key: str, reason: str = "late_telemetry_retraction", expected_generation: int | None = None) -> dict[str, Any]:
        """Retracts a previously committed spool batch and updates aggregate state."""
        spools = self._committed_spools.get(batch_key)
        if spools is None:
            raise BatchNotFoundError(f"Batch '{batch_key}' not tracked in active fold state")
        healthy = self._committed_healthy_spools.get(batch_key, ())
        updated_agg, delta = self._reducer.retract_spools(self._live_fold_states, healthy)
        retraction = self._db.record_retraction(batch_key, reason, json.dumps(delta.to_dict()), expected_generation=expected_generation)
        self._live_fold_states = dict(updated_agg.bell_states)
        del self._committed_spools[batch_key]
        self._committed_healthy_spools.pop(batch_key, None)
        return {"retraction": retraction.to_dict(), "delta": delta.to_dict(), "remaining_aggregate": updated_agg.to_dict()}

    def rollback_to_version(self, target_version: int, expected_generation: int | None = None) -> dict[str, Any]:
        """Atomically rolls back WAL ledger and fences norm, grad, and drift modules."""
        report = self._db.rollback_to_version(target_version, expected_generation=expected_generation)
        self._sync_modules_to_version(report.restored_version.version_id, keep_norm_cache=False)
        for batch_key in report.rolled_back_batches:
            self._committed_spools.pop(batch_key, None)
            self._committed_healthy_spools.pop(batch_key, None)
        remaining = [s for batch in self._committed_spools.values() for s in batch]
        remaining_healthy = [s for batch in self._committed_healthy_spools.values() for s in batch]
        # Rebuild the trustworthy fold from healthy spools only and re-align durable quarantine evidence.
        self._live_fold_states = self._reducer.fold_to_states(remaining_healthy)
        durable_quarantine = self._db.list_quarantined_spools()
        restored_keys = tuple(
            (str(r["furnace_bell"]), str(r["spool_id"]), int(r["pass_seq"]))
            for r in durable_quarantine
        )
        self._drift.restore_quarantined_spool_keys(restored_keys)
        return {
            "rollback": report.to_dict(),
            "norm_state": self._norm.get_cached_summary(),
            "stepper_state": self._stepper.checkpoint().to_dict(),
            "staged_spools": self._stepper.staged_buffer.spool_count,
            "drift_state": self._drift.snapshot().to_dict(),
            "remaining_spool_count": len(remaining),
            "remaining_healthy_spool_count": len(remaining_healthy),
            "ledger_quarantine_count": len(durable_quarantine),
        }

    def predict_records(
        self,
        raw_records: Sequence[RawSpoolTelemetry],
        cutoff_ts: int,
    ) -> dict[str, Any]:
        """Runs intake + normalization against the current model and returns predictions.

        The current frozen weights are used read-only; this call never mutates
        model or ledger state, making it safe for constant-condition alignment
        checks and historical reconciliation.
        """
        intake_res = self._intake.ingest(raw_records, cutoff_ts=cutoff_ts)
        active = self._db.get_active_version()
        norm_out = self._norm.fit_and_transform(intake_res.accepted, version_id=active.version_id)
        predictions = []
        for spool in norm_out.spools:
            pred = self._stepper.predict_elongation(spool)
            predictions.append({
                "furnace_bell": spool.furnace_bell,
                "spool_id": spool.spool_id,
                "pass_seq": spool.pass_seq,
                "actual_elongation_pct": spool.elongation_pct,
                "predicted_elongation_pct": pred,
                "residual": round(pred - spool.elongation_pct, 12),
            })
        residuals = [p["residual"] for p in predictions]
        mean_abs_residual = round(sum(abs(r) for r in residuals) / len(residuals), 12) if residuals else 0.0
        return {
            "active_version": active.version_id,
            "model_step_index": self._stepper.checkpoint().step_index,
            "record_count": len(predictions),
            "rejected_count": len(intake_res.rejected),
            "mean_abs_residual": mean_abs_residual,
            "predictions": predictions,
        }

    def reconcile_historical_batches(self, batch_keys: Sequence[str], cutoff_ts: int) -> dict[str, Any]:
        """Re-predicts committed healthy spools and reconciles against ledger receipts.

        After a rollback the same constant-condition inputs MUST produce the
        same predictions as a fresh fold; both the ledger quarantine audit and
        the live drift quarantine set are cross-checked and returned as evidence.
        """
        ledger_rows = self._db.list_quarantined_spools()
        ledger_keys = {(r["furnace_bell"], r["spool_id"], int(r["pass_seq"])) for r in ledger_rows}
        live_keys = set(self._drift.quarantined_spool_keys)
        per_batch: list[dict[str, Any]] = []
        all_healthy: list[NormalizedSpool] = []
        for batch_key in batch_keys:
            commit = self._db.get_commit(batch_key)
            if commit is None:
                raise BatchNotFoundError(f"Batch '{batch_key}' not found in ledger")
            healthy = self._committed_healthy_spools.get(batch_key, ())
            all_healthy.extend(healthy)
            per_batch.append({
                "batch_key": batch_key,
                "ledger_status": str(commit["status"]),
                "ledger_spool_count": int(commit["spool_count"]),
                "live_healthy_spool_count": len(healthy),
            })

        if all_healthy:
            fresh_fold = self._reducer.fold(all_healthy)
            live_fold = self._reducer.finalize_states(self._live_fold_states)
            fold_digest_match = fresh_fold.canonical_digest == live_fold.canonical_digest
            fresh_mean = fresh_fold.global_summary.mean_elongation_pct
            live_mean = live_fold.global_summary.mean_elongation_pct
            mean_elongation_aligned = abs(fresh_mean - live_mean) == 0.0
        else:
            fold_digest_match = True
            fresh_mean = live_mean = 0.0
            mean_elongation_aligned = True

        return {
            "batch_reports": tuple(per_batch),
            "ledger_quarantined_keys": sorted(f"{b}:{s}:{p}" for b, s, p in ledger_keys),
            "live_quarantined_keys": sorted(f"{b}:{s}:{p}" for b, s, p in live_keys),
            "quarantine_sets_aligned": ledger_keys == live_keys,
            "fresh_fold_digest": self._reducer.fold(all_healthy).canonical_digest if all_healthy else "",
            "fold_digest_match": fold_digest_match,
            "mean_elongation_aligned": mean_elongation_aligned,
            "fresh_mean_elongation_pct": fresh_mean,
            "live_mean_elongation_pct": live_mean,
            "healthy_spool_count": len(all_healthy),
            "cutoff_ts": cutoff_ts,
        }

    def get_ledger_state(self, limit: int = 20) -> dict[str, Any]:
        """Returns consolidated ledger, model checkpoint, drift, and quarantine state."""
        return {
            "ledger": self._db.get_snapshot(limit=limit).to_dict(),
            "stepper_checkpoint": self._stepper.checkpoint().to_dict(),
            "staged_spools": self._stepper.staged_buffer.spool_count,
            "drift_snapshot": self._drift.snapshot().to_dict(),
            "norm_cohorts": list(self._norm.cached_cohorts),
            "quarantined_spools": list(self._db.list_quarantined_spools()),
            "admission_audit": self._admission.audit_trail(),
        }

    def run_parity_audit(self, raw_records: Sequence[RawSpoolTelemetry] | None = None, cutoff_ts: int | None = None) -> ParityAuditReport:
        """Runs six-mode execution parity on supplied or deterministic sample records."""
        ts = 1733800000 if cutoff_ts is None else cutoff_ts
        records = list(raw_records) if raw_records is not None else self._bench.generate_synthetic_spools(24, base_ts=ts, seed=1515)
        return self._bench.run_six_mode_parity(records, cutoff_ts=ts)

    def load_sample_dataset(self, count: int = 24, base_ts: int = 1733800000) -> list[RawSpoolTelemetry]:
        return self._bench.generate_synthetic_spools(count=count, base_ts=base_ts, seed=1515)

    def close(self) -> None:
        self._db.close()
