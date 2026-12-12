"""End-to-end orchestrator tests: admission, quarantine, sparse guard, rollback reconciliation."""

from __future__ import annotations

import json
import unittest

from tungsten_wire_anneal.batch_admission_guard import AdmissionConfig
from tungsten_wire_anneal.brittle_drift_gate import DriftConfig
from tungsten_wire_anneal.pipeline import AnnealOrchestrator, PipelineConfig
from tungsten_wire_anneal.swaging_spool_intake import RawSpoolTelemetry


class TestOrchestratorBrittleAndAdmission(unittest.TestCase):
    def _raw_batch(self, prefix: str, count: int = 12, brittle_idx: tuple[int, ...] = ()) -> list[RawSpoolTelemetry]:
        raws = []
        for idx in range(count):
            bell = "bell-A1" if idx < count // 2 else "bell-B2"
            elong = 3.8 + 0.05 * (idx % 6)
            if idx in brittle_idx:
                elong = 0.35
            raws.append(
                RawSpoolTelemetry(
                    furnace_bell=bell,
                    spool_id=f"{prefix}-{idx:03d}",
                    pass_seq=idx,
                    cycle_ts=1733800000 - 100 + idx,
                    anneal_temp_c=1450.0 + 0.4 * (idx % 6),
                    h2_dewpoint_c=-52.0 + 0.2 * (idx % 6),
                    draw_reduction_pct=18.0 + 0.3 * (idx % 6),
                    spool_tension_n=40.0 + 0.4 * (idx % 6),
                    elongation_pct=elong,
                )
            )
        return raws

    def test_brittle_spool_quarantined_but_healthy_companions_released(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            raws = self._raw_batch("W", count=12, brittle_idx=(4,))
            result = orch.commit_batch("batch-01", raws, cutoff_ts=1733800000, expected_generation=0)
            self.assertTrue(result["admitted"])
            self.assertEqual(result["receipt"]["spool_count"], 12)
            self.assertEqual(result["receipt"]["quarantined_spool_count"], 1)
            self.assertEqual(result["receipt"]["healthy_spool_count"], 11)
            quarantined = result["quarantined_spools"]
            self.assertEqual(quarantined[0]["spool_id"], "W-004")
            self.assertEqual(quarantined[0]["reason"], "brittle_elongation_collapse")
            # Bell-level quarantine must not fire for a single bad spool.
            self.assertEqual(result["drift"]["quarantined_bells"], [])
            # Evidence is durable in the WAL ledger.
            rows = orch.db.list_quarantined_spools()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["spool_id"], "W-004")
            self.assertEqual(rows[0]["reason"], "brittle_elongation_collapse")
        finally:
            orch.close()

    def test_brittle_spool_never_biases_formal_weights(self) -> None:
        # The live fold and gradient must be driven exclusively by the eleven
        # healthy spools; the screened brittle spool contributes nothing.
        raws_mixed = self._raw_batch("M", count=12, brittle_idx=(4,))
        healthy_raw = [r for r in raws_mixed if r.spool_id != "M-004"]

        orch_mixed = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        mixed_res = orch_mixed.commit_batch("mixed", raws_mixed, cutoff_ts=1733800000, expected_generation=0)

        orch_clean = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        clean_res = orch_clean.commit_batch(
            "healthy-only", healthy_raw, cutoff_ts=1733800000, expected_generation=0
        )
        try:
            # Same healthy input set drives both gradient steps identically.
            self.assertEqual(
                mixed_res["step"]["updated_weights"],
                clean_res["step"]["updated_weights"],
            )
            self.assertEqual(
                mixed_res["step"]["gradient"],
                clean_res["step"]["gradient"],
            )
            self.assertEqual(mixed_res["step"]["spool_count"], 11)
            # The brittle spool is absent from every live fold state.
            ledger = orch_mixed.get_ledger_state()
            self.assertEqual(ledger["staged_spools"], 0)
            self.assertEqual(mixed_res["receipt"]["healthy_spool_count"], 11)
            self.assertEqual(mixed_res["receipt"]["quarantined_spool_count"], 1)
        finally:
            orch_mixed.close()
            orch_clean.close()

    def test_oversized_batch_rejected_with_evidence_and_no_ledger_mutation(self) -> None:
        cfg = PipelineConfig(db_path=":memory:", admission=AdmissionConfig(max_batch_spools=8))
        orch = AnnealOrchestrator(cfg)
        try:
            raws = self._raw_batch("BIG", count=12)
            result = orch.commit_batch("batch-big", raws, cutoff_ts=1733800000)
            self.assertFalse(result["admitted"])
            self.assertEqual(result["admission"]["rejection_reasons"], ["spool_count_exceeds_limit"])
            self.assertGreater(len(result["admission"]["evidence"]), 0)
            # No version, no commit, no model movement.
            snap = orch.db.get_snapshot()
            self.assertEqual(snap.active_version.version_id, 0)
            self.assertEqual(snap.commit_count, 0)
            self.assertEqual(orch.stepper.checkpoint().step_index, 0)
            self.assertEqual(len(orch.admission_guard.audit_log), 1)
        finally:
            orch.close()

    def test_sparse_sample_guard_skips_gradient_step_but_commits_evidence(self) -> None:
        cfg = PipelineConfig(
            db_path=":memory:",
            drift=DriftConfig(min_healthy_spools=20),
        )
        orch = AnnealOrchestrator(cfg)
        try:
            raws = self._raw_batch("SP", count=12, brittle_idx=(2,))
            before = orch.stepper.checkpoint().weights
            result = orch.commit_batch("sparse", raws, cutoff_ts=1733800000, expected_generation=0)
            self.assertTrue(result["sparse_sample_guard_triggered"])
            self.assertIsNone(result["step"])
            self.assertEqual(orch.stepper.checkpoint().weights, before)
            # Ledger still advances and quarantine evidence is retained.
            self.assertEqual(result["receipt"]["version_id"], 1)
            self.assertEqual(result["receipt"]["quarantined_spool_count"], 1)
        finally:
            orch.close()

    def test_rollback_reconciles_quarantine_and_constant_condition_fold(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            raws_a = self._raw_batch("A", count=12, brittle_idx=(3,))
            raws_b = self._raw_batch("B", count=12, brittle_idx=())
            c1 = orch.commit_batch("batch-a", raws_a, cutoff_ts=1733800000, expected_generation=0)
            self.assertEqual(c1["receipt"]["version_id"], 1)
            c2 = orch.commit_batch("batch-b", raws_b, cutoff_ts=1733800000, expected_generation=1)
            self.assertEqual(c2["receipt"]["version_id"], 2)
            self.assertEqual(orch.db.get_snapshot().quarantined_spool_count, 1)

            rb = orch.rollback_to_version(target_version=1, expected_generation=2)
            self.assertEqual(rb["rollback"]["restored_version"]["version_id"], 1)
            self.assertEqual(rb["ledger_quarantine_count"], 1)
            self.assertEqual(rb["remaining_healthy_spool_count"], 11)
            # Live drift quarantine set re-aligned to durable ledger evidence.
            self.assertEqual(
                len(orch.drift_gate.quarantined_spool_keys),
                rb["ledger_quarantine_count"],
            )
            report = orch.reconcile_historical_batches(["batch-a"], cutoff_ts=1733800000)
            self.assertTrue(report["quarantine_sets_aligned"])
            self.assertTrue(report["fold_digest_match"])
            self.assertTrue(report["mean_elongation_aligned"])
        finally:
            orch.close()

    def test_constant_condition_predictions_are_deterministic_and_read_only(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            train = self._raw_batch("T", count=12, brittle_idx=(5,))
            orch.commit_batch("train", train, cutoff_ts=1733800000, expected_generation=0)
            gen_before = orch.db.get_generation()
            probe = self._raw_batch("P", count=8)
            p1 = orch.predict_records(probe, cutoff_ts=1733800000)
            p2 = orch.predict_records(probe, cutoff_ts=1733800000)
            self.assertEqual(
                [(p["spool_id"], p["predicted_elongation_pct"]) for p in p1["predictions"]],
                [(p["spool_id"], p["predicted_elongation_pct"]) for p in p2["predictions"]],
            )
            # Prediction never mutates ledger state.
            self.assertEqual(orch.db.get_generation(), gen_before)
            self.assertEqual(p1["record_count"], 8)
        finally:
            orch.close()

    def test_temperature_spectrum_shift_preserves_predictions(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            train = self._raw_batch("T", count=12)
            orch.commit_batch("train", train, cutoff_ts=1733800000, expected_generation=0)
            probe = self._raw_batch("P", count=8)
            shifted = [
                RawSpoolTelemetry(
                    r.furnace_bell, r.spool_id, r.pass_seq, r.cycle_ts,
                    r.anneal_temp_c + 1e7, r.h2_dewpoint_c, r.draw_reduction_pct,
                    r.spool_tension_n, r.elongation_pct, r.is_leader_wire, r.weight,
                )
                for r in probe
            ]
            base = orch.predict_records(probe, cutoff_ts=1733800000)
            shift = orch.predict_records(shifted, cutoff_ts=1733800000)
            for a, b in zip(base["predictions"], shift["predictions"]):
                self.assertAlmostEqual(a["predicted_elongation_pct"], b["predicted_elongation_pct"], delta=1e-9)
        finally:
            orch.close()

    def test_commit_idempotency_preserved_with_quarantine_columns(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            raws = self._raw_batch("I", count=12, brittle_idx=(1,))
            r1 = orch.commit_batch("idem", raws, cutoff_ts=1733800000, expected_generation=0)
            r2 = orch.commit_batch("idem", raws, cutoff_ts=1733800000)
            self.assertTrue(r2["receipt"]["replayed"])
            self.assertEqual(r1["receipt"]["version_id"], r2["receipt"]["version_id"])
            self.assertEqual(orch.db.get_snapshot().quarantined_spool_count, 1)
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main()
