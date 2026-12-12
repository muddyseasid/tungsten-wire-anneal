"""Unit tests for batch_admission_guard deterministic adjudication and audit."""

from __future__ import annotations

import unittest

from tungsten_wire_anneal.batch_admission_guard import (
    AdmissionConfig,
    AdmissionRejectedError,
    BatchAdmissionGuard,
)


class TestBatchAdmissionGuard(unittest.TestCase):
    def test_small_batch_is_admitted_within_all_budgets(self) -> None:
        guard = BatchAdmissionGuard()
        decision = guard.evaluate("batch-ok", spool_count=64)
        self.assertTrue(decision.admitted)
        self.assertEqual(decision.rejection_reasons, ())
        self.assertEqual(decision.evidence, ())
        self.assertGreater(decision.estimated_elapsed_ms, 0.0)
        self.assertGreater(decision.estimated_peak_memory_kib, 0.0)

    def test_oversized_batch_is_rejected_with_count_evidence(self) -> None:
        guard = BatchAdmissionGuard(AdmissionConfig(max_batch_spools=10))
        decision = guard.evaluate("batch-huge", spool_count=40)
        self.assertFalse(decision.admitted)
        self.assertIn("spool_count_exceeds_limit", decision.rejection_reasons)
        evidence = {e.limit_name: e for e in decision.evidence}
        self.assertIn("max_batch_spools", evidence)
        self.assertEqual(evidence["max_batch_spools"].observed_value, 40.0)
        self.assertEqual(evidence["max_batch_spools"].configured_limit, 10.0)

    def test_time_budget_rejection_records_deterministic_estimate(self) -> None:
        guard = BatchAdmissionGuard(
            AdmissionConfig(
                max_batch_spools=10_000,
                max_estimated_elapsed_ms=100.0,
                max_estimated_peak_memory_kib=1e9,
                intercept_ms=1.0,
                per_spool_ms=2.0,
            )
        )
        decision = guard.evaluate("batch-slow", spool_count=100)
        self.assertFalse(decision.admitted)
        self.assertIn("elapsed_time_budget_exceeded", decision.rejection_reasons)
        self.assertEqual(decision.estimated_elapsed_ms, 201.0)
        evidence = {e.limit_name: e for e in decision.evidence}
        self.assertEqual(evidence["max_estimated_elapsed_ms"].configured_limit, 100.0)

    def test_memory_budget_rejection_uses_linear_model(self) -> None:
        guard = BatchAdmissionGuard(
            AdmissionConfig(
                max_batch_spools=10_000,
                max_estimated_elapsed_ms=1e9,
                max_estimated_peak_memory_kib=500.0,
                intercept_kib=100.0,
                per_spool_kib=10.0,
            )
        )
        decision = guard.evaluate("batch-fat", spool_count=50)
        self.assertFalse(decision.admitted)
        self.assertIn("peak_memory_budget_exceeded", decision.rejection_reasons)
        self.assertEqual(decision.estimated_peak_memory_kib, 600.0)

    def test_measured_override_drives_rejection_and_audit_trail(self) -> None:
        guard = BatchAdmissionGuard()
        ok = guard.enforce("batch-a", spool_count=8)
        self.assertTrue(ok.admitted)
        rejected = guard.evaluate(
            "batch-b", spool_count=8,
            measured={"elapsed_ms": 99_999.0, "peak_memory_kib": 12.0},
        )
        self.assertFalse(rejected.admitted)
        self.assertEqual(rejected.estimated_elapsed_ms, 99_999.0)
        trail = guard.audit_trail()
        self.assertEqual([d["batch_key"] for d in trail], ["batch-a", "batch-b"])
        self.assertTrue(trail[0]["admitted"])
        self.assertFalse(trail[1]["admitted"])

    def test_enforce_raises_typed_error_on_rejection(self) -> None:
        guard = BatchAdmissionGuard(AdmissionConfig(max_batch_spools=2))
        with self.assertRaises(AdmissionRejectedError):
            guard.enforce("batch-x", spool_count=99)

    def test_decision_is_json_serializable_and_complete(self) -> None:
        guard = BatchAdmissionGuard(AdmissionConfig(max_batch_spools=4))
        decision = guard.evaluate("batch-json", spool_count=12)
        payload = decision.to_dict()
        self.assertEqual(payload["candidate_spool_count"], 12)
        self.assertEqual(payload["config_limits"]["max_batch_spools"], 4.0)
        self.assertEqual(len(payload["evidence"]), len(payload["rejection_reasons"]))

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AdmissionConfig(max_batch_spools=0)
        with self.assertRaises(ValueError):
            AdmissionConfig(per_spool_ms=-1.0)


if __name__ == "__main__":
    unittest.main()
