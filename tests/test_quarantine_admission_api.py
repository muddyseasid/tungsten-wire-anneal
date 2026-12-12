"""HTTP dispatcher tests for admission 422, predict, reconcile, and quarantine routes."""

from __future__ import annotations

import json
import unittest

from tungsten_wire_anneal.batch_admission_guard import AdmissionConfig
from tungsten_wire_anneal.http_api import AnnealRequestDispatcher
from tungsten_wire_anneal.pipeline import AnnealOrchestrator, PipelineConfig


class TestQuarantineAndAdmissionRoutes(unittest.TestCase):
    def _records(self, orch: AnnealOrchestrator, count: int = 12) -> list[dict]:
        raws = orch.load_sample_dataset(count=count, base_ts=1733800000)
        return [r.to_dict() for r in raws]

    def test_routes_index_advertises_new_endpoints(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            disp = AnnealRequestDispatcher(orch)
            _, body = disp.dispatch("GET", "/routes")
            paths = {r["path"] for r in body["routes"]}
            for path in (
                "/api/v1/spools/predict",
                "/api/v1/spools/reconcile",
                "/api/v1/spools/quarantine",
            ):
                self.assertIn(path, paths)
        finally:
            orch.close()

    def test_oversized_commit_returns_422_with_evidence(self) -> None:
        cfg = PipelineConfig(db_path=":memory:", admission=AdmissionConfig(max_batch_spools=4))
        orch = AnnealOrchestrator(cfg)
        try:
            disp = AnnealRequestDispatcher(orch)
            payload = json.dumps(
                {"batch_key": "too-big", "cutoff_ts": 1733800000, "records": self._records(orch, 12)}
            ).encode("utf-8")
            status, body = disp.dispatch("POST", "/api/v1/spools/commit", payload)
            self.assertEqual(status, 422)
            self.assertFalse(body["admitted"])
            self.assertIn("spool_count_exceeds_limit", body["admission"]["rejection_reasons"])
            self.assertGreater(len(body["admission"]["evidence"]), 0)
        finally:
            orch.close()

    def test_predict_route_returns_residuals_without_ledger_change(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            disp = AnnealRequestDispatcher(orch)
            commit_payload = json.dumps(
                {"batch_key": "c1", "cutoff_ts": 1733800000, "records": self._records(orch, 12), "expected_generation": 0}
            ).encode("utf-8")
            status, _ = disp.dispatch("POST", "/api/v1/spools/commit", commit_payload)
            self.assertEqual(status, 200)
            gen_before = orch.db.get_generation()

            predict_payload = json.dumps(
                {"cutoff_ts": 1733800000, "records": self._records(orch, 6)}
            ).encode("utf-8")
            status, body = disp.dispatch("POST", "/api/v1/spools/predict", predict_payload)
            self.assertEqual(status, 200)
            self.assertEqual(body["record_count"], 6)
            self.assertIn("predicted_elongation_pct", body["predictions"][0])
            self.assertEqual(orch.db.get_generation(), gen_before)
        finally:
            orch.close()

    def test_quarantine_route_lists_persisted_evidence(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            disp = AnnealRequestDispatcher(orch)
            status, body = disp.dispatch("GET", "/api/v1/spools/quarantine")
            self.assertEqual(status, 200)
            self.assertEqual(body["quarantined_spools"], [])
        finally:
            orch.close()

    def test_reconcile_route_reports_alignment_after_rollback(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            disp = AnnealRequestDispatcher(orch)
            p1 = json.dumps(
                {"batch_key": "r1", "cutoff_ts": 1733800000, "records": self._records(orch, 12), "expected_generation": 0}
            ).encode("utf-8")
            disp.dispatch("POST", "/api/v1/spools/commit", p1)
            p2 = json.dumps(
                {"batch_key": "r2", "cutoff_ts": 1733800000, "records": self._records(orch, 8), "expected_generation": 1}
            ).encode("utf-8")
            disp.dispatch("POST", "/api/v1/spools/commit", p2)
            rb = json.dumps({"target_version": 1, "expected_generation": 2}).encode("utf-8")
            status, body = disp.dispatch("POST", "/api/v1/spools/rollback", rb)
            self.assertEqual(status, 200)
            rec_payload = json.dumps({"batch_keys": ["r1"], "cutoff_ts": 1733800000}).encode("utf-8")
            status, report = disp.dispatch("POST", "/api/v1/spools/reconcile", rec_payload)
            self.assertEqual(status, 200)
            self.assertTrue(report["fold_digest_match"])
            self.assertTrue(report["quarantine_sets_aligned"])
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main()
