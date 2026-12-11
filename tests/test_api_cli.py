"""Unit tests for top-level pipeline, HTTP API dispatcher/server, and CLI."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from tungsten_wire_anneal.cli import main as cli_main
from tungsten_wire_anneal.http_api import AnnealRequestDispatcher, create_http_server
from tungsten_wire_anneal.pipeline import AnnealOrchestrator, PipelineConfig


class TestApiCliAndOrchestrator(unittest.TestCase):
    def _sample_records_json(self, orch: AnnealOrchestrator, count: int = 8) -> list[dict]:
        return [r.to_dict() for r in orch.load_sample_dataset(count=count, base_ts=1733800000)]

    def test_http_dispatcher_healthz_and_routes(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            disp = AnnealRequestDispatcher(orch)
            s_h, body_h = disp.dispatch("GET", "/healthz")
            s_r, body_r = disp.dispatch("GET", "/routes")
            self.assertEqual(s_h, 200)
            self.assertEqual(body_h["status"], "ok")
            self.assertEqual(s_r, 200)
            paths = {r["path"] for r in body_r["routes"]}
            self.assertIn("/api/v1/spools/commit", paths)
            self.assertIn("/api/v1/spools/rollback", paths)
        finally:
            orch.close()

    def test_http_dispatcher_commit_ledger_and_rollback_fencing(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            disp = AnnealRequestDispatcher(orch)
            recs = self._sample_records_json(orch, count=8)
            payload = json.dumps(
                {"batch_key": "api-b1", "cutoff_ts": 1733800000, "records": recs, "expected_generation": 0}
            ).encode("utf-8")
            st1, res1 = disp.dispatch("POST", "/api/v1/spools/commit", payload)
            self.assertEqual(st1, 200)
            self.assertEqual(res1["receipt"]["version_id"], 1)

            st_led, led = disp.dispatch("GET", "/api/v1/spools/ledger")
            self.assertEqual(st_led, 200)
            self.assertEqual(led["ledger"]["active_version"]["version_id"], 1)

            rb_payload = json.dumps({"target_version": 0, "expected_generation": 1}).encode("utf-8")
            st_rb, rb = disp.dispatch("POST", "/api/v1/spools/rollback", rb_payload)
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb["rollback"]["restored_version"]["version_id"], 0)
            self.assertEqual(rb["staged_spools"], 0)
            self.assertEqual(rb["norm_state"]["cohorts"], {})
        finally:
            orch.close()

    def test_http_dispatcher_conflict_and_not_found_status_codes(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            disp = AnnealRequestDispatcher(orch)
            recs = self._sample_records_json(orch, count=6)
            p1 = json.dumps({"batch_key": "dup-key", "cutoff_ts": 1733800000, "records": recs}).encode("utf-8")
            st1, _ = disp.dispatch("POST", "/api/v1/spools/commit", p1)
            self.assertEqual(st1, 200)

            p2 = json.dumps({"batch_key": "dup-key", "cutoff_ts": 1733800000, "records": recs[:2]}).encode("utf-8")
            st_conflict, err = disp.dispatch("POST", "/api/v1/spools/commit", p2)
            self.assertEqual(st_conflict, 409)
            self.assertEqual(err["error"], "BatchPayloadConflictError")

            st_404, _ = disp.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(st_404, 404)
        finally:
            orch.close()

    def test_http_dispatcher_parity_endpoint(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        try:
            disp = AnnealRequestDispatcher(orch)
            st, body = disp.dispatch("POST", "/api/v1/spools/parity", b"{}")
            self.assertEqual(st, 200)
            self.assertTrue(body["passed"])
            self.assertEqual(body["max_weight_diff"], 0.0)
        finally:
            orch.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        orch = AnnealOrchestrator(PipelineConfig(db_path=":memory:"))
        server = create_http_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
                self.assertEqual(data["package"], "tungsten_wire_anneal")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            orch.close()

    def test_cli_demo_and_fault_replay_json_output(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo", "--spools", "16"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["parity_passed"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = cli_main(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        fault_out = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_out["report"]["all_passed"])

    def test_cli_bench_json_output(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "80", "--batches", "4"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["metrics"]["items"], 80)
        self.assertGreater(out["metrics"]["peak_memory_kib"], 0.0)


if __name__ == "__main__":
    unittest.main()
