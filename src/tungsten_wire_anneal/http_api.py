"""Standard-library HTTP API dispatcher and ThreadingHTTPServer for tungsten_wire_anneal."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from tungsten_wire_anneal.anneal_grad_step.contracts import VersionFenceError
from tungsten_wire_anneal.batch_admission_guard.contracts import AdmissionRejectedError
from tungsten_wire_anneal.brittle_drift_gate.contracts import ThermalFenceError
from tungsten_wire_anneal.filament_ckpt_db.contracts import (
    BatchNotFoundError,
    BatchPayloadConflictError,
    GenerationConflictError,
    VersionNotFoundError,
)
from tungsten_wire_anneal.pipeline import AnnealOrchestrator
from tungsten_wire_anneal.swaging_spool_intake.contracts import RawSpoolTelemetry

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service health and active version"},
    {"method": "GET", "path": "/routes", "description": "Available API routes"},
    {"method": "POST", "path": "/api/v1/spools/commit", "description": "Commit spool micro-batch with admission gate and brittle-spool quarantine"},
    {"method": "GET", "path": "/api/v1/spools/ledger", "description": "Inspect checkpoint ledger and quarantine audit"},
    {"method": "POST", "path": "/api/v1/spools/rollback", "description": "Rollback active version"},
    {"method": "POST", "path": "/api/v1/spools/parity", "description": "Run six-mode parity audit"},
    {"method": "POST", "path": "/api/v1/spools/predict", "description": "Read-only elongation predictions under the active model"},
    {"method": "POST", "path": "/api/v1/spools/reconcile", "description": "Reconcile post-rollback ledger quarantine and constant-condition folds"},
    {"method": "GET", "path": "/api/v1/spools/quarantine", "description": "List persisted brittle-spool quarantine evidence"},
)


class AnnealRequestDispatcher:
    """Socket-free HTTP request dispatcher for deterministic unit tests and serving."""

    def __init__(self, orchestrator: AnnealOrchestrator) -> None:
        self._orchestrator = orchestrator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Routes a single HTTP request and returns (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                snap = self._orchestrator.db.get_snapshot(limit=1)
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "package": "tungsten_wire_anneal",
                    "active_version": snap.active_version.version_id,
                    "generation": snap.generation,
                    "journal_mode": snap.journal_mode,
                }

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(API_ROUTES)}

            if verb == "GET" and path == "/api/v1/spools/ledger":
                return int(HTTPStatus.OK), self._orchestrator.get_ledger_state()

            if verb == "POST" and path == "/api/v1/spools/commit":
                payload = self._decode_json(body_bytes)
                return self._handle_commit(payload)

            if verb == "POST" and path == "/api/v1/spools/rollback":
                payload = self._decode_json(body_bytes)
                return self._handle_rollback(payload)

            if verb == "POST" and path == "/api/v1/spools/parity":
                payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
                return self._handle_parity(payload)

            if verb == "POST" and path == "/api/v1/spools/predict":
                payload = self._decode_json(body_bytes)
                return self._handle_predict(payload)

            if verb == "POST" and path == "/api/v1/spools/reconcile":
                payload = self._decode_json(body_bytes)
                return self._handle_reconcile(payload)

            if verb == "GET" and path == "/api/v1/spools/quarantine":
                return int(HTTPStatus.OK), {
                    "quarantined_spools": list(self._orchestrator.db.list_quarantined_spools())
                }

            return int(HTTPStatus.NOT_FOUND), {
                "error": "route_not_found",
                "method": verb,
                "path": path,
            }
        except (GenerationConflictError, BatchPayloadConflictError, VersionFenceError, ThermalFenceError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": type(exc).__name__, "detail": str(exc)}
        except AdmissionRejectedError as exc:
            return int(HTTPStatus.UNPROCESSABLE_ENTITY), {"error": type(exc).__name__, "detail": str(exc)}
        except (VersionNotFoundError, BatchNotFoundError) as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": type(exc).__name__, "detail": str(exc)}
        except (ValueError, KeyError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_request", "detail": str(exc)}

    def _decode_json(self, body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            raise ValueError("Request body must not be empty")
        try:
            decoded = json.loads(body_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON request body must be an object")
        return decoded

    def _handle_commit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(payload["batch_key"])
        cutoff_ts = int(payload["cutoff_ts"])
        raw_items = payload.get("records", [])
        if not isinstance(raw_items, list):
            raise ValueError("'records' must be a list of telemetry objects")
        records = [RawSpoolTelemetry.from_dict(item) for item in raw_items]
        expected_gen = payload.get("expected_generation")
        exp_gen_val = None if expected_gen is None else int(expected_gen)
        thermal_profile = payload.get("thermal_profile")
        result = self._orchestrator.commit_batch(
            batch_key=batch_key,
            raw_records=records,
            cutoff_ts=cutoff_ts,
            expected_generation=exp_gen_val,
            thermal_profile=None if thermal_profile is None else str(thermal_profile),
        )
        if not result.get("admitted", True):
            return int(HTTPStatus.UNPROCESSABLE_ENTITY), result
        return int(HTTPStatus.OK), result

    def _handle_predict(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cutoff_ts = int(payload["cutoff_ts"])
        raw_items = payload.get("records", [])
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("'records' must be a non-empty list of telemetry objects")
        records = [RawSpoolTelemetry.from_dict(item) for item in raw_items]
        return int(HTTPStatus.OK), self._orchestrator.predict_records(records, cutoff_ts=cutoff_ts)

    def _handle_reconcile(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_keys = payload.get("batch_keys", [])
        if not isinstance(batch_keys, list) or not batch_keys:
            raise ValueError("'batch_keys' must be a non-empty list of committed batch keys")
        cutoff_ts = int(payload.get("cutoff_ts", 1733800000))
        report = self._orchestrator.reconcile_historical_batches(
            [str(k) for k in batch_keys], cutoff_ts=cutoff_ts
        )
        return int(HTTPStatus.OK), report

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_version = int(payload["target_version"])
        expected_gen = payload.get("expected_generation")
        exp_gen_val = None if expected_gen is None else int(expected_gen)
        result = self._orchestrator.rollback_to_version(
            target_version=target_version,
            expected_generation=exp_gen_val,
        )
        return int(HTTPStatus.OK), result

    def _handle_parity(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_items = payload.get("records")
        cutoff_ts = payload.get("cutoff_ts")
        records = (
            [RawSpoolTelemetry.from_dict(item) for item in raw_items]
            if isinstance(raw_items, list) and len(raw_items) > 0
            else None
        )
        report = self._orchestrator.run_parity_audit(
            raw_records=records,
            cutoff_ts=None if cutoff_ts is None else int(cutoff_ts),
        )
        return int(HTTPStatus.OK), report.to_dict()


def create_http_server(
    orchestrator: AnnealOrchestrator,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Creates a ThreadingHTTPServer bound to an AnnealRequestDispatcher."""
    dispatcher = AnnealRequestDispatcher(orchestrator)

    class AnnealHTTPHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = dispatcher.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = dispatcher.dispatch("POST", self.path, body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, port), AnnealHTTPHandler)
