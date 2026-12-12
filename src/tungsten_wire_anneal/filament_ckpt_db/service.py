"""SQLite WAL transactional ledger for filament versions, commits, and retractions."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any

from tungsten_wire_anneal.filament_ckpt_db.contracts import (
    BatchNotFoundError,
    BatchPayloadConflictError,
    CommitReceipt,
    CommitRequest,
    GenerationConflictError,
    LedgerSnapshot,
    QuarantinedSpoolRecord,
    RetractionRecord,
    RollbackReport,
    VersionNotFoundError,
    VersionRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS ledger_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS filament_versions ("
    "version_id INTEGER PRIMARY KEY, generation INTEGER NOT NULL, parent_version INTEGER, "
    "thermal_profile TEXT NOT NULL, weights_json TEXT NOT NULL, velocity_json TEXT NOT NULL, "
    "step_index INTEGER NOT NULL, drift_baseline_json TEXT NOT NULL, active INTEGER NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS spool_commits ("
    "batch_key TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, version_id INTEGER NOT NULL, "
    "generation INTEGER NOT NULL, status TEXT NOT NULL, spool_count INTEGER NOT NULL, "
    "aggregate_json TEXT NOT NULL, record_keys_json TEXT NOT NULL, committed_ts INTEGER NOT NULL, "
    "healthy_spool_count INTEGER NOT NULL DEFAULT 0, quarantined_spool_count INTEGER NOT NULL DEFAULT 0, "
    "FOREIGN KEY(version_id) REFERENCES filament_versions(version_id));"
    "CREATE TABLE IF NOT EXISTS quarantined_spools ("
    "furnace_bell TEXT NOT NULL, spool_id TEXT NOT NULL, pass_seq INTEGER NOT NULL, "
    "batch_key TEXT NOT NULL, version_id INTEGER NOT NULL, generation INTEGER NOT NULL, "
    "reason TEXT NOT NULL, detail_json TEXT NOT NULL, quarantined_ts INTEGER NOT NULL, "
    "PRIMARY KEY (furnace_bell, spool_id, pass_seq, batch_key));"
    "CREATE TABLE IF NOT EXISTS retracted_spools ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, version_id INTEGER NOT NULL, "
    "generation INTEGER NOT NULL, reason TEXT NOT NULL, delta_json TEXT NOT NULL, retracted_ts INTEGER NOT NULL);"
)


class FilamentCheckpointDB:
    """Optimistic-concurrency SQLite WAL store for annealing checkpoints."""

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0),
        thermal_profile: str = "bell-h2-1450c",
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        row = cur.fetchone()
        self._journal_mode = str(row[0]) if row else "unknown"
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute("PRAGMA busy_timeout=5000;")
        self._init_schema(initial_weights, thermal_profile)

    def _init_schema(self, initial_weights: tuple[float, ...], thermal_profile: str) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cnt = int(self._conn.execute("SELECT COUNT(*) AS c FROM filament_versions;").fetchone()["c"])
                if cnt == 0:
                    self._conn.execute(
                        "INSERT INTO filament_versions VALUES (0, 0, NULL, ?, ?, ?, 0, '{}', 1, ?);",
                        (thermal_profile, json.dumps(list(initial_weights)), json.dumps([0.0] * len(initial_weights)), int(time.time())),
                    )
                    self._conn.execute("INSERT OR REPLACE INTO ledger_meta VALUES ('generation', '0');")
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def _row_to_version(self, row: sqlite3.Row) -> VersionRecord:
        return VersionRecord(
            version_id=int(row["version_id"]),
            generation=int(row["generation"]),
            parent_version=None if row["parent_version"] is None else int(row["parent_version"]),
            thermal_profile=str(row["thermal_profile"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            velocity=tuple(float(v) for v in json.loads(row["velocity_json"])),
            step_index=int(row["step_index"]),
            drift_baseline={str(k): float(v) for k, v in json.loads(row["drift_baseline_json"]).items()},
            active=bool(row["active"]),
            created_ts=int(row["created_ts"]),
        )

    def _read_gen(self) -> int:
        row = self._conn.execute("SELECT value FROM ledger_meta WHERE key = 'generation';").fetchone()
        return int(row["value"]) if row else 0

    def _check_gen(self, expected: int | None) -> int:
        cur = self._read_gen()
        if expected is not None and expected != cur:
            raise GenerationConflictError(f"Expected generation {expected}, found {cur}")
        return cur

    def get_generation(self) -> int:
        with self._lock:
            return self._read_gen()

    def get_active_version(self) -> VersionRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM filament_versions WHERE active = 1 ORDER BY version_id DESC LIMIT 1;").fetchone()
            if row is None:
                raise VersionNotFoundError("No active version present in ledger")
            return self._row_to_version(row)

    def get_version(self, version_id: int) -> VersionRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM filament_versions WHERE version_id = ?;", (version_id,)).fetchone()
            if row is None:
                raise VersionNotFoundError(f"Version {version_id} not found")
            return self._row_to_version(row)

    def get_commit(self, batch_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM spool_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
            return dict(row) if row is not None else None

    def commit_batch(self, req: CommitRequest) -> CommitReceipt:
        """Idempotently commits a spool batch under BEGIN IMMEDIATE + generation fence."""
        if not req.batch_key.strip():
            raise ValueError("batch_key must not be empty")
        now_ts = int(time.time()) if req.committed_ts is None else int(req.committed_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute("SELECT * FROM spool_commits WHERE batch_key = ?;", (req.batch_key,)).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != req.payload_digest:
                        raise BatchPayloadConflictError(f"batch_key '{req.batch_key}' already committed with different payload")
                    self._conn.execute("COMMIT;")
                    keys = existing.keys()
                    return CommitReceipt(
                        str(existing["batch_key"]), int(existing["version_id"]), int(existing["generation"]),
                        str(existing["status"]), True, int(existing["spool_count"]), str(existing["payload_digest"]),
                        healthy_spool_count=int(existing["healthy_spool_count"]) if "healthy_spool_count" in keys else 0,
                        quarantined_spool_count=int(existing["quarantined_spool_count"]) if "quarantined_spool_count" in keys else 0,
                    )

                cur_gen = self._check_gen(req.expected_generation)
                active = self._conn.execute("SELECT version_id FROM filament_versions WHERE active = 1 LIMIT 1;").fetchone()
                parent_ver = int(active["version_id"]) if active else 0
                next_ver = int(self._conn.execute("SELECT COALESCE(MAX(version_id), 0) AS m FROM filament_versions;").fetchone()["m"]) + 1
                next_gen = cur_gen + 1

                self._conn.execute("UPDATE filament_versions SET active = 0 WHERE active = 1;")
                self._conn.execute(
                    "INSERT INTO filament_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?);",
                    (next_ver, next_gen, parent_ver, req.thermal_profile, json.dumps(list(req.new_weights)), json.dumps(list(req.new_velocity)), int(req.new_step_index), json.dumps(dict(sorted(req.new_drift_baseline.items()))), now_ts),
                )
                self._conn.execute(
                    "INSERT INTO spool_commits VALUES (?, ?, ?, ?, 'COMMITTED', ?, ?, ?, ?, ?, ?);",
                    (req.batch_key, req.payload_digest, next_ver, next_gen, int(req.spool_count), req.aggregate_json, json.dumps(list(req.record_keys)), now_ts, int(req.healthy_spool_count), int(req.quarantined_spool_count)),
                )
                for rec in req.quarantined_records:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO quarantined_spools "
                        "(furnace_bell, spool_id, pass_seq, batch_key, version_id, generation, reason, detail_json, quarantined_ts) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                        (rec.furnace_bell, rec.spool_id, int(rec.pass_seq), req.batch_key, next_ver, next_gen,
                         rec.reason, json.dumps(rec.to_dict()["detail"], sort_keys=True), now_ts),
                    )
                self._conn.execute("UPDATE ledger_meta SET value = ? WHERE key = 'generation';", (str(next_gen),))
                self._conn.execute("COMMIT;")
                return CommitReceipt(
                    req.batch_key, next_ver, next_gen, "COMMITTED", False, int(req.spool_count), req.payload_digest,
                    healthy_spool_count=int(req.healthy_spool_count),
                    quarantined_spool_count=int(req.quarantined_spool_count),
                    sparse_sample_guard_triggered=bool(req.sparse_sample_guard_triggered),
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def record_quarantined_spools(
        self,
        batch_key: str,
        version_id: int,
        generation: int,
        records: Sequence[QuarantinedSpoolRecord],
        quarantined_ts: int | None = None,
    ) -> int:
        """Persists brittle-spool quarantine evidence inside one WAL transaction."""
        now_ts = int(time.time()) if quarantined_ts is None else int(quarantined_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                inserted = 0
                for rec in records:
                    cur = self._conn.execute(
                        "INSERT OR IGNORE INTO quarantined_spools "
                        "(furnace_bell, spool_id, pass_seq, batch_key, version_id, generation, reason, detail_json, quarantined_ts) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                        (rec.furnace_bell, rec.spool_id, int(rec.pass_seq), batch_key, int(version_id),
                         int(generation), rec.reason, json.dumps(rec.to_dict()["detail"], sort_keys=True), now_ts),
                    )
                    inserted += cur.rowcount
                self._conn.execute("COMMIT;")
                return inserted
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def list_quarantined_spools(self, batch_key: str | None = None) -> tuple[dict[str, Any], ...]:
        """Returns quarantine audit rows, optionally filtered to one batch."""
        with self._lock:
            if batch_key is None:
                rows = self._conn.execute(
                    "SELECT * FROM quarantined_spools ORDER BY version_id, batch_key, furnace_bell, spool_id, pass_seq;"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM quarantined_spools WHERE batch_key = ? ORDER BY furnace_bell, spool_id, pass_seq;",
                    (batch_key,),
                ).fetchall()
            return tuple(dict(r) for r in rows)

    def record_retraction(
        self,
        batch_key: str,
        reason: str,
        delta_json: str,
        expected_generation: int | None = None,
        retracted_ts: int | None = None,
    ) -> RetractionRecord:
        """Marks a committed batch as retracted and persists its numerical delta."""
        now_ts = int(time.time()) if retracted_ts is None else int(retracted_ts)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur_gen = self._check_gen(expected_generation)
                row = self._conn.execute("SELECT * FROM spool_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
                if row is None or str(row["status"]) != "COMMITTED":
                    raise BatchNotFoundError(f"Active committed batch '{batch_key}' not found")
                next_gen = cur_gen + 1
                self._conn.execute("UPDATE spool_commits SET status = 'RETRACTED' WHERE batch_key = ?;", (batch_key,))
                cur = self._conn.execute(
                    "INSERT INTO retracted_spools (batch_key, version_id, generation, reason, delta_json, retracted_ts) VALUES (?, ?, ?, ?, ?, ?);",
                    (batch_key, int(row["version_id"]), next_gen, reason, delta_json, now_ts),
                )
                self._conn.execute("UPDATE ledger_meta SET value = ? WHERE key = 'generation';", (str(next_gen),))
                self._conn.execute("COMMIT;")
                return RetractionRecord(int(cur.lastrowid), batch_key, int(row["version_id"]), next_gen, reason, delta_json, now_ts)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def rollback_to_version(self, target_version: int, expected_generation: int | None = None) -> RollbackReport:
        """Atomically restores a historical version and invalidates later commits."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur_gen = self._check_gen(expected_generation)
                if self._conn.execute("SELECT 1 FROM filament_versions WHERE version_id = ?;", (target_version,)).fetchone() is None:
                    raise VersionNotFoundError(f"Target version {target_version} does not exist")
                active = self._conn.execute("SELECT version_id FROM filament_versions WHERE active = 1 LIMIT 1;").fetchone()
                prev_ver = int(active["version_id"]) if active else target_version
                later_v = tuple(int(r["version_id"]) for r in self._conn.execute("SELECT version_id FROM filament_versions WHERE version_id > ? ORDER BY version_id;", (target_version,)).fetchall())
                later_b = tuple(str(r["batch_key"]) for r in self._conn.execute("SELECT batch_key FROM spool_commits WHERE version_id > ? AND status = 'COMMITTED' ORDER BY version_id, batch_key;", (target_version,)).fetchall())

                next_gen = cur_gen + 1
                self._conn.execute("UPDATE filament_versions SET active = 0 WHERE active = 1;")
                self._conn.execute("UPDATE filament_versions SET active = 1, generation = ? WHERE version_id = ?;", (next_gen, target_version))
                self._conn.execute("UPDATE spool_commits SET status = 'ROLLED_BACK' WHERE version_id > ? AND status = 'COMMITTED';", (target_version,))
                self._conn.execute("DELETE FROM quarantined_spools WHERE version_id > ?;", (target_version,))
                self._conn.execute("UPDATE ledger_meta SET value = ? WHERE key = 'generation';", (str(next_gen),))
                restored = self._row_to_version(self._conn.execute("SELECT * FROM filament_versions WHERE version_id = ?;", (target_version,)).fetchone())
                self._conn.execute("COMMIT;")
                return RollbackReport(restored, prev_ver, next_gen, later_v, later_b)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_snapshot(self, limit: int = 20) -> LedgerSnapshot:
        """Returns a consistent snapshot of the ledger state."""
        with self._lock:
            active = self.get_active_version()
            gen = self._read_gen()
            c_cnt = int(self._conn.execute("SELECT COUNT(*) AS c FROM spool_commits;").fetchone()["c"])
            r_cnt = int(self._conn.execute("SELECT COUNT(*) AS c FROM retracted_spools;").fetchone()["c"])
            q_cnt = int(self._conn.execute("SELECT COUNT(*) AS c FROM quarantined_spools;").fetchone()["c"])
            rows = self._conn.execute(
                "SELECT batch_key, version_id, generation, status, spool_count, committed_ts, "
                "healthy_spool_count, quarantined_spool_count FROM spool_commits "
                "ORDER BY version_id DESC, batch_key DESC LIMIT ?;",
                (limit,),
            ).fetchall()
            return LedgerSnapshot(active, gen, self._journal_mode, c_cnt, r_cnt, tuple(dict(r) for r in rows), q_cnt)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
