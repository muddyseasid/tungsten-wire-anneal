"""Unit tests for filament_ckpt_db."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from tungsten_wire_anneal.filament_ckpt_db import (
    BatchNotFoundError,
    BatchPayloadConflictError,
    CommitRequest,
    FilamentCheckpointDB,
    GenerationConflictError,
    VersionNotFoundError,
)


class TestFilamentCkptDB(unittest.TestCase):
    def _req(self, key: str, digest: str = "d1", gen: int | None = None, step: int = 1) -> CommitRequest:
        return CommitRequest(
            batch_key=key,
            payload_digest=digest,
            spool_count=6,
            aggregate_json='{"total_spools": 6}',
            record_keys=("bell-A1:S1:1",),
            new_weights=(0.1 * step, 0.2, -0.1, 0.05, 3.5),
            new_velocity=(0.01 * step, 0.0, 0.0, 0.0, 0.02),
            new_step_index=step,
            new_drift_baseline={"bell-A1": 3.8 + 0.1 * step},
            expected_generation=gen,
        )

    def test_wal_mode_enabled_on_file_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(pathlib.Path(tmp) / "ledger.sqlite3")
            db = FilamentCheckpointDB(db_path=db_file)
            try:
                self.assertEqual(db.journal_mode.lower(), "wal")
                self.assertEqual(db.get_active_version().version_id, 0)
            finally:
                db.close()

    def test_idempotent_replay_and_payload_conflict_detection(self) -> None:
        db = FilamentCheckpointDB(":memory:")
        try:
            r1 = db.commit_batch(self._req("batch-001", digest="sha-aaa", gen=0))
            r2 = db.commit_batch(self._req("batch-001", digest="sha-aaa", gen=0))
            self.assertFalse(r1.replayed)
            self.assertTrue(r2.replayed)
            self.assertEqual(r1.version_id, r2.version_id)
            self.assertEqual(db.get_generation(), 1)

            with self.assertRaises(BatchPayloadConflictError):
                db.commit_batch(self._req("batch-001", digest="sha-bbb"))
        finally:
            db.close()

    def test_optimistic_generation_conflict_rejected(self) -> None:
        db = FilamentCheckpointDB(":memory:")
        try:
            db.commit_batch(self._req("batch-001", digest="d1", gen=0))
            with self.assertRaises(GenerationConflictError):
                db.commit_batch(self._req("batch-002", digest="d2", gen=0))
            self.assertEqual(db.get_generation(), 1)
        finally:
            db.close()

    def test_late_retraction_marks_commit_and_logs_audit(self) -> None:
        db = FilamentCheckpointDB(":memory:")
        try:
            r1 = db.commit_batch(self._req("batch-late", digest="d1", gen=0))
            rec = db.record_retraction(
                "batch-late",
                reason="dewpoint_sensor_recal",
                delta_json='{"retracted_count": 6}',
                expected_generation=r1.generation,
            )
            self.assertEqual(rec.batch_key, "batch-late")
            self.assertEqual(rec.generation, 2)
            row = db.get_commit("batch-late")
            self.assertEqual(row["status"], "RETRACTED")

            with self.assertRaises(BatchNotFoundError):
                db.record_retraction("batch-late", reason="double", delta_json="{}")
        finally:
            db.close()

    def test_rollback_restores_historical_version_and_marks_later_batches(self) -> None:
        db = FilamentCheckpointDB(":memory:")
        try:
            r1 = db.commit_batch(self._req("b1", digest="d1", gen=0, step=1))
            r2 = db.commit_batch(self._req("b2", digest="d2", gen=r1.generation, step=2))
            rb = db.rollback_to_version(r1.version_id, expected_generation=r2.generation)
            self.assertEqual(rb.restored_version.version_id, r1.version_id)
            self.assertEqual(rb.rolled_back_versions, (r2.version_id,))
            self.assertEqual(rb.rolled_back_batches, ("b2",))
            self.assertEqual(db.get_active_version().version_id, r1.version_id)
            self.assertEqual(db.get_commit("b2")["status"], "ROLLED_BACK")
            self.assertEqual(db.get_generation(), 3)
        finally:
            db.close()

    def test_rollback_unknown_version_raises_not_found(self) -> None:
        db = FilamentCheckpointDB(":memory:")
        try:
            with self.assertRaises(VersionNotFoundError):
                db.rollback_to_version(99)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
