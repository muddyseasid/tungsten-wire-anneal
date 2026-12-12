"""Contracts and exceptions for SQLite WAL filament checkpoint ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class CheckpointLedgerError(RuntimeError):
    """Base error for checkpoint ledger operations."""


class GenerationConflictError(CheckpointLedgerError):
    """Raised when optimistic generation check fails under concurrent writes."""


class BatchPayloadConflictError(CheckpointLedgerError):
    """Raised when an existing batch_key is reused with a mutated payload digest."""


class VersionNotFoundError(CheckpointLedgerError):
    """Raised when a requested version_id does not exist in filament_versions."""


class BatchNotFoundError(CheckpointLedgerError):
    """Raised when a retraction targets an unknown or non-committed batch_key."""


@dataclass(frozen=True)
class VersionRecord:
    """Persisted checkpoint snapshot of elongation weights and drift baseline."""

    version_id: int
    generation: int
    parent_version: int | None
    thermal_profile: str
    weights: tuple[float, ...]
    velocity: tuple[float, ...]
    step_index: int
    drift_baseline: dict[str, float]
    active: bool
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["weights"] = list(self.weights)
        d["velocity"] = list(self.velocity)
        return d


@dataclass(frozen=True)
class QuarantinedSpoolRecord:
    """Persisted audit row proving why a brittle spool was held out of the model."""

    furnace_bell: str
    spool_id: str
    pass_seq: int
    reason: str
    detail: dict[str, Any]

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.furnace_bell, self.spool_id, self.pass_seq)

    def to_dict(self) -> dict[str, Any]:
        return {
            "furnace_bell": self.furnace_bell,
            "spool_id": self.spool_id,
            "pass_seq": self.pass_seq,
            "reason": self.reason,
            "detail": dict(sorted(self.detail.items())),
        }


@dataclass(frozen=True)
class CommitRequest:
    """Transactional request to commit a processed spool micro-batch."""

    batch_key: str
    payload_digest: str
    spool_count: int
    aggregate_json: str
    record_keys: tuple[str, ...]
    new_weights: tuple[float, ...]
    new_velocity: tuple[float, ...]
    new_step_index: int
    new_drift_baseline: dict[str, float]
    thermal_profile: str = "bell-h2-1450c"
    expected_generation: int | None = None
    committed_ts: int | None = None
    healthy_spool_count: int = 0
    quarantined_spool_count: int = 0
    quarantined_records: tuple[QuarantinedSpoolRecord, ...] = ()
    sparse_sample_guard_triggered: bool = False


@dataclass(frozen=True)
class CommitReceipt:
    """Receipt returned from committing or idempotently replaying a batch."""

    batch_key: str
    version_id: int
    generation: int
    status: str
    replayed: bool
    spool_count: int
    payload_digest: str
    healthy_spool_count: int = 0
    quarantined_spool_count: int = 0
    sparse_sample_guard_triggered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionRecord:
    """Audit record for a late batch retraction."""

    retraction_id: int
    batch_key: str
    version_id: int
    generation: int
    reason: str
    delta_json: str
    retracted_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReport:
    """Outcome of a transactional version rollback."""

    restored_version: VersionRecord
    previous_version_id: int
    new_generation: int
    rolled_back_versions: tuple[int, ...]
    rolled_back_batches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "restored_version": self.restored_version.to_dict(),
            "previous_version_id": self.previous_version_id,
            "new_generation": self.new_generation,
            "rolled_back_versions": list(self.rolled_back_versions),
            "rolled_back_batches": list(self.rolled_back_batches),
        }


@dataclass(frozen=True)
class LedgerSnapshot:
    """Read-only summary of current checkpoint ledger state."""

    active_version: VersionRecord
    generation: int
    journal_mode: str
    commit_count: int
    retraction_count: int
    recent_commits: tuple[dict[str, Any], ...]
    quarantined_spool_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_version": self.active_version.to_dict(),
            "generation": self.generation,
            "journal_mode": self.journal_mode,
            "commit_count": self.commit_count,
            "retraction_count": self.retraction_count,
            "recent_commits": list(self.recent_commits),
            "quarantined_spool_count": self.quarantined_spool_count,
        }
