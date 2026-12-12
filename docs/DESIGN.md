# Design Document: Tungsten Wire Anneal Pipeline

## 1. System Objectives

`tungsten_wire_anneal` estimates tensile elongation-at-break for drawn and bell-annealed tungsten wire spools while guaranteeing deterministic numerical equivalence across arbitrary batching, ordering, sharding, and padding strategies.

The system addresses four core operational challenges on tungsten wire annealing lines:

1. **Order and Partition Sensitivity**: Spool readings arrive as single-spool telemetry, small micro-batches, full furnace loads, out-of-order replays, multi-bell shards, or streams containing leader-wire padding rows. All execution modes must yield identical statistical aggregates, gradients, updated weights, and bell risk scores.
2. **High-Offset Numerical Stability**: Bell furnace temperatures hover around `1450°C` (or higher in shifted calibration frames) with millikelvin-scale variations. Raw floating-point variance calculations lose significant digits through subtraction of large nearly equal squares.
3. **Recrystallization Embrittlement Isolation**: Dewpoint excursions or faulty thermocouples in a single bell furnace produce extreme embrittlement logits. Risk normalization must avoid exponential overflow/underflow, and anomalous bells must be quarantined before corrupting global model state.
4. **Transactional State Fencing**: Late batch retractions and version rollbacks must atomically coordinate persistence (`filament_ckpt_db`) with in-memory standardization anchors (`ductility_shift_norm`), staged gradient buffers (`anneal_grad_step`), and drift baselines (`brittle_drift_gate`).

## 2. Module Topology (Strict Acyclic Graph)

Cross-module communication is restricted exclusively to public contracts (`contracts.py`), services (`service.py`), or package exports (`__init__.py`):

```text
swaging_spool_intake          filament_ckpt_db
         │                           │
         ▼                           │
batch_admission_guard                │
         │                           │
         ▼                           │
ductility_shift_norm                 │
         │                           │
         ▼                           │
  bell_furnace_sum                   │
     ├───┴──────────────┐            │
     ▼                  ▼            │
anneal_grad_step  brittle_drift_gate │
     └──────────┬───────┘            │
                ▼                    ▼
             wire_parity_bench  ◄────┘
                      │
                      ▼
       pipeline.py -> http_api.py / cli.py
```

## 3. Core Engineering Mechanisms

### 3.1 Canonical Intake & Causal Masking (`swaging_spool_intake`)
- Every record is keyed by `(furnace_bell, spool_id, pass_seq)`.
- Records with `cycle_ts > cutoff_ts` are strictly excluded to prevent future furnace-cycle leakage into historical feature windows.
- Sacrificial leader-wire padding records (`is_leader_wire=True`) and rows with non-finite floats or non-positive weights are dropped before feature statistics are computed.
- Deterministic sharding hashes the canonical tuple with `hashlib.blake2b` so shard assignment is invariant to ingestion order.

### 3.2 Trimmed Midpoint Shift Anchoring (`ductility_shift_norm`)
- Feature centering computes an interquartile-trimmed midpoint in extended-precision `Decimal` over canonically sorted feature values.
- Subtracting the exact midpoint before dispersion calculation preserves precision under arbitrary constant shifts (e.g., `+1e8` temperature offsets).
- Empty bell groups and zero-variance cohorts return explicit neutral anchors (`scale=1.0`, normalized coordinates `0.0`) with status flags rather than dividing by zero.

### 3.3 Compensated Extended-Precision Folding (`bell_furnace_sum`)
- Each normalized spool is quantized into a fixed-scale `Decimal` representation under a 30-digit decimal context.
- Per-bell and global reductions apply compensated residual tracking across canonically ordered spool keys.
- Partial shard accumulators merge associatively and commutatively without order-dependent rounding drift.
- Late-spool retraction computes the exact `Decimal` delta for the retracted spool set and subtracts it cleanly from the aggregate state.

### 3.4 Version-Fenced Optimization & Drift Monitoring (`anneal_grad_step`, `brittle_drift_gate`)
- `anneal_grad_step` stages micro-batch gradients in extended-precision `Decimal`, clips the L2 gradient norm, and applies momentum with a cosine-annealed learning rate schedule.
- `brittle_drift_gate` evaluates per-bell embrittlement logits using max-shifted exponential normalization with negative exponent clamping so extreme positive or negative logits remain finite and sum to `1.0`. Bells exceeding dewpoint or dispersion thresholds are quarantined.
- Spool-level brittle screening runs on cleaned **raw** records before normalization using robust median/MAD z-scores (with a population-std fallback when MAD degenerates and neutral zeros for fully constant cohorts). A brittle spool is held back on its own while healthy bell companions are released; because screening precedes the normalizer, the bad spool cannot shift anchors, scales, fold totals, the drift baseline, or formal weights.
- The sparse-sample guard freezes the optimizer (no gradient step) when fewer than `min_healthy_spools` trustworthy spools survive, preventing unstable updates on thin samples while still committing the batch and its quarantine evidence.
- Both modules enforce an active `version_id` fence. A rollback invocation atomically wipes uncommitted staged gradients, restores checkpoint weights/velocity, resets drift baselines, and clears rolled-back quarantine flags.

### 3.5 Transactional SQLite WAL Ledger (`filament_ckpt_db`)
- Configured with `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `BEGIN IMMEDIATE` write transactions.
- Optimistic concurrency checks `expected_generation` on every commit, retraction, and rollback.
- Idempotency checks `batch_key` against `payload_digest`: identical replays return the persisted receipt without side effects; mutated payloads under an existing `batch_key` raise a conflict error.
- The `quarantined_spools` table durably records each held-back spool's canonical key, reason, robust z-scores, batch, version, and generation. Rollback past a version cascade-deletes later quarantine rows inside the same WAL transaction.

### 3.6 Deterministic Batch Admission (`batch_admission_guard`)
- A pure-stdlib guard adjudicates every incoming batch against a spool-count ceiling and linear time/memory cost models before any pipeline state is touched.
- Rejected batches return a complete evidence list (limit name, observed value, configured limit) and raise `AdmissionRejectedError`, mapped to HTTP `422`; every verdict is appended to an in-memory audit trail for traceability.

## 4. Phase-2 Extension Hooks

1. **Distributed Checkpoint Backend**: `filament_ckpt_db.service.FilamentCheckpointDB` isolates SQLite persistence behind typed request/receipt contracts so a multi-node consensus store can be introduced without altering upstream numerical modules.
2. **Streaming Watermark Adapter**: `swaging_spool_intake.service.SpoolIntakeService` accepts explicit `cutoff_ts` watermarks, enabling drop-in connection to live furnace telemetry brokers.
3. **Custom Drift Scoring Policies**: `brittle_drift_gate.service.BrittleDriftGateService` decouples raw bell logit extraction from risk normalization and quarantine thresholding.
