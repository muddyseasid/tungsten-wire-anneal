# Technical Specification: `tungsten_wire_anneal`

## 1. Data Contracts

### 1.1 Raw Spool Telemetry (`RawSpoolTelemetry`)
| Field | Type | Description |
| --- | --- | --- |
| `furnace_bell` | `str` | Bell furnace chamber identifier (e.g. `bell-A1`) |
| `spool_id` | `str` | Drawn tungsten wire spool identifier |
| `pass_seq` | `int` | Swaging/drawing pass sequence index (`>= 0`) |
| `cycle_ts` | `int` | Furnace cycle Unix timestamp in seconds |
| `anneal_temp_c` | `float` | Measured bell annealing temperature in °C |
| `h2_dewpoint_c` | `float` | Hydrogen atmosphere dewpoint in °C |
| `draw_reduction_pct` | `float` | Die area reduction percentage |
| `spool_tension_n` | `float` | Winding tension in Newtons |
| `elongation_pct` | `float` | Measured tensile elongation at break (%) |
| `is_leader_wire` | `bool` | `True` for sacrificial leader-wire / padding records |
| `weight` | `float` | Positive sample weight (default `1.0`) |

Canonical sort key: `(furnace_bell, spool_id, pass_seq)`.

## 2. Numerical & Transactional Invariants

1. **Six-Mode Execution Parity**: Running identical cleaned telemetry under `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes MUST produce exact bit-for-bit agreement (maximum absolute difference `0.0`) on:
   - Weighted feature sums and elongation sums (`bell_furnace_sum`),
   - Regression gradient vector and updated model weights (`anneal_grad_step`),
   - Normalized bell embrittlement weights (`brittle_drift_gate`).
2. **Shift Invariance**: Adding an arbitrary large constant offset (e.g. `+1e7`) to `anneal_temp_c` across all spools in a cohort MUST preserve normalized feature coordinates within `1e-12`.
3. **Zero-Variance & Empty Guard**: Cohorts with zero records or identical feature values MUST return finite normalized coordinates (`0.0`) and finite scale (`1.0`) with zero exceptions.
4. **Causal Cutoff**: Any spool with `cycle_ts > cutoff_ts` MUST be excluded from standardization, aggregation, gradient updates, and drift statistics.
5. **Non-Finite & Leader-Wire Isolation**: Records with `is_leader_wire=True`, `NaN`/`Inf` numeric fields, or `weight <= 0` MUST be rejected at intake without perturbing valid records.
6. **Extreme Logit Stability**: Shifted exponential bell weighting MUST remain finite and sum to `1.0` for logits spanning `[-1000.0, +1000.0]`.
7. **Idempotency & Concurrency**:
   - Re-submitting an existing `batch_key` with the same payload digest MUST return the original committed receipt with `replayed=True`.
   - Re-submitting an existing `batch_key` with a different payload digest MUST raise `BatchPayloadConflictError`.
   - Submitting a mutation with a stale `expected_generation` MUST raise `GenerationConflictError`.
8. **Late Retraction Exactness**: Retracting a previously committed subset MUST restore aggregate totals to exact equality with a fresh fold excluding those spools.
9. **Atomic Rollback Fencing**: Rolling back to version `V` MUST atomically:
   - Restore active ledger version to `V` and increment `generation`,
   - Clear cached anchors in `ductility_shift_norm`,
   - Wipe uncommitted staged gradients and restore weights/velocity/step in `anneal_grad_step`,
   - Restore drift baseline and clear post-`V` quarantine flags in `brittle_drift_gate`.
10. **Bounded Memory Complexity**: Processing `N` records in streaming micro-batches MUST keep `tracemalloc` peak memory bounded linearly with batch/state size rather than quadratic blowup.

## 3. HTTP Contract Summary

- `GET /healthz` -> `200 OK` JSON `{status, package, active_version, generation}`
- `GET /routes` -> `200 OK` JSON `{routes: [...]}`
- `POST /api/v1/spools/commit` -> `200 OK` (or `400`/`409` on validation/conflict)
- `GET /api/v1/spools/ledger` -> `200 OK` JSON snapshot of active version, commits, retractions
- `POST /api/v1/spools/rollback` -> `200 OK` (or `400`/`404`/`409`)
- `POST /api/v1/spools/parity` -> `200 OK` JSON six-mode parity audit report

## 4. Phase-2 Evolution Boundaries

- Cross-node WAL replication and distributed leader election are intentionally deferred to Phase 2; single-node SQLite WAL provides full ACID durability in Phase 1.
- Multi-objective creep-rupture prediction heads are deferred to Phase 2; Phase 1 models single-target tensile elongation-at-break.
