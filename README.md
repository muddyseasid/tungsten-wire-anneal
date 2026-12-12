> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Tungsten Wire Anneal (`tungsten_wire_anneal`)

Deterministic micro-batch feature reduction, tensile elongation-at-break modeling, and bell-furnace checkpoint ledger for tungsten wire rotary swaging, drawing, and hydrogen bell-furnace annealing lines.

Implemented strictly with the Python 3.11 standard library (`sqlite3`, `decimal`, `math`, `http.server`, `unittest`, `tracemalloc`, `hashlib`, `argparse`, `json`).

## Local Quickstart & Verification

Run the complete test suite directly with Python 3.11:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is available in your local environment:

```bash
PYTHONPATH=src pytest -q
```

Execute the CLI workflows locally:

```bash
# End-to-end swaging/annealing batch commit, retraction, rollback, and parity report
PYTHONPATH=src python3 -m tungsten_wire_anneal demo

# Six-mode execution parity and transactional fault-replay suite
PYTHONPATH=src python3 -m tungsten_wire_anneal fault-replay

# Throughput, P95 batch latency, and tracemalloc peak memory benchmark
PYTHONPATH=src python3 -m tungsten_wire_anneal bench --items 600 --batches 12

# Deterministic admission adjudication (exit 3 when the batch exceeds budgets)
PYTHONPATH=src python3 -m tungsten_wire_anneal admission-check --spools 5000

# Start the local HTTP service on port 8000
PYTHONPATH=src python3 -m tungsten_wire_anneal serve --host 127.0.0.1 --port 8000
```

## Process Context & Architecture

In fine tungsten filament production, rotary-swaged rods undergo multi-pass die drawing followed by high-temperature annealing inside hydrogen-atmosphere bell furnaces near `1450°C`. Spool telemetry arrives asynchronously across multiple bell chambers, frequently containing leader-wire padding rows, out-of-order passes, late-arriving sensor records, and small thermal deviations riding on high baseline temperatures.

The codebase is organized into eight isolated subpackages under `src/tungsten_wire_anneal/`:

- `swaging_spool_intake`: Telemetry validation, causal furnace-cycle timestamp cutoff, leader-wire padding mask and non-finite filtering, and canonical `(furnace_bell, spool_id, pass_seq)` sharding.
- `batch_admission_guard`: Deterministic size/time/memory budget adjudication that rejects over-budget large annealing batches with per-limit audit evidence before any model or ledger mutation.
- `ductility_shift_norm`: Trimmed midpoint-anchored feature standardization resilient to high baseline offsets, zero-variance cohorts, and empty bell chambers.
- `bell_furnace_sum`: Extended-precision (`prec=30`) compensated decimal reduction over canonical sorted spool keys with exact shard merging and late-spool retraction deltas.
- `anneal_grad_step`: Momentum and cosine-decay tensile elongation gradient step with L2 norm clipping, version fencing, and atomic staged-buffer reset on rollback.
- `brittle_drift_gate`: Cross-batch recrystallization embrittlement drift monitor, bounded max-shifted exponential bell weighting, bell-level quarantine, and robust median/MAD spool-level brittle-fracture screening plus a sparse-sample guard.
- `filament_ckpt_db`: SQLite WAL checkpoint ledger (`filament_versions`, `spool_commits`, `quarantined_spools`, `retracted_spools`) with `BEGIN IMMEDIATE` optimistic generation checks, idempotent batch replay/conflict handling, durable quarantine audit, late retraction, and transactional version rollback.
- `wire_parity_bench`: Six-mode execution parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), fault-replay suite, and bounded-memory benchmark runner.

Top-level orchestration lives in `pipeline.py`, `http_api.py`, and `cli.py`.

## HTTP API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Service liveness, active version, and optimistic generation |
| `GET` | `/routes` | JSON index of supported routes |
| `POST` | `/api/v1/spools/commit` | Ingest and commit a spool telemetry micro-batch with admission gate and spool quarantine (`422` with evidence when over budget) |
| `GET` | `/api/v1/spools/ledger` | Inspect active version, weights, drift baseline, quarantine audit, and recent commits |
| `POST` | `/api/v1/spools/rollback` | Roll back the ledger and atomically fence downstream norm/gradient/drift state |
| `POST` | `/api/v1/spools/parity` | Execute six-mode execution parity verification on provided or sample records |
| `POST` | `/api/v1/spools/predict` | Read-only tensile elongation predictions and residuals under the active model |
| `POST` | `/api/v1/spools/reconcile` | Reconcile post-rollback quarantine sets and constant-condition folds |
| `GET` | `/api/v1/spools/quarantine` | List persisted brittle-spool quarantine evidence |

## Configuration & Phase-2 Roadmap

Runtime defaults are defined in `config/defaults.json` and can be overridden via CLI flags or environment variables (`ANNEAL_DB_PATH`). Detailed architectural contracts and invariants are documented in `docs/DESIGN.md` and `docs/SPEC.md`.

Planned Phase-2 extensions (cleanly scoped via extension interfaces without affecting current single-node guarantees):

1. Multi-furnace distributed consensus log adapter replacing local SQLite WAL for cross-plant bell clusters.
2. Live PLC/OPC-UA streaming connector feeding `swaging_spool_intake` with windowed watermark advection.
3. Non-linear grain-boundary microstructure feature plugin alongside the linear tensile elongation gradient step.

## Container Deployment

Build and launch the standalone HTTP service container (exposing host port `18584` mapped to container port `8000`):

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18584/healthz
```
