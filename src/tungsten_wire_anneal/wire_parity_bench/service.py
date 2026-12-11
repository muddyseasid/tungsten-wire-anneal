"""Six-mode execution parity verifier, fault-replay harness, and memory benchmark."""

from __future__ import annotations

import json
import math
import random
import time
import tracemalloc
from typing import Sequence

from tungsten_wire_anneal.anneal_grad_step.contracts import VersionFenceError
from tungsten_wire_anneal.anneal_grad_step.service import AnnealGradientStepper
from tungsten_wire_anneal.bell_furnace_sum.service import BellFurnaceReducer
from tungsten_wire_anneal.brittle_drift_gate.service import BrittleDriftGateService
from tungsten_wire_anneal.ductility_shift_norm.contracts import NormalizedSpool
from tungsten_wire_anneal.ductility_shift_norm.service import DuctilityShiftNormalizer
from tungsten_wire_anneal.filament_ckpt_db.contracts import (
    BatchPayloadConflictError,
    CommitRequest,
    GenerationConflictError,
)
from tungsten_wire_anneal.filament_ckpt_db.service import FilamentCheckpointDB
from tungsten_wire_anneal.swaging_spool_intake.contracts import RawSpoolTelemetry
from tungsten_wire_anneal.swaging_spool_intake.service import SpoolIntakeService
from tungsten_wire_anneal.wire_parity_bench.contracts import (
    BenchMetrics,
    FaultCheckOutcome,
    FaultReplayReport,
    ParityAuditReport,
    ParityModeResult,
)

BELL_NAMES = ("bell-A1", "bell-A2", "bell-B1", "bell-B2")


class WireParityBenchService:
    """Runs six-mode parity verification, fault-replay checks, and memory benchmarks."""

    def __init__(self, num_shards: int = 4) -> None:
        self._num_shards = num_shards

    def generate_synthetic_spools(
        self, count: int = 24, base_ts: int = 1733800000, seed: int = 1515, temp_offset: float = 0.0, start_index: int = 0
    ) -> list[RawSpoolTelemetry]:
        """Generates deterministic tungsten wire swaging and annealing telemetry."""
        rng = random.Random(seed)
        spools: list[RawSpoolTelemetry] = []
        for idx in range(count):
            g_idx = start_index + idx
            temp_c = round(1450.0 + temp_offset + rng.uniform(-6.5, 6.5), 4)
            dew_c = round(-52.5 + rng.uniform(-3.0, 3.0), 4)
            red = round(18.5 + rng.uniform(-3.5, 4.0), 4)
            tens = round(41.0 + rng.uniform(-6.0, 6.0), 4)
            elong = round(3.8 + 0.04 * (temp_c - (1450.0 + temp_offset)) - 0.03 * (dew_c + 52.5) - 0.05 * (red - 18.5) + 0.02 * (tens - 41.0) + rng.uniform(-0.15, 0.15), 4)
            spools.append(RawSpoolTelemetry(BELL_NAMES[g_idx % 4], f"W15-{g_idx:05d}", (g_idx % 5) + 1, base_ts - 600 + (idx % 300), temp_c, dew_c, red, tens, max(0.5, elong), False, round(rng.uniform(0.8, 1.5), 4)))
        return spools

    def _finalize_mode(self, mode: str, spools: Sequence[NormalizedSpool], states: dict, stepper: AnnealGradientStepper) -> ParityModeResult:
        agg = BellFurnaceReducer().finalize_states(states)
        step = stepper.apply_staged_step(aggregate=agg)
        dec = BrittleDriftGateService().evaluate_aggregate(agg)
        risks = {b: dec.bell_scores[b].normalized_weight for b in sorted(dec.bell_scores)}
        return ParityModeResult(mode, len(spools), agg.canonical_digest, agg.global_summary.mean_elongation_pct, step.updated_weights, step.gradient, risks)

    def run_six_mode_parity(self, raw_records: Sequence[RawSpoolTelemetry], cutoff_ts: int, micro_batch_size: int = 3) -> ParityAuditReport:
        """Verifies bit-for-bit parity across single, micro, full, shuffled, sharded, padded."""
        intake, reducer = SpoolIntakeService(), BellFurnaceReducer()
        results: dict[str, ParityModeResult] = {}

        def _end_to_end(mode_name: str, rows: Sequence[RawSpoolTelemetry]) -> tuple[tuple[NormalizedSpool, ...], tuple]:
            cleaned = intake.ingest(rows, cutoff_ts=cutoff_ts).accepted
            spools = DuctilityShiftNormalizer().fit_and_transform(cleaned).spools
            st = AnnealGradientStepper()
            st.stage_micro_batch(spools)
            results[mode_name] = self._finalize_mode(mode_name, spools, reducer.fold_to_states(spools), st)
            return spools, cleaned

        full_spools, full_cleaned = _end_to_end("full", raw_records)

        single_st = AnnealGradientStepper()
        single_maps = [reducer.fold_to_states([s]) for s in full_spools]
        for s in full_spools:
            single_st.stage_micro_batch([s])
        results["single"] = self._finalize_mode("single", full_spools, reducer.merge_state_maps(single_maps), single_st)

        micro_st, micro_maps, step_n = AnnealGradientStepper(), [], max(1, micro_batch_size)
        for i in range(0, len(full_spools), step_n):
            chunk = full_spools[i : i + step_n]
            micro_maps.append(reducer.fold_to_states(chunk))
            micro_st.stage_micro_batch(chunk)
        results["micro"] = self._finalize_mode("micro", full_spools, reducer.merge_state_maps(micro_maps), micro_st)

        shuffled = list(raw_records)
        random.Random(9001).shuffle(shuffled)
        _end_to_end("shuffled", shuffled)

        plan = intake.partition_shards(full_cleaned, num_shards=self._num_shards)
        lookup = {s.canonical_key(): s for s in full_spools}
        shard_st, shard_maps, shard_bufs = AnnealGradientStepper(), [], []
        for sid in sorted(plan.shards):
            s_list = [lookup[r.canonical_key()] for r in plan.shards[sid]]
            if s_list:
                shard_maps.append(reducer.fold_to_states(s_list))
                shard_bufs.append(shard_st.compute_partial_buffer(s_list))
        shard_st.load_merged_buffer(shard_st.merge_buffers(shard_bufs))
        results["sharded"] = self._finalize_mode("sharded", full_spools, reducer.merge_state_maps(shard_maps), shard_st)

        _end_to_end("padded", intake.inject_leader_padding(raw_records, cutoff_ts=cutoff_ts))

        base = results["full"]
        max_w = max(abs(a - b) for res in results.values() for a, b in zip(base.updated_weights, res.updated_weights))
        max_g = max(abs(a - b) for res in results.values() for a, b in zip(base.gradient, res.gradient))
        max_r = max((abs(v - res.bell_risk_weights.get(k, 0.0)) for res in results.values() for k, v in base.bell_risk_weights.items()), default=0.0)
        dig_ok = all(res.aggregate_digest == base.aggregate_digest for res in results.values())
        return ParityAuditReport(dig_ok and max_w == 0.0 and max_g == 0.0 and max_r == 0.0, "full", max_w, max_g, max_r, dig_ok, results)

    def run_fault_replay(self, db_path: str = ":memory:") -> FaultReplayReport:
        """Executes parity, shift invariance, idempotency, retraction, and rollback checks."""
        ts = 1733800000
        sp_a = self.generate_synthetic_spools(16, base_ts=ts, seed=1515)
        sp_b = self.generate_synthetic_spools(8, base_ts=ts, seed=2525, start_index=16)
        parity = self.run_six_mode_parity(sp_a + sp_b, cutoff_ts=ts)
        checks = [FaultCheckOutcome("six_mode_parity", parity.passed, f"digest={parity.digest_match} max_w={parity.max_weight_diff}")]

        intake, reducer = SpoolIntakeService(), BellFurnaceReducer()
        na = DuctilityShiftNormalizer().fit_and_transform(intake.ingest(sp_a, cutoff_ts=ts).accepted)
        ns = DuctilityShiftNormalizer().fit_and_transform(intake.ingest(self.generate_synthetic_spools(16, base_ts=ts, seed=1515, temp_offset=1e7), cutoff_ts=ts).accepted)
        s_diff = max(abs(a.norm_features[0] - b.norm_features[0]) for a, b in zip(na.spools, ns.spools))
        checks.append(FaultCheckOutcome("high_offset_shift_invariance", s_diff <= 1e-12, f"diff={s_diff:.3e}"))

        comb = DuctilityShiftNormalizer().fit_and_transform(intake.ingest(sp_a + sp_b, cutoff_ts=ts).accepted)
        keys_b = {r.canonical_key() for r in sp_b}
        agg_all = reducer.fold(comb.spools)
        agg_ret, _ = reducer.retract_spools(agg_all.bell_states, [s for s in comb.spools if s.canonical_key() in keys_b])
        agg_a = reducer.fold([s for s in comb.spools if s.canonical_key() not in keys_b])
        checks.append(FaultCheckOutcome("late_retraction_exactness", agg_ret.canonical_digest == agg_a.canonical_digest, f"spools={agg_ret.total_spools}"))

        db, norm_svc, stepper, drift = FilamentCheckpointDB(db_path), DuctilityShiftNormalizer(), AnnealGradientStepper(), BrittleDriftGateService()
        try:
            n1 = norm_svc.fit_and_transform(intake.ingest(sp_a, cutoff_ts=ts).accepted, version_id=0)
            agg1 = reducer.fold(n1.spools)
            stepper.stage_micro_batch(n1.spools, version_id=0)
            st1 = stepper.apply_staged_step(version_id=0, next_version=1, aggregate=agg1)
            dr1 = drift.evaluate_aggregate(agg1, version_id=0, next_version=1)
            req1 = CommitRequest("fault-b1", agg1.canonical_digest, agg1.total_spools, json.dumps(agg1.to_dict()), tuple(f"{s.furnace_bell}:{s.spool_id}:{s.pass_seq}" for s in n1.spools), st1.updated_weights, st1.updated_velocity, st1.step_index, dr1.updated_baseline, expected_generation=0)
            r1, r1_rep = db.commit_batch(req1), db.commit_batch(req1)
            conflict_ok = gen_ok = stale_ok = False
            try:
                db.commit_batch(CommitRequest("fault-b1", "mutated", 1, "{}", (), st1.updated_weights, st1.updated_velocity, st1.step_index, dr1.updated_baseline))
            except BatchPayloadConflictError:
                conflict_ok = True
            try:
                db.commit_batch(CommitRequest("fault-stale", "other", 1, "{}", (), st1.updated_weights, st1.updated_velocity, st1.step_index, dr1.updated_baseline, expected_generation=0))
            except GenerationConflictError:
                gen_ok = True
            checks.append(FaultCheckOutcome("idempotent_and_conflict_ledger", (not r1.replayed) and r1_rep.replayed and conflict_ok and gen_ok, f"replayed={r1_rep.replayed} conflict={conflict_ok}"))

            n2 = norm_svc.fit_and_transform(intake.ingest(sp_b, cutoff_ts=ts).accepted, version_id=1)
            stepper.stage_micro_batch(n2.spools, version_id=1)
            rb = db.rollback_to_version(0, expected_generation=r1.generation)
            norm_svc.reset_for_version(rb.restored_version.version_id)
            stepper.rollback_to_version(rb.restored_version.version_id, rb.restored_version.weights, rb.restored_version.velocity, rb.restored_version.step_index)
            drift.reset_to_version(rb.restored_version.version_id, rb.restored_version.drift_baseline, rb.restored_version.thermal_profile)
            try:
                stepper.stage_micro_batch(n2.spools, version_id=1)
            except VersionFenceError:
                stale_ok = True
            rb_ok = rb.restored_version.version_id == 0 and not norm_svc.cached_cohorts and stepper.staged_buffer.spool_count == 0 and drift.active_version == 0 and stale_ok
            checks.append(FaultCheckOutcome("rollback_atomic_fencing", rb_ok, f"v={rb.restored_version.version_id} gen={rb.new_generation}"))
        finally:
            db.close()

        ext = drift.compute_shifted_bell_weights({"bell-A1": 1000.0, "bell-A2": -1000.0, "bell-B1": 999.5})
        checks.append(FaultCheckOutcome("extreme_logit_stability", all(math.isfinite(v) for v in ext.values()) and abs(sum(ext.values()) - 1.0) <= 1e-9, f"sum={sum(ext.values()):.12f}"))
        return FaultReplayReport(all(c.passed for c in checks), parity, tuple(checks))

    def run_benchmark(self, items: int = 360, batches: int = 8, db_path: str = ":memory:") -> BenchMetrics:
        """Measures throughput, P95 batch latency, and tracemalloc peak memory."""
        n_b = max(1, batches)
        per_b = max(1, items // n_b)
        total, ts = per_b * n_b, 1733800000
        already = tracemalloc.is_tracing()
        tracemalloc.reset_peak() if already else tracemalloc.start()
        intake, norm, reducer, stepper, drift, db = SpoolIntakeService(), DuctilityShiftNormalizer(), BellFurnaceReducer(), AnnealGradientStepper(), BrittleDriftGateService(), FilamentCheckpointDB(db_path)
        lats: list[float] = []
        t0 = time.perf_counter()
        try:
            for idx in range(n_b):
                bt0 = time.perf_counter()
                raw = self.generate_synthetic_spools(per_b, base_ts=ts, seed=1515 + idx, start_index=idx * per_b)
                ver, gen = db.get_active_version().version_id, db.get_generation()
                cl = intake.ingest(raw, cutoff_ts=ts)
                no = norm.fit_and_transform(cl.accepted, version_id=ver)
                agg = reducer.fold(no.spools)
                stepper.stage_micro_batch(no.spools, version_id=ver)
                st = stepper.apply_staged_step(version_id=ver, next_version=ver + 1, aggregate=agg)
                dr = drift.evaluate_aggregate(agg, version_id=ver, next_version=ver + 1)
                db.commit_batch(CommitRequest(f"bench-{idx:04d}", cl.payload_digest, agg.total_spools, json.dumps(agg.to_dict()), tuple(f"{s.furnace_bell}:{s.spool_id}:{s.pass_seq}" for s in no.spools), st.updated_weights, st.updated_velocity, st.step_index, dr.updated_baseline, expected_generation=gen))
                lats.append((time.perf_counter() - bt0) * 1000.0)
            elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
            cur_b, peak_b = tracemalloc.get_traced_memory()
            ver, gen = db.get_active_version().version_id, db.get_generation()
        finally:
            db.close()
            if not already:
                tracemalloc.stop()
        s_lat = sorted(lats)
        p95 = s_lat[min(len(s_lat) - 1, int(math.ceil(0.95 * len(s_lat))) - 1)]
        return BenchMetrics(total, n_b, round(elapsed_ms, 3), round(total / (elapsed_ms / 1000.0), 2), round(p95, 3), round(peak_b / 1024.0, 2), round(cur_b / 1024.0, 2), ver, gen)
