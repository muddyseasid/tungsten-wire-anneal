"""Unit tests for wire_parity_bench."""

from __future__ import annotations

import unittest

from tungsten_wire_anneal.wire_parity_bench import WireParityBenchService


class TestWireParityBench(unittest.TestCase):
    def test_six_mode_parity_exact_zero_diff(self) -> None:
        svc = WireParityBenchService(num_shards=4)
        base_ts = 1733800000
        spools = svc.generate_synthetic_spools(count=24, base_ts=base_ts, seed=1515)
        report = svc.run_six_mode_parity(spools, cutoff_ts=base_ts, micro_batch_size=3)
        self.assertTrue(report.passed)
        self.assertTrue(report.digest_match)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(report.max_grad_diff, 0.0)
        self.assertEqual(report.max_risk_diff, 0.0)
        self.assertEqual(
            set(report.mode_results.keys()),
            {"single", "micro", "full", "shuffled", "sharded", "padded"},
        )

    def test_six_mode_parity_under_large_temperature_offset(self) -> None:
        svc = WireParityBenchService(num_shards=4)
        base_ts = 1733800000
        spools = svc.generate_synthetic_spools(
            count=20, base_ts=base_ts, seed=4242, temp_offset=5_000_000.0
        )
        report = svc.run_six_mode_parity(spools, cutoff_ts=base_ts, micro_batch_size=4)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_weight_diff, 0.0)

    def test_fault_replay_suite_all_checks_pass(self) -> None:
        svc = WireParityBenchService(num_shards=4)
        report = svc.run_fault_replay(db_path=":memory:")
        self.assertTrue(report.all_passed)
        names = {c.name for c in report.checks}
        self.assertIn("six_mode_parity", names)
        self.assertIn("high_offset_shift_invariance", names)
        self.assertIn("late_retraction_exactness", names)
        self.assertIn("idempotent_and_conflict_ledger", names)
        self.assertIn("rollback_atomic_fencing", names)
        self.assertIn("extreme_logit_stability", names)

    def test_benchmark_reports_throughput_latency_and_tracemalloc_memory(self) -> None:
        svc = WireParityBenchService(num_shards=4)
        metrics = svc.run_benchmark(items=120, batches=4, db_path=":memory:")
        self.assertEqual(metrics.items, 120)
        self.assertEqual(metrics.batches, 4)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_batch_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertEqual(metrics.active_version, 4)

    def test_synthetic_spool_generation_is_deterministic(self) -> None:
        svc = WireParityBenchService()
        a = svc.generate_synthetic_spools(count=10, seed=1515)
        b = svc.generate_synthetic_spools(count=10, seed=1515)
        self.assertEqual(a, b)

    def test_parity_handles_small_micro_batch_size_one(self) -> None:
        svc = WireParityBenchService(num_shards=2)
        base_ts = 1733800000
        spools = svc.generate_synthetic_spools(count=12, base_ts=base_ts, seed=707)
        report = svc.run_six_mode_parity(spools, cutoff_ts=base_ts, micro_batch_size=1)
        self.assertTrue(report.passed)
        self.assertEqual(report.mode_results["micro"], report.mode_results["single"].__class__(
            mode="micro",
            spool_count=report.mode_results["single"].spool_count,
            aggregate_digest=report.mode_results["single"].aggregate_digest,
            mean_elongation_pct=report.mode_results["single"].mean_elongation_pct,
            updated_weights=report.mode_results["single"].updated_weights,
            gradient=report.mode_results["single"].gradient,
            bell_risk_weights=report.mode_results["single"].bell_risk_weights,
        ))


if __name__ == "__main__":
    unittest.main()
