"""Unit tests for swaging_spool_intake."""

from __future__ import annotations

import unittest

from tungsten_wire_anneal.swaging_spool_intake import (
    IntakeConfig,
    RawSpoolTelemetry,
    SpoolIntakeService,
)


class TestSwagingSpoolIntake(unittest.TestCase):
    def _sample(self, bell: str = "bell-A1", spool: str = "W15-01", seq: int = 1, ts: int = 1000, **kw) -> RawSpoolTelemetry:
        base = dict(
            furnace_bell=bell,
            spool_id=spool,
            pass_seq=seq,
            cycle_ts=ts,
            anneal_temp_c=1450.25,
            h2_dewpoint_c=-52.4,
            draw_reduction_pct=18.2,
            spool_tension_n=40.5,
            elongation_pct=3.9,
            is_leader_wire=False,
            weight=1.0,
        )
        base.update(kw)
        return RawSpoolTelemetry(**base)

    def test_causal_cutoff_rejects_future_cycles(self) -> None:
        svc = SpoolIntakeService()
        rows = [
            self._sample(spool="W-PAST", ts=999),
            self._sample(spool="W-EXACT", ts=1000),
            self._sample(spool="W-FUTURE", ts=1001),
        ]
        res = svc.ingest(rows, cutoff_ts=1000)
        self.assertEqual([r.spool_id for r in res.accepted], ["W-EXACT", "W-PAST"])
        self.assertEqual(res.future_dropped_count, 1)

    def test_leader_wire_and_non_finite_isolation(self) -> None:
        svc = SpoolIntakeService()
        rows = [
            self._sample(spool="W-OK"),
            self._sample(spool="W-LEAD", is_leader_wire=True),
            self._sample(spool="W-NAN", anneal_temp_c=float("nan")),
            self._sample(spool="W-INF", h2_dewpoint_c=float("inf")),
            self._sample(spool="W-NEG-W", weight=0.0),
        ]
        res = svc.ingest(rows, cutoff_ts=1000)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.accepted[0].spool_id, "W-OK")
        self.assertEqual(res.leader_masked_count, 1)
        self.assertEqual(res.non_finite_dropped_count, 3)

    def test_permutation_invariant_canonical_ordering_and_digest(self) -> None:
        svc = SpoolIntakeService()
        rows = [
            self._sample(bell="bell-B2", spool="W-02", seq=2),
            self._sample(bell="bell-A1", spool="W-01", seq=1),
            self._sample(bell="bell-A1", spool="W-01", seq=3),
        ]
        r_fwd = svc.ingest(rows, cutoff_ts=1000)
        r_rev = svc.ingest(list(reversed(rows)), cutoff_ts=1000)
        self.assertEqual(r_fwd.accepted, r_rev.accepted)
        self.assertEqual(r_fwd.payload_digest, r_rev.payload_digest)
        self.assertEqual(
            [r.canonical_key() for r in r_fwd.accepted],
            [("bell-A1", "W-01", 1), ("bell-A1", "W-01", 3), ("bell-B2", "W-02", 2)],
        )

    def test_duplicate_key_dedup_is_order_invariant(self) -> None:
        svc = SpoolIntakeService()
        r1 = self._sample(spool="W-DUP", seq=1, ts=900, elongation_pct=3.5)
        r2 = self._sample(spool="W-DUP", seq=1, ts=950, elongation_pct=4.1)
        out_a = svc.ingest([r1, r2], cutoff_ts=1000)
        out_b = svc.ingest([r2, r1], cutoff_ts=1000)
        self.assertEqual(out_a.accepted, out_b.accepted)
        self.assertEqual(out_a.duplicate_dropped_count, 1)

    def test_deterministic_sharding_partition(self) -> None:
        svc = SpoolIntakeService(IntakeConfig(num_shards=4))
        rows = [
            self._sample(bell=f"bell-{i % 2}", spool=f"W-{i:02d}", seq=i)
            for i in range(12)
        ]
        cleaned = svc.ingest(rows, cutoff_ts=1000).accepted
        plan_a = svc.partition_shards(cleaned, num_shards=4)
        plan_b = svc.partition_shards(list(reversed(cleaned)), num_shards=4)
        self.assertEqual(plan_a.shards, plan_b.shards)
        self.assertEqual(sum(len(v) for v in plan_a.shards.values()), 12)

    def test_padding_injection_preserves_exact_accepted_set(self) -> None:
        svc = SpoolIntakeService()
        clean_raw = [self._sample(spool=f"W-{i}", seq=i) for i in range(6)]
        padded_raw = svc.inject_leader_padding(clean_raw, cutoff_ts=1000)
        res_clean = svc.ingest(clean_raw, cutoff_ts=1000)
        res_padded = svc.ingest(padded_raw, cutoff_ts=1000)
        self.assertEqual(res_clean.accepted, res_padded.accepted)
        self.assertEqual(res_clean.payload_digest, res_padded.payload_digest)
        self.assertGreater(res_padded.leader_masked_count, 0)
        self.assertGreater(res_padded.future_dropped_count, 0)


if __name__ == "__main__":
    unittest.main()
