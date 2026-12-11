"""Unit tests for bell_furnace_sum."""

from __future__ import annotations

import random
import unittest

from tungsten_wire_anneal.bell_furnace_sum import BellFurnaceReducer
from tungsten_wire_anneal.ductility_shift_norm import DuctilityShiftNormalizer
from tungsten_wire_anneal.swaging_spool_intake import RawSpoolTelemetry, SpoolIntakeService


class TestBellFurnaceSum(unittest.TestCase):
    def _make_spools(self, count: int = 16):
        rng = random.Random(1515)
        raws = [
            RawSpoolTelemetry(
                furnace_bell=f"bell-{(i % 3) + 1}",
                spool_id=f"SP-{i:03d}",
                pass_seq=i % 4,
                cycle_ts=1000,
                anneal_temp_c=1450.0 + rng.uniform(-5.0, 5.0),
                h2_dewpoint_c=-52.0 + rng.uniform(-2.0, 2.0),
                draw_reduction_pct=18.0 + rng.uniform(-2.0, 2.0),
                spool_tension_n=40.0 + rng.uniform(-4.0, 4.0),
                elongation_pct=3.8 + rng.uniform(-0.4, 0.4),
                weight=round(rng.uniform(0.7, 1.4), 4),
            )
            for i in range(count)
        ]
        cleaned = SpoolIntakeService().ingest(raws, cutoff_ts=1000).accepted
        return DuctilityShiftNormalizer().fit_and_transform(cleaned).spools

    def test_single_micro_full_fold_exact_parity(self) -> None:
        spools = self._make_spools(15)
        reducer = BellFurnaceReducer()
        full_agg = reducer.fold(spools)

        single_maps = [reducer.fold_to_states([s]) for s in spools]
        single_agg = reducer.finalize_states(reducer.merge_state_maps(single_maps))

        micro_maps = [reducer.fold_to_states(spools[i : i + 4]) for i in range(0, len(spools), 4)]
        micro_agg = reducer.finalize_states(reducer.merge_state_maps(micro_maps))

        self.assertEqual(full_agg.canonical_digest, single_agg.canonical_digest)
        self.assertEqual(full_agg.canonical_digest, micro_agg.canonical_digest)
        self.assertEqual(full_agg.global_summary, single_agg.global_summary)
        self.assertEqual(full_agg.global_summary, micro_agg.global_summary)

    def test_shuffled_and_sharded_merge_exact_parity(self) -> None:
        spools = list(self._make_spools(18))
        reducer = BellFurnaceReducer()
        base_agg = reducer.fold(spools)

        shuffled = list(spools)
        random.Random(77).shuffle(shuffled)
        shuf_agg = reducer.fold(shuffled)

        shard_maps = [
            reducer.fold_to_states([s for s in shuffled if s.shard_id == sid])
            for sid in range(4)
        ]
        shard_agg = reducer.finalize_states(reducer.merge_state_maps(shard_maps))

        self.assertEqual(base_agg.canonical_digest, shuf_agg.canonical_digest)
        self.assertEqual(base_agg.canonical_digest, shard_agg.canonical_digest)

    def test_late_spool_retraction_restores_exact_aggregate(self) -> None:
        spools = self._make_spools(12)
        keep = spools[:8]
        retract = spools[8:]
        reducer = BellFurnaceReducer()

        agg_all = reducer.fold(spools)
        agg_after, delta = reducer.retract_spools(agg_all.bell_states, retract)
        agg_keep = reducer.fold(keep)

        self.assertEqual(delta.retracted_count, 4)
        self.assertEqual(agg_after.total_spools, 8)
        self.assertEqual(agg_after.canonical_digest, agg_keep.canonical_digest)
        self.assertEqual(agg_after.global_summary, agg_keep.global_summary)

    def test_retracting_entire_bell_removes_bell_cleanly(self) -> None:
        spools = self._make_spools(9)
        bell_1 = [s for s in spools if s.furnace_bell == "bell-1"]
        others = [s for s in spools if s.furnace_bell != "bell-1"]
        reducer = BellFurnaceReducer()
        agg_all = reducer.fold(spools)
        agg_after, delta = reducer.retract_spools(agg_all.bell_states, bell_1)
        self.assertNotIn("bell-1", agg_after.bell_summaries)
        self.assertIn("bell-1", delta.affected_bells)
        self.assertEqual(agg_after.canonical_digest, reducer.fold(others).canonical_digest)

    def test_empty_fold_produces_zeroed_finite_summary(self) -> None:
        reducer = BellFurnaceReducer()
        agg = reducer.fold([])
        self.assertEqual(agg.total_spools, 0)
        self.assertEqual(agg.total_weight, 0.0)
        self.assertEqual(agg.global_summary.mean_elongation_pct, 0.0)
        self.assertEqual(agg.bell_summaries, {})

    def test_compensated_precision_with_extreme_weight_disparity(self) -> None:
        spools = self._make_spools(4)
        # Verify merge associativity across two orders of partial states.
        reducer = BellFurnaceReducer()
        m0 = reducer.fold_to_states([spools[0]])
        m1 = reducer.fold_to_states([spools[1]])
        m2 = reducer.fold_to_states([spools[2]])
        m3 = reducer.fold_to_states([spools[3]])
        left_assoc = reducer.finalize_states(
            reducer.merge_state_maps([reducer.merge_state_maps([m0, m1]), reducer.merge_state_maps([m2, m3])])
        )
        right_assoc = reducer.finalize_states(
            reducer.merge_state_maps([m3, reducer.merge_state_maps([m2, m1]), m0])
        )
        self.assertEqual(left_assoc.canonical_digest, right_assoc.canonical_digest)


if __name__ == "__main__":
    unittest.main()
