"""Unit tests for spool-level brittle quarantine and sparse-sample protection."""

from __future__ import annotations

import unittest

from tungsten_wire_anneal.bell_furnace_sum import BellFurnaceReducer
from tungsten_wire_anneal.brittle_drift_gate import (
    BrittleDriftGateService,
    DriftConfig,
)
from tungsten_wire_anneal.ductility_shift_norm import DuctilityShiftNormalizer
from tungsten_wire_anneal.swaging_spool_intake import RawSpoolTelemetry, SpoolIntakeService


class TestSpoolLevelQuarantine(unittest.TestCase):
    def _cohort_with_brittle_spool(self) -> tuple:
        # Eight spools share one healthy bell; one spool suffers an elongation collapse.
        raws = []
        for idx in range(8):
            elong = 3.8 + 0.05 * idx
            if idx == 5:
                elong = 0.4  # severe brittle fracture outlier
            raws.append(
                RawSpoolTelemetry(
                    furnace_bell="bell-A1",
                    spool_id=f"BR-{idx:02d}",
                    pass_seq=idx,
                    cycle_ts=1000,
                    anneal_temp_c=1450.0 + 0.2 * idx,
                    h2_dewpoint_c=-52.0 + 0.1 * idx,
                    draw_reduction_pct=18.0 + 0.2 * idx,
                    spool_tension_n=40.0 + 0.3 * idx,
                    elongation_pct=elong,
                )
            )
        cleaned = SpoolIntakeService().ingest(raws, cutoff_ts=1000).accepted
        norm_out = DuctilityShiftNormalizer().fit_and_transform(cleaned)
        agg = BellFurnaceReducer().fold(norm_out.spools)
        return agg, norm_out.spools

    def test_individual_brittle_spool_quarantined_without_bell_quarantine(self) -> None:
        gate = BrittleDriftGateService(DriftConfig(dewpoint_alarm_c=-35.0))
        agg, spools = self._cohort_with_brittle_spool()
        decision = gate.evaluate_aggregate(agg, version_id=0)
        self.assertEqual(decision.quarantined_bells, ())
        decision, healthy = gate.apply_spool_screening(spools, decision)
        self.assertEqual(decision.quarantined_spool_count, 1)
        quarantined = decision.quarantined_spools[0]
        self.assertEqual(quarantined.spool_id, "BR-05")
        self.assertEqual(quarantined.reason, "brittle_elongation_collapse")
        self.assertLessEqual(quarantined.z_elongation, -2.5)
        self.assertEqual(decision.healthy_spool_count, 7)
        self.assertNotIn(("bell-A1", "BR-05", 5), {s.canonical_key() for s in healthy})
        # Healthy companions on the same bell are still released for delivery.
        self.assertIn(("bell-A1", "BR-00", 0), {s.canonical_key() for s in healthy})

    def test_filter_healthy_spools_excludes_flagged_spool_keys(self) -> None:
        gate = BrittleDriftGateService()
        agg, spools = self._cohort_with_brittle_spool()
        decision = gate.evaluate_aggregate(agg, version_id=0)
        decision, healthy_screened = gate.apply_spool_screening(spools, decision)
        filtered = gate.filter_healthy_spools(spools, decision)
        self.assertEqual(
            {s.canonical_key() for s in filtered},
            {s.canonical_key() for s in healthy_screened},
        )

    def test_dewpoint_spike_on_single_spool_is_locally_quarantined(self) -> None:
        raws = []
        for idx in range(8):
            dew = -52.0
            elong = 3.8 + 0.04 * idx
            if idx == 3:
                dew = -20.0  # local atmosphere excursion on one spool
                elong = 3.8 + 0.04 * idx  # elongation stays on-trend: dewpoint rule, not elongation
            raws.append(
                RawSpoolTelemetry(
                    furnace_bell="bell-B1",
                    spool_id=f"DW-{idx:02d}",
                    pass_seq=idx,
                    cycle_ts=1000,
                    anneal_temp_c=1450.0 + 0.1 * idx,
                    h2_dewpoint_c=dew,
                    draw_reduction_pct=18.0 + 0.2 * idx,
                    spool_tension_n=40.0 + 0.2 * idx,
                    elongation_pct=elong,
                )
            )
        cleaned = SpoolIntakeService().ingest(raws, cutoff_ts=1000).accepted
        norm_out = DuctilityShiftNormalizer().fit_and_transform(cleaned)
        agg = BellFurnaceReducer().fold(norm_out.spools)
        gate = BrittleDriftGateService(DriftConfig(dewpoint_alarm_c=-35.0))
        decision = gate.evaluate_aggregate(agg, version_id=0)
        # Bell mean dewpoint stays below alarm: only spool-level quarantine fires.
        self.assertEqual(decision.quarantined_bells, ())
        decision, healthy = gate.apply_spool_screening(norm_out.spools, decision)
        self.assertEqual(decision.quarantined_spools[0].reason, "local_dewpoint_excursion")
        self.assertEqual(decision.healthy_spool_count, 7)

    def test_sparse_sample_guard_blocks_when_too_few_healthy_spools(self) -> None:
        gate = BrittleDriftGateService(DriftConfig(min_healthy_spools=8))
        agg, spools = self._cohort_with_brittle_spool()
        decision = gate.evaluate_aggregate(agg, version_id=0)
        decision, _ = gate.apply_spool_screening(spools, decision)
        self.assertTrue(decision.sparse_sample_guard_triggered)
        self.assertEqual(decision.healthy_spool_count, 7)

    def test_quarantine_keys_cleared_on_version_reset(self) -> None:
        gate = BrittleDriftGateService()
        agg, spools = self._cohort_with_brittle_spool()
        decision = gate.evaluate_aggregate(agg, version_id=0)
        gate.apply_spool_screening(spools, decision)
        self.assertEqual(len(gate.quarantined_spool_keys), 1)
        gate.reset_to_version(0, {}, "bell-h2-1450c")
        self.assertEqual(gate.quarantined_spool_keys, frozenset())
        gate.restore_quarantined_spool_keys((("bell-A1", "BR-05", 5),))
        self.assertIn(("bell-A1", "BR-05", 5), gate.quarantined_spool_keys)

    def test_zero_variance_cohort_does_not_false_positive(self) -> None:
        raws = [
            RawSpoolTelemetry(
                furnace_bell="bell-C1", spool_id=f"ZV-{i:02d}", pass_seq=i, cycle_ts=1000,
                anneal_temp_c=1450.0, h2_dewpoint_c=-52.0, draw_reduction_pct=18.0,
                spool_tension_n=40.0, elongation_pct=3.8,
            )
            for i in range(6)
        ]
        cleaned = SpoolIntakeService().ingest(raws, cutoff_ts=1000).accepted
        norm_out = DuctilityShiftNormalizer().fit_and_transform(cleaned)
        agg = BellFurnaceReducer().fold(norm_out.spools)
        gate = BrittleDriftGateService()
        decision = gate.evaluate_aggregate(agg, version_id=0)
        decision, healthy = gate.apply_spool_screening(norm_out.spools, decision)
        self.assertEqual(decision.quarantined_spool_count, 0)
        self.assertEqual(len(healthy), 6)


if __name__ == "__main__":
    unittest.main()
