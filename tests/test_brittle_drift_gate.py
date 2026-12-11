"""Unit tests for brittle_drift_gate."""

from __future__ import annotations

import math
import unittest

from tungsten_wire_anneal.bell_furnace_sum import BellFurnaceReducer
from tungsten_wire_anneal.brittle_drift_gate import (
    BrittleDriftGateService,
    DriftConfig,
    ThermalFenceError,
)
from tungsten_wire_anneal.ductility_shift_norm import DuctilityShiftNormalizer
from tungsten_wire_anneal.swaging_spool_intake import RawSpoolTelemetry, SpoolIntakeService


class TestBrittleDriftGate(unittest.TestCase):
    def _build_aggregate(self, bad_dewpoint: float = -52.0, elong_shift: float = 0.0):
        raws = []
        for idx in range(12):
            bell = "bell-A1" if idx < 6 else "bell-B2"
            dew = bad_dewpoint if bell == "bell-B2" else -53.0
            raws.append(
                RawSpoolTelemetry(
                    furnace_bell=bell,
                    spool_id=f"D-{idx:02d}",
                    pass_seq=idx,
                    cycle_ts=1000,
                    anneal_temp_c=1450.0 + 0.5 * (idx % 6),
                    h2_dewpoint_c=dew,
                    draw_reduction_pct=18.0 + 0.3 * (idx % 6),
                    spool_tension_n=40.0 + 0.5 * (idx % 6),
                    elongation_pct=3.8 + elong_shift + 0.05 * (idx % 6),
                )
            )
        cleaned = SpoolIntakeService().ingest(raws, cutoff_ts=1000).accepted
        norm_out = DuctilityShiftNormalizer().fit_and_transform(cleaned)
        return BellFurnaceReducer().fold(norm_out.spools), norm_out.spools

    def test_extreme_logits_shifted_normalization_no_overflow_or_underflow(self) -> None:
        gate = BrittleDriftGateService()
        weights = gate.compute_shifted_bell_weights(
            {"bell-A1": 1000.0, "bell-A2": 999.0, "bell-B1": -1000.0}
        )
        self.assertTrue(all(math.isfinite(w) for w in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)
        self.assertGreater(weights["bell-A1"], weights["bell-A2"])
        self.assertEqual(weights["bell-B1"], 0.0)

    def test_all_negative_extreme_logits_remain_valid_distribution(self) -> None:
        gate = BrittleDriftGateService()
        weights = gate.compute_shifted_bell_weights(
            {"bell-A1": -950.0, "bell-A2": -950.0, "bell-B1": -951.0}
        )
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)

    def test_dewpoint_excursion_quarantines_brittle_bell_and_protects_baseline(self) -> None:
        gate = BrittleDriftGateService(DriftConfig(dewpoint_alarm_c=-35.0))
        agg_ok, _ = self._build_aggregate(bad_dewpoint=-52.0)
        dec_ok = gate.evaluate_aggregate(agg_ok, version_id=0, next_version=1)
        self.assertEqual(dec_ok.quarantined_bells, ())
        baseline_b2 = dec_ok.updated_baseline["bell-B2"]

        agg_bad, spools_bad = self._build_aggregate(bad_dewpoint=-20.0, elong_shift=-2.0)
        dec_bad = gate.evaluate_aggregate(agg_bad, version_id=1, next_version=2)
        self.assertIn("bell-B2", dec_bad.quarantined_bells)
        self.assertTrue(dec_bad.alert_triggered)
        self.assertEqual(dec_bad.updated_baseline["bell-B2"], baseline_b2)
        healthy = gate.filter_healthy_spools(spools_bad, dec_bad)
        self.assertTrue(all(s.furnace_bell != "bell-B2" for s in healthy))

    def test_version_fence_rejects_mismatched_thermal_version(self) -> None:
        gate = BrittleDriftGateService(initial_version=3)
        agg, _ = self._build_aggregate()
        with self.assertRaises(ThermalFenceError):
            gate.evaluate_aggregate(agg, version_id=2)

    def test_reset_to_version_clears_quarantines_and_restores_baseline(self) -> None:
        gate = BrittleDriftGateService(DriftConfig(dewpoint_alarm_c=-35.0))
        agg_ok, _ = self._build_aggregate(bad_dewpoint=-52.0)
        dec1 = gate.evaluate_aggregate(agg_ok, version_id=0, next_version=1)
        agg_bad, _ = self._build_aggregate(bad_dewpoint=-18.0)
        gate.evaluate_aggregate(agg_bad, version_id=1, next_version=2)
        self.assertIn("bell-B2", gate.snapshot().quarantined_bells)

        snap = gate.reset_to_version(1, dec1.updated_baseline, "bell-h2-1450c")
        self.assertEqual(snap.active_version, 1)
        self.assertEqual(snap.quarantined_bells, ())
        self.assertEqual(snap.baseline_by_bell, dec1.updated_baseline)

    def test_empty_aggregate_evaluates_safely(self) -> None:
        gate = BrittleDriftGateService()
        empty_agg = BellFurnaceReducer().fold([])
        dec = gate.evaluate_aggregate(empty_agg, version_id=0, next_version=1)
        self.assertEqual(dec.drift_score, 0.0)
        self.assertFalse(dec.alert_triggered)
        self.assertEqual(dec.bell_scores, {})


if __name__ == "__main__":
    unittest.main()
