"""Unit tests for ductility_shift_norm."""

from __future__ import annotations

import math
import unittest

from tungsten_wire_anneal.ductility_shift_norm import DuctilityShiftNormalizer, NormConfig
from tungsten_wire_anneal.swaging_spool_intake import RawSpoolTelemetry, SpoolIntakeService


class TestDuctilityShiftNorm(unittest.TestCase):
    def _build_cleaned(self, temps: list[float], bell: str = "bell-A1"):
        intake = SpoolIntakeService()
        raws = [
            RawSpoolTelemetry(
                furnace_bell=bell,
                spool_id=f"S-{i:02d}",
                pass_seq=i,
                cycle_ts=1000,
                anneal_temp_c=t,
                h2_dewpoint_c=-52.0 + 0.2 * i,
                draw_reduction_pct=18.0 + 0.5 * i,
                spool_tension_n=40.0 + 1.1 * i,
                elongation_pct=3.5 + 0.1 * i,
            )
            for i, t in enumerate(temps)
        ]
        return intake.ingest(raws, cutoff_ts=1000).accepted

    def test_large_offset_shift_invariance(self) -> None:
        base_temps = [1450.001, 1450.002, 1450.004, 1450.007, 1450.011, 1450.016]
        shifted_temps = [t + 10_000_000.0 for t in base_temps]
        norm_a = DuctilityShiftNormalizer().fit_and_transform(self._build_cleaned(base_temps))
        norm_b = DuctilityShiftNormalizer().fit_and_transform(self._build_cleaned(shifted_temps))

        for sa, sb in zip(norm_a.spools, norm_b.spools):
            self.assertAlmostEqual(sa.norm_features[0], sb.norm_features[0], delta=1e-11)

    def test_zero_variance_cohort_safe_guard(self) -> None:
        const_temps = [1450.0] * 6
        cleaned = self._build_cleaned(const_temps)
        out = DuctilityShiftNormalizer().fit_and_transform(cleaned)
        temp_anchor = out.anchor_set.anchors[0]
        self.assertTrue(temp_anchor.zero_variance)
        self.assertEqual(temp_anchor.scale_dec, "1.000000000000")
        for spool in out.spools:
            self.assertEqual(spool.norm_features[0], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in spool.norm_features))

    def test_empty_cohort_returns_neutral_anchors(self) -> None:
        normalizer = DuctilityShiftNormalizer()
        out = normalizer.fit_and_transform([])
        self.assertTrue(out.anchor_set.is_empty)
        self.assertEqual(out.anchor_set.record_count, 0)
        self.assertEqual(len(out.spools), 0)
        self.assertTrue(all(a.zero_variance for a in out.anchor_set.anchors))

    def test_permutation_invariance_of_trimmed_midpoint_anchors(self) -> None:
        cleaned = self._build_cleaned([1445.0, 1448.5, 1450.2, 1452.1, 1455.8, 1499.0])
        out_fwd = DuctilityShiftNormalizer().fit_and_transform(cleaned)
        out_rev = DuctilityShiftNormalizer().fit_and_transform(list(reversed(cleaned)))
        self.assertEqual(out_fwd.anchor_set, out_rev.anchor_set)
        self.assertEqual(out_fwd.spools, out_rev.spools)

    def test_iqr_trimming_resists_single_outlier(self) -> None:
        clean_set = self._build_cleaned([1449.0, 1450.0, 1450.5, 1451.0, 1451.5, 1452.0])
        outlier_set = self._build_cleaned([1449.0, 1450.0, 1450.5, 1451.0, 1451.5, 2200.0])
        a_clean = DuctilityShiftNormalizer(NormConfig(trim_fraction=0.25)).fit_anchors(clean_set)
        a_outlier = DuctilityShiftNormalizer(NormConfig(trim_fraction=0.25)).fit_anchors(outlier_set)
        self.assertEqual(a_clean.anchors[0].midpoint_dec, a_outlier.anchors[0].midpoint_dec)

    def test_reset_for_version_clears_cached_bell_anchors(self) -> None:
        normalizer = DuctilityShiftNormalizer(initial_version=1)
        cleaned = self._build_cleaned([1449.0, 1450.0, 1451.0, 1452.0], bell="bell-A1")
        normalizer.fit_and_transform(cleaned, version_id=2)
        self.assertIn("bell:bell-A1", normalizer.cached_cohorts)
        normalizer.reset_for_version(1)
        self.assertEqual(normalizer.active_version, 1)
        self.assertEqual(normalizer.cached_cohorts, ())


if __name__ == "__main__":
    unittest.main()
