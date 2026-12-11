"""Unit tests for anneal_grad_step."""

from __future__ import annotations

import unittest

from tungsten_wire_anneal.anneal_grad_step import (
    AnnealGradientStepper,
    GradConfig,
    VersionFenceError,
)
from tungsten_wire_anneal.ductility_shift_norm import DuctilityShiftNormalizer
from tungsten_wire_anneal.swaging_spool_intake import RawSpoolTelemetry, SpoolIntakeService


class TestAnnealGradStep(unittest.TestCase):
    def _make_spools(self, count: int = 12, elong_scale: float = 1.0):
        raws = [
            RawSpoolTelemetry(
                furnace_bell=f"bell-{(i % 2) + 1}",
                spool_id=f"G-{i:03d}",
                pass_seq=i,
                cycle_ts=1000,
                anneal_temp_c=1448.0 + 0.6 * i,
                h2_dewpoint_c=-53.0 + 0.15 * i,
                draw_reduction_pct=17.0 + 0.4 * i,
                spool_tension_n=38.0 + 0.7 * i,
                elongation_pct=(3.2 + 0.18 * i) * elong_scale,
                weight=1.0 + 0.1 * (i % 3),
            )
            for i in range(count)
        ]
        cleaned = SpoolIntakeService().ingest(raws, cutoff_ts=1000).accepted
        return DuctilityShiftNormalizer().fit_and_transform(cleaned).spools

    def test_single_micro_full_gradient_accumulation_parity(self) -> None:
        spools = self._make_spools(12)
        s_full = AnnealGradientStepper()
        s_full.stage_micro_batch(spools)
        res_full = s_full.apply_staged_step()

        s_single = AnnealGradientStepper()
        for sp in spools:
            s_single.stage_micro_batch([sp])
        res_single = s_single.apply_staged_step()

        s_micro = AnnealGradientStepper()
        for idx in range(0, len(spools), 3):
            s_micro.stage_micro_batch(spools[idx : idx + 3])
        res_micro = s_micro.apply_staged_step()

        self.assertEqual(res_full.gradient, res_single.gradient)
        self.assertEqual(res_full.updated_weights, res_single.updated_weights)
        self.assertEqual(res_full.updated_weights, res_micro.updated_weights)

    def test_l2_gradient_norm_clipping_enforced(self) -> None:
        spools = self._make_spools(8, elong_scale=50.0)
        stepper = AnnealGradientStepper(GradConfig(max_grad_norm=1.25))
        stepper.stage_micro_batch(spools)
        res = stepper.apply_staged_step()
        self.assertTrue(res.was_clipped)
        self.assertGreater(res.raw_grad_norm, 1.25)
        self.assertAlmostEqual(res.clipped_grad_norm, 1.25, places=9)

    def test_cosine_learning_rate_monotonically_decays(self) -> None:
        stepper = AnnealGradientStepper(GradConfig(lr_max=0.1, lr_min=0.01, max_steps=10))
        lr_0 = float(stepper.cosine_learning_rate(0))
        lr_5 = float(stepper.cosine_learning_rate(5))
        lr_10 = float(stepper.cosine_learning_rate(10))
        self.assertAlmostEqual(lr_0, 0.1, places=9)
        self.assertAlmostEqual(lr_5, 0.055, places=9)
        self.assertAlmostEqual(lr_10, 0.01, places=9)
        self.assertGreater(lr_0, lr_5)
        self.assertGreater(lr_5, lr_10)

    def test_version_fence_rejects_stale_micro_batch(self) -> None:
        spools = self._make_spools(6)
        stepper = AnnealGradientStepper(initial_version=2)
        with self.assertRaises(VersionFenceError):
            stepper.stage_micro_batch(spools, version_id=1)

    def test_rollback_wipes_uncommitted_staged_buffer_atomically(self) -> None:
        spools = self._make_spools(8)
        stepper = AnnealGradientStepper(initial_version=0)
        ckpt_v0 = stepper.checkpoint()
        stepper.stage_micro_batch(spools[:4], version_id=0)
        res_v1 = stepper.apply_staged_step(version_id=0, next_version=1)
        self.assertNotEqual(res_v1.updated_weights, ckpt_v0.weights)

        # Stage uncommitted data on version 1, then roll back to version 0.
        stepper.stage_micro_batch(spools[4:], version_id=1)
        self.assertEqual(stepper.staged_buffer.spool_count, 4)

        restored = stepper.rollback_to_version(
            target_version=0,
            restored_weights=ckpt_v0.weights,
            restored_velocity=ckpt_v0.velocity,
            restored_step=ckpt_v0.step_index,
        )
        self.assertEqual(restored.version_id, 0)
        self.assertEqual(restored.weights, ckpt_v0.weights)
        self.assertEqual(stepper.staged_buffer.spool_count, 0)
        self.assertEqual(stepper.staged_buffer.grad_sums_dec, ("0", "0", "0", "0", "0"))

    def test_merge_buffers_rejects_mismatched_version(self) -> None:
        spools = self._make_spools(6)
        stepper_a = AnnealGradientStepper(initial_version=0)
        stepper_b = AnnealGradientStepper(initial_version=1)
        buf_a = stepper_a.compute_partial_buffer(spools[:3], version_id=0)
        buf_b = stepper_b.compute_partial_buffer(spools[3:], version_id=1)
        with self.assertRaises(VersionFenceError):
            stepper_a.merge_buffers([buf_a, buf_b])


if __name__ == "__main__":
    unittest.main()
