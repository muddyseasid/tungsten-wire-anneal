"""Micro-batch elongation gradient accumulator with momentum, cosine LR, and fencing."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from tungsten_wire_anneal.anneal_grad_step.contracts import (
    GradConfig,
    StagedGradBuffer,
    StepResult,
    VersionFenceError,
    WeightCheckpoint,
)
from tungsten_wire_anneal.bell_furnace_sum.contracts import FurnaceAggregate
from tungsten_wire_anneal.ductility_shift_norm.contracts import NormalizedSpool

PARAM_DIM = 5


class AnnealGradientStepper:
    """Accumulates order-invariant elongation gradients and applies fenced steps."""

    def __init__(
        self,
        config: GradConfig | None = None,
        initial_weights: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0),
        initial_velocity: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0),
        initial_version: int = 0,
        initial_step: int = 0,
    ) -> None:
        self._config = config or GradConfig()
        if len(initial_weights) != PARAM_DIM or len(initial_velocity) != PARAM_DIM:
            raise ValueError("weights and velocity must have length 5 (4 features + bias)")
        self._term_quant = Decimal(self._config.term_quant)
        self._out_quant = Decimal(self._config.output_quant)
        self._active_version = initial_version
        self._step_index = initial_step
        self._weights = tuple(Decimal(repr(float(v))) for v in initial_weights)
        self._velocity = tuple(Decimal(repr(float(v))) for v in initial_velocity)
        self._staged = self._empty_buffer(initial_version)

    def _empty_buffer(self, version_id: int) -> StagedGradBuffer:
        return StagedGradBuffer(version_id, 0, "0", ("0", "0", "0", "0", "0"), "0")

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def staged_buffer(self) -> StagedGradBuffer:
        return self._staged

    def checkpoint(self) -> WeightCheckpoint:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            w = tuple(float(v.quantize(self._out_quant)) for v in self._weights)
            vel = tuple(float(v.quantize(self._out_quant)) for v in self._velocity)
        return WeightCheckpoint(self._active_version, self._step_index, (w[0], w[1], w[2], w[3], w[4]), (vel[0], vel[1], vel[2], vel[3], vel[4]))

    def cosine_learning_rate(self, step_index: int | None = None) -> Decimal:
        """Computes the deterministic cosine-annealed learning rate for a step."""
        idx = self._step_index if step_index is None else step_index
        max_s = max(self._config.max_steps, 1)
        ratio = min(max(idx, 0), max_s) / max_s
        lr = self._config.lr_min + 0.5 * (self._config.lr_max - self._config.lr_min) * (1.0 + math.cos(math.pi * ratio))
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            return Decimal(repr(lr)).quantize(self._out_quant)

    def predict_elongation(self, spool: NormalizedSpool) -> float:
        """Predicts tensile elongation percentage for a single normalized spool."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            pred = self._weights[4] + sum(self._weights[i] * Decimal(spool.norm_features_dec[i]) for i in range(4))
            return float(pred.quantize(self._out_quant))

    def compute_partial_buffer(self, spools: Sequence[NormalizedSpool], version_id: int | None = None) -> StagedGradBuffer:
        """Computes a mergeable exact Decimal gradient buffer for a spool subset."""
        ver = self._active_version if version_id is None else version_id
        if ver != self._active_version:
            raise VersionFenceError(f"Stale gradient version {ver}; active fence is {self._active_version}")
        ordered = sorted(spools, key=lambda s: s.canonical_key())
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            total_w, loss_sum = Decimal("0"), Decimal("0")
            grad_sums = [Decimal("0") for _ in range(PARAM_DIM)]
            for spool in ordered:
                w = Decimal(repr(spool.weight)).quantize(Decimal("1e-8"))
                y = Decimal(repr(spool.elongation_pct)).quantize(Decimal("1e-8"))
                xs = [Decimal(d) for d in spool.norm_features_dec]
                pred = self._weights[4] + sum((self._weights[i] * xs[i] for i in range(4)), Decimal("0"))
                err = (pred - y).quantize(self._term_quant)
                total_w += w
                loss_sum += (Decimal("0.5") * w * err * err).quantize(self._term_quant)
                for i in range(4):
                    grad_sums[i] += (w * err * xs[i]).quantize(self._term_quant)
                grad_sums[4] += (w * err).quantize(self._term_quant)
            return StagedGradBuffer(
                ver, len(ordered), str(total_w),
                (str(grad_sums[0]), str(grad_sums[1]), str(grad_sums[2]), str(grad_sums[3]), str(grad_sums[4])),
                str(loss_sum),
            )

    def merge_buffers(self, buffers: Sequence[StagedGradBuffer]) -> StagedGradBuffer:
        """Associatively merges worker/micro-batch gradient buffers under the active fence."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            cnt, tw, ls = 0, Decimal("0"), Decimal("0")
            gs = [Decimal("0") for _ in range(PARAM_DIM)]
            for buf in buffers:
                if buf.version_id != self._active_version:
                    raise VersionFenceError(f"Cannot merge buffer version {buf.version_id} into {self._active_version}")
                cnt += buf.spool_count
                tw += Decimal(buf.total_weight_dec)
                ls += Decimal(buf.loss_sum_dec)
                for i in range(PARAM_DIM):
                    gs[i] += Decimal(buf.grad_sums_dec[i])
            return StagedGradBuffer(self._active_version, cnt, str(tw), (str(gs[0]), str(gs[1]), str(gs[2]), str(gs[3]), str(gs[4])), str(ls))

    def stage_micro_batch(self, spools: Sequence[NormalizedSpool], version_id: int | None = None) -> StagedGradBuffer:
        """Stages a micro-batch into the internal accumulation buffer."""
        self._staged = self.merge_buffers((self._staged, self.compute_partial_buffer(spools, version_id=version_id)))
        return self._staged

    def load_merged_buffer(self, buffer: StagedGradBuffer) -> StagedGradBuffer:
        """Replaces the active staged buffer with a pre-merged worker buffer."""
        if buffer.version_id != self._active_version:
            raise VersionFenceError(f"Merged buffer version {buffer.version_id} mismatches fence {self._active_version}")
        self._staged = buffer
        return self._staged

    def apply_staged_step(
        self,
        version_id: int | None = None,
        next_version: int | None = None,
        aggregate: FurnaceAggregate | None = None,
    ) -> StepResult:
        """Applies L2-clipped momentum + cosine-decay update from staged gradients."""
        ver = self._active_version if version_id is None else version_id
        if ver != self._active_version:
            raise VersionFenceError(f"Step rejected for version {ver}; active fence is {self._active_version}")
        if aggregate is not None and aggregate.total_spools == 0 and self._staged.spool_count == 0:
            raise ValueError("Cannot apply gradient step on empty staged buffer")
        lr_dec = self.cosine_learning_rate(self._step_index)
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            total_w = Decimal(self._staged.total_weight_dec)
            if self._staged.spool_count == 0 or total_w <= Decimal("0"):
                ckpt = self.checkpoint()
                return StepResult(self._active_version, self._step_index, float(lr_dec), 0.0, 0.0, 0.0, False, (0.0, 0.0, 0.0, 0.0, 0.0), ckpt.weights, ckpt.velocity, 0)

            decay = Decimal(repr(self._config.l2_decay))
            raw_g = [(Decimal(self._staged.grad_sums_dec[i]) / total_w) + (decay * self._weights[i] if i < 4 else Decimal("0")) for i in range(PARAM_DIM)]
            norm_sq = sum((g * g for g in raw_g), Decimal("0"))
            raw_norm = norm_sq.sqrt() if norm_sq > Decimal("0") else Decimal("0")
            max_norm = Decimal(repr(self._config.max_grad_norm))
            was_clipped = raw_norm > max_norm and raw_norm > Decimal("0")
            clipped_g = [g * (max_norm / raw_norm) for g in raw_g] if was_clipped else raw_g
            clipped_norm = max_norm if was_clipped else raw_norm

            mom = Decimal(repr(self._config.momentum))
            new_vel = [(mom * self._velocity[i] + clipped_g[i]).quantize(self._out_quant) for i in range(PARAM_DIM)]
            new_w = [(self._weights[i] - lr_dec * new_vel[i]).quantize(self._out_quant) for i in range(PARAM_DIM)]
            mean_loss = (Decimal(self._staged.loss_sum_dec) / total_w).quantize(self._out_quant)
            spools_used = self._staged.spool_count

            self._velocity, self._weights = tuple(new_vel), tuple(new_w)
            self._step_index += 1
            if next_version is not None:
                self._active_version = next_version
            self._staged = self._empty_buffer(self._active_version)
            g_out = tuple(float(g.quantize(self._out_quant)) for g in clipped_g)
            w_out = tuple(float(w) for w in self._weights)
            v_out = tuple(float(v) for v in self._velocity)

        return StepResult(
            self._active_version, self._step_index, float(lr_dec), float(mean_loss),
            float(raw_norm.quantize(self._out_quant)), float(clipped_norm.quantize(self._out_quant)), was_clipped,
            (g_out[0], g_out[1], g_out[2], g_out[3], g_out[4]),
            (w_out[0], w_out[1], w_out[2], w_out[3], w_out[4]),
            (v_out[0], v_out[1], v_out[2], v_out[3], v_out[4]),
            spools_used,
        )

    def rollback_to_version(
        self,
        target_version: int,
        restored_weights: tuple[float, ...],
        restored_velocity: tuple[float, ...],
        restored_step: int,
    ) -> WeightCheckpoint:
        """Atomically wipes staged micro-batch buffers and restores optimizer state."""
        if len(restored_weights) != PARAM_DIM or len(restored_velocity) != PARAM_DIM:
            raise ValueError("Restored weights and velocity must have length 5")
        self._active_version = target_version
        self._step_index = int(restored_step)
        self._weights = tuple(Decimal(repr(float(v))) for v in restored_weights)
        self._velocity = tuple(Decimal(repr(float(v))) for v in restored_velocity)
        self._staged = self._empty_buffer(target_version)
        return self.checkpoint()
