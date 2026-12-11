"""Compensated extended-precision decimal folding for bell-furnace spool cohorts."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
from typing import Sequence

from tungsten_wire_anneal.bell_furnace_sum.contracts import (
    BellFoldState,
    BellSummary,
    CompensatedSlot,
    FoldConfig,
    FurnaceAggregate,
    RetractionDelta,
)
from tungsten_wire_anneal.ductility_shift_norm.contracts import NormalizedSpool


class BellFurnaceReducer:
    """Performs order-invariant compensated Decimal(prec=30) folding and retraction."""

    def __init__(self, config: FoldConfig | None = None) -> None:
        self._config = config or FoldConfig()
        self._term_quant = Decimal(self._config.term_quant)
        self._out_quant = Decimal(self._config.output_quant)

    @property
    def config(self) -> FoldConfig:
        return self._config

    def _add_slot(self, slot: CompensatedSlot, term: Decimal) -> CompensatedSlot:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            total, comp = Decimal(slot.total_dec), Decimal(slot.comp_dec)
            q_term = term.quantize(self._term_quant)
            cand = total + q_term
            comp += ((total - cand) + q_term) if abs(total) >= abs(q_term) else ((q_term - cand) + total)
            return CompensatedSlot(total_dec=str(cand), comp_dec=str(comp))

    def _merge_slots(self, left: CompensatedSlot, right: CompensatedSlot) -> CompensatedSlot:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            return self._add_slot(left, Decimal(right.total_dec) + Decimal(right.comp_dec))

    def _slot_value(self, slot: CompensatedSlot) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            return Decimal(slot.total_dec) + Decimal(slot.comp_dec)

    def empty_bell_state(self, furnace_bell: str) -> BellFoldState:
        z = CompensatedSlot()
        z4 = (z, z, z, z)
        return BellFoldState(furnace_bell, 0, z, z4, z4, z, z, z, z, z4)

    def _accumulate_one(self, state: BellFoldState, spool: NormalizedSpool, sign: int = 1) -> BellFoldState:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            w = Decimal(repr(spool.weight)).quantize(Decimal("1e-8")) * Decimal(sign)
            y = Decimal(repr(spool.elongation_pct)).quantize(Decimal("1e-8"))
            raw_t = Decimal(repr(spool.raw_features[0])).quantize(Decimal("1e-8"))
            raw_d = Decimal(repr(spool.raw_features[1])).quantize(Decimal("1e-8"))
            xs = tuple(Decimal(d) for d in spool.norm_features_dec)
            nf = tuple(self._add_slot(state.feat_sums[i], w * xs[i]) for i in range(4))
            nf2 = tuple(self._add_slot(state.feat_sq_sums[i], w * xs[i] * xs[i]) for i in range(4))
            ncr = tuple(self._add_slot(state.cross_sums[i], w * xs[i] * y) for i in range(4))
            return BellFoldState(
                furnace_bell=state.furnace_bell,
                count=state.count + sign,
                weight_sum=self._add_slot(state.weight_sum, w),
                feat_sums=(nf[0], nf[1], nf[2], nf[3]),
                feat_sq_sums=(nf2[0], nf2[1], nf2[2], nf2[3]),
                raw_temp_sum=self._add_slot(state.raw_temp_sum, w * raw_t),
                raw_dewpoint_sum=self._add_slot(state.raw_dewpoint_sum, w * raw_d),
                elong_sum=self._add_slot(state.elong_sum, w * y),
                elong_sq_sum=self._add_slot(state.elong_sq_sum, w * y * y),
                cross_sums=(ncr[0], ncr[1], ncr[2], ncr[3]),
            )

    def fold_to_states(self, spools: Sequence[NormalizedSpool]) -> dict[str, BellFoldState]:
        """Folds normalized spools into canonical per-bell compensated states."""
        states: dict[str, BellFoldState] = {}
        for spool in sorted(spools, key=lambda s: s.canonical_key()):
            bell = spool.furnace_bell
            states[bell] = self._accumulate_one(states.get(bell) or self.empty_bell_state(bell), spool, 1)
        return dict(sorted(states.items()))

    def merge_bell_state(self, left: BellFoldState, right: BellFoldState) -> BellFoldState:
        """Associatively and commutatively merges two fold states for the same bell."""
        nf = tuple(self._merge_slots(left.feat_sums[i], right.feat_sums[i]) for i in range(4))
        nf2 = tuple(self._merge_slots(left.feat_sq_sums[i], right.feat_sq_sums[i]) for i in range(4))
        ncr = tuple(self._merge_slots(left.cross_sums[i], right.cross_sums[i]) for i in range(4))
        return BellFoldState(
            furnace_bell=left.furnace_bell,
            count=left.count + right.count,
            weight_sum=self._merge_slots(left.weight_sum, right.weight_sum),
            feat_sums=(nf[0], nf[1], nf[2], nf[3]),
            feat_sq_sums=(nf2[0], nf2[1], nf2[2], nf2[3]),
            raw_temp_sum=self._merge_slots(left.raw_temp_sum, right.raw_temp_sum),
            raw_dewpoint_sum=self._merge_slots(left.raw_dewpoint_sum, right.raw_dewpoint_sum),
            elong_sum=self._merge_slots(left.elong_sum, right.elong_sum),
            elong_sq_sum=self._merge_slots(left.elong_sq_sum, right.elong_sq_sum),
            cross_sums=(ncr[0], ncr[1], ncr[2], ncr[3]),
        )

    def merge_state_maps(self, maps: Sequence[dict[str, BellFoldState]]) -> dict[str, BellFoldState]:
        """Merges multiple partial shard/micro-batch state maps into one."""
        merged: dict[str, BellFoldState] = {}
        for bell in sorted({b for part in maps for b in part}):
            acc = self.empty_bell_state(bell)
            for part in maps:
                if bell in part:
                    acc = self.merge_bell_state(acc, part[bell])
            if acc.count > 0:
                merged[bell] = acc
        return merged

    def summarize_state(self, state: BellFoldState) -> BellSummary:
        """Converts an exact compensated state into a deterministic BellSummary."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            tw = self._slot_value(state.weight_sum)
            if state.count <= 0 or tw <= Decimal("0"):
                return BellSummary(state.furnace_bell, 0, 0.0, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 0.0))
            mx = [self._slot_value(state.feat_sums[i]) / tw for i in range(4)]
            rx = [max(Decimal("0"), self._slot_value(state.feat_sq_sums[i]) / tw).sqrt() for i in range(4)]
            mt = self._slot_value(state.raw_temp_sum) / tw
            md = self._slot_value(state.raw_dewpoint_sum) / tw
            my = self._slot_value(state.elong_sum) / tw
            vy = max(Decimal("0"), (self._slot_value(state.elong_sq_sum) / tw) - (my * my))
            cov = [(self._slot_value(state.cross_sums[i]) / tw) - (mx[i] * my) for i in range(4)]
            q = self._out_quant
            return BellSummary(
                furnace_bell=state.furnace_bell,
                spool_count=state.count,
                total_weight=float(tw.quantize(q)),
                mean_norm_features=tuple(float(v.quantize(q)) for v in mx),
                rms_norm_features=tuple(float(v.quantize(q)) for v in rx),
                mean_temp_c=float(mt.quantize(q)),
                mean_dewpoint_c=float(md.quantize(q)),
                mean_elongation_pct=float(my.quantize(q)),
                elongation_std=float(vy.sqrt().quantize(q)),
                feature_target_cov=tuple(float(v.quantize(q)) for v in cov),
            )

    def finalize_states(self, states: dict[str, BellFoldState]) -> FurnaceAggregate:
        """Builds a FurnaceAggregate from merged per-bell states."""
        sorted_states = dict(sorted(states.items()))
        bell_summaries: dict[str, BellSummary] = {}
        global_acc = self.empty_bell_state("__global__")
        for bell, st in sorted_states.items():
            if st.count > 0:
                bell_summaries[bell] = self.summarize_state(st)
                global_acc = self.merge_bell_state(global_acc, st)
        gs = self.summarize_state(global_acc)
        payload = {"global": gs.to_dict(), "bells": {b: bell_summaries[b].to_dict() for b in sorted(bell_summaries)}}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        return FurnaceAggregate(gs.spool_count, gs.total_weight, gs, bell_summaries, sorted_states, digest)

    def fold(self, spools: Sequence[NormalizedSpool]) -> FurnaceAggregate:
        """One-shot canonical fold from normalized spools to FurnaceAggregate."""
        return self.finalize_states(self.fold_to_states(spools))

    def retract_spools(
        self,
        current_states: dict[str, BellFoldState],
        retracted_spools: Sequence[NormalizedSpool],
    ) -> tuple[FurnaceAggregate, RetractionDelta]:
        """Subtracts exact Decimal contributions of late-retracted spools."""
        updated = dict(current_states)
        delta_acc = self.empty_bell_state("__retracted__")
        affected: set[str] = set()
        for spool in sorted(retracted_spools, key=lambda s: s.canonical_key()):
            bell = spool.furnace_bell
            if bell in updated:
                updated[bell] = self._accumulate_one(updated[bell], spool, sign=-1)
                if updated[bell].count <= 0:
                    del updated[bell]
                affected.add(bell)
            delta_acc = self._accumulate_one(delta_acc, spool, sign=1)

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            q = self._out_quant
            df = tuple(float(self._slot_value(delta_acc.feat_sums[i]).quantize(q)) for i in range(4))
            delta = RetractionDelta(
                retracted_count=delta_acc.count,
                retracted_weight=float(self._slot_value(delta_acc.weight_sum).quantize(q)),
                delta_elongation_sum=float(self._slot_value(delta_acc.elong_sum).quantize(q)),
                delta_feature_sums=(df[0], df[1], df[2], df[3]),
                affected_bells=tuple(sorted(affected)),
            )
        return self.finalize_states(updated), delta
