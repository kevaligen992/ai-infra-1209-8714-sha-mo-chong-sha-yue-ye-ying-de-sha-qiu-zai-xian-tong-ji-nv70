import math
from typing import Sequence

from dune_camp_rank.convoy_ctx_prep.contracts import PreparedCampSlice

from .contracts import (
    DEFAULT_Z_CLIP,
    ZERO_VARIANCE_EPSILON,
    NormalizedCampFeatures,
    TerrainMetricStats,
    WelfordNormalizationBatch,
    WelfordSnapshot,
)


class WelfordChannelAccumulator:
    """Single-pass Welford online mean & variance estimator avoiding cancellation."""

    def __init__(self, metric_name: str, variance_eps: float = ZERO_VARIANCE_EPSILON) -> None:
        self.metric_name = metric_name
        self.variance_eps = variance_eps
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_val: float | None = None
        self.max_val: float | None = None
        self.skipped_non_finite = 0

    def update(self, value: float | None) -> bool:
        if value is None or not math.isfinite(value):
            self.skipped_non_finite += 1
            return False
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2
        if self.min_val is None or value < self.min_val:
            self.min_val = value
        if self.max_val is None or value > self.max_val:
            self.max_val = value
        return True

    def snapshot(self) -> WelfordSnapshot:
        return WelfordSnapshot(
            metric_name=self.metric_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            min_val=self.min_val,
            max_val=self.max_val,
        )

    @classmethod
    def merge_snapshots(
        cls,
        left: WelfordSnapshot,
        right: WelfordSnapshot,
        variance_eps: float = ZERO_VARIANCE_EPSILON,
    ) -> "WelfordChannelAccumulator":
        if left.metric_name != right.metric_name:
            raise ValueError(f"Cannot merge distinct metrics: {left.metric_name} vs {right.metric_name}")
        acc = cls(left.metric_name, variance_eps=variance_eps)
        if left.count == 0 and right.count == 0:
            return acc
        if left.count == 0:
            acc.count, acc.mean, acc.m2 = right.count, right.mean, right.m2
            acc.min_val, acc.max_val = right.min_val, right.max_val
            return acc
        if right.count == 0:
            acc.count, acc.mean, acc.m2 = left.count, left.mean, left.m2
            acc.min_val, acc.max_val = left.min_val, left.max_val
            return acc

        total = left.count + right.count
        delta = right.mean - left.mean
        acc.count = total
        acc.mean = left.mean + delta * (right.count / total)
        acc.m2 = left.m2 + right.m2 + (delta * delta) * (left.count * right.count / total)
        mins = [v for v in (left.min_val, right.min_val) if v is not None]
        maxs = [v for v in (left.max_val, right.max_val) if v is not None]
        acc.min_val = min(mins) if mins else None
        acc.max_val = max(maxs) if maxs else None
        return acc

    def finalize(self) -> TerrainMetricStats:
        if self.count == 0:
            return TerrainMetricStats(
                metric_name=self.metric_name,
                count=0,
                mean=0.0,
                variance=0.0,
                std_dev=0.0,
                min_val=None,
                max_val=None,
                zero_variance_fallback=True,
            )
        variance = max(0.0, self.m2 / self.count)
        if self.count < 2 or variance <= self.variance_eps:
            return TerrainMetricStats(
                metric_name=self.metric_name,
                count=self.count,
                mean=self.mean,
                variance=variance,
                std_dev=0.0,
                min_val=self.min_val,
                max_val=self.max_val,
                zero_variance_fallback=True,
            )
        return TerrainMetricStats(
            metric_name=self.metric_name,
            count=self.count,
            mean=self.mean,
            variance=variance,
            std_dev=math.sqrt(variance),
            min_val=self.min_val,
            max_val=self.max_val,
            zero_variance_fallback=False,
        )


class SandslopeWelfordNormalizer:
    """Standardizes slip-face angle, sand compaction, and thermal load in a single pass."""

    def __init__(
        self,
        z_clip: float = DEFAULT_Z_CLIP,
        variance_eps: float = ZERO_VARIANCE_EPSILON,
    ) -> None:
        self.z_clip = abs(float(z_clip))
        self.variance_eps = float(variance_eps)

    def _standardize_value(
        self,
        raw_val: float | None,
        stats: TerrainMetricStats,
        degenerate: list[str],
    ) -> float:
        if raw_val is None or not math.isfinite(raw_val):
            degenerate.append(f"{stats.metric_name}:non_finite")
            return 0.0
        if stats.zero_variance_fallback or stats.std_dev <= 0.0:
            degenerate.append(f"{stats.metric_name}:zero_var_fallback")
            return 0.0
        z = (raw_val - stats.mean) / stats.std_dev
        if not math.isfinite(z):
            degenerate.append(f"{stats.metric_name}:non_finite_z")
            return 0.0
        return max(-self.z_clip, min(self.z_clip, z))

    def normalize_batch(self, camps: Sequence[PreparedCampSlice]) -> WelfordNormalizationBatch:
        slip_acc = WelfordChannelAccumulator("slip_face_angle_deg", self.variance_eps)
        comp_acc = WelfordChannelAccumulator("sand_compaction_kpa", self.variance_eps)
        therm_acc = WelfordChannelAccumulator("surface_thermal_c", self.variance_eps)

        # Canonical camp_id order for summation guarantees order-invariant Welford stats
        for camp in sorted(camps, key=lambda item: item.camp_id):
            slip_acc.update(camp.slip_face_angle_deg)
            comp_acc.update(camp.sand_compaction_kpa)
            therm_acc.update(camp.surface_thermal_c)

        slip_stats = slip_acc.finalize()
        comp_stats = comp_acc.finalize()
        therm_stats = therm_acc.finalize()

        normalized: list[NormalizedCampFeatures] = []
        for camp in camps:
            degenerate: list[str] = []
            slip_z = self._standardize_value(camp.slip_face_angle_deg, slip_stats, degenerate)
            comp_z = self._standardize_value(camp.sand_compaction_kpa, comp_stats, degenerate)
            therm_z = self._standardize_value(camp.surface_thermal_c, therm_stats, degenerate)

            # Higher slip angle and thermal load increase traversal burden; higher compaction stabilizes wheels
            composite = round(0.50 * max(0.0, slip_z) + 0.30 * max(0.0, therm_z) - 0.20 * comp_z, 8)
            normalized.append(
                NormalizedCampFeatures(
                    camp_id=camp.camp_id,
                    slip_angle_z=round(slip_z, 8),
                    compaction_z=round(comp_z, 8),
                    thermal_load_z=round(therm_z, 8),
                    composite_terrain_load=composite,
                    degenerate_metrics=tuple(degenerate),
                )
            )

        skipped = (
            slip_acc.skipped_non_finite
            + comp_acc.skipped_non_finite
            + therm_acc.skipped_non_finite
        )
        return WelfordNormalizationBatch(
            features=tuple(normalized),
            channel_stats={
                "slip_face_angle_deg": slip_stats,
                "sand_compaction_kpa": comp_stats,
                "surface_thermal_c": therm_stats,
            },
            skipped_non_finite=skipped,
        )
