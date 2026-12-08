from dataclasses import dataclass, field
from typing import Any

ZERO_VARIANCE_EPSILON = 1e-12
DEFAULT_Z_CLIP = 6.0


@dataclass(frozen=True)
class WelfordSnapshot:
    metric_name: str
    count: int
    mean: float
    m2: float
    min_val: float | None
    max_val: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "min_val": self.min_val,
            "max_val": self.max_val,
        }


@dataclass(frozen=True)
class TerrainMetricStats:
    metric_name: str
    count: int
    mean: float
    variance: float
    std_dev: float
    min_val: float | None
    max_val: float | None
    zero_variance_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "zero_variance_fallback": self.zero_variance_fallback,
        }


@dataclass(frozen=True)
class NormalizedCampFeatures:
    camp_id: str
    slip_angle_z: float
    compaction_z: float
    thermal_load_z: float
    composite_terrain_load: float
    degenerate_metrics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "slip_angle_z": self.slip_angle_z,
            "compaction_z": self.compaction_z,
            "thermal_load_z": self.thermal_load_z,
            "composite_terrain_load": self.composite_terrain_load,
            "degenerate_metrics": list(self.degenerate_metrics),
        }


@dataclass(frozen=True)
class WelfordNormalizationBatch:
    features: tuple[NormalizedCampFeatures, ...]
    channel_stats: dict[str, TerrainMetricStats] = field(default_factory=dict)
    skipped_non_finite: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": [f.to_dict() for f in self.features],
            "channel_stats": {k: v.to_dict() for k, v in self.channel_stats.items()},
            "skipped_non_finite": self.skipped_non_finite,
        }
