from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class DustLockoutWindow:
    window_id: str
    start_utc: int
    end_utc: int
    peak_pm10_ugm3: float
    visibility_m: float
    severity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "peak_pm10_ugm3": self.peak_pm10_ugm3,
            "visibility_m": self.visibility_m,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class FreshnessRerankConfig:
    config_hash: str
    version: int
    half_life_minutes: float
    min_visibility_m: float
    stale_cutoff_minutes: float
    freshness_weight: float

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], config_hash: str, version: int = 1
    ) -> "FreshnessRerankConfig":
        half_life = float(payload.get("half_life_minutes", 90.0))
        if half_life <= 0.0:
            half_life = 90.0
        min_vis = float(payload.get("min_visibility_m", 450.0))
        stale_cutoff = float(payload.get("stale_cutoff_minutes", 720.0))
        fresh_w = float(payload.get("freshness_weight", 0.30))
        return cls(
            config_hash=str(config_hash),
            version=int(version),
            half_life_minutes=half_life,
            min_visibility_m=min_vis,
            stale_cutoff_minutes=stale_cutoff,
            freshness_weight=fresh_w,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "version": self.version,
            "half_life_minutes": self.half_life_minutes,
            "min_visibility_m": self.min_visibility_m,
            "stale_cutoff_minutes": self.stale_cutoff_minutes,
            "freshness_weight": self.freshness_weight,
        }


DEFAULT_RERANK_CONFIG = FreshnessRerankConfig(
    config_hash="seed-default-v1",
    version=1,
    half_life_minutes=90.0,
    min_visibility_m=450.0,
    stale_cutoff_minutes=720.0,
    freshness_weight=0.30,
)


@dataclass(frozen=True)
class ExcludedCampRecord:
    camp_id: str
    camp_name: str
    reason_code: str
    window_id: str
    convoy_interval: tuple[int, int]
    window_interval: tuple[int, int]
    visibility_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "camp_name": self.camp_name,
            "reason_code": self.reason_code,
            "window_id": self.window_id,
            "convoy_interval": list(self.convoy_interval),
            "window_interval": list(self.window_interval),
            "visibility_m": self.visibility_m,
        }


@dataclass(frozen=True)
class FinalRankedCamp:
    final_rank: int
    camp_id: str
    camp_name: str
    dune_grade: str
    basin_morph: str
    diversity_adjusted_score: float
    freshness_factor: float
    final_score: float
    telemetry_age_min: float
    stale_warning: bool
    config_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "camp_id": self.camp_id,
            "camp_name": self.camp_name,
            "dune_grade": self.dune_grade,
            "basin_morph": self.basin_morph,
            "diversity_adjusted_score": self.diversity_adjusted_score,
            "freshness_factor": self.freshness_factor,
            "final_score": self.final_score,
            "telemetry_age_min": self.telemetry_age_min,
            "stale_warning": self.stale_warning,
            "config_hash": self.config_hash,
        }


@dataclass(frozen=True)
class RerankResult:
    config_hash: str
    policy_version: int
    invalidation_count: int
    cache_hits: int
    cache_misses: int
    final_slate: tuple[FinalRankedCamp, ...]
    excluded_camps: tuple[ExcludedCampRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "invalidation_count": self.invalidation_count,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "final_slate": [item.to_dict() for item in self.final_slate],
            "excluded_camps": [exc.to_dict() for exc in self.excluded_camps],
        }
