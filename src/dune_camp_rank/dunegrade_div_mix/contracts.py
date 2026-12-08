from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class DiversityPolicy:
    config_hash: str
    window_size: int
    max_consecutive_grade: int
    max_consecutive_basin: int
    total_slots: int
    grade_targets: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], config_hash: str) -> "DiversityPolicy":
        raw_targets = payload.get("grade_targets") or {
            "beginner_pan": 0.25,
            "moderate_ridge": 0.35,
            "steep_slipface": 0.25,
            "star_crest": 0.15,
        }
        targets = {str(k): max(0.0, float(v)) for k, v in raw_targets.items()}
        return cls(
            config_hash=str(config_hash),
            window_size=max(2, int(payload.get("window_size", 3))),
            max_consecutive_grade=max(1, int(payload.get("max_consecutive_grade", 1))),
            max_consecutive_basin=max(1, int(payload.get("max_consecutive_basin", 2))),
            total_slots=max(1, int(payload.get("total_slots", 8))),
            grade_targets=targets,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "window_size": self.window_size,
            "max_consecutive_grade": self.max_consecutive_grade,
            "max_consecutive_basin": self.max_consecutive_basin,
            "total_slots": self.total_slots,
            "grade_targets": dict(self.grade_targets),
        }


DEFAULT_DIVERSITY_POLICY = DiversityPolicy(
    config_hash="seed-default-v1",
    window_size=3,
    max_consecutive_grade=1,
    max_consecutive_basin=2,
    total_slots=8,
    grade_targets={
        "beginner_pan": 0.25,
        "moderate_ridge": 0.35,
        "steep_slipface": 0.25,
        "star_crest": 0.15,
    },
)


@dataclass(frozen=True)
class QuotaAllocation:
    grade: str
    target_ratio: float
    exact_quota: float
    allocated_slots: int
    remainder: float
    available_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "grade": self.grade,
            "target_ratio": self.target_ratio,
            "exact_quota": self.exact_quota,
            "allocated_slots": self.allocated_slots,
            "remainder": self.remainder,
            "available_count": self.available_count,
        }


@dataclass(frozen=True)
class ScatteredCampItem:
    rank_pos: int
    camp_id: str
    camp_name: str
    dune_grade: str
    basin_morph: str
    safety_score: float
    calibrated_prob: float
    telemetry_age_min: float
    scatter_penalty: float
    diversity_adjusted_score: float
    quota_bucket_matched: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_pos": self.rank_pos,
            "camp_id": self.camp_id,
            "camp_name": self.camp_name,
            "dune_grade": self.dune_grade,
            "basin_morph": self.basin_morph,
            "safety_score": self.safety_score,
            "calibrated_prob": self.calibrated_prob,
            "telemetry_age_min": self.telemetry_age_min,
            "scatter_penalty": self.scatter_penalty,
            "diversity_adjusted_score": self.diversity_adjusted_score,
            "quota_bucket_matched": self.quota_bucket_matched,
        }


@dataclass(frozen=True)
class DiversityMixReport:
    config_hash: str
    total_slots_requested: int
    total_slots_filled: int
    conservation_sum_ok: bool
    window_violations_avoided: int
    quotas: tuple[QuotaAllocation, ...]
    ordered_camps: tuple[ScatteredCampItem, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "total_slots_requested": self.total_slots_requested,
            "total_slots_filled": self.total_slots_filled,
            "conservation_sum_ok": self.conservation_sum_ok,
            "window_violations_avoided": self.window_violations_avoided,
            "quotas": [q.to_dict() for q in self.quotas],
            "ordered_camps": [c.to_dict() for c in self.ordered_camps],
        }
