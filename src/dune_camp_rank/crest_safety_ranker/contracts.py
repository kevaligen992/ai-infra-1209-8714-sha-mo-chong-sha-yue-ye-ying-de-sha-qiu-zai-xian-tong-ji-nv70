from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class SafetyRankConfig:
    config_hash: str
    version: int
    temperature: float
    terrain_penalty_weight: float
    beadlock_bonus_weight: float
    glare_penalty_weight: float
    logit_clip: float = 500.0

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], config_hash: str, version: int = 1
    ) -> "SafetyRankConfig":
        temp = float(payload.get("temperature", 1.15))
        if temp <= 0.0:
            temp = 1.0
        clip = abs(float(payload.get("logit_clip", 500.0)))
        if clip <= 0.0:
            clip = 500.0
        return cls(
            config_hash=str(config_hash),
            version=int(version),
            temperature=temp,
            terrain_penalty_weight=float(payload.get("terrain_penalty_weight", 0.42)),
            beadlock_bonus_weight=float(payload.get("beadlock_bonus_weight", 0.28)),
            glare_penalty_weight=float(payload.get("glare_penalty_weight", 0.18)),
            logit_clip=clip,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "version": self.version,
            "temperature": self.temperature,
            "terrain_penalty_weight": self.terrain_penalty_weight,
            "beadlock_bonus_weight": self.beadlock_bonus_weight,
            "glare_penalty_weight": self.glare_penalty_weight,
            "logit_clip": self.logit_clip,
        }


DEFAULT_RANK_CONFIG = SafetyRankConfig(
    config_hash="seed-default-v1",
    version=1,
    temperature=1.15,
    terrain_penalty_weight=0.42,
    beadlock_bonus_weight=0.28,
    glare_penalty_weight=0.18,
    logit_clip=500.0,
)


@dataclass(frozen=True)
class ScoredCampCandidate:
    camp_id: str
    camp_name: str
    dune_grade: str
    basin_morph: str
    raw_logit: float
    effective_logit: float
    calibrated_prob: float
    safety_score: float
    risk_tier: str
    telemetry_age_min: float
    config_hash: str
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "camp_name": self.camp_name,
            "dune_grade": self.dune_grade,
            "basin_morph": self.basin_morph,
            "raw_logit": self.raw_logit,
            "effective_logit": self.effective_logit,
            "calibrated_prob": self.calibrated_prob,
            "safety_score": self.safety_score,
            "risk_tier": self.risk_tier,
            "telemetry_age_min": self.telemetry_age_min,
            "config_hash": self.config_hash,
            "cache_hit": self.cache_hit,
        }


@dataclass(frozen=True)
class RankScoringBatch:
    config_hash: str
    policy_version: int
    logsumexp: float
    softmax_entropy: float
    cache_hits: int
    cache_misses: int
    invalidation_count: int
    items: tuple[ScoredCampCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "logsumexp": self.logsumexp,
            "softmax_entropy": self.softmax_entropy,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "invalidation_count": self.invalidation_count,
            "items": [item.to_dict() for item in self.items],
        }
