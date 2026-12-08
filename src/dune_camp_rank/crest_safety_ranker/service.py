import hashlib
import math
from typing import Mapping, Sequence

from dune_camp_rank.convoy_ctx_prep.contracts import ConvoyProfile, PreparedCampSlice
from dune_camp_rank.sandslope_welford_norm.contracts import NormalizedCampFeatures

from .contracts import (
    DEFAULT_RANK_CONFIG,
    RankScoringBatch,
    SafetyRankConfig,
    ScoredCampCandidate,
)

SKILL_GRADE_CAPACITY = {
    "ROOKIE_FLAT": 0.25,
    "INTERMEDIATE_CREST": 0.60,
    "EXPERT_SLIPFACE": 1.00,
}

DUNE_GRADE_DEMAND = {
    "beginner_pan": 0.15,
    "moderate_ridge": 0.45,
    "steep_slipface": 0.78,
    "star_crest": 0.95,
}


def shifted_logsumexp(logits: Sequence[float]) -> float:
    if not logits:
        return float("-inf")
    finite_vals = [float(x) for x in logits if math.isfinite(x)]
    if not finite_vals:
        return float("-inf")
    anchor = max(finite_vals)
    sum_exp = math.fsum(math.exp(x - anchor) for x in finite_vals)
    if sum_exp <= 0.0:
        return anchor
    return anchor + math.log(sum_exp)


def shifted_softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    clean = [float(x) if math.isfinite(x) else -1e9 for x in logits]
    anchor = max(clean)
    shifted = [math.exp(x - anchor) for x in clean]
    denom = math.fsum(shifted)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(clean)
        return [uniform for _ in clean]
    return [val / denom for val in shifted]


class CrestSafetyRankerService:
    """Computes shifted LogSumExp calibrated scores and batch-invariant camp safety scores."""

    def __init__(self, config: SafetyRankConfig = DEFAULT_RANK_CONFIG) -> None:
        self._config = config
        self._score_cache: dict[tuple[str, str, str], tuple[float, float, str]] = {}
        self._invalidation_count = 0

    @property
    def active_config_hash(self) -> str:
        return self._config.config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    @property
    def cache_size(self) -> int:
        return len(self._score_cache)

    def update_config(self, config: SafetyRankConfig) -> None:
        if config.config_hash != self._config.config_hash:
            self._score_cache.clear()
            self._invalidation_count += 1
        self._config = config

    def invalidate_cache(self, new_config_hash: str, version: int = 0, reason: str = "") -> None:
        _ = reason
        self._score_cache.clear()
        self._invalidation_count += 1
        self._config = SafetyRankConfig(
            config_hash=str(new_config_hash),
            version=version if version > 0 else self._config.version + 1,
            temperature=self._config.temperature,
            terrain_penalty_weight=self._config.terrain_penalty_weight,
            beadlock_bonus_weight=self._config.beadlock_bonus_weight,
            glare_penalty_weight=self._config.glare_penalty_weight,
            logit_clip=self._config.logit_clip,
        )

    def _feature_digest(self, camp: PreparedCampSlice, feat: NormalizedCampFeatures, convoy: ConvoyProfile) -> str:
        raw = (
            f"{camp.raw_logit:.6f}|{feat.composite_terrain_load:.6f}|"
            f"{camp.dune_grade}|{convoy.skill_grade}|{convoy.tire_beadlock_psi:.3f}|"
            f"{convoy.glare_risk_flag}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _compute_single_deterministic(
        self,
        camp: PreparedCampSlice,
        feat: NormalizedCampFeatures,
        convoy: ConvoyProfile,
    ) -> tuple[float, float, str, bool]:
        digest = self._feature_digest(camp, feat, convoy)
        key = (self._config.config_hash, camp.camp_id, digest)
        cached = self._score_cache.get(key)
        if cached is not None:
            eff_logit, safety, tier = cached
            return eff_logit, safety, tier, True

        demand = DUNE_GRADE_DEMAND.get(camp.dune_grade, 0.50)
        skill_cap = SKILL_GRADE_CAPACITY.get(convoy.skill_grade, 0.25)
        skill_gap = max(0.0, demand - skill_cap)

        # Lower beadlock PSI improves sand flotation up to 14 PSI, higher PSI increases bogging penalty
        flotation_bonus = max(0.0, (16.0 - convoy.tire_beadlock_psi) / 8.0)
        glare_penalty = 1.0 if convoy.glare_risk_flag and demand >= 0.70 else 0.0

        clipped_logit = max(-self._config.logit_clip, min(self._config.logit_clip, camp.raw_logit))
        effective_logit = (
            clipped_logit
            - self._config.terrain_penalty_weight * (feat.composite_terrain_load + 1.5 * skill_gap)
            + self._config.beadlock_bonus_weight * flotation_bonus
            - self._config.glare_penalty_weight * glare_penalty
        ) / self._config.temperature

        # Batch-invariant deterministic logistic-style bounded score + slight logit tiebreak
        bounded_logit = max(-40.0, min(40.0, effective_logit))
        logistic = 1.0 / (1.0 + math.exp(-bounded_logit))
        safety_score = round(logistic + 1e-4 * math.tanh(effective_logit / 100.0), 10)

        if skill_gap > 0.35 or feat.composite_terrain_load > 1.8:
            risk_tier = "HIGH_SLIP_RISK"
        elif skill_gap > 0.10 or feat.composite_terrain_load > 0.8:
            risk_tier = "MODERATE_CREST"
        else:
            risk_tier = "NOMINAL_SAND"

        self._score_cache[key] = (effective_logit, safety_score, risk_tier)
        return effective_logit, safety_score, risk_tier, False

    def score_single(
        self,
        camp: PreparedCampSlice,
        feat: NormalizedCampFeatures,
        convoy: ConvoyProfile,
    ) -> ScoredCampCandidate:
        eff_logit, safety_score, risk_tier, cache_hit = self._compute_single_deterministic(
            camp, feat, convoy
        )
        return ScoredCampCandidate(
            camp_id=camp.camp_id,
            camp_name=camp.camp_name,
            dune_grade=camp.dune_grade,
            basin_morph=camp.basin_morph,
            raw_logit=camp.raw_logit,
            effective_logit=eff_logit,
            calibrated_prob=1.0,
            safety_score=safety_score,
            risk_tier=risk_tier,
            telemetry_age_min=camp.telemetry_age_min,
            config_hash=self._config.config_hash,
            cache_hit=cache_hit,
        )

    def score_batch(
        self,
        camps: Sequence[PreparedCampSlice],
        features_by_id: Mapping[str, NormalizedCampFeatures],
        convoy: ConvoyProfile,
    ) -> RankScoringBatch:
        if not camps:
            return RankScoringBatch(
                config_hash=self._config.config_hash,
                policy_version=self._config.version,
                logsumexp=float("-inf"),
                softmax_entropy=0.0,
                cache_hits=0,
                cache_misses=0,
                invalidation_count=self._invalidation_count,
                items=(),
            )

        # Canonical camp_id order ensures permutation-invariant softmax denominator and LSE
        ordered = sorted(camps, key=lambda c: c.camp_id)
        per_camp_raw: list[tuple[PreparedCampSlice, float, float, str, bool]] = []
        cache_hits = 0
        cache_misses = 0

        for camp in ordered:
            feat = features_by_id.get(camp.camp_id)
            if feat is None:
                feat = NormalizedCampFeatures(
                    camp_id=camp.camp_id,
                    slip_angle_z=0.0,
                    compaction_z=0.0,
                    thermal_load_z=0.0,
                    composite_terrain_load=0.0,
                )
            eff_logit, safety_score, risk_tier, hit = self._compute_single_deterministic(
                camp, feat, convoy
            )
            if hit:
                cache_hits += 1
            else:
                cache_misses += 1
            per_camp_raw.append((camp, eff_logit, safety_score, risk_tier, hit))

        logits = [row[1] for row in per_camp_raw]
        lse = shifted_logsumexp(logits)
        probs = shifted_softmax(logits)

        entropy = 0.0
        for p in probs:
            if p > 1e-15:
                entropy -= p * math.log(p)

        scored: list[ScoredCampCandidate] = []
        for (camp, eff_logit, safety_score, risk_tier, hit), prob in zip(per_camp_raw, probs):
            scored.append(
                ScoredCampCandidate(
                    camp_id=camp.camp_id,
                    camp_name=camp.camp_name,
                    dune_grade=camp.dune_grade,
                    basin_morph=camp.basin_morph,
                    raw_logit=camp.raw_logit,
                    effective_logit=eff_logit,
                    calibrated_prob=prob,
                    safety_score=safety_score,
                    risk_tier=risk_tier,
                    telemetry_age_min=camp.telemetry_age_min,
                    config_hash=self._config.config_hash,
                    cache_hit=hit,
                )
            )

        scored.sort(key=lambda item: (-item.safety_score, item.camp_id))
        return RankScoringBatch(
            config_hash=self._config.config_hash,
            policy_version=self._config.version,
            logsumexp=lse,
            softmax_entropy=round(entropy, 8),
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            invalidation_count=self._invalidation_count,
            items=tuple(scored),
        )
