import math
from collections import Counter
from typing import Mapping, Sequence

from dune_camp_rank.crest_safety_ranker.contracts import ScoredCampCandidate

from .contracts import (
    DEFAULT_DIVERSITY_POLICY,
    DiversityMixReport,
    DiversityPolicy,
    QuotaAllocation,
    ScatteredCampItem,
)


def allocate_hamilton_quotas(
    grade_targets: Mapping[str, float],
    total_slots: int,
    available_counts: Mapping[str, int] | None = None,
) -> list[QuotaAllocation]:
    if total_slots <= 0 or not grade_targets:
        return []
    grades = sorted(grade_targets.keys())
    raw_weights = {g: max(0.0, float(grade_targets[g])) for g in grades}
    weight_sum = math.fsum(raw_weights.values())
    if weight_sum <= 0.0:
        raw_weights = {g: 1.0 for g in grades}
        weight_sum = float(len(grades))

    ratios = {g: raw_weights[g] / weight_sum for g in grades}
    avail = (
        {g: max(0, int(available_counts.get(g, 0))) for g in grades}
        if available_counts is not None
        else {g: total_slots for g in grades}
    )
    eff_total = min(total_slots, sum(avail.values())) if available_counts is not None else total_slots
    if eff_total <= 0:
        return [
            QuotaAllocation(
                grade=g,
                target_ratio=round(ratios[g], 6),
                exact_quota=0.0,
                allocated_slots=0,
                remainder=0.0,
                available_count=avail[g],
            )
            for g in grades
        ]

    exacts = {g: eff_total * ratios[g] for g in grades}
    allocated = {g: min(avail[g], math.floor(exacts[g])) for g in grades}
    remainders = {g: exacts[g] - math.floor(exacts[g]) for g in grades}

    # First pass: Hamilton largest-remainder allocation respecting available inventory
    remaining_seats = eff_total - sum(allocated.values())
    order = sorted(grades, key=lambda g: (-remainders[g], -ratios[g], g))
    for g in order:
        if remaining_seats <= 0:
            break
        if allocated[g] < avail[g]:
            allocated[g] += 1
            remaining_seats -= 1

    # Second pass: conserve eff_total when some grades hit inventory ceilings
    while remaining_seats > 0:
        eligible = [g for g in grades if allocated[g] < avail[g]]
        if not eligible:
            break
        eligible.sort(
            key=lambda g: (
                -((eff_total * ratios[g]) - allocated[g]),
                -ratios[g],
                g,
            )
        )
        allocated[eligible[0]] += 1
        remaining_seats -= 1

    return [
        QuotaAllocation(
            grade=g,
            target_ratio=round(ratios[g], 6),
            exact_quota=round(exacts[g], 6),
            allocated_slots=allocated[g],
            remainder=round(remainders[g], 6),
            available_count=avail[g],
        )
        for g in grades
    ]


class DunegradeDivMixService:
    """Scatters ranked camps across dune slope grades and basin morphologies."""

    def __init__(self, policy: DiversityPolicy = DEFAULT_DIVERSITY_POLICY) -> None:
        self._policy = policy

    @property
    def policy(self) -> DiversityPolicy:
        return self._policy

    def update_policy(self, policy: DiversityPolicy) -> None:
        self._policy = policy

    def _window_penalty(
        self,
        placed: Sequence[ScatteredCampItem],
        candidate: ScoredCampCandidate,
    ) -> tuple[float, int]:
        if not placed:
            return 0.0, 0
        win = placed[-(self._policy.window_size - 1) :] if self._policy.window_size > 1 else []
        grade_streak = 0
        for prev in reversed(placed):
            if prev.dune_grade == candidate.dune_grade:
                grade_streak += 1
            else:
                break
        basin_streak = 0
        for prev in reversed(placed):
            if prev.basin_morph == candidate.basin_morph:
                basin_streak += 1
            else:
                break

        grade_in_win = sum(1 for item in win if item.dune_grade == candidate.dune_grade)
        basin_in_win = sum(1 for item in win if item.basin_morph == candidate.basin_morph)

        penalty = 0.0
        violations = 0
        if grade_streak >= self._policy.max_consecutive_grade:
            penalty += 0.35 * (grade_streak - self._policy.max_consecutive_grade + 1)
            violations += 1
        if basin_streak >= self._policy.max_consecutive_basin:
            penalty += 0.25 * (basin_streak - self._policy.max_consecutive_basin + 1)
            violations += 1
        penalty += 0.08 * grade_in_win + 0.05 * basin_in_win
        return round(penalty, 6), violations

    def mix_candidates(
        self,
        scored: Sequence[ScoredCampCandidate],
        total_slots: int | None = None,
    ) -> DiversityMixReport:
        requested = total_slots if total_slots is not None else self._policy.total_slots
        requested = max(0, int(requested))
        if not scored or requested == 0:
            return DiversityMixReport(
                config_hash=self._policy.config_hash,
                total_slots_requested=requested,
                total_slots_filled=0,
                conservation_sum_ok=True,
                window_violations_avoided=0,
                quotas=(),
                ordered_camps=(),
            )

        avail_counts = Counter(item.dune_grade for item in scored)
        targets = dict(self._policy.grade_targets)
        for grade in avail_counts:
            targets.setdefault(grade, 0.05)

        quotas = allocate_hamilton_quotas(targets, requested, available_counts=avail_counts)
        remaining_quota = {q.grade: q.allocated_slots for q in quotas}
        pool = sorted(scored, key=lambda c: (-c.safety_score, c.camp_id))
        placed: list[ScatteredCampItem] = []
        avoided_count = 0
        target_fill = min(requested, len(pool))

        while pool and len(placed) < target_fill:
            best_idx = 0
            best_utility = float("-inf")
            best_penalty = 0.0
            best_matched = False

            top_naive_penalty, _ = self._window_penalty(placed, pool[0])
            for idx, cand in enumerate(pool):
                penalty, _ = self._window_penalty(placed, cand)
                quota_rem = remaining_quota.get(cand.dune_grade, 0)
                quota_bonus = 0.22 if quota_rem > 0 else 0.0
                utility = cand.safety_score + quota_bonus - penalty
                if utility > best_utility + 1e-12 or (
                    abs(utility - best_utility) <= 1e-12 and cand.camp_id < pool[best_idx].camp_id
                ):
                    best_idx = idx
                    best_utility = utility
                    best_penalty = penalty
                    best_matched = quota_rem > 0

            chosen = pool.pop(best_idx)
            if best_idx > 0 and top_naive_penalty > best_penalty:
                avoided_count += 1
            if remaining_quota.get(chosen.dune_grade, 0) > 0:
                remaining_quota[chosen.dune_grade] -= 1

            placed.append(
                ScatteredCampItem(
                    rank_pos=len(placed) + 1,
                    camp_id=chosen.camp_id,
                    camp_name=chosen.camp_name,
                    dune_grade=chosen.dune_grade,
                    basin_morph=chosen.basin_morph,
                    safety_score=chosen.safety_score,
                    calibrated_prob=chosen.calibrated_prob,
                    telemetry_age_min=chosen.telemetry_age_min,
                    scatter_penalty=best_penalty,
                    diversity_adjusted_score=round(chosen.safety_score - best_penalty, 8),
                    quota_bucket_matched=best_matched,
                )
            )

        quota_sum = sum(q.allocated_slots for q in quotas)
        return DiversityMixReport(
            config_hash=self._policy.config_hash,
            total_slots_requested=requested,
            total_slots_filled=len(placed),
            conservation_sum_ok=(quota_sum == min(requested, len(scored))),
            window_violations_avoided=avoided_count,
            quotas=tuple(quotas),
            ordered_camps=tuple(placed),
        )
