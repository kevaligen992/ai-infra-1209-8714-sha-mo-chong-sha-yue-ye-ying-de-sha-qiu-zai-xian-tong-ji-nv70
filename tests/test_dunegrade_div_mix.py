import unittest

from dune_camp_rank.crest_safety_ranker import ScoredCampCandidate
from dune_camp_rank.dunegrade_div_mix import (
    DiversityPolicy,
    DunegradeDivMixService,
    allocate_hamilton_quotas,
)


def _scored(
    cid: str,
    grade: str,
    basin: str,
    safety: float,
) -> ScoredCampCandidate:
    return ScoredCampCandidate(
        camp_id=cid,
        camp_name=cid,
        dune_grade=grade,
        basin_morph=basin,
        raw_logit=2.0,
        effective_logit=2.0,
        calibrated_prob=0.1,
        safety_score=safety,
        risk_tier="NOMINAL_SAND",
        telemetry_age_min=10.0,
        config_hash="cfg-1",
    )


class TestDunegradeDivMix(unittest.TestCase):
    def test_hamilton_largest_remainder_conserves_exact_total_slots(self) -> None:
        targets = {
            "beginner_pan": 0.33,
            "moderate_ridge": 0.33,
            "steep_slipface": 0.34,
        }
        for k in (1, 4, 7, 10, 13):
            quotas = allocate_hamilton_quotas(targets, total_slots=k)
            self.assertEqual(sum(q.allocated_slots for q in quotas), k)

    def test_hamilton_conserves_total_when_grade_inventory_short(self) -> None:
        targets = {
            "beginner_pan": 0.50,
            "moderate_ridge": 0.30,
            "steep_slipface": 0.20,
        }
        avail = {
            "beginner_pan": 1,
            "moderate_ridge": 5,
            "steep_slipface": 4,
        }
        quotas = allocate_hamilton_quotas(targets, total_slots=8, available_counts=avail)
        by_grade = {q.grade: q.allocated_slots for q in quotas}
        self.assertEqual(by_grade["beginner_pan"], 1)
        self.assertEqual(sum(by_grade.values()), 8)

    def test_sliding_window_prevents_consecutive_same_dune_grade(self) -> None:
        policy = DiversityPolicy(
            config_hash="cfg-1",
            window_size=3,
            max_consecutive_grade=1,
            max_consecutive_basin=2,
            total_slots=6,
            grade_targets={
                "steep_slipface": 0.5,
                "beginner_pan": 0.25,
                "moderate_ridge": 0.25,
            },
        )
        svc = DunegradeDivMixService(policy)
        candidates = [
            _scored("C1", "steep_slipface", "transverse_saddle", 0.98),
            _scored("C2", "steep_slipface", "transverse_saddle", 0.97),
            _scored("C3", "steep_slipface", "transverse_saddle", 0.96),
            _scored("C4", "beginner_pan", "interdune_sabkha", 0.92),
            _scored("C5", "moderate_ridge", "barchan_hollow", 0.90),
            _scored("C6", "beginner_pan", "interdune_sabkha", 0.88),
        ]
        report = svc.mix_candidates(candidates, total_slots=6)
        self.assertTrue(report.conservation_sum_ok)
        self.assertEqual(report.total_slots_filled, 6)
        grades = [c.dune_grade for c in report.ordered_camps]
        self.assertNotEqual(grades[0], grades[1])
        self.assertGreater(report.window_violations_avoided, 0)

    def test_empty_candidates_returns_empty_report(self) -> None:
        svc = DunegradeDivMixService()
        report = svc.mix_candidates([], total_slots=5)
        self.assertEqual(report.total_slots_filled, 0)
        self.assertTrue(report.conservation_sum_ok)
        self.assertEqual(report.ordered_camps, ())

    def test_total_slots_smaller_than_pool_truncates_and_conserves(self) -> None:
        svc = DunegradeDivMixService()
        candidates = [
            _scored("C1", "beginner_pan", "interdune_sabkha", 0.9),
            _scored("C2", "moderate_ridge", "barchan_hollow", 0.95),
            _scored("C3", "steep_slipface", "transverse_saddle", 0.85),
            _scored("C4", "star_crest", "star_lee", 0.80),
            _scored("C5", "moderate_ridge", "barchan_hollow", 0.75),
        ]
        report = svc.mix_candidates(candidates, total_slots=3)
        self.assertEqual(report.total_slots_filled, 3)
        self.assertTrue(report.conservation_sum_ok)
        self.assertEqual(sum(q.allocated_slots for q in report.quotas), 3)

    def test_zero_weight_targets_fall_back_to_uniform_hamilton_split(self) -> None:
        quotas = allocate_hamilton_quotas(
            {"beginner_pan": 0.0, "moderate_ridge": 0.0},
            total_slots=5,
        )
        self.assertEqual(sum(q.allocated_slots for q in quotas), 5)
        self.assertEqual(sorted(q.allocated_slots for q in quotas), [2, 3])


if __name__ == "__main__":
    unittest.main()
