import math
import unittest

from dune_camp_rank.convoy_ctx_prep import ConvoyProfile, PreparedCampSlice
from dune_camp_rank.crest_safety_ranker import (
    CrestSafetyRankerService,
    SafetyRankConfig,
    shifted_logsumexp,
    shifted_softmax,
)
from dune_camp_rank.sandslope_welford_norm import NormalizedCampFeatures


def _convoy() -> ConvoyProfile:
    return ConvoyProfile(
        convoy_id="CONVOY-1",
        lead_callsign="HAWK",
        wheelbase_mm=2850.0,
        tire_beadlock_psi=12.0,
        skill_grade="INTERMEDIATE_CREST",
        solar_elevation_deg=25.0,
        target_window_start_utc=1767268800,
        target_window_end_utc=1767283200,
        min_visibility_m=450.0,
    )


def _camp(cid: str, logit: float, grade: str = "moderate_ridge") -> PreparedCampSlice:
    return PreparedCampSlice(
        camp_id=cid,
        camp_name=cid,
        dune_grade=grade,
        basin_morph="barchan_hollow",
        slip_face_angle_deg=22.0,
        sand_compaction_kpa=340.0,
        surface_thermal_c=33.0,
        raw_logit=logit,
        telemetry_age_min=15.0,
        dust_windows=(),
    )


def _feat(cid: str, load: float = 0.25) -> NormalizedCampFeatures:
    return NormalizedCampFeatures(
        camp_id=cid,
        slip_angle_z=0.1,
        compaction_z=0.0,
        thermal_load_z=0.1,
        composite_terrain_load=load,
    )


class TestCrestSafetyRanker(unittest.TestCase):
    def test_shifted_logsumexp_and_softmax_handle_extreme_500_logits(self) -> None:
        logits = [500.0, 498.0, -500.0]
        lse = shifted_logsumexp(logits)
        probs = shifted_softmax(logits)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 500.0 + math.log(1.0 + math.exp(-2.0)), places=9)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertGreater(probs[0], probs[1])
        self.assertEqual(probs[2], 0.0)

    def test_shifted_softmax_handles_all_negative_500_logits(self) -> None:
        probs = shifted_softmax([-500.0, -501.0, -502.0])
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)

    def test_batch_invariant_single_vs_batch_scoring(self) -> None:
        ranker = CrestSafetyRankerService()
        convoy = _convoy()
        c1 = _camp("CAMP-1", 495.0, "steep_slipface")
        c2 = _camp("CAMP-2", -495.0, "beginner_pan")
        f1 = _feat("CAMP-1", 0.4)
        f2 = _feat("CAMP-2", -0.2)

        single1 = ranker.score_single(c1, f1, convoy)
        batch_res = ranker.score_batch([c1, c2], {"CAMP-1": f1, "CAMP-2": f2}, convoy)
        by_id = {item.camp_id: item for item in batch_res.items}

        self.assertAlmostEqual(single1.safety_score, by_id["CAMP-1"].safety_score, places=12)
        self.assertAlmostEqual(single1.effective_logit, by_id["CAMP-1"].effective_logit, places=12)
        self.assertTrue(math.isfinite(batch_res.logsumexp))

    def test_permutation_invariant_batch_probabilities_and_scores(self) -> None:
        ranker = CrestSafetyRankerService()
        convoy = _convoy()
        camps = [_camp("CAMP-A", 3.1), _camp("CAMP-B", 2.4), _camp("CAMP-C", 4.2)]
        feats = {c.camp_id: _feat(c.camp_id, 0.1 * idx) for idx, c in enumerate(camps)}

        b1 = ranker.score_batch(camps, feats, convoy)
        b2 = ranker.score_batch(list(reversed(camps)), feats, convoy)
        m1 = {item.camp_id: item for item in b1.items}
        m2 = {item.camp_id: item for item in b2.items}

        self.assertEqual(b1.logsumexp, b2.logsumexp)
        for cid in m1:
            self.assertEqual(m1[cid].safety_score, m2[cid].safety_score)
            self.assertEqual(m1[cid].calibrated_prob, m2[cid].calibrated_prob)

    def test_cache_hit_and_invalidation_on_config_hash_change(self) -> None:
        ranker = CrestSafetyRankerService()
        convoy = _convoy()
        camps = [_camp("CAMP-1", 2.5)]
        feats = {"CAMP-1": _feat("CAMP-1")}

        first = ranker.score_batch(camps, feats, convoy)
        second = ranker.score_batch(camps, feats, convoy)
        self.assertEqual(first.cache_misses, 1)
        self.assertEqual(second.cache_hits, 1)

        ranker.invalidate_cache("new-hash-v2", version=2, reason="POLICY_PUBLISH")
        self.assertEqual(ranker.active_config_hash, "new-hash-v2")
        self.assertEqual(ranker.cache_size, 0)
        self.assertEqual(ranker.invalidation_count, 1)

        third = ranker.score_batch(camps, feats, convoy)
        self.assertEqual(third.cache_misses, 1)
        self.assertEqual(third.config_hash, "new-hash-v2")

    def test_update_config_recomputes_scores_when_weights_change(self) -> None:
        ranker = CrestSafetyRankerService()
        convoy = _convoy()
        c1 = _camp("CAMP-1", 2.5, "star_crest")
        f1 = _feat("CAMP-1", 1.5)
        s1 = ranker.score_single(c1, f1, convoy)

        heavier_penalty = SafetyRankConfig(
            config_hash="heavy-penalty-hash",
            version=2,
            temperature=1.0,
            terrain_penalty_weight=1.25,
            beadlock_bonus_weight=0.1,
            glare_penalty_weight=0.5,
        )
        ranker.update_config(heavier_penalty)
        s2 = ranker.score_single(c1, f1, convoy)
        self.assertLess(s2.safety_score, s1.safety_score)


if __name__ == "__main__":
    unittest.main()
