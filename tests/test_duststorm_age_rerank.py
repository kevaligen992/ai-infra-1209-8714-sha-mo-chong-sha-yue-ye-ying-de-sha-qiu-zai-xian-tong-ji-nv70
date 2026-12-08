import unittest

from dune_camp_rank.convoy_ctx_prep import ConvoyProfile, DustWindowRaw, PreparedCampSlice
from dune_camp_rank.dunegrade_div_mix import ScatteredCampItem
from dune_camp_rank.duststorm_age_rerank import (
    DuststormAgeRerankService,
    FreshnessRerankConfig,
    intervals_overlap_half_open,
    is_locked_at,
)


def _convoy(start_utc: int = 1000, end_utc: int = 2000) -> ConvoyProfile:
    return ConvoyProfile(
        convoy_id="CONVOY-WIND",
        lead_callsign="FOX",
        wheelbase_mm=2850.0,
        tire_beadlock_psi=12.0,
        skill_grade="INTERMEDIATE_CREST",
        solar_elevation_deg=25.0,
        target_window_start_utc=start_utc,
        target_window_end_utc=end_utc,
        min_visibility_m=450.0,
    )


def _raw_camp(cid: str, windows: tuple[DustWindowRaw, ...], age: float = 10.0) -> PreparedCampSlice:
    return PreparedCampSlice(
        camp_id=cid,
        camp_name=cid,
        dune_grade="moderate_ridge",
        basin_morph="barchan_hollow",
        slip_face_angle_deg=22.0,
        sand_compaction_kpa=340.0,
        surface_thermal_c=32.0,
        raw_logit=2.0,
        telemetry_age_min=age,
        dust_windows=windows,
    )


def _scattered(cid: str, div_score: float = 0.85, age: float = 10.0) -> ScatteredCampItem:
    return ScatteredCampItem(
        rank_pos=1,
        camp_id=cid,
        camp_name=cid,
        dune_grade="moderate_ridge",
        basin_morph="barchan_hollow",
        safety_score=div_score,
        calibrated_prob=0.25,
        telemetry_age_min=age,
        scatter_penalty=0.0,
        diversity_adjusted_score=div_score,
        quota_bucket_matched=True,
    )


class TestDuststormAgeRerank(unittest.TestCase):
    def test_half_open_boundary_adjacent_windows_do_not_overlap(self) -> None:
        self.assertFalse(intervals_overlap_half_open(1000, 2000, 500, 1000))
        self.assertFalse(intervals_overlap_half_open(1000, 2000, 2000, 3000))
        self.assertTrue(is_locked_at(1000, 1000, 2000))
        self.assertFalse(is_locked_at(2000, 1000, 2000))

    def test_one_second_overlap_triggers_dust_lockout_exclusion(self) -> None:
        svc = DuststormAgeRerankService()
        convoy = _convoy(1000, 2000)
        w_adj = DustWindowRaw("DW-ADJ", 2000, 2500, 900.0, 150.0, "SEVERE")
        w_ov = DustWindowRaw("DW-1S", 1999, 2500, 900.0, 150.0, "SEVERE")
        raw_map = {
            "CAMP-ALLOW": _raw_camp("CAMP-ALLOW", (w_adj,)),
            "CAMP-BLOCK": _raw_camp("CAMP-BLOCK", (w_ov,)),
        }
        scattered = [_scattered("CAMP-ALLOW"), _scattered("CAMP-BLOCK")]
        res = svc.rerank(scattered, raw_map, convoy)
        self.assertEqual([c.camp_id for c in res.final_slate], ["CAMP-ALLOW"])
        self.assertEqual([e.camp_id for e in res.excluded_camps], ["CAMP-BLOCK"])
        self.assertEqual(res.excluded_camps[0].window_id, "DW-1S")

    def test_benign_clear_wind_window_above_min_visibility_is_allowed(self) -> None:
        svc = DuststormAgeRerankService()
        convoy = _convoy(1000, 2000)
        clear_window = DustWindowRaw("DW-CLEAR", 1200, 1800, 80.0, 1200.0, "ADVISORY")
        res = svc.rerank(
            [_scattered("CAMP-CLEAR")],
            {"CAMP-CLEAR": _raw_camp("CAMP-CLEAR", (clear_window,))},
            convoy,
        )
        self.assertEqual(len(res.final_slate), 1)
        self.assertEqual(len(res.excluded_camps), 0)

    def test_freshness_decay_promotes_newer_observation_and_flags_stale(self) -> None:
        cfg = FreshnessRerankConfig("h1", 1, half_life_minutes=60.0, min_visibility_m=450.0, stale_cutoff_minutes=300.0, freshness_weight=0.4)
        svc = DuststormAgeRerankService(cfg)
        convoy = _convoy(1000, 2000)
        raw_map = {
            "CAMP-FRESH": _raw_camp("CAMP-FRESH", (), age=5.0),
            "CAMP-STALE": _raw_camp("CAMP-STALE", (), age=420.0),
        }
        res = svc.rerank(
            [_scattered("CAMP-STALE", 0.85, 420.0), _scattered("CAMP-FRESH", 0.85, 5.0)],
            raw_map,
            convoy,
        )
        self.assertEqual(res.final_slate[0].camp_id, "CAMP-FRESH")
        self.assertFalse(res.final_slate[0].stale_warning)
        self.assertTrue(res.final_slate[1].stale_warning)

    def test_negative_telemetry_age_clamped_to_zero_without_boosting(self) -> None:
        svc = DuststormAgeRerankService()
        f_neg, _ = svc.compute_freshness_factor(-45.0)
        f_zero, _ = svc.compute_freshness_factor(0.0)
        self.assertEqual(f_neg, 1.0)
        self.assertEqual(f_zero, 1.0)

    def test_lockout_cache_hits_and_clears_on_config_hash_invalidation(self) -> None:
        svc = DuststormAgeRerankService()
        convoy = _convoy(1000, 2000)
        raw_map = {"CAMP-1": _raw_camp("CAMP-1", ())}
        scattered = [_scattered("CAMP-1")]

        r1 = svc.rerank(scattered, raw_map, convoy)
        r2 = svc.rerank(scattered, raw_map, convoy)
        self.assertEqual(r1.cache_misses, 1)
        self.assertEqual(r2.cache_hits, 1)

        svc.invalidate_cache("hash-v3", version=3, reason="POLICY_UPDATE")
        self.assertEqual(svc.cache_size, 0)
        self.assertEqual(svc.invalidation_count, 1)
        self.assertEqual(svc.active_config_hash, "hash-v3")


if __name__ == "__main__":
    unittest.main()
