import math
import unittest

from dune_camp_rank.convoy_ctx_prep import PreparedCampSlice
from dune_camp_rank.sandslope_welford_norm import (
    SandslopeWelfordNormalizer,
    WelfordChannelAccumulator,
)


def _make_camp(cid: str, slip: float | None, comp: float | None, therm: float | None) -> PreparedCampSlice:
    return PreparedCampSlice(
        camp_id=cid,
        camp_name=cid,
        dune_grade="moderate_ridge",
        basin_morph="barchan_hollow",
        slip_face_angle_deg=slip,
        sand_compaction_kpa=comp,
        surface_thermal_c=therm,
        raw_logit=1.0,
        telemetry_age_min=10.0,
        dust_windows=(),
    )


class TestSandslopeWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = SandslopeWelfordNormalizer()

    def test_welford_avoids_catastrophic_cancellation_on_1e5_offset(self) -> None:
        offset = 100000.0
        camps = [
            _make_camp("C1", offset + 0.1, 300.0, 30.0),
            _make_camp("C2", offset + 0.2, 320.0, 32.0),
            _make_camp("C3", offset + 0.3, 340.0, 34.0),
        ]
        res = self.normalizer.normalize_batch(camps)
        slip_stats = res.channel_stats["slip_face_angle_deg"]
        expected_var = ((0.1 - 0.2) ** 2 + 0.0 + (0.3 - 0.2) ** 2) / 3.0
        self.assertFalse(slip_stats.zero_variance_fallback)
        self.assertAlmostEqual(slip_stats.mean, offset + 0.2, places=9)
        self.assertAlmostEqual(slip_stats.variance, expected_var, places=10)
        self.assertAlmostEqual(res.features[0].slip_angle_z, -math.sqrt(1.5), places=6)
        self.assertAlmostEqual(res.features[2].slip_angle_z, math.sqrt(1.5), places=6)

    def test_zero_variance_channel_falls_back_without_div_by_zero(self) -> None:
        camps = [
            _make_camp("C1", 25.0, 310.0, 35.0),
            _make_camp("C2", 25.0, 310.0, 35.0),
            _make_camp("C3", 25.0, 310.0, 35.0),
        ]
        res = self.normalizer.normalize_batch(camps)
        for stats in res.channel_stats.values():
            self.assertTrue(stats.zero_variance_fallback)
            self.assertEqual(stats.std_dev, 0.0)
        for feat in res.features:
            self.assertEqual(feat.slip_angle_z, 0.0)
            self.assertEqual(feat.compaction_z, 0.0)
            self.assertEqual(feat.thermal_load_z, 0.0)
            self.assertEqual(len(feat.degenerate_metrics), 3)

    def test_single_sample_triggers_zero_variance_fallback(self) -> None:
        res = self.normalizer.normalize_batch([_make_camp("C1", 28.0, 310.0, 36.0)])
        self.assertTrue(res.channel_stats["slip_face_angle_deg"].zero_variance_fallback)
        self.assertEqual(res.features[0].composite_terrain_load, 0.0)

    def test_non_finite_values_are_skipped_without_poisoning_mean(self) -> None:
        camps = [
            _make_camp("C1", 10.0, 200.0, 20.0),
            _make_camp("C2", None, float("nan"), float("inf")),
            _make_camp("C3", 20.0, 400.0, 40.0),
        ]
        res = self.normalizer.normalize_batch(camps)
        self.assertEqual(res.skipped_non_finite, 3)
        self.assertAlmostEqual(res.channel_stats["slip_face_angle_deg"].mean, 15.0, places=9)
        self.assertEqual(res.features[1].slip_angle_z, 0.0)
        self.assertIn("slip_face_angle_deg:non_finite", res.features[1].degenerate_metrics)

    def test_order_invariant_normalization_under_permutation(self) -> None:
        camps = [
            _make_camp("C-A", 12.0, 390.0, 27.0),
            _make_camp("C-B", 24.0, 310.0, 34.0),
            _make_camp("C-C", 33.0, 250.0, 41.0),
        ]
        res_fwd = self.normalizer.normalize_batch(camps)
        res_rev = self.normalizer.normalize_batch(list(reversed(camps)))
        map_fwd = {f.camp_id: f for f in res_fwd.features}
        map_rev = {f.camp_id: f for f in res_rev.features}
        for cid in map_fwd:
            self.assertEqual(map_fwd[cid].slip_angle_z, map_rev[cid].slip_angle_z)
            self.assertEqual(map_fwd[cid].composite_terrain_load, map_rev[cid].composite_terrain_load)

    def test_parallel_welford_snapshot_merge_matches_single_pass(self) -> None:
        values = [100001.1, 100001.4, 100001.9, 100002.3, 100002.8]
        full = WelfordChannelAccumulator("slip_face_angle_deg")
        left = WelfordChannelAccumulator("slip_face_angle_deg")
        right = WelfordChannelAccumulator("slip_face_angle_deg")
        for idx, v in enumerate(values):
            full.update(v)
            (left if idx < 2 else right).update(v)
        merged = WelfordChannelAccumulator.merge_snapshots(left.snapshot(), right.snapshot())
        s_full = full.finalize()
        s_merged = merged.finalize()
        self.assertEqual(s_full.count, s_merged.count)
        self.assertAlmostEqual(s_full.mean, s_merged.mean, places=10)
        self.assertAlmostEqual(s_full.variance, s_merged.variance, places=10)


if __name__ == "__main__":
    unittest.main()
