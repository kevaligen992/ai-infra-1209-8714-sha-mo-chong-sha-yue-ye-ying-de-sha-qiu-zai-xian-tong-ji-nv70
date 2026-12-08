import unittest

from dune_camp_rank.convoy_ctx_prep import ConvoyContextService, clean_desert_text


class TestConvoyCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ConvoyContextService()

    def test_clean_desert_text_strips_bom_zw_emoji_and_nfkc(self) -> None:
        dirty = "\ufeffＣＯＮＶＯＹ\u200b-０９🏜️\u200d  "
        self.assertEqual(clean_desert_text(dirty), "CONVOY-09")

    def test_prepare_convoy_clamps_wheelbase_and_beadlock_psi(self) -> None:
        profile = self.svc.prepare_convoy(
            {
                "convoy_id": "C-CLAMP",
                "wheelbase_mm": 5100,
                "tire_beadlock_psi": 4.0,
                "skill_grade": "INVALID",
                "solar_elevation_deg": 7.0,
                "target_window_start_utc": 1767268800,
                "target_window_end_utc": 1767283200,
            }
        )
        self.assertEqual(profile.wheelbase_mm, 3800.0)
        self.assertEqual(profile.tire_beadlock_psi, 8.0)
        self.assertEqual(profile.skill_grade, "ROOKIE_FLAT")
        self.assertTrue(profile.glare_risk_flag)
        self.assertIn("SOLAR_GLARE_EXPOSURE_HIGH", profile.warnings)

    def test_prepare_convoy_repairs_inverted_utc_window(self) -> None:
        profile = self.svc.prepare_convoy(
            {
                "convoy_id": "C-INV",
                "target_window_start_utc": 1767283200,
                "target_window_end_utc": 1767268800,
            }
        )
        self.assertGreater(profile.target_window_end_utc, profile.target_window_start_utc)
        self.assertIn("TARGET_UTC_WINDOW_INVERTED_REPAIRED", profile.warnings)

    def test_prepare_batch_handles_non_finite_and_negative_age(self) -> None:
        batch = self.svc.prepare_batch(
            {"convoy_id": "C-1", "target_window_start_utc": 100, "target_window_end_utc": 200},
            [
                {
                    "camp_id": "\ufeffCAMP\u200b-1",
                    "camp_name": "Ｓｕｎ Dune🚙",
                    "dune_grade": "star_crest",
                    "basin_morph": "star_lee",
                    "slip_face_angle_deg": "NaN",
                    "sand_compaction_kpa": "inf",
                    "surface_thermal_c": 38.0,
                    "raw_logit": "not-a-num",
                    "telemetry_age_min": -12.0,
                }
            ],
        )
        self.assertEqual(len(batch.prepared_camps), 1)
        camp = batch.prepared_camps[0]
        self.assertEqual(camp.camp_id, "CAMP-1")
        self.assertEqual(camp.camp_name, "Sun Dune")
        self.assertIsNone(camp.slip_face_angle_deg)
        self.assertIsNone(camp.sand_compaction_kpa)
        self.assertEqual(camp.raw_logit, 0.0)
        self.assertEqual(camp.telemetry_age_min, 0.0)
        self.assertIn("FUTURE_TELEMETRY_CLAMPED", camp.degraded_flags)

    def test_prepare_batch_rejects_missing_and_duplicate_camp_ids(self) -> None:
        batch = self.svc.prepare_batch(
            {"convoy_id": "C-DUP"},
            [
                {"camp_id": "   ", "camp_name": "Empty"},
                {"camp_id": "CAMP-X", "camp_name": "First"},
                {"camp_id": "CAMP-X", "camp_name": "Second"},
            ],
        )
        self.assertEqual(len(batch.prepared_camps), 1)
        self.assertEqual(len(batch.rejected_camps), 2)
        self.assertEqual(batch.rejected_camps[0]["reason"], "MISSING_CAMP_ID")
        self.assertEqual(batch.rejected_camps[1]["reason"], "DUPLICATE_CAMP_ID")

    def test_prepare_batch_drops_malformed_dust_windows(self) -> None:
        batch = self.svc.prepare_batch(
            {"convoy_id": "C-DW"},
            [
                {
                    "camp_id": "CAMP-DW",
                    "dust_windows": [
                        {"window_id": "BAD-1", "start_utc": 200, "end_utc": 100},
                        "corrupt-entry",
                        {"window_id": "GOOD-1", "start_utc": 100, "end_utc": 200, "visibility_m": 150},
                    ],
                }
            ],
        )
        camp = batch.prepared_camps[0]
        self.assertEqual(len(camp.dust_windows), 1)
        self.assertEqual(camp.dust_windows[0].window_id, "GOOD-1")


if __name__ == "__main__":
    unittest.main()
