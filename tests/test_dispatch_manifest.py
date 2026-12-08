import dataclasses
import io
import json
import random
import tempfile
import threading
import time
import tracemalloc
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from dune_camp_rank.cli import main as cli_main
from dune_camp_rank.dispatch_manifest import (
    DECISION_HELD,
    DECISION_RELEASED,
    DispatchManifestConfig,
    DispatchManifestService,
    NaiveDispatchProcessor,
    TerrainReading,
)
from dune_camp_rank.pipeline import DuneCampRankingOrchestrator, resolve_default_paths
from dune_camp_rank.server import create_server

TEST_CONFIG = DispatchManifestConfig(config_hash="test-cfg-v1", version=1)
FIXED_NOW = 1767225600


def _reading(
    cid: str,
    slip: float | None,
    comp: float | None,
    therm: float | None,
    calibration: str = "CAL-A",
) -> TerrainReading:
    return TerrainReading(
        camp_id=cid,
        slip_face_angle=slip,
        sand_compaction=comp,
        surface_thermal=therm,
        calibration_id=calibration,
        observed_utc=FIXED_NOW,
    )


def _base_readings(n: int = 12, seed: int = 7) -> list[TerrainReading]:
    rng = random.Random(seed)
    readings = []
    for i in range(n):
        readings.append(
            _reading(
                f"CAMP-{i:03d}",
                32.0 + rng.uniform(-6.0, 6.0),
                320.0 + rng.uniform(-60.0, 60.0),
                46.0 + rng.uniform(-8.0, 8.0),
            )
        )
    return readings


def _affine_transform(
    readings: list[TerrainReading],
    slip_scale: float = 1.0,
    slip_shift: float = 0.0,
    comp_scale: float = 1.0,
    comp_shift: float = 0.0,
    therm_scale: float = 1.0,
    therm_shift: float = 0.0,
) -> list[TerrainReading]:
    out = []
    for r in readings:
        out.append(
            TerrainReading(
                camp_id=r.camp_id,
                slip_face_angle=None if r.slip_face_angle is None else slip_scale * r.slip_face_angle + slip_shift,
                sand_compaction=None if r.sand_compaction is None else comp_scale * r.sand_compaction + comp_shift,
                surface_thermal=None if r.surface_thermal is None else therm_scale * r.surface_thermal + therm_shift,
                calibration_id=r.calibration_id,
                observed_utc=r.observed_utc,
            )
        )
    return out


def _issue(readings: list[TerrainReading], now_utc: int = FIXED_NOW):
    svc = DispatchManifestService(TEST_CONFIG)
    svc.ingest_readings(readings)
    return svc.issue_manifest("CONVOY-T", now_utc=now_utc)


class TestAffineInvariance(unittest.TestCase):
    """地形仪换单位（缩放）或挪零点（平移）不得改判。"""

    def test_unit_change_and_zero_shift_preserve_ranking_and_release(self) -> None:
        base = _base_readings(16)
        manifest_base = _issue(base)

        # 滑沙角挪零点 +1e5（高偏移测绘基准），紧实度 kPa→Pa（×1000），
        # 温度 °C→°F（×1.8+32）
        transformed = _affine_transform(
            base,
            slip_shift=100000.0,
            comp_scale=1000.0,
            therm_scale=1.8,
            therm_shift=32.0,
        )
        manifest_conv = _issue(transformed)

        self.assertEqual(manifest_base.released_camp_ids, manifest_conv.released_camp_ids)
        self.assertEqual(manifest_base.held_camp_ids, manifest_conv.held_camp_ids)
        base_by_id = {e.camp_id: e for e in manifest_base.entries}
        for entry in manifest_conv.entries:
            ref = base_by_id[entry.camp_id]
            self.assertEqual(ref.decision, entry.decision)
            self.assertEqual(ref.rank, entry.rank)
            self.assertAlmostEqual(ref.release_score, entry.release_score, places=6)
            self.assertAlmostEqual(ref.composite_load, entry.composite_load, places=6)

    def test_negative_free_scale_shift_only_preserves_decisions(self) -> None:
        base = _base_readings(10, seed=11)
        manifest_base = _issue(base)
        shifted = _affine_transform(base, slip_shift=-273.15, comp_shift=1e6, therm_shift=-40.0)
        manifest_shift = _issue(shifted)
        self.assertEqual(manifest_base.released_camp_ids, manifest_shift.released_camp_ids)
        self.assertEqual(manifest_base.held_camp_ids, manifest_shift.held_camp_ids)

    def test_constant_channel_stays_degenerate_under_unit_change(self) -> None:
        # 恒定通道在任何单位/零点下都必须判为退化，不得因绝对阈值改判
        readings = [
            _reading("C1", 25.0, 310.0, 35.0),
            _reading("C2", 25.0, 310.0, 35.0),
            _reading("C3", 25.0, 310.0, 35.0),
        ]
        m1 = _issue(readings)
        scaled = _affine_transform(readings, comp_scale=1e6, therm_shift=273.15)
        m2 = _issue(scaled)
        self.assertEqual(m1.released_camp_ids, m2.released_camp_ids)
        self.assertEqual(m1.held_camp_ids, m2.held_camp_ids)


class TestBatchDeliveryConsistency(unittest.TestCase):
    """等价读数分批或整批送到，名次和放行结果应一致。"""

    def test_batched_delivery_matches_single_shot_bit_for_bit(self) -> None:
        readings = _base_readings(40, seed=23)

        whole = DispatchManifestService(TEST_CONFIG)
        whole.ingest_readings(readings)
        m_whole = whole.issue_manifest("CONVOY-B", now_utc=FIXED_NOW)

        batched = DispatchManifestService(TEST_CONFIG)
        rng = random.Random(99)
        shuffled = list(readings)
        rng.shuffle(shuffled)
        batch_size = 6
        for i in range(0, len(shuffled), batch_size):
            batched.ingest_readings(shuffled[i : i + batch_size])
        m_batched = batched.issue_manifest("CONVOY-B", now_utc=FIXED_NOW)

        self.assertEqual(m_whole.manifest_hash, m_batched.manifest_hash)
        self.assertEqual(m_whole.released_camp_ids, m_batched.released_camp_ids)
        self.assertEqual(m_whole.held_camp_ids, m_batched.held_camp_ids)
        self.assertEqual(
            [e.entry_digest for e in m_whole.entries],
            [e.entry_digest for e in m_batched.entries],
        )

    def test_supplementary_reading_updates_only_after_ingest(self) -> None:
        readings = _base_readings(8, seed=31)
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(readings[:5])
        svc.ingest_readings(readings[5:])
        m_staged = svc.issue_manifest("CONVOY-B2", now_utc=FIXED_NOW)
        m_whole = _issue(readings)
        self.assertEqual(
            [e.entry_digest for e in m_staged.entries],
            [e.entry_digest for e in m_whole.entries],
        )


class TestCalibrationRevocation(unittest.TestCase):
    """出单时若校准被撤回，受影响的旧结论不能发出。"""

    def test_revoked_calibration_blocks_affected_conclusions(self) -> None:
        readings = [
            _reading("CAMP-OK-1", 28.0, 330.0, 44.0, "CAL-GOOD"),
            _reading("CAMP-OK-2", 30.0, 340.0, 46.0, "CAL-GOOD"),
            _reading("CAMP-OLD-1", 29.0, 335.0, 45.0, "CAL-STALE"),
            _reading("CAMP-OLD-2", 27.0, 325.0, 43.0, "CAL-STALE"),
        ]
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(readings)
        m1 = svc.issue_manifest("CONVOY-C", now_utc=FIXED_NOW)
        self.assertEqual(set(m1.released_camp_ids), {"CAMP-OK-1", "CAMP-OK-2", "CAMP-OLD-1", "CAMP-OLD-2"})

        svc.revoke_calibration("CAL-STALE", revoked_utc=FIXED_NOW + 60, reason="drift-detected")
        m2 = svc.issue_manifest("CONVOY-C", now_utc=FIXED_NOW + 120)
        self.assertEqual(set(m2.released_camp_ids), {"CAMP-OK-1", "CAMP-OK-2"})
        self.assertEqual(set(m2.held_camp_ids), {"CAMP-OLD-1", "CAMP-OLD-2"})
        reasons = {e.camp_id: e.reason_codes for e in m2.entries}
        self.assertIn("CALIBRATION_REVOKED", reasons["CAMP-OLD-1"])
        self.assertIn("CALIBRATION_REVOKED", reasons["CAMP-OLD-2"])
        self.assertEqual(m2.revoked_calibration_ids, ("CAL-STALE",))

    def test_recalibrated_late_reading_reenters_after_revocation(self) -> None:
        readings = [
            _reading("CAMP-A", 28.0, 330.0, 44.0, "CAL-STALE"),
            _reading("CAMP-B", 30.0, 340.0, 46.0, "CAL-STALE"),
            _reading("CAMP-C", 27.0, 325.0, 43.0, "CAL-STALE"),
        ]
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(readings)
        svc.revoke_calibration("CAL-STALE", revoked_utc=FIXED_NOW + 60)
        m1 = svc.issue_manifest("CONVOY-C2", now_utc=FIXED_NOW + 120)
        self.assertEqual(m1.released_camp_ids, ())
        self.assertEqual(set(m1.held_camp_ids), {"CAMP-A", "CAMP-B", "CAMP-C"})

        # 迟到补测使用新校准周期，足以证明安全 → 重新入单
        svc.ingest_readings([_reading("CAMP-B", 30.1, 341.0, 46.1, "CAL-2026Q3")])
        m2 = svc.issue_manifest("CONVOY-C2", now_utc=FIXED_NOW + 240)
        self.assertEqual(m2.released_camp_ids, ("CAMP-B",))
        self.assertEqual(m2.reinstated_camp_ids, ("CAMP-B",))
        self.assertEqual(set(m2.held_camp_ids), {"CAMP-A", "CAMP-C"})


class TestPartialHoldAndReinstatement(unittest.TestCase):
    """偏僻沙脊来不及补测：只扣受影响营地，不拖整单；补测达标后重新入单。"""

    def test_missing_reading_holds_single_camp_not_whole_manifest(self) -> None:
        readings = _base_readings(6, seed=41)
        ridge = _reading("CAMP-RIDGE", None, None, None)
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(readings + [ridge])
        manifest = svc.issue_manifest("CONVOY-P", now_utc=FIXED_NOW)

        # 已证实安全的路段照常放行，整单不被扣下
        self.assertEqual(len(manifest.released_camp_ids), 6)
        self.assertEqual(manifest.held_camp_ids, ("CAMP-RIDGE",))
        held_entry = next(e for e in manifest.entries if e.camp_id == "CAMP-RIDGE")
        self.assertEqual(held_entry.decision, DECISION_HELD)
        self.assertTrue(any(code.startswith("READING_MISSING") for code in held_entry.reason_codes))

    def test_late_survey_reinstates_held_ridge(self) -> None:
        readings = _base_readings(6, seed=43)
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(readings + [_reading("CAMP-RIDGE", None, None, None)])
        m1 = svc.issue_manifest("CONVOY-P2", now_utc=FIXED_NOW)
        self.assertEqual(m1.held_camp_ids, ("CAMP-RIDGE",))

        svc.ingest_readings([_reading("CAMP-RIDGE", 31.0, 335.0, 45.0, "CAL-A")])
        m2 = svc.issue_manifest("CONVOY-P2", now_utc=FIXED_NOW + 300)
        self.assertIn("CAMP-RIDGE", m2.released_camp_ids)
        self.assertEqual(m2.reinstated_camp_ids, ("CAMP-RIDGE",))
        self.assertEqual(m2.held_camp_ids, ())

    def test_late_survey_still_hazardous_stays_held(self) -> None:
        readings = _base_readings(6, seed=47)
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(readings + [_reading("CAMP-RIDGE", None, None, None)])
        svc.issue_manifest("CONVOY-P3", now_utc=FIXED_NOW)
        # 补测到了，但数据显示是险坡 → 继续扣下，不得因“补测到了”就放行
        svc.ingest_readings([_reading("CAMP-RIDGE", 95.0, 60.0, 120.0, "CAL-A")])
        m2 = svc.issue_manifest("CONVOY-P3", now_utc=FIXED_NOW + 300)
        self.assertEqual(m2.held_camp_ids, ("CAMP-RIDGE",))
        self.assertEqual(m2.reinstated_camp_ids, ())
        entry = next(e for e in m2.entries if e.camp_id == "CAMP-RIDGE")
        self.assertIn("HAZARDOUS_SLOPE_HOLD", entry.reason_codes)


class TestManifestVerifiability(unittest.TestCase):
    """领队可独立重算核查发车单；篡改任何结论都会破坏摘要。"""

    def test_manifest_and_chain_verify_ok(self) -> None:
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(_base_readings(8, seed=53))
        m1 = svc.issue_manifest("CONVOY-V", now_utc=FIXED_NOW)
        svc.ingest_readings([_reading("CAMP-NEW", 29.0, 330.0, 44.0)])
        m2 = svc.issue_manifest("CONVOY-V", now_utc=FIXED_NOW + 60)

        self.assertTrue(svc.verify_manifest(m1).valid)
        self.assertTrue(svc.verify_manifest(m2).valid)
        self.assertEqual(m2.prev_manifest_hash, m1.manifest_hash)
        chain = svc.verify_chain()
        self.assertTrue(chain.valid)
        self.assertEqual(chain.checked_manifests, 2)

    def test_tampered_entry_decision_breaks_digest(self) -> None:
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(_base_readings(6, seed=59))
        manifest = svc.issue_manifest("CONVOY-V2", now_utc=FIXED_NOW)

        forged_entry = dataclasses.replace(manifest.entries[0], decision=DECISION_HELD)
        forged = dataclasses.replace(
            manifest,
            entries=(forged_entry,) + manifest.entries[1:],
        )
        result = svc.verify_manifest(forged)
        self.assertFalse(result.valid)
        self.assertEqual(result.error_code, "ENTRY_DIGEST_MISMATCH")
        self.assertEqual(result.broken_camp_id, forged_entry.camp_id)

    def test_tampered_manifest_head_breaks_hash(self) -> None:
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(_base_readings(6, seed=61))
        manifest = svc.issue_manifest("CONVOY-V3", now_utc=FIXED_NOW)
        forged = dataclasses.replace(manifest, convoy_id="CONVOY-FORGED")
        result = svc.verify_manifest(forged)
        self.assertFalse(result.valid)
        self.assertEqual(result.error_code, "MANIFEST_HASH_MISMATCH")

    def test_broken_prev_link_detected_by_chain_verification(self) -> None:
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(_base_readings(5, seed=67))
        svc.issue_manifest("CONVOY-V4", now_utc=FIXED_NOW)
        m2 = svc.issue_manifest("CONVOY-V4", now_utc=FIXED_NOW + 60)
        forged = dataclasses.replace(m2, prev_manifest_hash="0" * 64)
        svc._manifests[1] = forged  # 模拟链上记录被替换
        chain = svc.verify_chain()
        self.assertFalse(chain.valid)
        self.assertEqual(chain.error_code, "PREV_HASH_MISMATCH")
        self.assertEqual(chain.broken_seq_no, 2)

    def test_export_atomic_json_roundtrip(self) -> None:
        svc = DispatchManifestService(TEST_CONFIG)
        svc.ingest_readings(_base_readings(5, seed=71))
        svc.issue_manifest("CONVOY-V5", now_utc=FIXED_NOW)
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "manifest_export.json"
            receipt = svc.export_manifest_json(dest)
            self.assertTrue(dest.is_file())
            self.assertEqual(receipt.manifests_exported, 1)
            payload = json.loads(dest.read_text(encoding="utf-8"))
            self.assertTrue(payload["chain_verification"]["valid"])
            self.assertEqual(len(payload["manifests"]), 1)


class TestOrchestratorIntegration(unittest.TestCase):
    def test_build_dispatch_manifest_end_to_end_with_late_readings(self) -> None:
        defaults = resolve_default_paths()
        data = json.loads(
            (defaults["sample_dir"] / "dispatch_readings_nominal.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = DuneCampRankingOrchestrator(db_path=Path(tmpdir) / "dispatch.sqlite")
            try:
                res = orch.build_dispatch_manifest(
                    data["convoy"],
                    data["camps"],
                    late_readings=data["late_readings"],
                    revoke_calibration_ids=data["revoked_calibration_ids"],
                )
                m1 = res["manifest"]
                # 偏僻沙脊缺测：单独扣下，不拖整单
                self.assertIn("CAMP-RIDGE-09", m1["held_camp_ids"])
                # 旧校准被撤回：受影响结论不得发出
                self.assertIn("CAMP-LEGACY-03", m1["held_camp_ids"])
                # 险坡扣下
                self.assertIn("CAMP-STEEP-07", m1["held_camp_ids"])
                # 已证实安全路段照常放行
                self.assertIn("CAMP-R01", m1["released_camp_ids"])
                self.assertGreaterEqual(len(m1["released_camp_ids"]), 5)
                self.assertTrue(res["verification"]["valid"])

                m2 = res["reissued_manifest"]
                # 迟到补测足以证明安全 → 重新入单
                self.assertIn("CAMP-RIDGE-09", m2["released_camp_ids"])
                self.assertIn("CAMP-LEGACY-03", m2["released_camp_ids"])
                self.assertIn("CAMP-RIDGE-09", m2["reinstated_camp_ids"])
                # 险坡依旧扣下
                self.assertIn("CAMP-STEEP-07", m2["held_camp_ids"])
                self.assertTrue(res["chain_verification"]["valid"])
                self.assertEqual(res["chain_verification"]["checked_manifests"], 2)
                self.assertIn("audit_entry", res)
            finally:
                orch.close()

    def test_policy_publish_syncs_dispatch_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = DuneCampRankingOrchestrator(db_path=Path(tmpdir) / "dispatch_pol.sqlite")
            try:
                old_hash = orch.dispatch.active_config_hash
                rev, _ = orch.publish_policy(
                    expected_version=1,
                    payload={"dispatch_hazard_hold_load": 2.4, "min_visibility_m": 700.0},
                )
                self.assertNotEqual(old_hash, rev.config_hash)
                self.assertEqual(orch.dispatch.active_config_hash, rev.config_hash)
            finally:
                orch.close()


class TestCliAndHttpSurface(unittest.TestCase):
    def test_cli_dispatch_subcommand(self) -> None:
        defaults = resolve_default_paths()
        sample = defaults["sample_dir"] / "dispatch_readings_nominal.json"
        with tempfile.TemporaryDirectory() as tmpdir:
            export_path = str(Path(tmpdir) / "dispatch_export.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "--db-path", str(Path(tmpdir) / "cli.sqlite"),
                    "dispatch", "--input", str(sample), "--export", export_path,
                ])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertIn("manifest", out)
            self.assertIn("CAMP-RIDGE-09", out["manifest"]["held_camp_ids"])
            self.assertIn("CAMP-RIDGE-09", out["reissued_manifest"]["released_camp_ids"])
            self.assertTrue(Path(export_path).is_file())

    @staticmethod
    def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_http_dispatch_and_revoke_endpoints(self) -> None:
        defaults = resolve_default_paths()
        data = json.loads(
            (defaults["sample_dir"] / "dispatch_readings_nominal.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            srv = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmpdir) / "http.sqlite"))
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                st, routes = self._http_json(f"{base}/routes")
                self.assertEqual(st, 200)
                paths = [r["path"] for r in routes["routes"]]
                self.assertIn("/api/dune/dispatch", paths)
                self.assertIn("/api/dune/dispatch/revoke", paths)

                st1, res1 = self._http_json(
                    f"{base}/api/dune/dispatch",
                    method="POST",
                    payload={"convoy": data["convoy"], "camps": data["camps"]},
                )
                self.assertEqual(st1, 200)
                self.assertIn("CAMP-R01", res1["manifest"]["released_camp_ids"])

                # 出单间隙校准被撤回 → 下一张单受影响结论不得发出
                st2, _ = self._http_json(
                    f"{base}/api/dune/dispatch/revoke",
                    method="POST",
                    payload={"calibration_id": "CAL-2026Q2-A", "reason": "probe drift"},
                )
                self.assertEqual(st2, 200)

                st3, res3 = self._http_json(
                    f"{base}/api/dune/dispatch",
                    method="POST",
                    payload={"convoy": data["convoy"], "camps": data["camps"]},
                )
                self.assertEqual(st3, 200)
                self.assertNotIn("CAMP-R01", res3["manifest"]["released_camp_ids"])
                self.assertIn("CAMP-R01", res3["manifest"]["held_camp_ids"])

                st4, bad = self._http_json(
                    f"{base}/api/dune/dispatch", method="POST", payload={"convoy": {}}
                )
                self.assertEqual(st4, 400)
                self.assertEqual(bad["error"], "InvalidPayload")
            finally:
                srv.shutdown()
                srv.orchestrator.close()
                srv.server_close()
                thread.join(timeout=3)


class TestPerformance100k(unittest.TestCase):
    """十万条读数：增量引擎耗时降两成，峰值内存不超基线 1.5 倍，结论逐位一致。"""

    @staticmethod
    def _readings(n: int) -> list[TerrainReading]:
        rng = random.Random(20261208)
        return [
            TerrainReading(
                camp_id=f"CAMP-{i:06d}",
                slip_face_angle=rng.gauss(32.0, 4.5),
                sand_compaction=rng.gauss(320.0, 45.0),
                surface_thermal=rng.gauss(46.0, 6.0),
                calibration_id="CAL-BENCH",
                observed_utc=FIXED_NOW,
            )
            for i in range(n)
        ]

    @staticmethod
    def _chunks(readings: list[TerrainReading], batches: int) -> list[list[TerrainReading]]:
        size = max(1, (len(readings) + batches - 1) // batches)
        return [readings[i : i + size] for i in range(0, len(readings), size)]

    @staticmethod
    def _entry_key(entries) -> list[tuple]:
        return [
            (e.camp_id, e.decision, e.rank, e.release_score, e.composite_load, e.entry_digest)
            for e in entries
        ]

    def test_incremental_engine_meets_time_and_memory_budget(self) -> None:
        n = 100_000
        readings = self._readings(n)

        # 相位 A：耗时（不挂内存探针，20 批送达）
        chunks = self._chunks(readings, 20)
        t0 = time.perf_counter()
        naive = NaiveDispatchProcessor(TEST_CONFIG)
        for chunk in chunks:
            naive.ingest_readings(chunk)
        naive_entries = naive.last_entries
        naive_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        svc = DispatchManifestService(TEST_CONFIG)
        for chunk in chunks:
            svc.ingest_readings(chunk)
        manifest = svc.issue_manifest("CONVOY-BENCH", now_utc=FIXED_NOW)
        opt_time = time.perf_counter() - t0

        self.assertEqual(
            self._entry_key(naive_entries),
            self._entry_key(manifest.entries),
            "增量引擎与基线的最终名次/放行结果必须逐位一致",
        )
        time_ratio = opt_time / naive_time

        # 相位 B：峰值内存（tracemalloc；峰值形态与批次数无关，4 批即可）
        del naive, naive_entries, svc, manifest
        mem_chunks = self._chunks(readings, 4)

        tracemalloc.start()
        naive = NaiveDispatchProcessor(TEST_CONFIG)
        for chunk in mem_chunks:
            naive.ingest_readings(chunk)
        naive_entries = naive.last_entries
        _, naive_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del naive, naive_entries

        tracemalloc.start()
        svc = DispatchManifestService(TEST_CONFIG)
        for chunk in mem_chunks:
            svc.ingest_readings(chunk)
        svc.issue_manifest("CONVOY-BENCH", now_utc=FIXED_NOW)
        _, opt_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        mem_ratio = opt_peak / naive_peak
        print(
            f"\n[perf] n={n} time: naive={naive_time:.3f}s opt={opt_time:.3f}s ratio={time_ratio:.3f} "
            f"| peak_mem: naive={naive_peak / 1e6:.1f}MB opt={opt_peak / 1e6:.1f}MB ratio={mem_ratio:.3f}"
        )
        self.assertLessEqual(time_ratio, 0.80, "耗时需较基线降两成")
        self.assertLessEqual(mem_ratio, 1.50, "峰值内存不得超基线 1.5 倍")


if __name__ == "__main__":
    unittest.main()
