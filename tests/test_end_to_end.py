import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from dune_camp_rank.cli import main as cli_main
from dune_camp_rank.pipeline import DuneCampRankingOrchestrator, resolve_default_paths
from dune_camp_rank.server import create_server


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestEndToEnd(unittest.TestCase):
    def test_orchestrator_nominal_pipeline_scatters_grades_and_excludes_dust_storm(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = DuneCampRankingOrchestrator(db_path=Path(tmpdir) / "e2e.sqlite")
            try:
                res = orch.run_demo()
                self.assertEqual(res["storage_mode"], "SQLITE_WAL")
                final_ids = [c["camp_id"] for c in res["rerank_result"]["final_slate"]]
                excluded_ids = [c["camp_id"] for c in res["rerank_result"]["excluded_camps"]]
                self.assertIn("CAMP-A05", excluded_ids)
                self.assertIn("CAMP-A02", final_ids)
                self.assertTrue(res["diversity_mix"]["conservation_sum_ok"])
                self.assertTrue(res["chain_verification"]["valid"])
                self.assertEqual(res["ndcg_eval"]["valid_queries"], 1)
            finally:
                orch.close()

    def test_cli_demo_and_degraded_exit_zero_with_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertIn("rerank_result", demo_out)

        buf_deg = io.StringIO()
        with redirect_stdout(buf_deg):
            rc_deg = cli_main(["degraded"])
        self.assertEqual(rc_deg, 0)
        deg_out = json.loads(buf_deg.getvalue())
        self.assertEqual(deg_out["storage_mode"], "READ_ONLY_FALLBACK")
        self.assertIn("CAMP-D04", [c["camp_id"] for c in deg_out["rerank_result"]["excluded_camps"]])
        self.assertIn("CAMP-D03", [c["camp_id"] for c in deg_out["rerank_result"]["final_slate"]])

    def test_cli_rank_policy_and_ndcg_subcommands(self) -> None:
        defaults = resolve_default_paths()
        nominal_file = defaults["sample_dir"] / "convoy_camps_nominal.json"
        eval_file = defaults["sample_dir"] / "ndcg_eval_cases.json"
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            db_path = str(root / "cli.sqlite")
            export_path = str(root / "audit_export.json")
            payload_path = root / "new_pol.json"
            payload_path.write_text(json.dumps({"min_visibility_m": 650.0, "temperature": 1.4}), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = cli_main(["--db-path", db_path, "rank", "--input", str(nominal_file), "--export-log", export_path])
            self.assertEqual(rc1, 0)
            self.assertTrue(Path(export_path).is_file())

            buf_pub = io.StringIO()
            with redirect_stdout(buf_pub):
                rc2 = cli_main([
                    "--db-path", db_path, "policy", "publish",
                    "--expected-version", "1", "--payload-file", str(payload_path),
                ])
            self.assertEqual(rc2, 0)
            pub_out = json.loads(buf_pub.getvalue())
            self.assertEqual(pub_out["revision"]["version"], 2)

            buf_ndcg = io.StringIO()
            with redirect_stdout(buf_ndcg):
                rc3 = cli_main(["--db-path", db_path, "ndcg", "--input", str(eval_file), "--k", "5"])
            self.assertEqual(rc3, 0)
            ndcg_out = json.loads(buf_ndcg.getvalue())
            self.assertEqual(ndcg_out["total_queries"], 4)

    def test_http_server_rank_logs_and_ndcg_roundtrip(self) -> None:
        defaults = resolve_default_paths()
        nominal = json.loads((defaults["sample_dir"] / "convoy_camps_nominal.json").read_text(encoding="utf-8"))
        eval_cases = json.loads((defaults["sample_dir"] / "ndcg_eval_cases.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmpdir:
            srv = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmpdir) / "http.sqlite"))
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                st_h, health = _http_json(f"{base}/healthz")
                self.assertEqual(st_h, 200)
                self.assertEqual(health["status"], "ok")

                st_r, routes = _http_json(f"{base}/routes")
                self.assertEqual(st_r, 200)
                self.assertGreaterEqual(len(routes["routes"]), 8)

                st_rk, rank_res = _http_json(f"{base}/api/dune/rank", method="POST", payload=nominal)
                self.assertEqual(st_rk, 200)
                self.assertIn("final_slate", rank_res["rerank_result"])

                st_lg, logs = _http_json(f"{base}/api/dune/logs")
                self.assertEqual(st_lg, 200)
                self.assertEqual(len(logs["entries"]), 1)
                self.assertTrue(logs["chain_verification"]["valid"])

                st_ev, ev_res = _http_json(f"{base}/api/dune/ndcg", method="POST", payload=eval_cases)
                self.assertEqual(st_ev, 200)
                self.assertEqual(ev_res["total_queries"], 4)
            finally:
                srv.shutdown()
                srv.orchestrator.close()
                srv.server_close()
                thread.join(timeout=3)

    def test_http_server_policy_publish_conflict_and_rollback_propagates_to_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            srv = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmpdir) / "http_pol.sqlite"))
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                st_get, pol = _http_json(f"{base}/api/dune/policies")
                self.assertEqual(st_get, 200)
                v1_hash = pol["active"]["config_hash"]

                st_pub, pub = _http_json(
                    f"{base}/api/dune/policies/publish",
                    method="POST",
                    payload={"expected_version": 1, "payload": {"min_visibility_m": 820.0}},
                )
                self.assertEqual(st_pub, 200)
                self.assertEqual(pub["revision"]["version"], 2)
                self.assertEqual(
                    set(pub["invalidation"]["notified_modules"]),
                    {"crest_safety_ranker", "duststorm_age_rerank", "bivouac_rank_log"},
                )
                self.assertEqual(srv.orchestrator.ranker.active_config_hash, pub["revision"]["config_hash"])
                self.assertEqual(srv.orchestrator.reranker.active_config_hash, pub["revision"]["config_hash"])
                self.assertEqual(srv.orchestrator.audit_log.active_config_hash, pub["revision"]["config_hash"])

                st_conf, _ = _http_json(
                    f"{base}/api/dune/policies/publish",
                    method="POST",
                    payload={"expected_version": 1, "payload": {"min_visibility_m": 300.0}},
                )
                self.assertEqual(st_conf, 409)

                st_rb, rb = _http_json(
                    f"{base}/api/dune/policies/rollback",
                    method="POST",
                    payload={"target_version": 1, "expected_version": 2},
                )
                self.assertEqual(st_rb, 200)
                self.assertEqual(rb["revision"]["config_hash"], v1_hash)
                self.assertEqual(srv.orchestrator.ranker.active_config_hash, v1_hash)
            finally:
                srv.shutdown()
                srv.orchestrator.close()
                srv.server_close()
                thread.join(timeout=3)

    def test_http_server_rejects_malformed_json_and_missing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            srv = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmpdir) / "http_err.sqlite"))
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                st_bad, body_bad = _http_json(f"{base}/api/dune/rank", method="POST", payload={"convoy": {}})
                self.assertEqual(st_bad, 400)
                self.assertEqual(body_bad["error"], "InvalidPayload")

                st_404, body_404 = _http_json(f"{base}/api/dune/nonexistent")
                self.assertEqual(st_404, 404)
                self.assertEqual(body_404["error"], "NotFound")
            finally:
                srv.shutdown()
                srv.orchestrator.close()
                srv.server_close()
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
