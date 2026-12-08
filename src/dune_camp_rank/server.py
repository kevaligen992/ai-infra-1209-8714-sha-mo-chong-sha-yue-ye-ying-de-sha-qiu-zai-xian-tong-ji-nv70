import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from dune_camp_rank.desert_policy_vault import PolicyConflictError, PolicyNotFoundError
from dune_camp_rank.desert_sqlite import ReadOnlyStorageError
from dune_camp_rank.pipeline import DuneCampRankingOrchestrator

PUBLIC_ROUTES = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and storage mode probe"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API inventory"},
    {"method": "GET", "path": "/api/dune/policies", "summary": "Active policy and revision history"},
    {"method": "POST", "path": "/api/dune/policies/publish", "summary": "Optimistic-locked policy publish"},
    {"method": "POST", "path": "/api/dune/policies/rollback", "summary": "Rollback policy to target version"},
    {"method": "POST", "path": "/api/dune/rank", "summary": "Rank convoy camps with slope scatter & dust lockout"},
    {"method": "POST", "path": "/api/dune/dispatch", "summary": "Issue verifiable dispatch manifest with partial holds"},
    {"method": "POST", "path": "/api/dune/dispatch/revoke", "summary": "Revoke an instrument calibration epoch"},
    {"method": "GET", "path": "/api/dune/logs", "summary": "Hash-chained ranking audit log & verification"},
    {"method": "POST", "path": "/api/dune/ndcg", "summary": "Compute NDCG@k, Recall@k, and MRR metrics"},
]


class DuneCampHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        orchestrator: DuneCampRankingOrchestrator,
    ) -> None:
        self.orchestrator = orchestrator
        super().__init__(server_address, DuneCampRequestHandler)


class DuneCampRequestHandler(BaseHTTPRequestHandler):
    server: DuneCampHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        _ = format, args

    def _send_json(self, status: int, body: Any) -> None:
        raw = (json.dumps(body, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = max(0, int(raw_len))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length == 0:
            return {}
        data = self.rfile.read(length)
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        orch = self.server.orchestrator

        if path == "/healthz":
            active = orch.vault.get_active_policy(orch.policy_id)
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "storage_mode": orch.store.storage_mode,
                    "active_policy_id": active.policy_id,
                    "active_version": active.version,
                    "config_hash": active.config_hash,
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": PUBLIC_ROUTES})
            return

        if path == "/api/dune/policies":
            try:
                active = orch.vault.get_active_policy(orch.policy_id)
                revs = orch.vault.list_revisions(orch.policy_id)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "storage_mode": orch.vault.storage_mode,
                        "active": active.to_dict(),
                        "revisions": [r.to_dict() for r in revs],
                        "invalidations": [n.to_dict() for n in orch.vault.invalidation_history],
                    },
                )
            except PolicyNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "PolicyNotFoundError", "message": str(exc)})
            return

        if path == "/api/dune/logs":
            entries = orch.audit_log.list_entries(limit=100)
            verification = orch.audit_log.verify_chain()
            self._send_json(
                HTTPStatus.OK,
                {
                    "storage_mode": orch.store.storage_mode,
                    "cache_epoch": orch.audit_log.cache_epoch,
                    "active_config_hash": orch.audit_log.active_config_hash,
                    "chain_verification": verification.to_dict(),
                    "entries": [e.to_dict() for e in entries],
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NotFound", "path": path})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        orch = self.server.orchestrator

        try:
            body = self._read_json_body()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "InvalidJSON", "message": str(exc)})
            return

        if path == "/api/dune/rank":
            convoy = body.get("convoy")
            camps = body.get("camps")
            if not isinstance(convoy, dict) or not isinstance(camps, list):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "InvalidPayload", "message": "Fields 'convoy' (object) and 'camps' (list) are required"},
                )
                return
            slots = body.get("total_slots")
            res = orch.rank_camps(convoy, camps, total_slots=int(slots) if slots is not None else None)
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/dune/dispatch":
            convoy = body.get("convoy")
            camps = body.get("camps")
            if not isinstance(convoy, dict) or not isinstance(camps, list):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "InvalidPayload", "message": "Fields 'convoy' (object) and 'camps' (list) are required"},
                )
                return
            late_readings = body.get("late_readings")
            revoked = body.get("revoked_calibration_ids") or ()
            res = orch.build_dispatch_manifest(
                convoy,
                camps,
                late_readings=late_readings if isinstance(late_readings, list) else None,
                revoke_calibration_ids=[str(c) for c in revoked],
            )
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/dune/dispatch/revoke":
            calibration_id = body.get("calibration_id")
            if not calibration_id:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "InvalidPayload", "message": "Field 'calibration_id' is required"},
                )
                return
            receipt = orch.dispatch.revoke_calibration(
                str(calibration_id),
                reason=str(body.get("reason") or "api-revoke"),
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "revocation": receipt.to_dict(),
                    "revoked_calibration_ids": orch.dispatch.revoked_calibration_ids,
                },
            )
            return

        if path == "/api/dune/policies/publish":
            if "expected_version" not in body or not isinstance(body.get("payload"), dict):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "InvalidPayload", "message": "Fields 'expected_version' and 'payload' are required"},
                )
                return
            try:
                rev, notice = orch.publish_policy(
                    expected_version=int(body["expected_version"]),
                    payload=body["payload"],
                    actor=str(body.get("actor") or "api-operator"),
                    mode=str(body.get("mode") or "ACTIVE"),
                    comment=str(body.get("comment") or "API publish"),
                    policy_id=body.get("policy_id"),
                )
                self._send_json(HTTPStatus.OK, {"revision": rev.to_dict(), "invalidation": notice.to_dict()})
            except PolicyConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": "PolicyConflictError", "message": str(exc)})
            except ReadOnlyStorageError as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "ReadOnlyStorageError", "message": str(exc)})
            return

        if path == "/api/dune/policies/rollback":
            if "target_version" not in body or "expected_version" not in body:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "InvalidPayload", "message": "Fields 'target_version' and 'expected_version' are required"},
                )
                return
            try:
                rev, notice = orch.rollback_policy(
                    target_version=int(body["target_version"]),
                    expected_version=int(body["expected_version"]),
                    actor=str(body.get("actor") or "api-operator"),
                    comment=str(body.get("comment") or "API rollback"),
                    policy_id=body.get("policy_id"),
                )
                self._send_json(HTTPStatus.OK, {"revision": rev.to_dict(), "invalidation": notice.to_dict()})
            except PolicyNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "PolicyNotFoundError", "message": str(exc)})
            except PolicyConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": "PolicyConflictError", "message": str(exc)})
            except ReadOnlyStorageError as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "ReadOnlyStorageError", "message": str(exc)})
            return

        if path == "/api/dune/ndcg":
            queries = body.get("queries")
            if not isinstance(queries, list):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "InvalidPayload", "message": "Field 'queries' (list) is required"},
                )
                return
            k = int(body.get("k", 5))
            self._send_json(HTTPStatus.OK, orch.evaluate_ndcg(queries, k=k))
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NotFound", "path": path})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | None = None,
    config_dir: str | None = None,
) -> DuneCampHTTPServer:
    orch = DuneCampRankingOrchestrator(db_path=db_path, config_dir=config_dir)
    return DuneCampHTTPServer((host, port), orch)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dune Camp Rank HTTP Server")
    parser.add_argument("--host", default=os.environ.get("DUNE_RANK_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DUNE_RANK_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("DUNE_DB_PATH"))
    parser.add_argument("--config-dir", default=os.environ.get("DUNE_CONFIG_DIR"))
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db_path,
        config_dir=args.config_dir,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.orchestrator.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
