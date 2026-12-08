import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from dune_camp_rank.desert_policy_vault import PolicyConflictError, PolicyNotFoundError
from dune_camp_rank.desert_sqlite import ReadOnlyStorageError
from dune_camp_rank.pipeline import DuneCampRankingOrchestrator


def _read_json_file(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    with path.open("r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def _emit_json(payload: Any) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dune-camp-rank",
        description="Desert dune-bashing camp ranking, slope scatter & dust-storm window CLI",
    )
    parser.add_argument("--db-path", default=None, help="Path to SQLite WAL database")
    parser.add_argument("--config-dir", default=None, help="Path to JSON configuration directory")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run nominal convoy camp ranking and evaluation demo")
    sub.add_parser("degraded", help="Run degraded dirty-input & read-only fallback scenario")

    rank_p = sub.add_parser("rank", help="Rank candidate camps from JSON input")
    rank_p.add_argument("--input", required=True, help="Input convoy & camps JSON file")
    rank_p.add_argument("--slots", type=int, default=None, help="Override diversity target slots")
    rank_p.add_argument("--export-log", default=None, help="Atomic JSON export path for audit log")

    disp_p = sub.add_parser("dispatch", help="Issue verifiable dispatch manifest with partial holds")
    disp_p.add_argument("--input", required=True, help="Input convoy, camps & optional late_readings JSON file")
    disp_p.add_argument("--export", default=None, help="Atomic JSON export path for issued manifests")

    pol_p = sub.add_parser("policy", help="Inspect, publish, or rollback ranking policies")
    pol_sub = pol_p.add_subparsers(dest="policy_action", required=True)

    pol_list = pol_sub.add_parser("list", help="List active policy and revision history")
    pol_list.add_argument("--policy-id", default=None, help="Target policy ID")

    pol_pub = pol_sub.add_parser("publish", help="Publish a new policy revision with optimistic lock")
    pol_pub.add_argument("--policy-id", default=None, help="Target policy ID")
    pol_pub.add_argument("--expected-version", type=int, required=True, help="Expected current version")
    pol_pub.add_argument("--payload-file", required=True, help="JSON file containing policy payload")
    pol_pub.add_argument("--actor", default="cli-operator", help="Operator identifier")
    pol_pub.add_argument("--mode", default="ACTIVE", choices=["ACTIVE", "CANARY"], help="Publish status")
    pol_pub.add_argument("--comment", default="CLI policy update", help="Revision comment")

    pol_rb = pol_sub.add_parser("rollback", help="Rollback active policy to a prior version")
    pol_rb.add_argument("--policy-id", default=None, help="Target policy ID")
    pol_rb.add_argument("--target-version", type=int, required=True, help="Historical version to restore")
    pol_rb.add_argument("--expected-version", type=int, required=True, help="Expected current version")
    pol_rb.add_argument("--actor", default="cli-operator", help="Operator identifier")
    pol_rb.add_argument("--comment", default="CLI policy rollback", help="Rollback comment")

    ndcg_p = sub.add_parser("ndcg", help="Evaluate NDCG@k, Recall@k, and MRR on query batch")
    ndcg_p.add_argument("--input", required=True, help="Input query evaluation JSON file")
    ndcg_p.add_argument("--k", type=int, default=None, help="Cutoff rank k")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    temp_dir_ctx = None
    db_path = args.db_path
    if db_path is None and args.command in {"demo", "degraded"}:
        temp_dir_ctx = tempfile.TemporaryDirectory()
        db_path = str(Path(temp_dir_ctx.name) / "cli_demo.sqlite")

    orch = DuneCampRankingOrchestrator(db_path=db_path, config_dir=args.config_dir)
    try:
        if args.command == "demo":
            _emit_json(orch.run_demo())
            return 0

        if args.command == "degraded":
            _emit_json(orch.run_degraded())
            return 0

        if args.command == "rank":
            data = _read_json_file(args.input)
            result = orch.rank_camps(
                data.get("convoy") or {},
                data.get("camps") or [],
                total_slots=args.slots,
            )
            if args.export_log:
                receipt = orch.audit_log.export_atomic_json(args.export_log)
                result["export_receipt"] = receipt.to_dict()
            _emit_json(result)
            return 0

        if args.command == "dispatch":
            data = _read_json_file(args.input)
            result = orch.build_dispatch_manifest(
                data.get("convoy") or {},
                data.get("camps") or [],
                late_readings=data.get("late_readings"),
                revoke_calibration_ids=data.get("revoked_calibration_ids") or (),
            )
            if args.export:
                receipt = orch.dispatch.export_manifest_json(args.export)
                result["export_receipt"] = receipt.to_dict()
            _emit_json(result)
            return 0

        if args.command == "policy":
            pid = args.policy_id or orch.policy_id
            if args.policy_action == "list":
                active = orch.vault.get_active_policy(pid)
                revs = orch.vault.list_revisions(pid)
                _emit_json(
                    {
                        "storage_mode": orch.vault.storage_mode,
                        "active": active.to_dict(),
                        "revisions": [r.to_dict() for r in revs],
                    }
                )
                return 0
            if args.policy_action == "publish":
                payload = _read_json_file(args.payload_file)
                if "payload" in payload and isinstance(payload["payload"], dict):
                    payload = payload["payload"]
                rev, notice = orch.publish_policy(
                    expected_version=args.expected_version,
                    payload=payload,
                    actor=args.actor,
                    mode=args.mode,
                    comment=args.comment,
                    policy_id=pid,
                )
                _emit_json({"revision": rev.to_dict(), "invalidation": notice.to_dict()})
                return 0
            if args.policy_action == "rollback":
                rev, notice = orch.rollback_policy(
                    target_version=args.target_version,
                    expected_version=args.expected_version,
                    actor=args.actor,
                    comment=args.comment,
                    policy_id=pid,
                )
                _emit_json({"revision": rev.to_dict(), "invalidation": notice.to_dict()})
                return 0

        if args.command == "ndcg":
            data = _read_json_file(args.input)
            k = args.k if args.k is not None else int(data.get("k", 5))
            queries = data.get("queries") if isinstance(data, dict) else data
            _emit_json(orch.evaluate_ndcg(queries or [], k=k))
            return 0

        parser.print_help()
        return 2
    except (PolicyConflictError, PolicyNotFoundError, ReadOnlyStorageError, OSError, ValueError) as exc:
        _emit_json({"error": type(exc).__name__, "message": str(exc)})
        return 1
    finally:
        orch.close()
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
