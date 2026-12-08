import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from dune_camp_rank.bivouac_rank_log import BivouacRankLogService
from dune_camp_rank.convoy_ctx_prep import ConvoyContextService
from dune_camp_rank.convoy_ctx_prep.service import clean_desert_text
from dune_camp_rank.crest_safety_ranker import CrestSafetyRankerService, SafetyRankConfig
from dune_camp_rank.desert_policy_vault import (
    DesertPolicyVaultService,
    InvalidationNotice,
    PolicyPublishRequest,
    PolicyRevision,
)
from dune_camp_rank.desert_sqlite import DesertSQLiteStore
from dune_camp_rank.dispatch_manifest import (
    DispatchManifestConfig,
    DispatchManifestService,
    TerrainReading,
)
from dune_camp_rank.dune_ndcg_eval import DuneNdcgEvalService
from dune_camp_rank.dune_ndcg_eval.contracts import parse_eval_samples
from dune_camp_rank.dunegrade_div_mix import DiversityPolicy, DunegradeDivMixService
from dune_camp_rank.duststorm_age_rerank import DuststormAgeRerankService, FreshnessRerankConfig
from dune_camp_rank.sandslope_welford_norm import SandslopeWelfordNormalizer


def resolve_default_paths() -> dict[str, Path]:
    pkg_root = Path(__file__).resolve().parents[2]
    config_dir = Path(os.environ.get("DUNE_CONFIG_DIR", str(pkg_root / "configs")))
    sample_dir = Path(os.environ.get("DUNE_SAMPLE_DIR", str(pkg_root / "sample_data")))
    db_path = Path(
        os.environ.get(
            "DUNE_DB_PATH",
            str(Path(tempfile.gettempdir()) / "dune_camp_rank" / "dune_bivouac.sqlite"),
        )
    )
    return {
        "pkg_root": pkg_root,
        "config_dir": config_dir,
        "sample_dir": sample_dir,
        "db_path": db_path,
    }


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as fh:
        return json.load(fh)


class DuneCampRankingOrchestrator:
    """Coordinates all eight dune-camp ranking, policy, logging, and evaluation modules."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        config_dir: str | Path | None = None,
    ) -> None:
        defaults = resolve_default_paths()
        self.config_dir = Path(config_dir) if config_dir is not None else defaults["config_dir"]
        resolved_db = Path(db_path) if db_path is not None else defaults["db_path"]

        seed_policy_id = "badain_maritime_dune_v1"
        seed_payload: dict[str, Any] = {}
        policy_file = self.config_dir / "desert_rank_policy.json"
        if policy_file.is_file():
            raw_policy = _load_json(policy_file)
            seed_policy_id = str(raw_policy.get("policy_id") or seed_policy_id)
            seed_payload = dict(raw_policy.get("payload") or {})

        self.store = DesertSQLiteStore(resolved_db)
        self.policy_id = seed_policy_id
        self.vault = DesertPolicyVaultService(
            self.store,
            seed_policy_id=seed_policy_id,
            seed_payload=seed_payload,
        )
        active = self.vault.get_active_policy(seed_policy_id)

        self.ctx_prep = ConvoyContextService()
        self.welford = SandslopeWelfordNormalizer()
        self.ranker = CrestSafetyRankerService(
            SafetyRankConfig.from_payload(active.payload, active.config_hash, active.version)
        )
        self.div_mix = DunegradeDivMixService(
            DiversityPolicy.from_payload(active.payload, active.config_hash)
        )
        self.reranker = DuststormAgeRerankService(
            FreshnessRerankConfig.from_payload(active.payload, active.config_hash, active.version)
        )
        self.dispatch = DispatchManifestService(
            DispatchManifestConfig.from_payload(active.payload, active.config_hash, active.version)
        )
        self.audit_log = BivouacRankLogService(self.store, initial_config_hash=active.config_hash)
        self.ndcg_eval = DuneNdcgEvalService()

        # Register >=3 downstream modules for cross-module config_hash invalidation propagation
        self.vault.register_subscriber("crest_safety_ranker", self.ranker)
        self.vault.register_subscriber("duststorm_age_rerank", self.reranker)
        self.vault.register_subscriber("bivouac_rank_log", self.audit_log)

    def _sync_downstream_configs(self, revision: PolicyRevision) -> None:
        self.ranker.update_config(
            SafetyRankConfig.from_payload(revision.payload, revision.config_hash, revision.version)
        )
        self.div_mix.update_policy(
            DiversityPolicy.from_payload(revision.payload, revision.config_hash)
        )
        self.reranker.update_config(
            FreshnessRerankConfig.from_payload(revision.payload, revision.config_hash, revision.version)
        )
        self.dispatch.update_config(
            DispatchManifestConfig.from_payload(revision.payload, revision.config_hash, revision.version)
        )

    def publish_policy(
        self,
        expected_version: int,
        payload: Mapping[str, Any],
        actor: str = "expedition-control",
        mode: str = "ACTIVE",
        comment: str = "",
        policy_id: str | None = None,
    ) -> tuple[PolicyRevision, InvalidationNotice]:
        pid = policy_id or self.policy_id
        revision, notice = self.vault.publish_policy(
            PolicyPublishRequest(
                policy_id=pid,
                expected_version=expected_version,
                payload=payload,
                actor=actor,
                mode=mode,
                comment=comment,
            )
        )
        self._sync_downstream_configs(revision)
        return revision, notice

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        actor: str = "expedition-control",
        comment: str = "Rollback to prior policy",
        policy_id: str | None = None,
    ) -> tuple[PolicyRevision, InvalidationNotice]:
        pid = policy_id or self.policy_id
        revision, notice = self.vault.rollback_policy(
            policy_id=pid,
            target_version=target_version,
            expected_version=expected_version,
            actor=actor,
            comment=comment,
        )
        self._sync_downstream_configs(revision)
        return revision, notice

    def rank_camps(
        self,
        raw_convoy: Mapping[str, Any],
        raw_camps: Sequence[Mapping[str, Any]],
        total_slots: int | None = None,
    ) -> dict[str, Any]:
        active = self.vault.get_active_policy(self.policy_id)
        if active.config_hash != self.ranker.active_config_hash:
            self._sync_downstream_configs(active)

        prep_batch = self.ctx_prep.prepare_batch(raw_convoy, raw_camps)
        norm_batch = self.welford.normalize_batch(prep_batch.prepared_camps)
        features_by_id = {f.camp_id: f for f in norm_batch.features}
        score_batch = self.ranker.score_batch(
            prep_batch.prepared_camps,
            features_by_id,
            prep_batch.convoy,
        )
        div_report = self.div_mix.mix_candidates(score_batch.items, total_slots=total_slots)
        raw_by_id = {c.camp_id: c for c in prep_batch.prepared_camps}
        rerank_res = self.reranker.rerank(div_report.ordered_camps, raw_by_id, prep_batch.convoy)

        log_entry = self.audit_log.append_rank_event(
            convoy_id=prep_batch.convoy.convoy_id,
            policy_version=active.version,
            config_hash=active.config_hash,
            ranked_camp_ids=[c.camp_id for c in rerank_res.final_slate],
            excluded_camp_ids=[e.camp_id for e in rerank_res.excluded_camps],
        )

        return {
            "storage_mode": self.store.storage_mode,
            "policy": {
                "policy_id": active.policy_id,
                "version": active.version,
                "status": active.status,
                "config_hash": active.config_hash,
            },
            "convoy": prep_batch.convoy.to_dict(),
            "prep_diagnostics": list(prep_batch.diagnostics),
            "rejected_camps": list(prep_batch.rejected_camps),
            "welford_stats": {k: v.to_dict() for k, v in norm_batch.channel_stats.items()},
            "scoring_summary": {
                "logsumexp": score_batch.logsumexp,
                "softmax_entropy": score_batch.softmax_entropy,
                "invalidation_count": score_batch.invalidation_count,
            },
            "diversity_mix": div_report.to_dict(),
            "rerank_result": rerank_res.to_dict(),
            "audit_entry": log_entry.to_dict(),
        }

    def build_dispatch_manifest(
        self,
        raw_convoy: Mapping[str, Any],
        raw_camps: Sequence[Mapping[str, Any]],
        late_readings: Sequence[Mapping[str, Any]] | None = None,
        revoke_calibration_ids: Sequence[str] = (),
        now_utc: int | None = None,
    ) -> dict[str, Any]:
        """签发可核查发车单：缺测/校准撤回/险坡营地单独扣下，其余照常放行；
        提供迟到补测时重新出单，被扣营地证明安全后重新入单。"""
        active = self.vault.get_active_policy(self.policy_id)
        if active.config_hash != self.dispatch.active_config_hash:
            self._sync_downstream_configs(active)

        prep_batch = self.ctx_prep.prepare_batch(raw_convoy, raw_camps)

        cal_by_id: dict[str, str] = {}
        obs_by_id: dict[str, int] = {}
        seen_ids: set[str] = set()
        for item in raw_camps:
            if not isinstance(item, Mapping):
                continue
            cid = clean_desert_text(item.get("camp_id"), fallback="")
            if not cid or cid in seen_ids:
                continue
            seen_ids.add(cid)
            cal = clean_desert_text(item.get("calibration_id"), fallback="")
            if cal:
                cal_by_id[cid] = cal
            try:
                obs_by_id[cid] = int(float(item.get("observed_utc")))
            except (TypeError, ValueError):
                pass

        readings = [
            TerrainReading(
                camp_id=c.camp_id,
                slip_face_angle=c.slip_face_angle_deg,
                sand_compaction=c.sand_compaction_kpa,
                surface_thermal=c.surface_thermal_c,
                calibration_id=cal_by_id.get(c.camp_id, "CAL-DEFAULT"),
                observed_utc=obs_by_id.get(c.camp_id, 0),
            )
            for c in prep_batch.prepared_camps
        ]
        ingest_receipt = self.dispatch.ingest_readings(readings)

        revocations = [
            self.dispatch.revoke_calibration(cal, reason="dispatch-request").to_dict()
            for cal in revoke_calibration_ids
        ]

        manifest = self.dispatch.issue_manifest(prep_batch.convoy.convoy_id, now_utc=now_utc)
        result: dict[str, Any] = {
            "storage_mode": self.store.storage_mode,
            "policy": {
                "policy_id": active.policy_id,
                "version": active.version,
                "status": active.status,
                "config_hash": active.config_hash,
            },
            "convoy_id": prep_batch.convoy.convoy_id,
            "ingest": ingest_receipt.to_dict(),
            "revocations": revocations,
            "manifest": manifest.to_dict(),
            "verification": self.dispatch.verify_manifest(manifest).to_dict(),
        }

        latest = manifest
        if late_readings:
            late = [
                TerrainReading.from_mapping(r) for r in late_readings if isinstance(r, Mapping)
            ]
            late_receipt = self.dispatch.ingest_readings(late)
            latest = self.dispatch.issue_manifest(prep_batch.convoy.convoy_id, now_utc=now_utc)
            result["late_ingest"] = late_receipt.to_dict()
            result["reissued_manifest"] = latest.to_dict()
            result["reissued_verification"] = self.dispatch.verify_manifest(latest).to_dict()

        result["chain_verification"] = self.dispatch.verify_chain().to_dict()
        log_entry = self.audit_log.append_rank_event(
            convoy_id=prep_batch.convoy.convoy_id,
            policy_version=active.version,
            config_hash=active.config_hash,
            ranked_camp_ids=list(latest.released_camp_ids),
            excluded_camp_ids=list(latest.held_camp_ids),
        )
        result["audit_entry"] = log_entry.to_dict()
        return result


    def evaluate_ndcg(self, raw_samples: Sequence[Mapping[str, Any]], k: int = 5) -> dict[str, Any]:
        samples = parse_eval_samples(raw_samples)
        summary = self.ndcg_eval.evaluate_batch(samples, k=k)
        return summary.to_dict()

    def run_demo(self) -> dict[str, Any]:
        defaults = resolve_default_paths()
        nominal_path = defaults["sample_dir"] / "convoy_camps_nominal.json"
        eval_path = defaults["sample_dir"] / "ndcg_eval_cases.json"
        data = _load_json(nominal_path)
        result = self.rank_camps(data["convoy"], data["camps"])
        if eval_path.is_file():
            eval_data = _load_json(eval_path)
            result["ndcg_eval"] = self.evaluate_ndcg(
                eval_data.get("queries", []),
                k=int(eval_data.get("k", 5)),
            )
        result["chain_verification"] = self.audit_log.verify_chain().to_dict()
        return result

    def run_degraded(self) -> dict[str, Any]:
        defaults = resolve_default_paths()
        degraded_path = defaults["sample_dir"] / "convoy_camps_degraded.json"
        data = _load_json(degraded_path)

        # Exercise read-only fallback via a blocker regular file as parent directory
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "readonly_blocker"
            blocker.write_text("occupied-by-regular-file", encoding="utf-8")
            ro_orch = DuneCampRankingOrchestrator(
                db_path=blocker / "blocked.sqlite",
                config_dir=self.config_dir,
            )
            try:
                degraded_rank = ro_orch.rank_camps(data["convoy"], data["camps"])
                degraded_rank["fallback_reason"] = ro_orch.store.fallback_reason
                degraded_rank["chain_verification"] = ro_orch.audit_log.verify_chain().to_dict()
            finally:
                ro_orch.close()
        return degraded_rank

    def close(self) -> None:
        self.store.close()
