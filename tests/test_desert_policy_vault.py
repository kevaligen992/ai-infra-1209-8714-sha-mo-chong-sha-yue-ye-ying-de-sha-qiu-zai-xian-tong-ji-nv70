import tempfile
import unittest
from pathlib import Path

from dune_camp_rank.bivouac_rank_log import BivouacRankLogService
from dune_camp_rank.crest_safety_ranker import CrestSafetyRankerService
from dune_camp_rank.desert_policy_vault import (
    DesertPolicyVaultService,
    PolicyConflictError,
    PolicyNotFoundError,
    PolicyPublishRequest,
)
from dune_camp_rank.desert_sqlite import DesertSQLiteStore, ReadOnlyStorageError
from dune_camp_rank.duststorm_age_rerank import DuststormAgeRerankService


class TestDesertPolicyVault(unittest.TestCase):
    def test_seed_and_publish_increments_version_and_computes_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DesertSQLiteStore(Path(tmpdir) / "vault.sqlite")
            try:
                vault = DesertPolicyVaultService(store)
                v1 = vault.get_active_policy()
                self.assertEqual(v1.version, 1)
                self.assertEqual(vault.storage_mode, "SQLITE_WAL")

                rev2, _ = vault.publish_policy(
                    PolicyPublishRequest(
                        policy_id=v1.policy_id,
                        expected_version=1,
                        payload={"temperature": 1.35, "min_visibility_m": 600.0},
                        actor="marshal-1",
                        mode="CANARY",
                        comment="Canary dust threshold tightening",
                    )
                )
                self.assertEqual(rev2.version, 2)
                self.assertEqual(rev2.status, "CANARY")
                self.assertNotEqual(rev2.config_hash, v1.config_hash)
            finally:
                store.close()

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DesertSQLiteStore(Path(tmpdir) / "vault.sqlite")
            try:
                vault = DesertPolicyVaultService(store)
                v1 = vault.get_active_policy()
                vault.publish_policy(
                    PolicyPublishRequest(
                        policy_id=v1.policy_id,
                        expected_version=1,
                        payload={"temperature": 1.25},
                    )
                )
                with self.assertRaises(PolicyConflictError):
                    vault.publish_policy(
                        PolicyPublishRequest(
                            policy_id=v1.policy_id,
                            expected_version=1,
                            payload={"temperature": 1.80},
                        )
                    )
            finally:
                store.close()

    def test_rollback_restores_prior_payload_and_config_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DesertSQLiteStore(Path(tmpdir) / "vault.sqlite")
            try:
                vault = DesertPolicyVaultService(store)
                v1 = vault.get_active_policy()
                vault.publish_policy(
                    PolicyPublishRequest(
                        policy_id=v1.policy_id,
                        expected_version=1,
                        payload={"min_visibility_m": 850.0},
                    )
                )
                rev3, _ = vault.rollback_policy(v1.policy_id, target_version=1, expected_version=2)
                self.assertEqual(rev3.version, 3)
                self.assertEqual(rev3.status, "ROLLED_BACK")
                self.assertEqual(rev3.config_hash, v1.config_hash)
            finally:
                store.close()

    def test_cross_three_module_cache_invalidation_broadcast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DesertSQLiteStore(Path(tmpdir) / "vault.sqlite")
            try:
                vault = DesertPolicyVaultService(store)
                ranker = CrestSafetyRankerService()
                reranker = DuststormAgeRerankService()
                audit_log = BivouacRankLogService(store)

                vault.register_subscriber("crest_safety_ranker", ranker)
                vault.register_subscriber("duststorm_age_rerank", reranker)
                vault.register_subscriber("bivouac_rank_log", audit_log)

                v1 = vault.get_active_policy()
                rev2, notice = vault.publish_policy(
                    PolicyPublishRequest(
                        policy_id=v1.policy_id,
                        expected_version=1,
                        payload={"min_visibility_m": 700.0},
                    )
                )
                self.assertEqual(
                    set(notice.notified_modules),
                    {"crest_safety_ranker", "duststorm_age_rerank", "bivouac_rank_log"},
                )
                self.assertEqual(ranker.active_config_hash, rev2.config_hash)
                self.assertEqual(reranker.active_config_hash, rev2.config_hash)
                self.assertEqual(audit_log.active_config_hash, rev2.config_hash)
                self.assertEqual(ranker.invalidation_count, 1)
                self.assertEqual(reranker.invalidation_count, 1)
                self.assertEqual(audit_log.cache_epoch, 2)
            finally:
                store.close()

    def test_blocker_file_triggers_read_only_fallback_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "blocker"
            blocker.write_text("occupied-regular-file", encoding="utf-8")
            store = DesertSQLiteStore(blocker / "nested.sqlite")
            try:
                vault = DesertPolicyVaultService(store)
                self.assertTrue(store.read_only_fallback)
                self.assertEqual(vault.storage_mode, "READ_ONLY_FALLBACK")
                active = vault.get_active_policy()
                self.assertEqual(active.version, 1)
                with self.assertRaises(ReadOnlyStorageError):
                    vault.publish_policy(
                        PolicyPublishRequest(
                            policy_id=active.policy_id,
                            expected_version=1,
                            payload={"temperature": 2.0},
                        )
                    )
            finally:
                store.close()

    def test_trip_dust_circuit_and_missing_version_raises_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DesertSQLiteStore(Path(tmpdir) / "vault.sqlite")
            try:
                vault = DesertPolicyVaultService(store)
                v1 = vault.get_active_policy()
                tripped, _ = vault.trip_dust_circuit(v1.policy_id, expected_version=1, min_visibility_m=950.0)
                self.assertEqual(tripped.payload["min_visibility_m"], 950.0)
                with self.assertRaises(PolicyNotFoundError):
                    vault.rollback_policy(v1.policy_id, target_version=99, expected_version=2)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
