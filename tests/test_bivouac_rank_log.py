import json
import tempfile
import unittest
from pathlib import Path

from dune_camp_rank.bivouac_rank_log import BivouacRankLogService, GENESIS_CHAIN_HASH
from dune_camp_rank.desert_sqlite import DesertSQLiteStore


class TestBivouacRankLog(unittest.TestCase):
    def test_hash_chain_links_from_genesis_and_verifies_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DesertSQLiteStore(Path(tmpdir) / "audit.sqlite")
            try:
                log_svc = BivouacRankLogService(store, initial_config_hash="cfg-a")
                e1 = log_svc.append_rank_event("CONV-1", 1, "cfg-a", ["C1", "C2"], ["C3"], timestamp_utc=1000)
                e2 = log_svc.append_rank_event("CONV-2", 1, "cfg-a", ["C4"], [], timestamp_utc=1010)
                self.assertEqual(e1.prev_hash, GENESIS_CHAIN_HASH)
                self.assertEqual(e2.prev_hash, e1.entry_hash)
                verification = log_svc.verify_chain()
                self.assertTrue(verification.valid)
                self.assertEqual(verification.checked_entries, 2)
            finally:
                store.close()

    def test_verify_chain_detects_sqlite_payload_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DesertSQLiteStore(Path(tmpdir) / "audit.sqlite")
            try:
                log_svc = BivouacRankLogService(store, initial_config_hash="cfg-a")
                log_svc.append_rank_event("CONV-1", 1, "cfg-a", ["C1", "C2"], [], timestamp_utc=1000)
                log_svc.append_rank_event("CONV-2", 1, "cfg-a", ["C3"], [], timestamp_utc=1010)

                store.connection.execute(
                    "UPDATE bivouac_audit_chain SET ranked_camp_ids_json = '[\"TAMPERED\"]' WHERE seq_no = 1"
                )
                verification = log_svc.verify_chain()
                self.assertFalse(verification.valid)
                self.assertEqual(verification.broken_seq_no, 1)
                self.assertEqual(verification.error_code, "ENTRY_HASH_MISMATCH")
            finally:
                store.close()

    def test_verify_chain_detects_prev_hash_break(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DesertSQLiteStore(Path(tmpdir) / "audit.sqlite")
            try:
                log_svc = BivouacRankLogService(store, initial_config_hash="cfg-a")
                log_svc.append_rank_event("CONV-1", 1, "cfg-a", ["C1"], [], timestamp_utc=1000)
                log_svc.append_rank_event("CONV-2", 1, "cfg-a", ["C2"], [], timestamp_utc=1010)

                store.connection.execute(
                    "UPDATE bivouac_audit_chain SET prev_hash = 'forged-prev' WHERE seq_no = 2"
                )
                verification = log_svc.verify_chain()
                self.assertFalse(verification.valid)
                self.assertEqual(verification.broken_seq_no, 2)
                self.assertEqual(verification.error_code, "PREV_HASH_MISMATCH")
            finally:
                store.close()

    def test_atomic_json_export_writes_valid_payload_without_leftover_temps(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = DesertSQLiteStore(root / "audit.sqlite")
            try:
                log_svc = BivouacRankLogService(store, initial_config_hash="cfg-a")
                e1 = log_svc.append_rank_event("CONV-1", 1, "cfg-a", ["C1", "C2"], ["C3"], timestamp_utc=1000)
                export_path = root / "exports" / "bivouac_ledger.json"
                receipt = log_svc.export_atomic_json(export_path)
                self.assertTrue(receipt.atomic_replace_used)
                self.assertEqual(receipt.entries_exported, 1)
                self.assertEqual(receipt.chain_head_hash, e1.entry_hash)

                loaded = json.loads(export_path.read_text(encoding="utf-8"))
                self.assertTrue(loaded["chain_verification"]["valid"])
                self.assertEqual(len(loaded["entries"]), 1)
                leftover_tmps = list((root / "exports").glob("*.tmp"))
                self.assertEqual(leftover_tmps, [])
            finally:
                store.close()

    def test_invalidate_cache_advances_epoch_and_clears_summary_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DesertSQLiteStore(Path(tmpdir) / "audit.sqlite")
            try:
                log_svc = BivouacRankLogService(store, initial_config_hash="cfg-1")
                s1 = log_svc.summarize_cached()
                self.assertEqual(s1["cache_epoch"], 1)
                log_svc.invalidate_cache("cfg-2", version=2, reason="PUBLISH")
                s2 = log_svc.summarize_cached()
                self.assertEqual(s2["cache_epoch"], 2)
                self.assertEqual(s2["active_config_hash"], "cfg-2")
            finally:
                store.close()

    def test_read_only_fallback_appends_to_memory_chain_and_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker = Path(tmpdir) / "blocker"
            blocker.write_text("file", encoding="utf-8")
            store = DesertSQLiteStore(blocker / "audit.sqlite")
            try:
                log_svc = BivouacRankLogService(store)
                log_svc.append_rank_event("CONV-RO", 1, "cfg-ro", ["C1"], [], timestamp_utc=1000)
                verification = log_svc.verify_chain()
                self.assertTrue(verification.valid)
                self.assertEqual(verification.checked_entries, 1)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
