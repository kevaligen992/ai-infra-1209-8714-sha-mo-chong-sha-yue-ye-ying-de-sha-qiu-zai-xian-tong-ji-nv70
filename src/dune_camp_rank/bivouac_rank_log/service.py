import hashlib
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from dune_camp_rank.desert_sqlite import DesertSQLiteStore

from .contracts import (
    GENESIS_CHAIN_HASH,
    ExportReceipt,
    HashChainVerification,
    RankLogEntry,
)


def compute_entry_hash(
    seq_no: int,
    entry_id: str,
    timestamp_utc: int,
    convoy_id: str,
    policy_version: int,
    config_hash: str,
    cache_epoch: int,
    ranked_camp_ids: Sequence[str],
    excluded_camp_ids: Sequence[str],
    prev_hash: str,
) -> str:
    payload = {
        "seq_no": int(seq_no),
        "entry_id": entry_id,
        "timestamp_utc": int(timestamp_utc),
        "convoy_id": convoy_id,
        "policy_version": int(policy_version),
        "config_hash": config_hash,
        "cache_epoch": int(cache_epoch),
        "ranked_camp_ids": list(ranked_camp_ids),
        "excluded_camp_ids": list(excluded_camp_ids),
        "prev_hash": prev_hash,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class BivouacRankLogService:
    """Appends SHA-256 hash-chained camp ranking records and exports JSON atomically."""

    def __init__(self, store: DesertSQLiteStore, initial_config_hash: str = "seed-default-v1") -> None:
        self._store = store
        self._active_config_hash = initial_config_hash
        self._cache_epoch = 1
        self._invalidation_count = 0
        self._summary_cache: dict[str, Any] = {}
        self._memory_chain: list[RankLogEntry] = []

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def cache_epoch(self) -> int:
        return self._cache_epoch

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str, version: int = 0, reason: str = "") -> None:
        _ = version, reason
        self._active_config_hash = str(new_config_hash)
        self._cache_epoch += 1
        self._invalidation_count += 1
        self._summary_cache.clear()

    def append_rank_event(
        self,
        convoy_id: str,
        policy_version: int,
        config_hash: str,
        ranked_camp_ids: Sequence[str],
        excluded_camp_ids: Sequence[str],
        timestamp_utc: int | None = None,
    ) -> RankLogEntry:
        ts = int(time.time()) if timestamp_utc is None else int(timestamp_utc)
        entry_id = f"BIV-{uuid.uuid4().hex[:12]}"
        ranked = tuple(str(x) for x in ranked_camp_ids)
        excluded = tuple(str(x) for x in excluded_camp_ids)
        self._summary_cache.clear()

        if self._store.read_only_fallback:
            seq_no = len(self._memory_chain) + 1
            prev_hash = self._memory_chain[-1].entry_hash if self._memory_chain else GENESIS_CHAIN_HASH
            entry_hash = compute_entry_hash(
                seq_no,
                entry_id,
                ts,
                convoy_id,
                policy_version,
                config_hash,
                self._cache_epoch,
                ranked,
                excluded,
                prev_hash,
            )
            entry = RankLogEntry(
                seq_no=seq_no,
                entry_id=entry_id,
                timestamp_utc=ts,
                convoy_id=convoy_id,
                policy_version=policy_version,
                config_hash=config_hash,
                cache_epoch=self._cache_epoch,
                ranked_camp_ids=ranked,
                excluded_camp_ids=excluded,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
            self._memory_chain.append(entry)
            return entry

        with self._store.begin_immediate() as conn:
            tail = conn.execute(
                "SELECT seq_no, entry_hash FROM bivouac_audit_chain ORDER BY seq_no DESC LIMIT 1"
            ).fetchone()
            seq_no = (int(tail["seq_no"]) + 1) if tail is not None else 1
            prev_hash = tail["entry_hash"] if tail is not None else GENESIS_CHAIN_HASH
            entry_hash = compute_entry_hash(
                seq_no,
                entry_id,
                ts,
                convoy_id,
                policy_version,
                config_hash,
                self._cache_epoch,
                ranked,
                excluded,
                prev_hash,
            )
            conn.execute(
                """
                INSERT INTO bivouac_audit_chain (
                    seq_no, entry_id, timestamp_utc, convoy_id, policy_version,
                    config_hash, cache_epoch, ranked_camp_ids_json, excluded_camp_ids_json,
                    prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seq_no,
                    entry_id,
                    ts,
                    convoy_id,
                    int(policy_version),
                    config_hash,
                    self._cache_epoch,
                    json.dumps(list(ranked), ensure_ascii=False),
                    json.dumps(list(excluded), ensure_ascii=False),
                    prev_hash,
                    entry_hash,
                ),
            )
        return RankLogEntry(
            seq_no=seq_no,
            entry_id=entry_id,
            timestamp_utc=ts,
            convoy_id=convoy_id,
            policy_version=int(policy_version),
            config_hash=config_hash,
            cache_epoch=self._cache_epoch,
            ranked_camp_ids=ranked,
            excluded_camp_ids=excluded,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )

    def list_entries(self, limit: int = 100) -> list[RankLogEntry]:
        if self._store.read_only_fallback:
            return list(self._memory_chain[-limit:]) if limit > 0 else list(self._memory_chain)

        rows = self._store.connection.execute(
            """
            SELECT seq_no, entry_id, timestamp_utc, convoy_id, policy_version,
                   config_hash, cache_epoch, ranked_camp_ids_json, excluded_camp_ids_json,
                   prev_hash, entry_hash
            FROM bivouac_audit_chain
            ORDER BY seq_no ASC
            """
        ).fetchall()
        entries = [
            RankLogEntry(
                seq_no=int(r["seq_no"]),
                entry_id=r["entry_id"],
                timestamp_utc=int(r["timestamp_utc"]),
                convoy_id=r["convoy_id"],
                policy_version=int(r["policy_version"]),
                config_hash=r["config_hash"],
                cache_epoch=int(r["cache_epoch"]),
                ranked_camp_ids=tuple(json.loads(r["ranked_camp_ids_json"])),
                excluded_camp_ids=tuple(json.loads(r["excluded_camp_ids_json"])),
                prev_hash=r["prev_hash"],
                entry_hash=r["entry_hash"],
            )
            for r in rows
        ]
        return entries[-limit:] if limit > 0 and len(entries) > limit else entries

    def verify_chain(self) -> HashChainVerification:
        entries = self.list_entries(limit=0)
        expected_prev = GENESIS_CHAIN_HASH
        for entry in entries:
            if entry.prev_hash != expected_prev:
                return HashChainVerification(
                    valid=False,
                    checked_entries=entry.seq_no,
                    broken_seq_no=entry.seq_no,
                    expected_hash=expected_prev,
                    actual_hash=entry.prev_hash,
                    error_code="PREV_HASH_MISMATCH",
                )
            recomputed = compute_entry_hash(
                entry.seq_no,
                entry.entry_id,
                entry.timestamp_utc,
                entry.convoy_id,
                entry.policy_version,
                entry.config_hash,
                entry.cache_epoch,
                entry.ranked_camp_ids,
                entry.excluded_camp_ids,
                entry.prev_hash,
            )
            if recomputed != entry.entry_hash:
                return HashChainVerification(
                    valid=False,
                    checked_entries=entry.seq_no,
                    broken_seq_no=entry.seq_no,
                    expected_hash=recomputed,
                    actual_hash=entry.entry_hash,
                    error_code="ENTRY_HASH_MISMATCH",
                )
            expected_prev = entry.entry_hash

        return HashChainVerification(
            valid=True,
            checked_entries=len(entries),
            broken_seq_no=None,
            expected_hash=expected_prev,
            actual_hash=expected_prev,
            error_code="OK",
        )

    def summarize_cached(self) -> dict[str, Any]:
        key = f"{self._active_config_hash}:{self._cache_epoch}"
        if key in self._summary_cache:
            return dict(self._summary_cache[key])
        entries = self.list_entries(limit=0)
        verification = self.verify_chain()
        summary = {
            "total_entries": len(entries),
            "cache_epoch": self._cache_epoch,
            "active_config_hash": self._active_config_hash,
            "chain_valid": verification.valid,
            "head_hash": entries[-1].entry_hash if entries else GENESIS_CHAIN_HASH,
        }
        self._summary_cache[key] = summary
        return dict(summary)

    def export_atomic_json(self, dest_path: str | Path) -> ExportReceipt:
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        entries = self.list_entries(limit=0)
        verification = self.verify_chain()
        head_hash = entries[-1].entry_hash if entries else GENESIS_CHAIN_HASH
        payload = {
            "active_config_hash": self._active_config_hash,
            "cache_epoch": self._cache_epoch,
            "chain_verification": verification.to_dict(),
            "entries": [e.to_dict() for e in entries],
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        raw_bytes = serialized.encode("utf-8")

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(dest.parent),
                prefix=f".{dest.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(raw_bytes)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, dest)
            tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        return ExportReceipt(
            output_path=str(dest),
            entries_exported=len(entries),
            chain_head_hash=head_hash,
            bytes_written=len(raw_bytes),
            atomic_replace_used=True,
        )
