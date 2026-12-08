from dataclasses import dataclass
from typing import Any

GENESIS_CHAIN_HASH = "GENESIS"


@dataclass(frozen=True)
class RankLogEntry:
    seq_no: int
    entry_id: str
    timestamp_utc: int
    convoy_id: str
    policy_version: int
    config_hash: str
    cache_epoch: int
    ranked_camp_ids: tuple[str, ...]
    excluded_camp_ids: tuple[str, ...]
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_no": self.seq_no,
            "entry_id": self.entry_id,
            "timestamp_utc": self.timestamp_utc,
            "convoy_id": self.convoy_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "cache_epoch": self.cache_epoch,
            "ranked_camp_ids": list(self.ranked_camp_ids),
            "excluded_camp_ids": list(self.excluded_camp_ids),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


@dataclass(frozen=True)
class HashChainVerification:
    valid: bool
    checked_entries: int
    broken_seq_no: int | None
    expected_hash: str
    actual_hash: str
    error_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "checked_entries": self.checked_entries,
            "broken_seq_no": self.broken_seq_no,
            "expected_hash": self.expected_hash,
            "actual_hash": self.actual_hash,
            "error_code": self.error_code,
        }


@dataclass(frozen=True)
class ExportReceipt:
    output_path: str
    entries_exported: int
    chain_head_hash: str
    bytes_written: int
    atomic_replace_used: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "entries_exported": self.entries_exported,
            "chain_head_hash": self.chain_head_hash,
            "bytes_written": self.bytes_written,
            "atomic_replace_used": self.atomic_replace_used,
        }
