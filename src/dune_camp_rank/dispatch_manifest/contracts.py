import math
from dataclasses import dataclass
from typing import Any, Mapping

# 判定阈值全部作用于 z 分数 / 复合负荷等仿射不变量，因此地形仪更换单位
# （读数乘以正常数）或挪动零点（读数加上任意偏移）都不会改变名次与放行结论。
DEFAULT_Z_CLIP = 6.0
DEFAULT_HAZARD_HOLD_LOAD = 1.8
# 零方差退化判据采用相对量程 std <= rel_var_eps * (max - min)，
# 相对量程本身是仿射不变量，避免绝对阈值（如 1e-12）在换单位后改判。
DEFAULT_REL_VAR_EPS = 1e-9

GENESIS_MANIFEST_HASH = "GENESIS"

DECISION_RELEASED = "RELEASED"
DECISION_HELD = "HELD"

REASON_CALIBRATION_REVOKED = "CALIBRATION_REVOKED"
REASON_READING_MISSING = "READING_MISSING"
REASON_READING_NON_FINITE = "READING_NON_FINITE"
REASON_HAZARDOUS_SLOPE_HOLD = "HAZARDOUS_SLOPE_HOLD"

DEFAULT_CALIBRATION_ID = "CAL-DEFAULT"


def _coerce_optional_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


@dataclass(frozen=True)
class TerrainReading:
    """单条地形仪读数。通道字段刻意不带单位后缀：发车单判定是仿射不变的，
    读数允许以任何线性换算后的单位/零点送达。"""

    camp_id: str
    slip_face_angle: float | None
    sand_compaction: float | None
    surface_thermal: float | None
    calibration_id: str = DEFAULT_CALIBRATION_ID
    observed_utc: int = 0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "TerrainReading":
        camp_id = str(raw.get("camp_id") or "").strip()
        calibration = str(raw.get("calibration_id") or DEFAULT_CALIBRATION_ID).strip()
        if not calibration:
            calibration = DEFAULT_CALIBRATION_ID
        try:
            observed = int(float(raw.get("observed_utc") or 0))
        except (TypeError, ValueError):
            observed = 0
        return cls(
            camp_id=camp_id,
            slip_face_angle=_coerce_optional_float(raw.get("slip_face_angle")),
            sand_compaction=_coerce_optional_float(raw.get("sand_compaction")),
            surface_thermal=_coerce_optional_float(raw.get("surface_thermal")),
            calibration_id=calibration,
            observed_utc=observed,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "slip_face_angle": self.slip_face_angle,
            "sand_compaction": self.sand_compaction,
            "surface_thermal": self.surface_thermal,
            "calibration_id": self.calibration_id,
            "observed_utc": self.observed_utc,
        }


@dataclass(frozen=True)
class DispatchManifestConfig:
    config_hash: str
    version: int
    z_clip: float = DEFAULT_Z_CLIP
    hazard_hold_load: float = DEFAULT_HAZARD_HOLD_LOAD
    rel_var_eps: float = DEFAULT_REL_VAR_EPS

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], config_hash: str, version: int = 1
    ) -> "DispatchManifestConfig":
        z_clip = abs(float(payload.get("dispatch_z_clip", DEFAULT_Z_CLIP)))
        if z_clip <= 0.0:
            z_clip = DEFAULT_Z_CLIP
        hazard = float(payload.get("dispatch_hazard_hold_load", DEFAULT_HAZARD_HOLD_LOAD))
        if hazard <= 0.0:
            hazard = DEFAULT_HAZARD_HOLD_LOAD
        rel_eps = float(payload.get("dispatch_rel_var_eps", DEFAULT_REL_VAR_EPS))
        if rel_eps <= 0.0:
            rel_eps = DEFAULT_REL_VAR_EPS
        return cls(
            config_hash=str(config_hash),
            version=int(version),
            z_clip=z_clip,
            hazard_hold_load=hazard,
            rel_var_eps=rel_eps,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "version": self.version,
            "z_clip": self.z_clip,
            "hazard_hold_load": self.hazard_hold_load,
            "rel_var_eps": self.rel_var_eps,
        }


DEFAULT_DISPATCH_CONFIG = DispatchManifestConfig(config_hash="seed-default-v1", version=1)


@dataclass(frozen=True)
class IngestReceipt:
    accepted: int
    updated: int
    skipped: int
    total_readings: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "updated": self.updated,
            "skipped": self.skipped,
            "total_readings": self.total_readings,
        }


@dataclass(frozen=True)
class RevocationReceipt:
    calibration_id: str
    revoked_utc: int
    reason: str
    total_revoked: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration_id": self.calibration_id,
            "revoked_utc": self.revoked_utc,
            "reason": self.reason,
            "total_revoked": self.total_revoked,
        }


@dataclass(frozen=True)
class DispatchEntry:
    camp_id: str
    decision: str
    rank: int
    release_score: float
    composite_load: float
    calibration_id: str
    reason_codes: tuple[str, ...]
    entry_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "decision": self.decision,
            "rank": self.rank,
            "release_score": self.release_score,
            "composite_load": self.composite_load,
            "calibration_id": self.calibration_id,
            "reason_codes": list(self.reason_codes),
            "entry_digest": self.entry_digest,
        }


@dataclass(frozen=True)
class DispatchManifest:
    manifest_id: str
    seq_no: int
    issued_utc: int
    convoy_id: str
    config_hash: str
    policy_version: int
    entries: tuple[DispatchEntry, ...]
    released_camp_ids: tuple[str, ...]
    held_camp_ids: tuple[str, ...]
    reinstated_camp_ids: tuple[str, ...]
    revoked_calibration_ids: tuple[str, ...]
    prev_manifest_hash: str
    manifest_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "seq_no": self.seq_no,
            "issued_utc": self.issued_utc,
            "convoy_id": self.convoy_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "entries": [e.to_dict() for e in self.entries],
            "released_camp_ids": list(self.released_camp_ids),
            "held_camp_ids": list(self.held_camp_ids),
            "reinstated_camp_ids": list(self.reinstated_camp_ids),
            "revoked_calibration_ids": list(self.revoked_calibration_ids),
            "prev_manifest_hash": self.prev_manifest_hash,
            "manifest_hash": self.manifest_hash,
        }


@dataclass(frozen=True)
class ManifestVerification:
    valid: bool
    checked_entries: int
    broken_camp_id: str | None
    expected_hash: str
    actual_hash: str
    error_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "checked_entries": self.checked_entries,
            "broken_camp_id": self.broken_camp_id,
            "expected_hash": self.expected_hash,
            "actual_hash": self.actual_hash,
            "error_code": self.error_code,
        }


@dataclass(frozen=True)
class DispatchChainVerification:
    valid: bool
    checked_manifests: int
    broken_seq_no: int | None
    expected_hash: str
    actual_hash: str
    error_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "checked_manifests": self.checked_manifests,
            "broken_seq_no": self.broken_seq_no,
            "expected_hash": self.expected_hash,
            "actual_hash": self.actual_hash,
            "error_code": self.error_code,
        }


@dataclass(frozen=True)
class ManifestExportReceipt:
    output_path: str
    manifests_exported: int
    head_manifest_hash: str
    bytes_written: int
    atomic_replace_used: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "manifests_exported": self.manifests_exported,
            "head_manifest_hash": self.head_manifest_hash,
            "bytes_written": self.bytes_written,
            "atomic_replace_used": self.atomic_replace_used,
        }
