import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from .contracts import (
    DECISION_HELD,
    DECISION_RELEASED,
    DEFAULT_DISPATCH_CONFIG,
    GENESIS_MANIFEST_HASH,
    REASON_CALIBRATION_REVOKED,
    REASON_HAZARDOUS_SLOPE_HOLD,
    REASON_READING_MISSING,
    REASON_READING_NON_FINITE,
    DispatchChainVerification,
    DispatchEntry,
    DispatchManifest,
    DispatchManifestConfig,
    IngestReceipt,
    ManifestExportReceipt,
    ManifestVerification,
    RevocationReceipt,
    TerrainReading,
)

_CHANNELS = ("slip_face_angle", "sand_compaction", "surface_thermal")


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_entry_digest(
    camp_id: str,
    decision: str,
    rank: int,
    release_score: float,
    composite_load: float,
    calibration_id: str,
    reason_codes: Sequence[str],
    config_hash: str,
) -> str:
    """单条发车结论的防篡改摘要（不含出单时间，便于跨单比对同一结论）。"""
    payload = {
        "camp_id": camp_id,
        "decision": decision,
        "rank": int(rank),
        "release_score": f"{release_score:.10f}",
        "composite_load": f"{composite_load:.9f}",
        "calibration_id": calibration_id,
        "reason_codes": list(reason_codes),
        "config_hash": config_hash,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def compute_manifest_hash(
    manifest_id: str,
    seq_no: int,
    issued_utc: int,
    convoy_id: str,
    config_hash: str,
    policy_version: int,
    entry_digests: Sequence[str],
    prev_manifest_hash: str,
) -> str:
    payload = {
        "manifest_id": manifest_id,
        "seq_no": int(seq_no),
        "issued_utc": int(issued_utc),
        "convoy_id": convoy_id,
        "config_hash": config_hash,
        "policy_version": int(policy_version),
        "entry_digests": list(entry_digests),
        "prev_manifest_hash": prev_manifest_hash,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


class _ChannelAccumulator:
    """单遍 Welford 累加器（调用方保证只送入有限值），并跟踪量程供仿射不变判据使用。"""

    __slots__ = ("count", "mean", "m2", "min_val", "max_val")

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_val = 0.0
        self.max_val = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        if self.count == 1 or value < self.min_val:
            self.min_val = value
        if self.count == 1 or value > self.max_val:
            self.max_val = value


class _ChannelStats:
    __slots__ = ("count", "mean", "std_dev", "degenerate")

    def __init__(self, count: int, mean: float, std_dev: float, degenerate: bool) -> None:
        self.count = count
        self.mean = mean
        self.std_dev = std_dev
        self.degenerate = degenerate


def _finalize_channel(acc: _ChannelAccumulator, rel_var_eps: float) -> _ChannelStats:
    if acc.count < 2:
        return _ChannelStats(acc.count, acc.mean, 0.0, True)
    value_range = acc.max_val - acc.min_val
    variance = max(0.0, acc.m2 / acc.count)
    std_dev = math.sqrt(variance)
    # 仿射不变退化判据：量程为零（恒定通道）或标准差相对量程可忽略。
    # 换单位（缩放）与挪零点（平移）对 std/range 与零量程判定均无影响。
    degenerate = value_range <= 0.0 or std_dev <= rel_var_eps * value_range
    return _ChannelStats(acc.count, acc.mean, std_dev, degenerate)


class AdjudicationRow:
    """判定中间结果（RELEASED 在前、HELD 在后，与发车单条目顺序一致）。"""

    __slots__ = ("camp_id", "decision", "rank", "release_score", "composite_load", "calibration_id", "reason_codes")

    def __init__(
        self,
        camp_id: str,
        decision: str,
        rank: int,
        release_score: float,
        composite_load: float,
        calibration_id: str,
        reason_codes: tuple[str, ...],
    ) -> None:
        self.camp_id = camp_id
        self.decision = decision
        self.rank = rank
        self.release_score = release_score
        self.composite_load = composite_load
        self.calibration_id = calibration_id
        self.reason_codes = reason_codes


def compute_adjudication_rows(
    sorted_readings: Sequence[TerrainReading],
    config: DispatchManifestConfig,
    revoked_calibration_ids: frozenset[str] | set[str],
) -> list[AdjudicationRow]:
    """对按 camp_id 升序排列的读数执行仿射不变判定。

    名次与放行结论只依赖 z 分数（(x - mean) / std）及其组合，因此对任意
    线性再标定 x' = a*x + b（a > 0）保持不变；统计量按 camp_id 规范序单遍
    扫描求得，与读数分批或整批送达无关。
    """
    accs = {ch: _ChannelAccumulator() for ch in _CHANNELS}
    for reading in sorted_readings:
        for ch in _CHANNELS:
            val = getattr(reading, ch)
            if val is not None and math.isfinite(val):
                accs[ch].update(val)
    stats = {ch: _finalize_channel(accs[ch], config.rel_var_eps) for ch in _CHANNELS}

    rows: list[AdjudicationRow] = []
    for reading in sorted_readings:
        reasons: list[str] = []
        if reading.calibration_id in revoked_calibration_ids:
            reasons.append(REASON_CALIBRATION_REVOKED)

        z_vals: dict[str, float] = {}
        for ch in _CHANNELS:
            val = getattr(reading, ch)
            if val is None:
                reasons.append(f"{REASON_READING_MISSING}:{ch}")
                continue
            if not math.isfinite(val):
                reasons.append(f"{REASON_READING_NON_FINITE}:{ch}")
                continue
            st = stats[ch]
            if st.degenerate or st.std_dev <= 0.0:
                z_vals[ch] = 0.0
                continue
            z = (val - st.mean) / st.std_dev
            z_vals[ch] = max(-config.z_clip, min(config.z_clip, z))

        if len(z_vals) == len(_CHANNELS):
            slip_z = round(z_vals["slip_face_angle"], 9)
            comp_z = round(z_vals["sand_compaction"], 9)
            therm_z = round(z_vals["surface_thermal"], 9)
            composite = round(
                0.50 * max(0.0, slip_z) + 0.30 * max(0.0, therm_z) - 0.20 * comp_z,
                9,
            )
        else:
            composite = 0.0

        if not reasons and composite >= config.hazard_hold_load:
            reasons.append(REASON_HAZARDOUS_SLOPE_HOLD)

        bounded = max(-40.0, min(40.0, composite))
        release_score = round(1.0 / (1.0 + math.exp(bounded)), 10)
        decision = DECISION_HELD if reasons else DECISION_RELEASED
        rows.append(
            AdjudicationRow(
                camp_id=reading.camp_id,
                decision=decision,
                rank=0,
                release_score=release_score,
                composite_load=composite,
                calibration_id=reading.calibration_id,
                reason_codes=tuple(reasons),
            )
        )

    released = [r for r in rows if r.decision == DECISION_RELEASED]
    released.sort(key=lambda r: (-r.release_score, r.camp_id))
    for idx, row in enumerate(released):
        row.rank = idx + 1
    held = [r for r in rows if r.decision == DECISION_HELD]
    held.sort(key=lambda r: r.camp_id)
    return released + held


def build_dispatch_entries(
    rows: Sequence[AdjudicationRow],
    config: DispatchManifestConfig,
) -> list[DispatchEntry]:
    """把判定行物化为带防篡改摘要的发车单条目（两引擎共用，保证结论逐位一致）。"""
    entries: list[DispatchEntry] = []
    for row in rows:
        digest = compute_entry_digest(
            row.camp_id,
            row.decision,
            row.rank,
            row.release_score,
            row.composite_load,
            row.calibration_id,
            row.reason_codes,
            config.config_hash,
        )
        entries.append(
            DispatchEntry(
                camp_id=row.camp_id,
                decision=row.decision,
                rank=row.rank,
                release_score=row.release_score,
                composite_load=row.composite_load,
                calibration_id=row.calibration_id,
                reason_codes=row.reason_codes,
                entry_digest=digest,
            )
        )
    return entries


class DispatchManifestService:
    """可核查发车单（dispatch manifest）引擎：增量接收地形仪读数，出单时执行
    仿射不变判定并签发带哈希链的发车单。缺测/校准撤回/险坡营地单独扣下，
    不拖整单；迟到补测足以证明安全时在后续单中重新入单。"""

    def __init__(self, config: DispatchManifestConfig = DEFAULT_DISPATCH_CONFIG) -> None:
        self._config = config
        self._readings: dict[str, TerrainReading] = {}
        self._revoked: dict[str, tuple[int, str]] = {}
        self._manifests: list[DispatchManifest] = []
        self._last_decisions: dict[str, str] = {}
        self._invalidation_count = 0

    @property
    def active_config_hash(self) -> str:
        return self._config.config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    @property
    def reading_count(self) -> int:
        return len(self._readings)

    @property
    def revoked_calibration_ids(self) -> list[str]:
        return sorted(self._revoked)

    @property
    def manifests(self) -> list[DispatchManifest]:
        return list(self._manifests)

    def update_config(self, config: DispatchManifestConfig) -> None:
        if config.config_hash != self._config.config_hash:
            self._invalidation_count += 1
        self._config = config

    def invalidate_cache(self, new_config_hash: str, version: int = 0, reason: str = "") -> None:
        _ = reason
        self._invalidation_count += 1
        self._config = DispatchManifestConfig(
            config_hash=str(new_config_hash),
            version=version if version > 0 else self._config.version + 1,
            z_clip=self._config.z_clip,
            hazard_hold_load=self._config.hazard_hold_load,
            rel_var_eps=self._config.rel_var_eps,
        )

    def ingest_readings(self, readings: Iterable[TerrainReading]) -> IngestReceipt:
        """增量接收读数；同一 camp_id 后到的记录视为补测并覆盖先前读数。"""
        accepted = 0
        updated = 0
        skipped = 0
        for reading in readings:
            if not reading.camp_id:
                skipped += 1
                continue
            if reading.camp_id in self._readings:
                updated += 1
            else:
                accepted += 1
            self._readings[reading.camp_id] = reading
        return IngestReceipt(
            accepted=accepted,
            updated=updated,
            skipped=skipped,
            total_readings=len(self._readings),
        )

    def revoke_calibration(
        self,
        calibration_id: str,
        revoked_utc: int | None = None,
        reason: str = "",
    ) -> RevocationReceipt:
        """撤回一段仪器校准；此后出单时，依赖该校准的旧结论一律不得放行。"""
        cal_id = str(calibration_id).strip()
        ts = int(time.time()) if revoked_utc is None else int(revoked_utc)
        if cal_id and cal_id not in self._revoked:
            self._revoked[cal_id] = (ts, str(reason))
        return RevocationReceipt(
            calibration_id=cal_id,
            revoked_utc=ts,
            reason=str(reason),
            total_revoked=len(self._revoked),
        )

    def _issue_entries(self) -> list[DispatchEntry]:
        ordered = [self._readings[cid] for cid in sorted(self._readings)]
        rows = compute_adjudication_rows(ordered, self._config, frozenset(self._revoked))
        return build_dispatch_entries(rows, self._config)

    def issue_manifest(self, convoy_id: str, now_utc: int | None = None) -> DispatchManifest:
        """签发发车单。对当前全部读数做一次 camp_id 规范序扫描，因此读数无论
        分批还是整批送达，签出的名次与放行结果逐位一致。"""
        ts = int(time.time()) if now_utc is None else int(now_utc)
        entries = self._issue_entries()

        released: list[str] = []
        held: list[str] = []
        reinstated: list[str] = []
        new_decisions: dict[str, str] = {}
        for entry in entries:
            new_decisions[entry.camp_id] = entry.decision
            if entry.decision == DECISION_RELEASED:
                released.append(entry.camp_id)
                if self._last_decisions.get(entry.camp_id) == DECISION_HELD:
                    reinstated.append(entry.camp_id)
            else:
                held.append(entry.camp_id)

        seq_no = len(self._manifests) + 1
        manifest_id = f"DSP-{seq_no:06d}"
        prev_hash = self._manifests[-1].manifest_hash if self._manifests else GENESIS_MANIFEST_HASH
        manifest_hash = compute_manifest_hash(
            manifest_id,
            seq_no,
            ts,
            convoy_id,
            self._config.config_hash,
            self._config.version,
            [e.entry_digest for e in entries],
            prev_hash,
        )
        manifest = DispatchManifest(
            manifest_id=manifest_id,
            seq_no=seq_no,
            issued_utc=ts,
            convoy_id=convoy_id,
            config_hash=self._config.config_hash,
            policy_version=self._config.version,
            entries=tuple(entries),
            released_camp_ids=tuple(released),
            held_camp_ids=tuple(held),
            reinstated_camp_ids=tuple(reinstated),
            revoked_calibration_ids=tuple(sorted(self._revoked)),
            prev_manifest_hash=prev_hash,
            manifest_hash=manifest_hash,
        )
        self._manifests.append(manifest)
        self._last_decisions = new_decisions
        return manifest

    def verify_manifest(self, manifest: DispatchManifest) -> ManifestVerification:
        """重算单张发车单的全部条目摘要与单头哈希，供领队独立核查。"""
        digests: list[str] = []
        for entry in manifest.entries:
            recomputed = compute_entry_digest(
                entry.camp_id,
                entry.decision,
                entry.rank,
                entry.release_score,
                entry.composite_load,
                entry.calibration_id,
                entry.reason_codes,
                manifest.config_hash,
            )
            if recomputed != entry.entry_digest:
                return ManifestVerification(
                    valid=False,
                    checked_entries=entry.rank or 0,
                    broken_camp_id=entry.camp_id,
                    expected_hash=recomputed,
                    actual_hash=entry.entry_digest,
                    error_code="ENTRY_DIGEST_MISMATCH",
                )
            digests.append(entry.entry_digest)
        recomputed_head = compute_manifest_hash(
            manifest.manifest_id,
            manifest.seq_no,
            manifest.issued_utc,
            manifest.convoy_id,
            manifest.config_hash,
            manifest.policy_version,
            digests,
            manifest.prev_manifest_hash,
        )
        if recomputed_head != manifest.manifest_hash:
            return ManifestVerification(
                valid=False,
                checked_entries=len(manifest.entries),
                broken_camp_id=None,
                expected_hash=recomputed_head,
                actual_hash=manifest.manifest_hash,
                error_code="MANIFEST_HASH_MISMATCH",
            )
        return ManifestVerification(
            valid=True,
            checked_entries=len(manifest.entries),
            broken_camp_id=None,
            expected_hash=recomputed_head,
            actual_hash=recomputed_head,
            error_code="OK",
        )

    def verify_chain(self) -> DispatchChainVerification:
        """校验本引擎签发的全部发车单之间的 prev_manifest_hash 链接。"""
        expected_prev = GENESIS_MANIFEST_HASH
        for manifest in self._manifests:
            if manifest.prev_manifest_hash != expected_prev:
                return DispatchChainVerification(
                    valid=False,
                    checked_manifests=manifest.seq_no,
                    broken_seq_no=manifest.seq_no,
                    expected_hash=expected_prev,
                    actual_hash=manifest.prev_manifest_hash,
                    error_code="PREV_HASH_MISMATCH",
                )
            verification = self.verify_manifest(manifest)
            if not verification.valid:
                return DispatchChainVerification(
                    valid=False,
                    checked_manifests=manifest.seq_no,
                    broken_seq_no=manifest.seq_no,
                    expected_hash=verification.expected_hash,
                    actual_hash=verification.actual_hash,
                    error_code=verification.error_code,
                )
            expected_prev = manifest.manifest_hash
        return DispatchChainVerification(
            valid=True,
            checked_manifests=len(self._manifests),
            broken_seq_no=None,
            expected_hash=expected_prev,
            actual_hash=expected_prev,
            error_code="OK",
        )

    def export_manifest_json(self, dest_path: str | Path) -> ManifestExportReceipt:
        """经临时文件 flush + fsync 后 os.replace 原子落盘全部已签发车单。"""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        head_hash = self._manifests[-1].manifest_hash if self._manifests else GENESIS_MANIFEST_HASH
        payload = {
            "active_config_hash": self._config.config_hash,
            "revoked_calibration_ids": sorted(self._revoked),
            "chain_verification": self.verify_chain().to_dict(),
            "manifests": [m.to_dict() for m in self._manifests],
        }
        raw_bytes = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")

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

        return ManifestExportReceipt(
            output_path=str(dest),
            manifests_exported=len(self._manifests),
            head_manifest_hash=head_hash,
            bytes_written=len(raw_bytes),
            atomic_replace_used=True,
        )


class NaiveDispatchProcessor:
    """参照基线（不用于服务路径）：每批读数到达即对全部累积读数重算判定并
    重建完整发车单条目（含摘要），总工作量为 O(批次数 × 读数总量)。
    与 DispatchManifestService 共用同一判定与条目构建函数，用于性能回归对照。"""

    def __init__(self, config: DispatchManifestConfig = DEFAULT_DISPATCH_CONFIG) -> None:
        self._config = config
        self._readings: dict[str, TerrainReading] = {}
        self._revoked: set[str] = set()
        self._last_entries: list[DispatchEntry] = []

    def revoke_calibration(self, calibration_id: str) -> None:
        self._revoked.add(str(calibration_id))

    def ingest_readings(self, readings: Iterable[TerrainReading]) -> None:
        for reading in readings:
            if reading.camp_id:
                self._readings[reading.camp_id] = reading
        ordered = [self._readings[cid] for cid in sorted(self._readings)]
        rows = compute_adjudication_rows(ordered, self._config, self._revoked)
        self._last_entries = build_dispatch_entries(rows, self._config)

    @property
    def last_entries(self) -> list[DispatchEntry]:
        return list(self._last_entries)
