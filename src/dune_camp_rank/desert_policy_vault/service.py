import hashlib
import json
import sqlite3
import time
from typing import Any, Callable, Mapping

from dune_camp_rank.desert_sqlite import DesertSQLiteStore, ReadOnlyStorageError

from .contracts import (
    DEFAULT_POLICY_PAYLOAD,
    InvalidationNotice,
    PolicyCacheSubscriber,
    PolicyConflictError,
    PolicyNotFoundError,
    PolicyPublishRequest,
    PolicyRevision,
)


def compute_config_hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


class DesertPolicyVaultService:
    """Manages versioned ranking policies in SQLite WAL with optimistic locks and fallback."""

    def __init__(
        self,
        store: DesertSQLiteStore,
        seed_policy_id: str = "badain_maritime_dune_v1",
        seed_payload: Mapping[str, Any] | None = None,
    ) -> None:
        self._store = store
        self._seed_policy_id = seed_policy_id
        merged_payload = dict(DEFAULT_POLICY_PAYLOAD)
        if seed_payload:
            merged_payload.update(dict(seed_payload))
        self._fallback_revision = PolicyRevision(
            policy_id=seed_policy_id,
            version=1,
            status="ACTIVE",
            config_hash=compute_config_hash(merged_payload),
            payload=merged_payload,
            created_utc=int(time.time()),
            actor="seed-bootstrap",
            comment="Baseline expedition ranking policy",
        )
        self._subscribers: dict[str, PolicyCacheSubscriber | Callable[[str, int, str], None]] = {}
        self._invalidation_log: list[InvalidationNotice] = []
        if not self._store.read_only_fallback:
            self._ensure_seeded(merged_payload)

    @property
    def storage_mode(self) -> str:
        return self._store.storage_mode

    @property
    def invalidation_history(self) -> list[InvalidationNotice]:
        return list(self._invalidation_log)

    def register_subscriber(
        self,
        module_name: str,
        subscriber: PolicyCacheSubscriber | Callable[[str, int, str], None],
    ) -> None:
        self._subscribers[module_name] = subscriber

    def _broadcast_invalidation(
        self,
        policy_id: str,
        old_hash: str,
        new_hash: str,
        version: int,
        action: str,
    ) -> InvalidationNotice:
        notified: list[str] = []
        for name, sub in self._subscribers.items():
            if isinstance(sub, PolicyCacheSubscriber) or hasattr(sub, "invalidate_cache"):
                sub.invalidate_cache(new_hash, version, action)
            else:
                sub(new_hash, version, action)
            notified.append(name)
        notice = InvalidationNotice(
            policy_id=policy_id,
            old_hash=old_hash,
            new_hash=new_hash,
            version=version,
            action=action,
            notified_modules=tuple(notified),
        )
        self._invalidation_log.append(notice)
        return notice

    def _ensure_seeded(self, payload: Mapping[str, Any]) -> None:
        now = int(time.time())
        cfg_hash = compute_config_hash(payload)
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        try:
            with self._store.begin_immediate() as conn:
                existing = conn.execute(
                    "SELECT policy_id FROM desert_policies WHERE policy_id = ?",
                    (self._seed_policy_id,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO desert_policies (
                            policy_id, active_version, status, config_hash,
                            payload_json, updated_by, comment, updated_utc
                        ) VALUES (?, 1, 'ACTIVE', ?, ?, 'seed-bootstrap', 'Initial baseline policy', ?)
                        """,
                        (self._seed_policy_id, cfg_hash, payload_json, now),
                    )
                    conn.execute(
                        """
                        INSERT INTO desert_policy_history (
                            policy_id, version, status, config_hash,
                            payload_json, actor, comment, created_utc
                        ) VALUES (?, 1, 'ACTIVE', ?, ?, 'seed-bootstrap', 'Initial baseline policy', ?)
                        """,
                        (self._seed_policy_id, cfg_hash, payload_json, now),
                    )
        except (OSError, sqlite3.Error) as exc:
            self._store.read_only_fallback = True
            self._store.fallback_reason = f"{type(exc).__name__}: {exc}"

    def get_active_policy(self, policy_id: str | None = None) -> PolicyRevision:
        target_id = policy_id or self._seed_policy_id
        if self._store.read_only_fallback:
            if target_id != self._fallback_revision.policy_id:
                raise PolicyNotFoundError(f"Policy '{target_id}' not found in fallback mode")
            return self._fallback_revision

        row = self._store.connection.execute(
            """
            SELECT policy_id, active_version, status, config_hash,
                   payload_json, updated_utc, updated_by, comment
            FROM desert_policies
            WHERE policy_id = ?
            """,
            (target_id,),
        ).fetchone()
        if row is None:
            raise PolicyNotFoundError(f"Policy '{target_id}' not found")
        return PolicyRevision(
            policy_id=row["policy_id"],
            version=int(row["active_version"]),
            status=row["status"],
            config_hash=row["config_hash"],
            payload=json.loads(row["payload_json"]),
            created_utc=int(row["updated_utc"]),
            actor=row["updated_by"],
            comment=row["comment"],
        )

    def list_revisions(self, policy_id: str | None = None) -> list[PolicyRevision]:
        target_id = policy_id or self._seed_policy_id
        if self._store.read_only_fallback:
            return [self._fallback_revision] if target_id == self._fallback_revision.policy_id else []

        rows = self._store.connection.execute(
            """
            SELECT policy_id, version, status, config_hash,
                   payload_json, created_utc, actor, comment
            FROM desert_policy_history
            WHERE policy_id = ?
            ORDER BY version DESC
            """,
            (target_id,),
        ).fetchall()
        return [
            PolicyRevision(
                policy_id=r["policy_id"],
                version=int(r["version"]),
                status=r["status"],
                config_hash=r["config_hash"],
                payload=json.loads(r["payload_json"]),
                created_utc=int(r["created_utc"]),
                actor=r["actor"],
                comment=r["comment"],
            )
            for r in rows
        ]

    def publish_policy(self, req: PolicyPublishRequest) -> tuple[PolicyRevision, InvalidationNotice]:
        if self._store.read_only_fallback:
            raise ReadOnlyStorageError("Cannot publish policy in READ_ONLY_FALLBACK mode")
        now = int(time.time())
        merged_payload = dict(DEFAULT_POLICY_PAYLOAD)
        merged_payload.update(dict(req.payload))
        new_hash = compute_config_hash(merged_payload)
        payload_json = json.dumps(merged_payload, sort_keys=True, ensure_ascii=False)
        status = req.mode.upper() if req.mode.upper() in {"ACTIVE", "CANARY"} else "ACTIVE"

        with self._store.begin_immediate() as conn:
            row = conn.execute(
                "SELECT active_version, config_hash FROM desert_policies WHERE policy_id = ?",
                (req.policy_id,),
            ).fetchone()
            if row is None:
                if req.expected_version != 0:
                    raise PolicyConflictError(
                        f"Policy '{req.policy_id}' does not exist; expected_version={req.expected_version}"
                    )
                new_version = 1
                old_hash = ""
                conn.execute(
                    """
                    INSERT INTO desert_policies (
                        policy_id, active_version, status, config_hash,
                        payload_json, updated_by, comment, updated_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (req.policy_id, new_version, status, new_hash, payload_json, req.actor, req.comment, now),
                )
            else:
                current_version = int(row["active_version"])
                old_hash = row["config_hash"]
                if current_version != req.expected_version:
                    raise PolicyConflictError(
                        f"Optimistic lock conflict for '{req.policy_id}': "
                        f"expected v{req.expected_version}, current is v{current_version}"
                    )
                new_version = current_version + 1
                cur = conn.execute(
                    """
                    UPDATE desert_policies
                    SET active_version = ?, status = ?, config_hash = ?,
                        payload_json = ?, updated_by = ?, comment = ?, updated_utc = ?
                    WHERE policy_id = ? AND active_version = ?
                    """,
                    (
                        new_version,
                        status,
                        new_hash,
                        payload_json,
                        req.actor,
                        req.comment,
                        now,
                        req.policy_id,
                        req.expected_version,
                    ),
                )
                if cur.rowcount != 1:
                    raise PolicyConflictError(f"Concurrent version update detected for '{req.policy_id}'")

            conn.execute(
                """
                INSERT INTO desert_policy_history (
                    policy_id, version, status, config_hash,
                    payload_json, actor, comment, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (req.policy_id, new_version, status, new_hash, payload_json, req.actor, req.comment, now),
            )

        revision = PolicyRevision(
            policy_id=req.policy_id,
            version=new_version,
            status=status,
            config_hash=new_hash,
            payload=merged_payload,
            created_utc=now,
            actor=req.actor,
            comment=req.comment,
        )
        notice = self._broadcast_invalidation(req.policy_id, old_hash, new_hash, new_version, f"PUBLISH_{status}")
        return revision, notice

    def rollback_policy(
        self,
        policy_id: str,
        target_version: int,
        expected_version: int,
        actor: str = "expedition-control",
        comment: str = "Rollback to verified baseline",
    ) -> tuple[PolicyRevision, InvalidationNotice]:
        if self._store.read_only_fallback:
            raise ReadOnlyStorageError("Cannot rollback policy in READ_ONLY_FALLBACK mode")
        now = int(time.time())

        with self._store.begin_immediate() as conn:
            cur_row = conn.execute(
                "SELECT active_version, config_hash FROM desert_policies WHERE policy_id = ?",
                (policy_id,),
            ).fetchone()
            if cur_row is None:
                raise PolicyNotFoundError(f"Policy '{policy_id}' not found")
            current_version = int(cur_row["active_version"])
            old_hash = cur_row["config_hash"]
            if current_version != expected_version:
                raise PolicyConflictError(
                    f"Optimistic lock conflict on rollback: expected v{expected_version}, current v{current_version}"
                )

            hist = conn.execute(
                """
                SELECT config_hash, payload_json
                FROM desert_policy_history
                WHERE policy_id = ? AND version = ?
                """,
                (policy_id, target_version),
            ).fetchone()
            if hist is None:
                raise PolicyNotFoundError(f"Target version v{target_version} not found for '{policy_id}'")

            new_version = current_version + 1
            new_hash = hist["config_hash"]
            payload_json = hist["payload_json"]
            cur = conn.execute(
                """
                UPDATE desert_policies
                SET active_version = ?, status = 'ROLLED_BACK', config_hash = ?,
                    payload_json = ?, updated_by = ?, comment = ?, updated_utc = ?
                WHERE policy_id = ? AND active_version = ?
                """,
                (new_version, new_hash, payload_json, actor, comment, now, policy_id, expected_version),
            )
            if cur.rowcount != 1:
                raise PolicyConflictError(f"Concurrent update during rollback of '{policy_id}'")

            conn.execute(
                """
                INSERT INTO desert_policy_history (
                    policy_id, version, status, config_hash,
                    payload_json, actor, comment, created_utc
                ) VALUES (?, ?, 'ROLLED_BACK', ?, ?, ?, ?, ?)
                """,
                (policy_id, new_version, new_hash, payload_json, actor, comment, now),
            )

        revision = PolicyRevision(
            policy_id=policy_id,
            version=new_version,
            status="ROLLED_BACK",
            config_hash=new_hash,
            payload=json.loads(payload_json),
            created_utc=now,
            actor=actor,
            comment=comment,
        )
        notice = self._broadcast_invalidation(policy_id, old_hash, new_hash, new_version, "ROLLBACK")
        return revision, notice

    def trip_dust_circuit(
        self,
        policy_id: str,
        expected_version: int,
        min_visibility_m: float = 900.0,
        actor: str = "storm-watchdog",
    ) -> tuple[PolicyRevision, InvalidationNotice]:
        active = self.get_active_policy(policy_id)
        tripped_payload = dict(active.payload)
        tripped_payload["min_visibility_m"] = float(min_visibility_m)
        tripped_payload["freshness_weight"] = max(0.5, float(tripped_payload.get("freshness_weight", 0.3)))
        req = PolicyPublishRequest(
            policy_id=policy_id,
            expected_version=expected_version,
            payload=tripped_payload,
            actor=actor,
            mode="ACTIVE",
            comment=f"Emergency dust-circuit visibility floor raised to {min_visibility_m}m",
        )
        return self.publish_policy(req)
