from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable


class PolicyConflictError(RuntimeError):
    """Raised when optimistic version check fails during policy mutation."""


class PolicyNotFoundError(LookupError):
    """Raised when the requested policy or historical version does not exist."""


@runtime_checkable
class PolicyCacheSubscriber(Protocol):
    def invalidate_cache(self, new_config_hash: str, version: int = 0, reason: str = "") -> None:
        ...


DEFAULT_POLICY_PAYLOAD: dict[str, Any] = {
    "temperature": 1.15,
    "terrain_penalty_weight": 0.42,
    "beadlock_bonus_weight": 0.28,
    "glare_penalty_weight": 0.18,
    "logit_clip": 500.0,
    "window_size": 3,
    "max_consecutive_grade": 1,
    "max_consecutive_basin": 2,
    "total_slots": 8,
    "grade_targets": {
        "beginner_pan": 0.25,
        "moderate_ridge": 0.35,
        "steep_slipface": 0.25,
        "star_crest": 0.15,
    },
    "half_life_minutes": 90.0,
    "min_visibility_m": 450.0,
    "stale_cutoff_minutes": 720.0,
    "freshness_weight": 0.30,
}


@dataclass(frozen=True)
class PolicyRevision:
    policy_id: str
    version: int
    status: str
    config_hash: str
    payload: dict[str, Any]
    created_utc: int
    actor: str
    comment: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "status": self.status,
            "config_hash": self.config_hash,
            "payload": dict(self.payload),
            "created_utc": self.created_utc,
            "actor": self.actor,
            "comment": self.comment,
        }


@dataclass(frozen=True)
class PolicyPublishRequest:
    policy_id: str
    expected_version: int
    payload: Mapping[str, Any]
    actor: str = "expedition-control"
    mode: str = "ACTIVE"
    comment: str = ""


@dataclass(frozen=True)
class InvalidationNotice:
    policy_id: str
    old_hash: str
    new_hash: str
    version: int
    action: str
    notified_modules: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "old_hash": self.old_hash,
            "new_hash": self.new_hash,
            "version": self.version,
            "action": self.action,
            "notified_modules": list(self.notified_modules),
        }
