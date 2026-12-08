import hashlib
import math
from typing import Mapping, Sequence

from dune_camp_rank.convoy_ctx_prep.contracts import (
    ConvoyProfile,
    DustWindowRaw,
    PreparedCampSlice,
)
from dune_camp_rank.dunegrade_div_mix.contracts import ScatteredCampItem

from .contracts import (
    DEFAULT_RERANK_CONFIG,
    DustLockoutWindow,
    ExcludedCampRecord,
    FinalRankedCamp,
    FreshnessRerankConfig,
    RerankResult,
)

LOCKOUT_SEVERITIES = {"WARNING", "SEVERE", "EXTREME", "CRITICAL"}


def intervals_overlap_half_open(
    a_start: int, a_end: int, b_start: int, b_end: int
) -> bool:
    """Half-open interval [a_start, a_end) vs [b_start, b_end) overlap check."""
    if a_end <= a_start or b_end <= b_start:
        return False
    return max(a_start, b_start) < min(a_end, b_end)


def is_locked_at(timestamp_utc: int, window_start_utc: int, window_end_utc: int) -> bool:
    """Point-in-time half-open lockout membership: start <= ts < end."""
    return window_start_utc <= timestamp_utc < window_end_utc


class DuststormAgeRerankService:
    """Filters camps overlapping half-open dust-storm windows and applies freshness decay."""

    def __init__(self, config: FreshnessRerankConfig = DEFAULT_RERANK_CONFIG) -> None:
        self._config = config
        self._lockout_cache: dict[tuple[str, str, str], tuple[bool, DustLockoutWindow | None]] = {}
        self._invalidation_count = 0

    @property
    def active_config_hash(self) -> str:
        return self._config.config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    @property
    def cache_size(self) -> int:
        return len(self._lockout_cache)

    def update_config(self, config: FreshnessRerankConfig) -> None:
        if config.config_hash != self._config.config_hash:
            self._lockout_cache.clear()
            self._invalidation_count += 1
        self._config = config

    def invalidate_cache(self, new_config_hash: str, version: int = 0, reason: str = "") -> None:
        _ = reason
        self._lockout_cache.clear()
        self._invalidation_count += 1
        self._config = FreshnessRerankConfig(
            config_hash=str(new_config_hash),
            version=version if version > 0 else self._config.version + 1,
            half_life_minutes=self._config.half_life_minutes,
            min_visibility_m=self._config.min_visibility_m,
            stale_cutoff_minutes=self._config.stale_cutoff_minutes,
            freshness_weight=self._config.freshness_weight,
        )

    def _window_digest(
        self,
        camp_id: str,
        windows: Sequence[DustWindowRaw],
        c_start: int,
        c_end: int,
        vis_floor: float,
    ) -> str:
        parts = [f"{camp_id}:{c_start}:{c_end}:{vis_floor:.2f}"]
        for w in windows:
            parts.append(f"{w.window_id}:{w.start_utc}:{w.end_utc}:{w.visibility_m:.1f}:{w.severity}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]

    def evaluate_dust_lockout(
        self,
        camp_id: str,
        windows: Sequence[DustWindowRaw],
        convoy: ConvoyProfile,
    ) -> tuple[bool, DustLockoutWindow | None, bool]:
        vis_floor = max(self._config.min_visibility_m, convoy.min_visibility_m)
        digest = self._window_digest(
            camp_id,
            windows,
            convoy.target_window_start_utc,
            convoy.target_window_end_utc,
            vis_floor,
        )
        cache_key = (self._config.config_hash, camp_id, digest)
        cached = self._lockout_cache.get(cache_key)
        if cached is not None:
            return cached[0], cached[1], True

        blocking_window: DustLockoutWindow | None = None
        for w in windows:
            if not intervals_overlap_half_open(
                convoy.target_window_start_utc,
                convoy.target_window_end_utc,
                w.start_utc,
                w.end_utc,
            ):
                continue
            if w.visibility_m < vis_floor or w.severity.upper() in LOCKOUT_SEVERITIES:
                blocking_window = DustLockoutWindow(
                    window_id=w.window_id,
                    start_utc=w.start_utc,
                    end_utc=w.end_utc,
                    peak_pm10_ugm3=w.peak_pm10_ugm3,
                    visibility_m=w.visibility_m,
                    severity=w.severity,
                )
                break

        locked = blocking_window is not None
        self._lockout_cache[cache_key] = (locked, blocking_window)
        return locked, blocking_window, False

    def compute_freshness_factor(self, telemetry_age_min: float) -> tuple[float, bool]:
        clamped_age = max(0.0, float(telemetry_age_min))
        if not math.isfinite(clamped_age):
            return 0.0, True
        factor = math.pow(0.5, clamped_age / self._config.half_life_minutes)
        stale_warning = clamped_age > self._config.stale_cutoff_minutes
        return round(factor, 8), stale_warning

    def rerank(
        self,
        scattered_camps: Sequence[ScatteredCampItem],
        raw_camps_by_id: Mapping[str, PreparedCampSlice],
        convoy: ConvoyProfile,
    ) -> RerankResult:
        surviving: list[FinalRankedCamp] = []
        excluded: list[ExcludedCampRecord] = []
        cache_hits = 0
        cache_misses = 0

        for item in scattered_camps:
            raw_camp = raw_camps_by_id.get(item.camp_id)
            windows = raw_camp.dust_windows if raw_camp is not None else ()
            locked, blocking, hit = self.evaluate_dust_lockout(item.camp_id, windows, convoy)
            if hit:
                cache_hits += 1
            else:
                cache_misses += 1

            if locked and blocking is not None:
                excluded.append(
                    ExcludedCampRecord(
                        camp_id=item.camp_id,
                        camp_name=item.camp_name,
                        reason_code="DUST_STORM_VISIBILITY_LOCKOUT",
                        window_id=blocking.window_id,
                        convoy_interval=(convoy.target_window_start_utc, convoy.target_window_end_utc),
                        window_interval=(blocking.start_utc, blocking.end_utc),
                        visibility_m=blocking.visibility_m,
                    )
                )
                continue

            freshness, stale_warn = self.compute_freshness_factor(item.telemetry_age_min)
            # Combine diversity-adjusted score with recency decay while keeping relative scatter order stable
            final_score = round(
                item.diversity_adjusted_score + self._config.freshness_weight * freshness,
                8,
            )
            surviving.append(
                FinalRankedCamp(
                    final_rank=0,
                    camp_id=item.camp_id,
                    camp_name=item.camp_name,
                    dune_grade=item.dune_grade,
                    basin_morph=item.basin_morph,
                    diversity_adjusted_score=item.diversity_adjusted_score,
                    freshness_factor=freshness,
                    final_score=final_score,
                    telemetry_age_min=item.telemetry_age_min,
                    stale_warning=stale_warn,
                    config_hash=self._config.config_hash,
                )
            )

        # Preserve diversity scatter order for camps within close score bands while promoting fresher options
        surviving.sort(key=lambda c: (-c.final_score, c.camp_id))
        reindexed = tuple(
            FinalRankedCamp(
                final_rank=idx + 1,
                camp_id=c.camp_id,
                camp_name=c.camp_name,
                dune_grade=c.dune_grade,
                basin_morph=c.basin_morph,
                diversity_adjusted_score=c.diversity_adjusted_score,
                freshness_factor=c.freshness_factor,
                final_score=c.final_score,
                telemetry_age_min=c.telemetry_age_min,
                stale_warning=c.stale_warning,
                config_hash=c.config_hash,
            )
            for idx, c in enumerate(surviving)
        )

        return RerankResult(
            config_hash=self._config.config_hash,
            policy_version=self._config.version,
            invalidation_count=self._invalidation_count,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            final_slate=reindexed,
            excluded_camps=tuple(excluded),
        )
