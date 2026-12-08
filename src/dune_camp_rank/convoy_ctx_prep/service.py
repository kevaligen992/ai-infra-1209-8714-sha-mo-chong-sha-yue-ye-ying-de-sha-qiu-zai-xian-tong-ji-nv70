import math
import re
import unicodedata
from typing import Any, Mapping, Sequence

from .contracts import (
    ALLOWED_BASIN_MORPHS,
    ALLOWED_DUNE_GRADES,
    ALLOWED_SKILL_GRADES,
    BEADLOCK_MAX_PSI,
    BEADLOCK_MIN_PSI,
    DEFAULT_MIN_VISIBILITY_M,
    SOLAR_GLARE_HIGH_DEG,
    SOLAR_GLARE_LOW_DEG,
    WHEELBASE_MAX_MM,
    WHEELBASE_MIN_MM,
    ConvoyPrepBatch,
    ConvoyProfile,
    DustWindowRaw,
    PreparedCampSlice,
)

ZERO_WIDTH_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u2060\u00ad]")
EMOJI_SURROGATE_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\uFE0E\uFE0F]"
)
WHITESPACE_RE = re.compile(r"\s+")


def clean_desert_text(raw: Any, fallback: str = "") -> str:
    if raw is None:
        return fallback
    text = str(raw)
    text = ZERO_WIDTH_RE.sub("", text)
    text = EMOJI_SURROGATE_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\t\n ")
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text if text else fallback


def _coerce_finite_float(raw: Any) -> tuple[float | None, bool]:
    if raw is None or isinstance(raw, bool):
        return None, False
    if isinstance(raw, str):
        cleaned = clean_desert_text(raw)
        if not cleaned:
            return None, False
        try:
            val = float(cleaned)
        except ValueError:
            return None, False
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None, False
    if not math.isfinite(val):
        return None, False
    return val, True


def _coerce_int_ts(raw: Any, default_val: int) -> tuple[int, bool]:
    if raw is None or isinstance(raw, bool):
        return default_val, False
    if isinstance(raw, str):
        cleaned = clean_desert_text(raw)
        if not cleaned:
            return default_val, False
        try:
            return int(float(cleaned)), True
        except ValueError:
            return default_val, False
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default_val, False
    return val, True


class ConvoyContextService:
    """Validates off-road convoy telemetry and sanitizes camp candidate slices."""

    def prepare_convoy(self, raw_convoy: Mapping[str, Any]) -> ConvoyProfile:
        warnings: list[str] = []
        convoy_id = clean_desert_text(raw_convoy.get("convoy_id"), fallback="CONVOY-UNKNOWN")
        lead_callsign = clean_desert_text(raw_convoy.get("lead_callsign"), fallback="LEAD-UNIT")

        wb_val, wb_ok = _coerce_finite_float(raw_convoy.get("wheelbase_mm"))
        if not wb_ok or wb_val is None:
            wb_val = 2850.0
            warnings.append("WHEELBASE_NON_FINITE_FALLBACK")
        elif wb_val < WHEELBASE_MIN_MM:
            wb_val = WHEELBASE_MIN_MM
            warnings.append("WHEELBASE_CLAMPED_MIN")
        elif wb_val > WHEELBASE_MAX_MM:
            wb_val = WHEELBASE_MAX_MM
            warnings.append("WHEELBASE_CLAMPED_MAX")

        psi_val, psi_ok = _coerce_finite_float(raw_convoy.get("tire_beadlock_psi"))
        if not psi_ok or psi_val is None or psi_val <= 0.0:
            psi_val = 12.0
            warnings.append("BEADLOCK_PSI_INVALID_FALLBACK")
        elif psi_val < BEADLOCK_MIN_PSI:
            psi_val = BEADLOCK_MIN_PSI
            warnings.append("BEADLOCK_PSI_BELOW_SAFETY_FLOOR")
        elif psi_val > BEADLOCK_MAX_PSI:
            psi_val = BEADLOCK_MAX_PSI
            warnings.append("BEADLOCK_PSI_ABOVE_SAND_LIMIT")

        raw_skill = clean_desert_text(raw_convoy.get("skill_grade"), fallback="ROOKIE_FLAT").upper()
        if raw_skill not in ALLOWED_SKILL_GRADES:
            raw_skill = "ROOKIE_FLAT"
            warnings.append("SKILL_GRADE_FALLBACK_ROOKIE")

        solar_val, solar_ok = _coerce_finite_float(raw_convoy.get("solar_elevation_deg"))
        if not solar_ok or solar_val is None:
            solar_val = 25.0
            warnings.append("SOLAR_ELEVATION_FALLBACK")
        else:
            solar_val = max(-90.0, min(90.0, solar_val))
        glare_risk = solar_val < SOLAR_GLARE_LOW_DEG or solar_val > SOLAR_GLARE_HIGH_DEG
        if glare_risk:
            warnings.append("SOLAR_GLARE_EXPOSURE_HIGH")

        start_utc, s_ok = _coerce_int_ts(raw_convoy.get("target_window_start_utc"), 1767268800)
        end_utc, e_ok = _coerce_int_ts(raw_convoy.get("target_window_end_utc"), start_utc + 14400)
        if not s_ok or not e_ok:
            warnings.append("TARGET_UTC_WINDOW_DEFAULTED")
        if end_utc <= start_utc:
            end_utc = start_utc + 3600
            warnings.append("TARGET_UTC_WINDOW_INVERTED_REPAIRED")

        vis_val, vis_ok = _coerce_finite_float(raw_convoy.get("min_visibility_m"))
        if not vis_ok or vis_val is None or vis_val <= 0.0:
            vis_val = DEFAULT_MIN_VISIBILITY_M
            warnings.append("MIN_VISIBILITY_FALLBACK")

        return ConvoyProfile(
            convoy_id=convoy_id,
            lead_callsign=lead_callsign,
            wheelbase_mm=wb_val,
            tire_beadlock_psi=psi_val,
            skill_grade=raw_skill,
            solar_elevation_deg=solar_val,
            target_window_start_utc=start_utc,
            target_window_end_utc=end_utc,
            min_visibility_m=vis_val,
            glare_risk_flag=glare_risk,
            warnings=tuple(warnings),
        )

    def _prepare_dust_windows(
        self, raw_windows: Any, flags: list[str]
    ) -> tuple[DustWindowRaw, ...]:
        if not isinstance(raw_windows, Sequence) or isinstance(raw_windows, (str, bytes)):
            return ()
        cleaned: list[DustWindowRaw] = []
        for idx, item in enumerate(raw_windows):
            if not isinstance(item, Mapping):
                flags.append(f"DUST_WINDOW_MALFORMED_{idx}")
                continue
            wid = clean_desert_text(item.get("window_id"), fallback=f"DW-{idx}")
            ws, ws_ok = _coerce_int_ts(item.get("start_utc"), -1)
            we, we_ok = _coerce_int_ts(item.get("end_utc"), -1)
            if not ws_ok or not we_ok or we <= ws:
                flags.append(f"DUST_WINDOW_INVALID_INTERVAL_{wid}")
                continue
            pm10, pm_ok = _coerce_finite_float(item.get("peak_pm10_ugm3"))
            vis, vis_ok = _coerce_finite_float(item.get("visibility_m"))
            sev = clean_desert_text(item.get("severity"), fallback="WARNING").upper()
            cleaned.append(
                DustWindowRaw(
                    window_id=wid,
                    start_utc=ws,
                    end_utc=we,
                    peak_pm10_ugm3=pm10 if pm_ok and pm10 is not None else 500.0,
                    visibility_m=vis if vis_ok and vis is not None else 250.0,
                    severity=sev,
                )
            )
        return tuple(cleaned)

    def prepare_batch(
        self, raw_convoy: Mapping[str, Any], raw_camps: Sequence[Mapping[str, Any]]
    ) -> ConvoyPrepBatch:
        convoy = self.prepare_convoy(raw_convoy)
        prepared: list[PreparedCampSlice] = []
        rejected: list[dict[str, str]] = []
        diagnostics: list[str] = list(convoy.warnings)
        seen_ids: set[str] = set()

        for idx, item in enumerate(raw_camps):
            if not isinstance(item, Mapping):
                rejected.append({"index": str(idx), "reason": "CAMP_RECORD_NOT_MAPPING"})
                continue
            camp_id = clean_desert_text(item.get("camp_id"), fallback="")
            if not camp_id:
                rejected.append({"index": str(idx), "reason": "MISSING_CAMP_ID"})
                continue
            if camp_id in seen_ids:
                rejected.append({"camp_id": camp_id, "reason": "DUPLICATE_CAMP_ID"})
                continue
            seen_ids.add(camp_id)

            flags: list[str] = []
            camp_name = clean_desert_text(item.get("camp_name"), fallback=camp_id)
            dune_grade = clean_desert_text(item.get("dune_grade"), fallback="moderate_ridge").lower()
            if dune_grade not in ALLOWED_DUNE_GRADES:
                dune_grade = "moderate_ridge"
                flags.append("DUNE_GRADE_NORMALIZED")

            basin_morph = clean_desert_text(item.get("basin_morph"), fallback="barchan_hollow").lower()
            if basin_morph not in ALLOWED_BASIN_MORPHS:
                basin_morph = "barchan_hollow"
                flags.append("BASIN_MORPH_NORMALIZED")

            slip_val, slip_ok = _coerce_finite_float(item.get("slip_face_angle_deg"))
            if not slip_ok:
                flags.append("SLIP_ANGLE_NON_FINITE")
            comp_val, comp_ok = _coerce_finite_float(item.get("sand_compaction_kpa"))
            if not comp_ok:
                flags.append("COMPACTION_NON_FINITE")
            therm_val, therm_ok = _coerce_finite_float(item.get("surface_thermal_c"))
            if not therm_ok:
                flags.append("THERMAL_NON_FINITE")

            logit_val, logit_ok = _coerce_finite_float(item.get("raw_logit"))
            if not logit_ok or logit_val is None:
                logit_val = 0.0
                flags.append("RAW_LOGIT_NON_FINITE_ZEROED")

            age_val, age_ok = _coerce_finite_float(item.get("telemetry_age_min"))
            if not age_ok or age_val is None:
                age_val = 60.0
                flags.append("TELEMETRY_AGE_DEFAULTED")
            elif age_val < 0.0:
                age_val = 0.0
                flags.append("FUTURE_TELEMETRY_CLAMPED")

            dust_windows = self._prepare_dust_windows(item.get("dust_windows"), flags)
            if flags:
                diagnostics.append(f"{camp_id}:{','.join(flags)}")

            prepared.append(
                PreparedCampSlice(
                    camp_id=camp_id,
                    camp_name=camp_name,
                    dune_grade=dune_grade,
                    basin_morph=basin_morph,
                    slip_face_angle_deg=slip_val,
                    sand_compaction_kpa=comp_val,
                    surface_thermal_c=therm_val,
                    raw_logit=logit_val,
                    telemetry_age_min=age_val,
                    dust_windows=dust_windows,
                    degraded_flags=tuple(flags),
                )
            )

        return ConvoyPrepBatch(
            convoy=convoy,
            prepared_camps=tuple(prepared),
            rejected_camps=tuple(rejected),
            diagnostics=tuple(diagnostics),
        )
