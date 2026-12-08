from dataclasses import dataclass, field
from typing import Any

ALLOWED_SKILL_GRADES = ("ROOKIE_FLAT", "INTERMEDIATE_CREST", "EXPERT_SLIPFACE")
ALLOWED_DUNE_GRADES = ("beginner_pan", "moderate_ridge", "steep_slipface", "star_crest")
ALLOWED_BASIN_MORPHS = ("interdune_sabkha", "barchan_hollow", "transverse_saddle", "star_lee")

WHEELBASE_MIN_MM = 2100.0
WHEELBASE_MAX_MM = 3800.0
BEADLOCK_MIN_PSI = 8.0
BEADLOCK_MAX_PSI = 22.0
SOLAR_GLARE_LOW_DEG = 12.0
SOLAR_GLARE_HIGH_DEG = 75.0
DEFAULT_MIN_VISIBILITY_M = 450.0


@dataclass(frozen=True)
class DustWindowRaw:
    window_id: str
    start_utc: int
    end_utc: int
    peak_pm10_ugm3: float
    visibility_m: float
    severity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "peak_pm10_ugm3": self.peak_pm10_ugm3,
            "visibility_m": self.visibility_m,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class ConvoyProfile:
    convoy_id: str
    lead_callsign: str
    wheelbase_mm: float
    tire_beadlock_psi: float
    skill_grade: str
    solar_elevation_deg: float
    target_window_start_utc: int
    target_window_end_utc: int
    min_visibility_m: float
    glare_risk_flag: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "convoy_id": self.convoy_id,
            "lead_callsign": self.lead_callsign,
            "wheelbase_mm": self.wheelbase_mm,
            "tire_beadlock_psi": self.tire_beadlock_psi,
            "skill_grade": self.skill_grade,
            "solar_elevation_deg": self.solar_elevation_deg,
            "target_window_start_utc": self.target_window_start_utc,
            "target_window_end_utc": self.target_window_end_utc,
            "min_visibility_m": self.min_visibility_m,
            "glare_risk_flag": self.glare_risk_flag,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class CampTelemetryInput:
    camp_id: str
    camp_name: str
    dune_grade: str
    basin_morph: str
    slip_face_angle_deg: Any
    sand_compaction_kpa: Any
    surface_thermal_c: Any
    raw_logit: Any
    telemetry_age_min: Any
    dust_windows: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class PreparedCampSlice:
    camp_id: str
    camp_name: str
    dune_grade: str
    basin_morph: str
    slip_face_angle_deg: float | None
    sand_compaction_kpa: float | None
    surface_thermal_c: float | None
    raw_logit: float
    telemetry_age_min: float
    dust_windows: tuple[DustWindowRaw, ...]
    degraded_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "camp_name": self.camp_name,
            "dune_grade": self.dune_grade,
            "basin_morph": self.basin_morph,
            "slip_face_angle_deg": self.slip_face_angle_deg,
            "sand_compaction_kpa": self.sand_compaction_kpa,
            "surface_thermal_c": self.surface_thermal_c,
            "raw_logit": self.raw_logit,
            "telemetry_age_min": self.telemetry_age_min,
            "dust_windows": [dw.to_dict() for dw in self.dust_windows],
            "degraded_flags": list(self.degraded_flags),
        }


@dataclass(frozen=True)
class ConvoyPrepBatch:
    convoy: ConvoyProfile
    prepared_camps: tuple[PreparedCampSlice, ...]
    rejected_camps: tuple[dict[str, str], ...] = field(default_factory=tuple)
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "convoy": self.convoy.to_dict(),
            "prepared_camps": [c.to_dict() for c in self.prepared_camps],
            "rejected_camps": list(self.rejected_camps),
            "diagnostics": list(self.diagnostics),
        }
