"""Central hardware & camera calibration profile loader/validator.

All physical per-car parameters (servo trim, asymmetric turning radii,
cornering throttle floor, and optional A4 camera IPM alignment) are stored in
a local gitignored JSON file (`car_calibration.json`) and optional named
backups under `car_profiles/<name>.json`.

Safety & Isolation:
- Every loaded parameter is clamped to safe physical bounds before use.
- Missing or malformed JSON cleanly falls back to verified built-in defaults.
- Unit tests, simulator tracks, and offline video evaluation stay isolated
  (they only load local calibration when explicitly opted in).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import logging
import math
from pathlib import Path
import re
from typing import Optional

from src.hardware.car_config import CarConfig, DEFAULT_CONFIG

logger = logging.getLogger(__name__)

DEFAULT_CALIBRATION_PATH = Path("car_calibration.json")
PROFILES_DIR = Path("car_profiles")

# Safe physical clamping bounds (Guardrail #3)
TRIM_RAW_BOUNDS = (-20, 20)
TURN_RADIUS_M_BOUNDS = (0.08, 0.50)
CORNER_FLOOR_PCT_BOUNDS = (9.0, 15.0)
IPM_CX_BOUNDS = (0.35, 0.65)
IPM_HALF_W_TOP_BOUNDS = (0.10, 0.45)
IPM_HALF_W_BOT_BOUNDS = (0.45, 1.30)
BEV_PX_TO_M_BOUNDS = (1.0 / 1600.0, 1.0 / 350.0)
WHEELBASE_M_BOUNDS = (0.02, 0.30)
BLIND_SPOT_M_BOUNDS = (0.02, 0.30)


def _clamp_int(val: object, lo: int, hi: int, default: int, name: str) -> int:
    try:
        if isinstance(val, bool):
            raise TypeError("bool not allowed for int field")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError("non-finite")
        v = int(round(fv))
    except (TypeError, ValueError, OverflowError):
        logger.warning("Calibration field %s=%r invalid; using default %d", name, val, default)
        return default
    if v < lo or v > hi:
        clamped = max(lo, min(hi, v))
        logger.warning("Calibration field %s=%d out of bounds [%d, %d]; clamped to %d", name, v, lo, hi, clamped)
        return clamped
    return v


def _clamp_float(val: object, lo: float, hi: float, default: float, name: str) -> float:
    try:
        if isinstance(val, bool):
            raise TypeError("bool not allowed for float field")
        v = float(val)
        if not math.isfinite(v):
            raise ValueError("non-finite")
    except (TypeError, ValueError, OverflowError):
        logger.warning("Calibration field %s=%r invalid; using default %.4f", name, val, default)
        return default
    if v < lo or v > hi:
        clamped = max(lo, min(hi, v))
        logger.warning(
            "Calibration field %s=%.4f out of bounds [%.4f, %.4f]; clamped to %.4f",
            name, v, lo, hi, clamped,
        )
        return clamped
    return v


@dataclass(frozen=True)
class CalibrationProfile:
    """Validated per-car hardware and camera calibration profile."""

    profile_name: str = "default"
    source: str = "defaults"

    # Module 1: Straight-line servo trim
    steering_trim_raw: int = -2

    # Module 2: Asymmetric physical turning radii (meters)
    min_turn_radius_right_m: float = 0.125
    min_turn_radius_left_m: float = 0.180

    # Module 2 optional informational metadata (ignored by Pure Pursuit)
    slip_right_pct: Optional[float] = None
    slip_left_pct: Optional[float] = None
    slip_test_throttle_pct: Optional[float] = None

    # Module 3: Minimum cornering throttle floor (%)
    live_corner_floor: float = 14.8

    # Module 4: Optional A4 camera IPM alignment
    use_custom_ipm: bool = False
    ipm_top_cx_ratio: float = 0.5137
    ipm_bot_cx_ratio: float = 0.4819
    ipm_top_half_w_ratio: float = 0.22
    ipm_bot_half_w_ratio: float = 0.86
    bev_px_to_meters: float = 1.0 / 880.0
    wheelbase_m: float = 0.040
    camera_blind_spot_m: float = 0.088

    def to_car_config(self, base: CarConfig = DEFAULT_CONFIG) -> CarConfig:
        """Return a CarConfig with this profile's servo trim applied."""
        return replace(base, steering_trim_raw=self.steering_trim_raw)

    def to_status_dict(self) -> dict:
        """Compact summary dictionary for Web API / dashboard visibility."""
        out = {
            "profile_name": self.profile_name,
            "source": self.source,
            "steering_trim_raw": self.steering_trim_raw,
            "min_turn_radius_right_m": round(self.min_turn_radius_right_m, 4),
            "min_turn_radius_left_m": round(self.min_turn_radius_left_m, 4),
            "live_corner_floor": round(self.live_corner_floor, 2),
            "use_custom_ipm": self.use_custom_ipm,
        }
        if self.slip_right_pct is not None or self.slip_left_pct is not None:
            out["slip_right_pct"] = None if self.slip_right_pct is None else round(self.slip_right_pct, 1)
            out["slip_left_pct"] = None if self.slip_left_pct is None else round(self.slip_left_pct, 1)
            out["slip_test_throttle_pct"] = (
                None if self.slip_test_throttle_pct is None else round(self.slip_test_throttle_pct, 1)
            )
        return out


def validate_profile(profile: CalibrationProfile, source: Optional[str] = None) -> CalibrationProfile:
    """Clamp all fields of a CalibrationProfile to safe physical bounds."""
    defaults = CalibrationProfile()
    clean_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(profile.profile_name or "default")).strip("_") or "default"
    def _opt_float(val: object) -> Optional[float]:
        if val is None or isinstance(val, bool):
            return None
        try:
            fv = float(val)
            return round(fv, 2) if math.isfinite(fv) else None
        except (TypeError, ValueError, OverflowError):
            return None

    raw_custom_ipm = profile.use_custom_ipm
    if isinstance(raw_custom_ipm, str):
        parsed_custom_ipm = raw_custom_ipm.strip().lower() in ("true", "1", "yes")
    else:
        parsed_custom_ipm = bool(raw_custom_ipm)

    return CalibrationProfile(
        profile_name=clean_name,
        source=source if source is not None else profile.source,
        steering_trim_raw=_clamp_int(
            profile.steering_trim_raw, *TRIM_RAW_BOUNDS, defaults.steering_trim_raw, "steering_trim_raw"
        ),
        min_turn_radius_right_m=_clamp_float(
            profile.min_turn_radius_right_m,
            *TURN_RADIUS_M_BOUNDS,
            defaults.min_turn_radius_right_m,
            "min_turn_radius_right_m",
        ),
        min_turn_radius_left_m=_clamp_float(
            profile.min_turn_radius_left_m,
            *TURN_RADIUS_M_BOUNDS,
            defaults.min_turn_radius_left_m,
            "min_turn_radius_left_m",
        ),
        slip_right_pct=_opt_float(profile.slip_right_pct),
        slip_left_pct=_opt_float(profile.slip_left_pct),
        slip_test_throttle_pct=_opt_float(profile.slip_test_throttle_pct),
        live_corner_floor=_clamp_float(
            profile.live_corner_floor,
            *CORNER_FLOOR_PCT_BOUNDS,
            defaults.live_corner_floor,
            "live_corner_floor",
        ),
        use_custom_ipm=parsed_custom_ipm,
        ipm_top_cx_ratio=_clamp_float(
            profile.ipm_top_cx_ratio, *IPM_CX_BOUNDS, defaults.ipm_top_cx_ratio, "ipm_top_cx_ratio"
        ),
        ipm_bot_cx_ratio=_clamp_float(
            profile.ipm_bot_cx_ratio, *IPM_CX_BOUNDS, defaults.ipm_bot_cx_ratio, "ipm_bot_cx_ratio"
        ),
        ipm_top_half_w_ratio=_clamp_float(
            profile.ipm_top_half_w_ratio,
            *IPM_HALF_W_TOP_BOUNDS,
            defaults.ipm_top_half_w_ratio,
            "ipm_top_half_w_ratio",
        ),
        ipm_bot_half_w_ratio=_clamp_float(
            profile.ipm_bot_half_w_ratio,
            *IPM_HALF_W_BOT_BOUNDS,
            defaults.ipm_bot_half_w_ratio,
            "ipm_bot_half_w_ratio",
        ),
        bev_px_to_meters=_clamp_float(
            profile.bev_px_to_meters, *BEV_PX_TO_M_BOUNDS, defaults.bev_px_to_meters, "bev_px_to_meters"
        ),
        wheelbase_m=_clamp_float(
            profile.wheelbase_m, *WHEELBASE_M_BOUNDS, defaults.wheelbase_m, "wheelbase_m"
        ),
        camera_blind_spot_m=_clamp_float(
            profile.camera_blind_spot_m,
            *BLIND_SPOT_M_BOUNDS,
            defaults.camera_blind_spot_m,
            "camera_blind_spot_m",
        ),
    )


def load_calibration(
    path: Optional[Path | str] = None,
    *,
    enabled: bool = True,
) -> CalibrationProfile:
    """Load and validate a CalibrationProfile from JSON, falling back cleanly to defaults."""
    if not enabled:
        return CalibrationProfile(source="defaults")

    target = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    if not target.exists():
        return CalibrationProfile(source="defaults")

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Calibration JSON root must be an object")
    except Exception as exc:
        logger.warning("Failed to read calibration file %s (%s); using built-in defaults.", target, exc)
        return CalibrationProfile(source="defaults")

    defaults = CalibrationProfile()
    merged = CalibrationProfile(
        profile_name=str(raw.get("profile_name", defaults.profile_name)),
        source=str(target),
        steering_trim_raw=raw.get("steering_trim_raw", defaults.steering_trim_raw),
        min_turn_radius_right_m=raw.get("min_turn_radius_right_m", defaults.min_turn_radius_right_m),
        min_turn_radius_left_m=raw.get("min_turn_radius_left_m", defaults.min_turn_radius_left_m),
        slip_right_pct=raw.get("slip_right_pct", defaults.slip_right_pct),
        slip_left_pct=raw.get("slip_left_pct", defaults.slip_left_pct),
        slip_test_throttle_pct=raw.get("slip_test_throttle_pct", defaults.slip_test_throttle_pct),
        live_corner_floor=raw.get("live_corner_floor", defaults.live_corner_floor),
        use_custom_ipm=bool(raw.get("use_custom_ipm", defaults.use_custom_ipm)),
        ipm_top_cx_ratio=raw.get("ipm_top_cx_ratio", defaults.ipm_top_cx_ratio),
        ipm_bot_cx_ratio=raw.get("ipm_bot_cx_ratio", defaults.ipm_bot_cx_ratio),
        ipm_top_half_w_ratio=raw.get("ipm_top_half_w_ratio", defaults.ipm_top_half_w_ratio),
        ipm_bot_half_w_ratio=raw.get("ipm_bot_half_w_ratio", defaults.ipm_bot_half_w_ratio),
        bev_px_to_meters=raw.get("bev_px_to_meters", defaults.bev_px_to_meters),
        wheelbase_m=raw.get("wheelbase_m", defaults.wheelbase_m),
        camera_blind_spot_m=raw.get("camera_blind_spot_m", defaults.camera_blind_spot_m),
    )
    return validate_profile(merged, source=str(target))


def save_calibration(
    profile: CalibrationProfile,
    path: Path | str = DEFAULT_CALIBRATION_PATH,
    *,
    save_named: bool = True,
    profiles_dir: Path | str = PROFILES_DIR,
) -> Path:
    """Validate and save a CalibrationProfile to the active JSON (and optional named backup)."""
    clean = validate_profile(profile)
    payload = asdict(clean)
    payload.pop("source", None)
    text = json.dumps(payload, indent=2) + "\n"

    target = Path(path)
    target.write_text(text, encoding="utf-8")

    if save_named and clean.profile_name != "default":
        pdir = Path(profiles_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"{clean.profile_name}.json").write_text(text, encoding="utf-8")

    return target


def list_profiles(profiles_dir: Path | str = PROFILES_DIR) -> list[str]:
    """Return sorted list of saved named calibration profiles."""
    pdir = Path(profiles_dir)
    if not pdir.exists():
        return []
    return sorted(p.stem for p in pdir.glob("*.json"))


def apply_profile(
    name: str,
    *,
    active_path: Path | str = DEFAULT_CALIBRATION_PATH,
    profiles_dir: Path | str = PROFILES_DIR,
) -> CalibrationProfile:
    """Copy a saved named profile to `car_calibration.json` and return it."""
    src = Path(profiles_dir) / f"{name}.json"
    if not src.exists():
        raise FileNotFoundError(f"Profile '{name}' not found in {profiles_dir}/")
    prof = load_calibration(src, enabled=True)
    save_calibration(prof, path=active_path, save_named=False)
    return load_calibration(active_path, enabled=True)


def format_calibration_summary(profile: CalibrationProfile) -> str:
    """Format a concise one-line summary for startup logs and CLI output."""
    ipm_str = (
        f"custom(top_cx={profile.ipm_top_cx_ratio:.4f}, bot_cx={profile.ipm_bot_cx_ratio:.4f})"
        if profile.use_custom_ipm
        else "default-A4"
    )
    slip_str = ""
    if profile.slip_right_pct is not None and profile.slip_left_pct is not None:
        thr_s = f"@{profile.slip_test_throttle_pct:.0f}%" if profile.slip_test_throttle_pct is not None else ""
        slip_str = f" | slip{thr_s}=R:{profile.slip_right_pct:+.1f}%/L:{profile.slip_left_pct:+.1f}%"
    return (
        f"[Calibration] profile='{profile.profile_name}' ({profile.source}) | "
        f"trim={profile.steering_trim_raw:+d} | "
        f"R_right={profile.min_turn_radius_right_m:.3f}m / R_left={profile.min_turn_radius_left_m:.3f}m | "
        f"corner_floor={profile.live_corner_floor:.1f}% | IPM={ipm_str}{slip_str}"
    )

