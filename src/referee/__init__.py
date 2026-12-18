"""Overhead Smart Referee package (passive overhead race timing & foul detection)."""

from src.referee.calibration import (
    apply_mask_brush,
    apply_mask_polygon,
    build_legal_mask,
    build_track_mask_magic_wand,
    compute_padded_homography,
    compute_temporal_median_bg,
    list_profiles,
    load_profile,
    sample_sticker_color,
    save_profile,
    warp_topdown,
)
from src.referee.detector_tracker import (
    OverheadCarTracker,
    compute_foreground_mask,
    compute_off_track_pct,
    hsv_inrange_circular,
)
from src.referee.race_engine import RaceEngine, build_personal_finish_line
from src.referee.synthetic_source import SyntheticCarSpec, SyntheticOverheadSource
from src.referee.types import (
    CarColorProfile,
    CarDetection,
    CarRaceTelemetry,
    LineGate,
    RefereeConfig,
    RefereeSnapshot,
    TrackProfile,
)
from src.referee.worker import RefereeProcessManager

__all__ = [
    "CarColorProfile",
    "CarDetection",
    "CarRaceTelemetry",
    "LineGate",
    "OverheadCarTracker",
    "RaceEngine",
    "RefereeConfig",
    "RefereeProcessManager",
    "RefereeSnapshot",
    "SyntheticCarSpec",
    "SyntheticOverheadSource",
    "TrackProfile",
    "apply_mask_brush",
    "apply_mask_polygon",
    "build_legal_mask",
    "build_personal_finish_line",
    "build_track_mask_magic_wand",
    "compute_foreground_mask",
    "compute_off_track_pct",
    "compute_padded_homography",
    "compute_temporal_median_bg",
    "hsv_inrange_circular",
    "list_profiles",
    "load_profile",
    "sample_sticker_color",
    "save_profile",
    "warp_topdown",
]

