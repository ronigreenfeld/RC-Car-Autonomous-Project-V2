"""Overhead Smart Referee package (passive overhead race timing & foul detection)."""

from src.referee.calibration import (
    apply_mask_brush,
    apply_mask_polygon,
    auto_detect_track_mask,
    auto_place_sectors_from_finish,
    build_legal_mask,
    build_track_mask_magic_wand,
    compute_padded_homography,
    compute_temporal_median_bg,
    detect_aruco_corners,
    extract_ordered_centerline,
    list_profiles,
    load_profile,
    sample_sticker_color,
    save_profile,
    warp_topdown,
)
from src.referee.camera_discovery import discover_usb_cameras, parse_dshow_video_devices
from src.referee.detector_tracker import (
    OverheadCarTracker,
    compute_foreground_mask,
    compute_off_track_pct,
    hsv_inrange_circular,
)
from src.referee.exporter import RaceArtifactRecorder, list_race_exports
from src.referee.race_engine import RaceEngine, build_personal_finish_line
from src.referee.synthetic_source import SyntheticCarSpec, SyntheticOverheadSource
from src.referee.types import (
    CarColorProfile,
    CarDetection,
    CarPose,
    CarRaceTelemetry,
    FoulEvent,
    LineGate,
    OverheadWorldState,
    RefereeConfig,
    RefereeSnapshot,
    TrackGeometry,
    TrackProfile,
)
from src.referee.vision_layer import OverheadVisionLayer
from src.referee.worker import RefereeProcessManager

__all__ = [
    "CarColorProfile",
    "CarDetection",
    "CarPose",
    "CarRaceTelemetry",
    "FoulEvent",
    "LineGate",
    "OverheadCarTracker",
    "OverheadVisionLayer",
    "OverheadWorldState",
    "RaceArtifactRecorder",
    "RaceEngine",
    "RefereeConfig",
    "RefereeProcessManager",
    "RefereeSnapshot",
    "SyntheticCarSpec",
    "SyntheticOverheadSource",
    "TrackGeometry",
    "TrackProfile",
    "apply_mask_brush",
    "apply_mask_polygon",
    "auto_detect_track_mask",
    "auto_place_sectors_from_finish",
    "build_legal_mask",
    "build_personal_finish_line",
    "build_track_mask_magic_wand",
    "compute_foreground_mask",
    "compute_off_track_pct",
    "compute_padded_homography",
    "compute_temporal_median_bg",
    "detect_aruco_corners",
    "discover_usb_cameras",
    "extract_ordered_centerline",
    "hsv_inrange_circular",
    "list_profiles",
    "list_race_exports",
    "load_profile",
    "parse_dshow_video_devices",
    "sample_sticker_color",
    "save_profile",
    "warp_topdown",
]
