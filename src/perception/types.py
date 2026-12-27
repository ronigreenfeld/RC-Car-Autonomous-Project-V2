"""Extensible perception & AEB data contracts (Waves 3-5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

DetectedKind = Literal["pedestrian", "obstacle", "lead_vehicle"]
DetectionSource = Literal["yolo_person", "yolo_obj", "road_anomaly", "yolo_vehicle", "rear_marker"]
LateralZone = Literal["left", "center", "right", "unknown"]
AebState = Literal["CLEAR", "SLOWING", "YIELD_STOP", "BYPASSED_R"]


@dataclass
class DetectedObject:
    """Unified camera-derived detection contract (strictly from real/sim pixels, zero GT)."""

    kind: DetectedKind
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in frame pixel coordinates
    mask_bottom_xy: tuple[float, float]  # Ground-contact point from segmentation mask bottom edge
    mask_contour: list[tuple[int, int]] = field(default_factory=list)
    in_corridor: bool = False
    corridor_depth_norm: float = 0.0  # (feet_y - horizon_y) / (H - horizon_y)
    source: DetectionSource = "yolo_person"
    lateral_zone: LateralZone = "unknown"
    left_clearance_frac: float = 0.0
    right_clearance_frac: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "confidence": round(float(self.confidence), 3),
            "bbox": list(self.bbox),
            "mask_bottom_xy": [round(self.mask_bottom_xy[0], 1), round(self.mask_bottom_xy[1], 1)],
            "in_corridor": bool(self.in_corridor),
            "corridor_depth_norm": round(float(self.corridor_depth_norm), 3),
            "source": self.source,
            "lateral_zone": self.lateral_zone,
            "left_clearance_frac": round(float(self.left_clearance_frac), 3),
            "right_clearance_frac": round(float(self.right_clearance_frac), 3),
        }


@dataclass
class AebConfig:
    """Tunable parameters for camera-aware Feet-in-Corridor Pedestrian AEB."""

    enabled: bool = True
    conf_thresh: float = 0.35
    horizon_y: float = 202.0  # 202.0 for FPV Drive / live camera; 115.0 for Overhead FPV PiP
    corridor_top_y_offset_px: float = 8.0  # Start corridor slightly below horizon to reject wall pillars
    # Road-aligned forward driving corridor trapezoid (y=210 -> +-48px, y=359 -> +-269px, excluding far-edge curbs)
    corridor_top_half_w_frac: float = 0.075
    corridor_bot_half_w_frac: float = 0.420
    slow_depth_thresh: float = 0.05
    stop_depth_thresh: float = 0.14
    min_stop_height_px: int = 48  # Reject tiny distant blobs & short road dashes
    min_aspect_ratio: float = 1.05  # Standing pedestrian bbox must be taller than wide (rejects flat road dashes)
    entry_confirm_ticks: int = 2  # Require >=2 distinct inference ticks before latching SLOWING/YIELD_STOP
    slow_speed_scale: float = 0.50
    resume_clear_s: float = 1.0
    max_result_age_s: float = 0.65

    @classmethod
    def for_overhead_sim(cls, enabled: bool = True) -> "AebConfig":
        """Road-border trapezoid & depth thresholds calibrated to ClosedLoopOverheadSim FPV PiP (horizon_y=115)."""
        return cls(
            enabled=enabled,
            horizon_y=115.0,
            corridor_top_y_offset_px=10.0,
            corridor_top_half_w_frac=0.012,
            corridor_bot_half_w_frac=0.142,
            slow_depth_thresh=0.72,  # ~245px / 0.48m approach slowdown
            stop_depth_thresh=0.82,  # ~175px / 0.34m trigger -> brakes to rest at ~125-165px
            min_stop_height_px=68,
            min_aspect_ratio=1.05,
            entry_confirm_ticks=2,
        )


@dataclass
class AebDecision:
    """Single-tick output of PedestrianAebGate."""

    state: AebState = "CLEAR"
    speed_scale: float = 1.0  # 1.0=normal, 0.5=slowing, 0.0=yield stop
    hold_neutral_steer: bool = False
    clear_countdown_s: float = 0.0
    pedestrian_count: int = 0
    in_corridor_count: int = 0
    max_confidence: float = 0.0
    max_depth_norm: float = 0.0
    detections: list[DetectedObject] = field(default_factory=list)
    reason: str = ""

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "speed_scale": round(float(self.speed_scale), 2),
            "pedestrian_count": int(self.pedestrian_count),
            "in_corridor_count": int(self.in_corridor_count),
            "max_confidence": round(float(self.max_confidence), 2),
            "clear_countdown_s": round(float(self.clear_countdown_s), 2),
            "reason": self.reason,
        }
