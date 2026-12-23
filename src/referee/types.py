"""Data contracts and configuration types for the Overhead Smart Referee."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class CarColorProfile:
    """HSV color profile for a roof-mounted car sticker."""

    name: str
    h_center: int  # OpenCV Hue [0..179]
    h_tol: int = 14
    s_min: int = 80
    s_max: int = 255
    v_min: int = 70
    v_max: int = 255
    display_bgr: tuple[int, int, int] = (0, 220, 255)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "h_center": int(self.h_center),
            "h_tol": int(self.h_tol),
            "s_min": int(self.s_min),
            "s_max": int(self.s_max),
            "v_min": int(self.v_min),
            "v_max": int(self.v_max),
            "display_bgr": [int(c) for c in self.display_bgr],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CarColorProfile":
        bgr = data.get("display_bgr", [0, 220, 255])
        return cls(
            name=str(data.get("name", "Car")),
            h_center=int(data["h_center"]) % 180,
            h_tol=int(data.get("h_tol", 14)),
            s_min=int(data.get("s_min", 80)),
            s_max=int(data.get("s_max", 255)),
            v_min=int(data.get("v_min", 70)),
            v_max=int(data.get("v_max", 255)),
            display_bgr=(int(bgr[0]), int(bgr[1]), int(bgr[2])),
        )


@dataclass
class LineGate:
    """2D line segment in top-down pixel coordinates."""

    p1: tuple[float, float]
    p2: tuple[float, float]
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "p1": [float(self.p1[0]), float(self.p1[1])],
            "p2": [float(self.p2[0]), float(self.p2[1])],
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LineGate":
        return cls(
            p1=(float(data["p1"][0]), float(data["p1"][1])),
            p2=(float(data["p2"][0]), float(data["p2"][1])),
            label=str(data.get("label", "")),
        )


@dataclass(frozen=True)
class CarPose:
    """Read-only per-car pose emitted by the Shared Overhead Vision & Map Layer."""

    car_id: str
    x: float
    y: float
    heading_rad: Optional[float]  # None when stationary/unknown at startup
    heading_valid: bool
    vx: float
    vy: float
    confidence: float  # [0.0..1.0]
    status: str  # "TRACKING" | "COASTING" | "LOST"
    is_moving: bool
    off_track_pct: float
    is_off_track: bool
    off_track_event: bool
    axis_angle_rad: Optional[float] = None  # [0, pi) long-axis of elongated footprint

    def to_dict(self) -> dict[str, Any]:
        return {
            "car_id": self.car_id,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "heading_rad": round(self.heading_rad, 4) if self.heading_rad is not None else None,
            "heading_valid": self.heading_valid,
            "axis_angle_rad": round(self.axis_angle_rad, 4) if self.axis_angle_rad is not None else None,
            "vx": round(self.vx, 2),
            "vy": round(self.vy, 2),
            "confidence": round(self.confidence, 3),
            "status": self.status,
            "is_moving": self.is_moving,
            "off_track_pct": round(self.off_track_pct, 3),
            "is_off_track": self.is_off_track,
            "off_track_event": self.off_track_event,
        }


@dataclass(frozen=True)
class TrackGeometry:
    """Calibrated top-down track geometry shared with referee and future overhead driving."""

    proc_width: int = 640
    proc_height: int = 360
    padding_ratio: float = 0.14
    centerline_waypoints: tuple[tuple[float, float], ...] = ()
    mean_road_half_width_px: float = 28.0
    has_homography: bool = False
    has_mask: bool = False

    @property
    def has_centerline(self) -> bool:
        return len(self.centerline_waypoints) >= 12

    def to_dict(self) -> dict[str, Any]:
        return {
            "proc_width": self.proc_width,
            "proc_height": self.proc_height,
            "padding_ratio": self.padding_ratio,
            "centerline_waypoints": [[round(x, 2), round(y, 2)] for x, y in self.centerline_waypoints],
            "mean_road_half_width_px": round(self.mean_road_half_width_px, 2),
            "has_homography": self.has_homography,
            "has_mask": self.has_mask,
            "has_centerline": self.has_centerline,
        }


@dataclass(frozen=True)
class OverheadWorldState:
    """Immutable, JSON-serializable per-frame world state from the Shared Vision & Map Layer."""

    timestamp_s: float
    frame_id: int
    source: str
    cars: dict[str, CarPose]
    track: TrackGeometry

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": round(self.timestamp_s, 4),
            "frame_id": int(self.frame_id),
            "source": self.source,
            "cars": {cid: pose.to_dict() for cid, pose in self.cars.items()},
            "track": self.track.to_dict(),
        }


@dataclass
class FoulEvent:
    """Extensible typed infraction record (off_track only in Issue #2, informational)."""

    car_id: str
    foul_type: str = "off_track"
    race_elapsed_s: float = 0.0
    value: float = 0.0
    penalty_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "car_id": self.car_id,
            "foul_type": self.foul_type,
            "race_elapsed_s": round(self.race_elapsed_s, 3),
            "value": round(self.value, 3),
            "penalty_s": round(self.penalty_s, 3),
        }


@dataclass
class RefereeConfig:
    """Configurable parameters for overhead vision, tracking, fouls, and race rules."""

    proc_width: int = 640
    proc_height: int = 360
    target_fps: float = 22.0
    homography_padding_ratio: float = 0.14

    # Foreground subtraction (LAB delta-E with global luminance compensation)
    fg_delta_e_thresh: float = 20.0
    fg_l_weight: float = 0.35
    fg_dilate_px: int = 7

    # Sticker blob filtering & Kalman coasting
    min_sticker_area_px: int = 10
    max_sticker_area_px: int = 1200
    fg_only_single_car: bool = False
    participant_mode: str = "head_to_head"  # "solo" (stickerless Car A) or "head_to_head"
    max_coast_frames: int = 5
    gate_radius_px: float = 75.0

    # Virtual car footprint & off-track foul rules
    car_length_px: float = 34.0
    car_width_px: float = 18.0
    off_track_threshold_pct: float = 0.80
    off_track_hysteresis_delta: float = 0.15
    parallax_margin_px: int = 10
    off_track_debounce_frames: int = 3

    # Lap, sector, and recording rules
    min_lap_cooldown_s: float = 2.0
    per_car_init_move_px: float = 20.0
    personal_line_max_half_len_px: float = 55.0
    personal_line_min_half_len_px: float = 28.0
    race_mode: str = "pursuit"  # "pursuit" (per-car start) or "shared"
    win_condition: str = "laps"  # "laps" or "timed"
    target_laps: int = 3
    race_duration_s: float = 60.0
    record_race: bool = True
    arm_on_start_line: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RefereeConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


@dataclass
class TrackProfile:
    """Saved calibration profile for a specific track and camera setup."""

    name: str
    corners_src: list[tuple[float, float]] = field(default_factory=list)
    homography: Optional[list[list[float]]] = None
    sector_gates: list[LineGate] = field(default_factory=list)
    shared_finish_line: Optional[LineGate] = None
    car_colors: dict[str, CarColorProfile] = field(default_factory=dict)
    config: RefereeConfig = field(default_factory=RefereeConfig)
    centerline_waypoints: list[list[float]] = field(default_factory=list)
    aruco_calibrated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "corners_src": [[float(x), float(y)] for x, y in self.corners_src],
            "homography": self.homography,
            "sector_gates": [g.to_dict() for g in self.sector_gates],
            "shared_finish_line": (
                self.shared_finish_line.to_dict() if self.shared_finish_line is not None else None
            ),
            "car_colors": {k: v.to_dict() for k, v in self.car_colors.items()},
            "config": self.config.to_dict(),
            "centerline_waypoints": [[float(p[0]), float(p[1])] for p in self.centerline_waypoints],
            "aruco_calibrated": bool(self.aruco_calibrated),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrackProfile":
        corners = [(float(p[0]), float(p[1])) for p in data.get("corners_src", [])]
        gates = [LineGate.from_dict(g) for g in data.get("sector_gates", [])]
        shared = (
            LineGate.from_dict(data["shared_finish_line"])
            if data.get("shared_finish_line")
            else None
        )
        colors = {
            k: CarColorProfile.from_dict(v) for k, v in data.get("car_colors", {}).items()
        }
        cfg = RefereeConfig.from_dict(data.get("config", {}))
        centerline = [[float(p[0]), float(p[1])] for p in data.get("centerline_waypoints", [])]
        return cls(
            name=str(data.get("name", "default")),
            corners_src=corners,
            homography=data.get("homography"),
            sector_gates=gates,
            shared_finish_line=shared,
            car_colors=colors,
            config=cfg,
            centerline_waypoints=centerline,
            aruco_calibrated=bool(data.get("aruco_calibrated", False)),
        )


@dataclass
class CarDetection:
    """Per-frame tracking output for a single car in top-down coordinates."""

    car_id: str
    x: float
    y: float
    vx: float
    vy: float
    heading_rad: float
    is_moving: bool
    detected: bool
    lost: bool
    coast_frames: int
    off_track_pct: float
    is_off_track: bool
    off_track_event: bool
    area_px: float = 0.0
    heading_valid: bool = False
    confidence: float = 1.0
    axis_angle_rad: Optional[float] = None

    def to_car_pose(self) -> CarPose:
        if self.lost:
            status = "LOST"
        elif self.detected:
            status = "TRACKING"
        else:
            status = "COASTING"
        return CarPose(
            car_id=self.car_id,
            x=self.x,
            y=self.y,
            heading_rad=self.heading_rad if self.heading_valid else None,
            heading_valid=self.heading_valid,
            vx=self.vx,
            vy=self.vy,
            confidence=self.confidence,
            status=status,
            is_moving=self.is_moving,
            off_track_pct=self.off_track_pct,
            is_off_track=self.is_off_track,
            off_track_event=self.off_track_event,
            axis_angle_rad=self.axis_angle_rad,
        )


@dataclass
class CarRaceTelemetry:
    """Race status and timing telemetry for one car."""

    car_id: str
    laps: int = 0
    lpm: float = 0.0
    final_lpm: Optional[float] = None
    last_lap_s: Optional[float] = None
    best_lap_s: Optional[float] = None
    total_race_s: float = 0.0
    last_cross_t: Optional[float] = None
    fouls: int = 0
    foul_events: list[dict[str, Any]] = field(default_factory=list)
    is_off_track: bool = False
    off_track_pct: float = 0.0
    sectors_visited: int = 0
    lap_armed: bool = False
    finished: bool = False
    finish_time_s: Optional[float] = None
    status: str = "LOST"  # "TRACKING" | "COASTING" | "LOST"
    x: float = 0.0
    y: float = 0.0
    personal_line: Optional[list[list[float]]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RefereeSnapshot:
    """Lightweight JSON-serializable state pushed from the referee process to the UI."""

    running: bool = False
    source: str = "synthetic"
    view_mode: str = "topdown"  # "raw" (for corner picking) or "topdown"
    video_paused: bool = False
    video_frame: int = 0
    video_total_frames: int = 0
    fps: float = 0.0
    proc_ms: float = 0.0
    has_bg: bool = False
    has_homography: bool = False
    has_mask: bool = False
    has_centerline: bool = False
    centerline_count: int = 0
    aruco_calibrated: bool = False
    corners_mode: str = "none"  # "none" | "auto" | "manual"
    mask_mode: str = "none"  # "none" | "auto" | "manual"
    sector_count: int = 0
    has_shared_line: bool = False
    shared_finish_line: Optional[dict[str, Any]] = None
    sampled_cars: list[str] = field(default_factory=list)
    participant_mode: str = "head_to_head"
    race_state: str = "IDLE"  # "IDLE" | "ARMED" | "RACING" | "FINISHED"
    race_elapsed_s: float = 0.0
    winner: Optional[str] = None
    win_gap_s: Optional[float] = None
    win_reason: str = ""
    cars: dict[str, dict[str, Any]] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    profile_name: str = "default"
    recording_active: bool = False
    active_export_dir: Optional[str] = None
    last_export_dir: Optional[str] = None
    last_export_id: Optional[str] = None
    dropped_rec_frames: int = 0
    last_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
