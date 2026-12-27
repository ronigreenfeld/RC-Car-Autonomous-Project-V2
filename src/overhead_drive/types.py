"""Data contracts and configuration types for Overhead Autonomous Driving."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class OverheadDriveConfig:
    """User-tunable parameters for overhead Pure-Pursuit track-following."""

    speed_cap: float = 16.0              # [5..100] % throttle ceiling (clamped strictly)
    corner_speed_floor: float = 11.0     # [5..25] % minimum throttle in tight hairpins (sim)
    live_corner_floor: float = 14.5      # [9..25] % physical RC car corner floor (matches Live Control)
    live_mode: bool = False              # True in live physical-mat mode, False in closed-loop sim
    lookahead_px: float = 44.0           # [18..110] base lookahead in 640x360 topdown px
    min_lookahead_px: float = 24.0       # [14..60] hairpin lookahead floor
    steering_gain: float = 1.15          # [0.4..2.5] steering multiplier
    direction: str = "cw"                # "cw" (default) or "ccw"
    gear: str = "D"                      # "D" (Drive/Forward, default) or "R" (Reverse)
    wheelbase_px: float = 14.0           # Effective wheelbase in 640x360 topdown px
    max_steer_deg: float = 19.0          # Matches physical RC car steering limit
    latency_comp_s: float = 0.15         # [0.0..0.30] kinematic forward prediction (s)
    watchdog_timeout_ms: int = 300       # [150..400] stale-feed timeout -> SAFETY_PAUSE
    resume_debounce_frames: int = 4      # [2..10] distinct valid frames to auto-resume
    backwards_guard_dist_px: float = 10.0  # [6..18] noise floor before backwards E_STOP check
    record_fpv_video: bool = True        # Record run videos (overhead + passive fpv_raw.mp4), ON by default
    fpv_stream_enabled: bool = True      # Enable passive FPV RTSP preview/recording (disable for zero car Wi-Fi RTSP load)
    sim_latency_ms: int = 150            # [0..250] simulated command delay (ms)
    sim_speed_mult: int = 1              # 1 or 2 (2x sim playback using fixed dt)
    sim_lighting_perturb: bool = True    # Enable room-lighting/shadow perturbations in sim
    scenario_id: str = "clean"           # Unified scenario preset ("clean" default)
    aeb_enabled: bool = True             # Yield-to-Pedestrian AEB enabled in Drive (D); auto-bypassed in R
    overtake_enabled: bool = True        # Adaptive obstacle overtaking in Drive (D); auto-bypassed in R
    acc_enabled: bool = True             # Lead-vehicle ACC in Drive (D); auto-bypassed in R

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OverheadDriveConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        cfg = cls(**filtered)
        cfg.direction = "ccw" if str(cfg.direction).lower() == "ccw" else "cw"
        cfg.gear = "R" if str(cfg.gear).upper() == "R" else "D"
        cfg.speed_cap = max(5.0, min(100.0, float(cfg.speed_cap)))
        cfg.corner_speed_floor = max(5.0, min(cfg.speed_cap, float(cfg.corner_speed_floor)))
        cfg.live_corner_floor = max(9.0, min(25.0, float(cfg.live_corner_floor)))
        cfg.live_mode = bool(cfg.live_mode)
        cfg.wheelbase_px = max(3.0, min(40.0, float(cfg.wheelbase_px)))
        cfg.lookahead_px = max(18.0, min(110.0, float(cfg.lookahead_px)))
        cfg.min_lookahead_px = max(14.0, min(cfg.lookahead_px, float(cfg.min_lookahead_px)))
        cfg.steering_gain = max(0.4, min(2.5, float(cfg.steering_gain)))
        cfg.latency_comp_s = max(0.0, min(0.30, float(cfg.latency_comp_s)))
        cfg.watchdog_timeout_ms = max(150, min(400, int(cfg.watchdog_timeout_ms)))
        cfg.resume_debounce_frames = max(2, min(10, int(cfg.resume_debounce_frames)))
        cfg.backwards_guard_dist_px = max(6.0, min(18.0, float(cfg.backwards_guard_dist_px)))
        cfg.fpv_stream_enabled = bool(cfg.fpv_stream_enabled)
        cfg.sim_latency_ms = max(0, min(250, int(cfg.sim_latency_ms)))
        cfg.sim_speed_mult = 2 if int(cfg.sim_speed_mult) >= 2 else 1
        from src.sim_scenarios.types import normalize_scenario_id
        cfg.scenario_id = normalize_scenario_id(cfg.scenario_id) or "clean"
        cfg.aeb_enabled = bool(cfg.aeb_enabled)
        cfg.overtake_enabled = bool(cfg.overtake_enabled)
        cfg.acc_enabled = bool(cfg.acc_enabled)
        return cfg


@dataclass
class DriveControlOutput:
    """Single-tick Pure-Pursuit control command and diagnostic geometry."""

    wheel_pct: float = 50.0  # 0=full left, 50=straight, 100=full right
    speed_pct: float = 0.0   # D: [0..+speed_cap], R: [-speed_cap..0]
    gear: str = "D"          # "D" | "R"
    fsm_state: str = "IDLE"  # "IDLE" | "DRIVING" | "SAFETY_PAUSE" | "E_STOP"
    stop_reason: str = ""
    heading_rad: Optional[float] = None
    heading_source: str = "none"  # "none" | "footprint_tangent" | "velocity_fused"
    lookahead_point: Optional[tuple[float, float]] = None
    planned_arc: list[tuple[float, float]] = field(default_factory=list)
    l_eff: float = 0.0
    local_curvature: float = 0.0
    cross_track_err_px: float = 0.0


@dataclass
class DriveOverlayHint:
    """Compact IPC payload sent to the overhead renderer for diagnostic overlays."""

    direction: str = "cw"
    gear: str = "D"
    fsm_state: str = "IDLE"
    heading_rad: Optional[float] = None
    lookahead_point: Optional[list[float]] = None
    planned_arc: list[list[float]] = field(default_factory=list)
    show_arrows: bool = True
    wheel_pct: float = 50.0
    speed_pct: float = 0.0
    speed_cap: float = 16.0
    laps: int = 0
    off_track: int = 0
    recording_active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OverheadDriveState:
    """JSON-serializable status snapshot polled by the Overhead Drive UI."""

    running: bool = False
    mode: str = "sim"  # "sim" | "live"
    fsm_state: str = "IDLE"  # "IDLE" | "DRIVING" | "SAFETY_PAUSE" | "E_STOP"
    stop_reason: str = ""
    control_owner: str = "NONE"
    direction: str = "cw"
    gear: str = "D"
    heading_rad: Optional[float] = None
    heading_source: str = "none"
    commanded_wheel: float = 50.0
    commanded_speed: float = 0.0
    lookahead_point: Optional[list[float]] = None
    planned_arc: list[list[float]] = field(default_factory=list)
    vision_latency_ms: float = 0.0
    control_fps: float = 0.0
    last_processed_frame_id: int = -1
    laps: int = 0
    lpm: float = 0.0
    off_track_events: int = 0
    elapsed_s: float = 0.0
    sim_speed_mult: int = 1
    has_calibration: bool = False
    fpv_recording: bool = False
    fpv_recording_status: str = "OFF"
    fpv_status: str = "OFF"
    export_ready: bool = False
    last_export_id: Optional[str] = None
    sim_pipeline: str = "overhead_fpv"
    scenario_id: str = "clean"
    scenario_metrics: Optional[dict[str, Any]] = None
    aeb_enabled: bool = True
    aeb_state: str = "CLEAR"
    aeb_info: Optional[dict[str, Any]] = None
    overtake_enabled: bool = True
    overtake_state: str = "LANE_KEEP"
    overtake_side: Optional[str] = None
    acc_enabled: bool = True
    acc_state: str = "CRUISE"
    acc_gap_depth: float = 0.0
    last_message: str = "Ready"
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
