"""Overhead Pure-Pursuit path-following controller with instant heading lock.

Key guarantees:
- Canonicalizes centerline_waypoints to screen-space CW via signed Shoelace area
  (Y downward), reversing only when direction == "ccw".
- Instant t = 0 stationary heading lock aligning elongated footprint axis with
  local CW/CCW tangent (no AI, no headlight heuristics, no blind launch).
- Distinct frame_id gating for velocity-heading EMA fusion and SAFETY_PAUSE
  auto-resume counting (>= 4 distinct fresh frames) so 50 Hz ticks never
  double-count cached 20-25 FPS vision frames.
- Noise-safe backwards-placement guard (>= 10 px cumulative displacement).
- Kinematic latency compensation (latency_comp_s + frame_age) + curvature-aware
  lookahead bounding & speed modulation strictly clamped <= speed_cap.
- Steering convention verified against CarController & RCVehicle:
    wheel_pct in [0..100], 50 = straight, > 50 = right (CW on screen), < 50 = left.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from src.overhead_drive.types import DriveControlOutput, OverheadDriveConfig
from src.referee.types import CarPose, OverheadWorldState

BACKWARDS_WARNING = "Car facing opposite to selected direction — rotate car or flip CW/CCW"
BACKWARDS_WARNING_REV = (
    "Car moving opposite to selected direction in Reverse — rotate car 180 deg (rear-first) or flip CW/CCW"
)


def wrap_pi(angle: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def signed_polygon_area_img(pts: np.ndarray) -> float:
    """Signed Shoelace area in image coordinates (Y downward).

    Positive (> 0) indicates Clockwise (CW) winding on screen;
    Negative (< 0) indicates Counter-Clockwise (CCW) winding on screen.
    """
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def canonicalize_centerline_cw(
    waypoints: Sequence[tuple[float, float] | Sequence[float]],
    direction: str = "cw",
) -> np.ndarray:
    """Return closed centerline as (N, 2) float64 array ordered in screen-space CW (or CCW)."""
    if len(waypoints) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    pts = np.array([[float(p[0]), float(p[1])] for p in waypoints], dtype=np.float64)
    if signed_polygon_area_img(pts) < 0.0:
        pts = pts[::-1].copy()
    if str(direction).lower() == "ccw":
        pts = pts[::-1].copy()
    return pts


class OverheadPurePursuitController:
    """Closed-loop overhead track-following controller and two-tier stop FSM."""

    def __init__(self, config: Optional[OverheadDriveConfig] = None) -> None:
        self.cfg = config or OverheadDriveConfig()
        self.fsm_state: str = "IDLE"  # "IDLE" | "DRIVING" | "SAFETY_PAUSE" | "E_STOP"
        self.stop_reason: str = ""

        # Canonicalized path geometry cache
        self._path_pts: np.ndarray = np.zeros((0, 2), dtype=np.float64)
        self._path_tangents: np.ndarray = np.zeros((0, 2), dtype=np.float64)
        self._path_curvatures: np.ndarray = np.zeros((0,), dtype=np.float64)
        self._path_signed_curvatures: np.ndarray = np.zeros((0,), dtype=np.float64)
        self._path_cum_s: np.ndarray = np.zeros((0,), dtype=np.float64)
        self._path_total_len: float = 0.0
        self._path_sig: Optional[tuple[int, str, float, float]] = None

        # Heading & launch-direction verification state
        self._heading_rad: Optional[float] = None
        self._heading_source: str = "none"
        self._launch_xy: Optional[tuple[float, float]] = None
        self._launch_tangent: Optional[tuple[float, float]] = None
        self._launch_verified: bool = False

        # Distinct frame_id gating & local path progress tracking
        self._last_processed_frame_id: int = -1
        self._last_path_idx: Optional[int] = None
        self._last_pose_xy: Optional[tuple[float, float]] = None
        self._pos_history: list[tuple[float, float, float]] = []
        self._valid_resume_streak: int = 0
        self._last_wheel_pct: float = 50.0
        self._slew_wheel_pct: float = 50.0
        self._last_delta_rad: float = 0.0
        self._last_alpha: float = 0.0
        self._drag_boost_ema: float = 0.0

    def update_config(self, config: OverheadDriveConfig) -> None:
        old_dir = self.cfg.direction
        old_gear = self.cfg.gear
        # Prevent mid-drive 180-degree direction reversal or gear shift while DRIVING or SAFETY_PAUSE
        if config.direction != old_dir and self.fsm_state in ("DRIVING", "SAFETY_PAUSE"):
            config.direction = old_dir
        if config.gear != old_gear and self.fsm_state in ("DRIVING", "SAFETY_PAUSE"):
            config.gear = old_gear
        self.cfg = config
        if config.direction != old_dir:
            # Invalidate path cache so CW/CCW flips immediately in IDLE / E_STOP
            self._path_sig = None
            if self.fsm_state == "IDLE":
                self._heading_rad = None
                self._heading_source = "none"
        if config.gear != old_gear and self.fsm_state == "IDLE":
            self._heading_rad = None
            self._heading_source = "none"
            self._last_alpha = 0.0

    def reset_to_idle(self) -> None:
        self.fsm_state = "IDLE"
        self.stop_reason = ""
        self._heading_rad = None
        self._heading_source = "none"
        self._launch_xy = None
        self._launch_tangent = None
        self._launch_verified = False
        self._last_path_idx = None
        self._last_pose_xy = None
        self._pos_history.clear()
        self._valid_resume_streak = 0
        self._last_wheel_pct = 50.0
        self._slew_wheel_pct = 50.0
        self._last_delta_rad = 0.0
        self._last_alpha = 0.0
        self._drag_boost_ema = 0.0

    def trigger_estop(self, reason: str = "Manual E-STOP") -> DriveControlOutput:
        """Strictly latched hard stop (never auto-resumes)."""
        self.fsm_state = "E_STOP"
        self.stop_reason = reason
        self._valid_resume_streak = 0
        self._last_wheel_pct = 50.0
        self._slew_wheel_pct = 50.0
        self._last_delta_rad = 0.0
        self._last_alpha = 0.0
        self._drag_boost_ema = 0.0
        return DriveControlOutput(
            wheel_pct=50.0,
            speed_pct=0.0,
            gear=self.cfg.gear,
            fsm_state="E_STOP",
            stop_reason=reason,
            heading_rad=self._heading_rad,
            heading_source=self._heading_source,
        )

    def clear_estop(self) -> None:
        """Explicit user release from latched E_STOP back to IDLE."""
        if self.fsm_state == "E_STOP":
            self.reset_to_idle()

    def trigger_safety_pause(self, reason: str) -> DriveControlOutput:
        """Auto-hold on LOST tracking or stale overhead feed (auto-resumes after >= 4 frames)."""
        if self.fsm_state == "E_STOP":
            return DriveControlOutput(
                wheel_pct=50.0,
                speed_pct=0.0,
                fsm_state="E_STOP",
                stop_reason=self.stop_reason,
                heading_rad=self._heading_rad,
                heading_source=self._heading_source,
            )
        if self.fsm_state == "DRIVING":
            self.fsm_state = "SAFETY_PAUSE"
            self.stop_reason = reason
            self._valid_resume_streak = 0
        elif self.fsm_state == "SAFETY_PAUSE":
            self.stop_reason = reason
            self._valid_resume_streak = 0
        self._last_wheel_pct = 50.0
        self._slew_wheel_pct = 50.0
        self._last_delta_rad = 0.0
        self._drag_boost_ema = 0.0
        return DriveControlOutput(
            wheel_pct=50.0,
            speed_pct=0.0,
            fsm_state=self.fsm_state,
            stop_reason=self.stop_reason,
            heading_rad=self._heading_rad,
            heading_source=self._heading_source,
        )

    def start(self, world_state: Optional[OverheadWorldState]) -> tuple[bool, str]:
        """Validate calibration and immediately lock t=0 heading to enter DRIVING."""
        if self.fsm_state == "E_STOP":
            return False, f"Cannot start: E-STOP latched ({self.stop_reason}). Clear E-STOP first."

        if world_state is None or not world_state.track.has_centerline:
            return False, "Cannot start: calibrate track mask & centerline first"

        self._ensure_path(world_state.track.centerline_waypoints)
        if len(self._path_pts) < 12:
            return False, "Cannot start: invalid closed centerline"

        pose = world_state.cars.get("Car A")
        if pose is None or pose.status == "LOST":
            return False, "Cannot start: Car A is not tracked on the overhead view"

        # Instant stationary heading lock at t = 0
        idx_near, _ = self._nearest_index(pose.x, pose.y)
        tx, ty = float(self._path_tangents[idx_near, 0]), float(self._path_tangents[idx_near, 1])
        self._heading_rad, self._heading_source = self._lock_stationary_heading(
            pose.axis_angle_rad, (tx, ty)
        )
        self._drag_boost_ema = 0.0
        self._launch_xy = (pose.x, pose.y)
        self._launch_tangent = (tx, ty)
        self._launch_verified = False
        self._last_path_idx = idx_near
        self._last_pose_xy = (pose.x, pose.y)
        self._pos_history = [(float(world_state.timestamp_s), float(pose.x), float(pose.y))]
        self._valid_resume_streak = 0
        self._last_processed_frame_id = world_state.frame_id
        self.fsm_state = "DRIVING"
        self.stop_reason = ""
        return True, f"Driving started ({self.cfg.direction.upper()}, heading locked)"

    @staticmethod
    def _lock_stationary_heading(
        axis_angle_rad: Optional[float],
        tangent: tuple[float, float],
    ) -> tuple[float, str]:
        """Resolve 180-deg ambiguity of elongated footprint axis against CW/CCW tangent."""
        tx, ty = tangent
        tang_angle = math.atan2(ty, tx)
        if axis_angle_rad is None:
            return tang_angle, "footprint_tangent"
        ax, ay = math.cos(axis_angle_rad), math.sin(axis_angle_rad)
        if ax * tx + ay * ty >= 0.0:
            return wrap_pi(axis_angle_rad), "footprint_tangent"
        return wrap_pi(axis_angle_rad + math.pi), "footprint_tangent"

    def _ensure_path(self, waypoints: Sequence[tuple[float, float]]) -> None:
        if len(waypoints) < 12:
            self._path_pts = np.zeros((0, 2), dtype=np.float64)
            self._path_sig = None
            return
        sig = (len(waypoints), self.cfg.direction, round(waypoints[0][0], 1), round(waypoints[0][1], 1))
        if sig == self._path_sig and len(self._path_pts) == len(waypoints):
            return

        pts = canonicalize_centerline_cw(waypoints, direction=self.cfg.direction)
        n = len(pts)
        # Cyclic arc lengths
        next_pts = np.roll(pts, -1, axis=0)
        seg_lens = np.linalg.norm(next_pts - pts, axis=1)
        cum_s = np.concatenate([[0.0], np.cumsum(seg_lens[:-1])])
        total_len = float(np.sum(seg_lens))

        # Smoothed unit tangents over +/- 3 waypoint window
        win = max(2, min(4, n // 20))
        prev_w = np.roll(pts, win, axis=0)
        next_w = np.roll(pts, -win, axis=0)
        diff = next_w - prev_w
        norms = np.linalg.norm(diff, axis=1, keepdims=True)
        tangents = diff / np.maximum(norms, 1e-6)

        # Local signed & unsigned curvature dtheta / ds over +/- 5 waypoint window
        # (in Y-down coords: > 0 = turning right/CW, < 0 = turning left/CCW)
        k_win = max(3, min(6, n // 15))
        t_prev = np.roll(tangents, k_win, axis=0)
        t_next = np.roll(tangents, -k_win, axis=0)
        cross = t_prev[:, 0] * t_next[:, 1] - t_prev[:, 1] * t_next[:, 0]
        dot = np.clip(t_prev[:, 0] * t_next[:, 0] + t_prev[:, 1] * t_next[:, 1], -1.0, 1.0)
        signed_dtheta = np.arctan2(cross, dot)
        ds = np.maximum(2.0 * k_win * (total_len / max(1, n)), 1e-3)
        signed_curvatures = signed_dtheta / ds
        curvatures = np.abs(signed_curvatures)

        self._path_pts = pts
        self._path_tangents = tangents
        self._path_curvatures = curvatures
        self._path_signed_curvatures = signed_curvatures
        self._path_cum_s = cum_s
        self._path_total_len = total_len
        self._path_sig = sig

    def _nearest_index(self, x: float, y: float) -> tuple[int, float]:
        dx = self._path_pts[:, 0] - x
        dy = self._path_pts[:, 1] - y
        dists_sq = dx * dx + dy * dy
        idx = int(np.argmin(dists_sq))
        return idx, float(math.sqrt(float(dists_sq[idx])))

    def _nearest_index_windowed(
        self,
        x: float,
        y: float,
        back_steps: int = 10,
        fwd_steps: int = 35,
        fallback_dist_px: float = 110.0,
    ) -> tuple[int, float]:
        """Search a local cyclic window around _last_path_idx to prevent cross-lane jumping."""
        n = len(self._path_pts)
        if self._last_path_idx is None or n < 12:
            return self._nearest_index(x, y)
        offsets = np.arange(-back_steps, fwd_steps + 1, dtype=np.int64)
        cand_idxs = (int(self._last_path_idx) + offsets) % n
        cand_pts = self._path_pts[cand_idxs]
        dx = cand_pts[:, 0] - x
        dy = cand_pts[:, 1] - y
        dists_sq = dx * dx + dy * dy
        best_local = int(np.argmin(dists_sq))
        best_dist = float(math.sqrt(float(dists_sq[best_local])))
        if best_dist <= fallback_dist_px:
            return int(cand_idxs[best_local]), best_dist
        return self._nearest_index(x, y)

    def _point_ahead_by_arc(self, start_idx: int, dist_px: float) -> tuple[int, tuple[float, float]]:
        n = len(self._path_pts)
        if n == 0 or self._path_total_len < 1e-3:
            return 0, (0.0, 0.0)
        target_s = (self._path_cum_s[start_idx] + dist_px) % self._path_total_len
        idx = int(np.searchsorted(self._path_cum_s, target_s, side="left")) % n
        return idx, (float(self._path_pts[idx, 0]), float(self._path_pts[idx, 1]))

    def _max_curvature_ahead(self, start_idx: int, dist_px: float) -> float:
        n = len(self._path_pts)
        if n == 0 or self._path_total_len < 1e-3:
            return 0.0
        step_ds = self._path_total_len / float(n)
        n_steps = max(2, min(n // 2, int(round(dist_px / max(1e-3, step_ds)))))
        idxs = (start_idx + np.arange(0, n_steps + 1)) % n
        return float(np.max(self._path_curvatures[idxs]))

    @staticmethod
    def _build_planned_arc(
        x: float,
        y: float,
        heading_rad: float,
        target: tuple[float, float],
        n_pts: int = 8,
    ) -> list[tuple[float, float]]:
        """Generate a smooth quadratic Bezier arc from car pose along heading to lookahead target."""
        tx, ty = target
        dist = math.hypot(tx - x, ty - y)
        ctrl_d = 0.45 * dist
        cx = x + ctrl_d * math.cos(heading_rad)
        cy = y + ctrl_d * math.sin(heading_rad)
        arc: list[tuple[float, float]] = []
        for i in range(n_pts):
            t = i / float(max(1, n_pts - 1))
            om = 1.0 - t
            px = om * om * x + 2.0 * om * t * cx + t * t * tx
            py = om * om * y + 2.0 * om * t * cy + t * t * ty
            arc.append((round(px, 1), round(py, 1)))
        return arc

    def step(
        self,
        world_state: Optional[OverheadWorldState],
        now_s: float,
        lateral_offset_px: float = 0.0,
    ) -> DriveControlOutput:
        """Compute one control tick from the latest OverheadWorldState."""
        # Latched E_STOP never auto-resumes
        if self.fsm_state == "E_STOP":
            return DriveControlOutput(
                wheel_pct=50.0,
                speed_pct=0.0,
                gear=self.cfg.gear,
                fsm_state="E_STOP",
                stop_reason=self.stop_reason,
                heading_rad=self._heading_rad,
                heading_source=self._heading_source,
            )

        if self.fsm_state == "IDLE":
            # Keep path canonicalized so pre-launch CW/CCW arrows stay accurate
            if world_state is not None and world_state.track.has_centerline:
                self._ensure_path(world_state.track.centerline_waypoints)
            return DriveControlOutput(
                wheel_pct=50.0,
                speed_pct=0.0,
                gear=self.cfg.gear,
                fsm_state="IDLE",
                heading_rad=self._heading_rad,
                heading_source=self._heading_source,
            )

        # Active states: DRIVING or SAFETY_PAUSE
        if world_state is None:
            return self.trigger_safety_pause("No overhead vision state")

        if not world_state.track.has_centerline:
            return self.trigger_estop("Track calibration/centerline lost")

        self._ensure_path(world_state.track.centerline_waypoints)
        frame_age_s = max(0.0, float(now_s) - float(world_state.timestamp_s))
        timeout_s = float(self.cfg.watchdog_timeout_ms) / 1000.0
        if frame_age_s > timeout_s:
            return self.trigger_safety_pause(f"Overhead feed stale ({frame_age_s * 1000:.0f} ms)")

        pose: Optional[CarPose] = world_state.cars.get("Car A")
        if pose is None or pose.status == "LOST":
            return self.trigger_safety_pause("Car A tracking LOST")

        is_new_frame = world_state.frame_id != self._last_processed_frame_id
        if is_new_frame:
            self._last_processed_frame_id = world_state.frame_id

        # Handle SAFETY_PAUSE auto-resume strictly on distinct fresh TRACKING frames
        if self.fsm_state == "SAFETY_PAUSE":
            if is_new_frame and pose.status == "TRACKING":
                self._valid_resume_streak += 1
                if self._valid_resume_streak >= self.cfg.resume_debounce_frames:
                    self.fsm_state = "DRIVING"
                    self.stop_reason = ""
                    self._valid_resume_streak = 0
                    # Re-lock heading & local path index cleanly on resume
                    idx_r, _ = self._nearest_index(pose.x, pose.y)
                    self._last_path_idx = idx_r
                    self._last_pose_xy = (pose.x, pose.y)
                    self._pos_history = [(float(world_state.timestamp_s), float(pose.x), float(pose.y))]
                    tang_r = (float(self._path_tangents[idx_r, 0]), float(self._path_tangents[idx_r, 1]))
                    speed_r = math.hypot(pose.vx, pose.vy)
                    if speed_r >= 15.0 and pose.heading_valid and pose.heading_rad is not None:
                        self._heading_rad = pose.heading_rad
                        self._heading_source = "velocity_fused"
                    else:
                        # Stationary or repositioned pickup: align cleanly to local CW/CCW tangent
                        self._heading_rad, self._heading_source = self._lock_stationary_heading(
                            pose.axis_angle_rad, tang_r
                        )
                        self._launch_xy = (pose.x, pose.y)
                        self._launch_tangent = tang_r
                        self._launch_verified = False
            elif is_new_frame and pose.status != "TRACKING":
                self._valid_resume_streak = 0

            if self.fsm_state == "SAFETY_PAUSE":
                return DriveControlOutput(
                    wheel_pct=50.0,
                    speed_pct=0.0,
                    gear=self.cfg.gear,
                    fsm_state="SAFETY_PAUSE",
                    stop_reason=self.stop_reason,
                    heading_rad=self._heading_rad,
                    heading_source=self._heading_source,
                )

        # --- DRIVING state ---
        # Detect sudden single-frame reposition/teleport (> 65 px) and re-lock heading to local tangent
        repositioned = False
        if is_new_frame and self._last_pose_xy is not None:
            jump_px = math.hypot(pose.x - self._last_pose_xy[0], pose.y - self._last_pose_xy[1])
            if jump_px > 65.0:
                repositioned = True

        if repositioned or self._last_path_idx is None:
            idx_raw, _ = self._nearest_index(pose.x, pose.y)
            self._last_path_idx = idx_raw
        else:
            idx_raw, _ = self._nearest_index_windowed(pose.x, pose.y)
        tang_raw = (float(self._path_tangents[idx_raw, 0]), float(self._path_tangents[idx_raw, 1]))

        if repositioned:
            self._heading_rad, self._heading_source = self._lock_stationary_heading(
                pose.axis_angle_rad, tang_raw
            )
            self._launch_xy = (pose.x, pose.y)
            self._launch_tangent = tang_raw
            self._launch_verified = False
            self._pos_history = [(float(world_state.timestamp_s), float(pose.x), float(pose.y))]
        elif self._heading_rad is None:
            self._heading_rad, self._heading_source = self._lock_stationary_heading(
                pose.axis_angle_rad, tang_raw
            )

        if is_new_frame:
            self._last_pose_xy = (pose.x, pose.y)

        # Update heading fusion & backwards-placement guard ONLY on new distinct frames
        if is_new_frame and not repositioned:
            self._pos_history.append((float(world_state.timestamp_s), float(pose.x), float(pose.y)))
            max_hist = 30 if self.cfg.live_mode else 4
            if len(self._pos_history) > max_hist:
                self._pos_history = self._pos_history[-max_hist:]

            speed_px_s = math.hypot(pose.vx, pose.vy)
            vel_hdg = math.atan2(pose.vy, pose.vx) if speed_px_s >= 15.0 else None

            if self.cfg.live_mode:
                # Live mode: ignore noisy LED/shadow axis_angle_rad once moving; use a
                # distance-anchored history walk (newest -> oldest, first point >= 5.0 px)
                # so fast driving stays low-lag (1-2 frames) while slow reverse cornering
                # (6-15 px/s) never freezes heading_rad.
                disp_hdg: Optional[float] = None
                for k in range(len(self._pos_history) - 2, -1, -1):
                    _, ox, oy = self._pos_history[k]
                    dx_h = float(pose.x) - ox
                    dy_h = float(pose.y) - oy
                    if math.hypot(dx_h, dy_h) >= 5.0:
                        disp_hdg = math.atan2(dy_h, dx_h)
                        break
                if disp_hdg is not None:
                    err = wrap_pi(disp_hdg - self._heading_rad)
                    self._heading_rad = wrap_pi(self._heading_rad + 0.55 * err)
                    self._heading_source = "velocity_fused"
                elif speed_px_s >= 18.0 and vel_hdg is not None:
                    err = wrap_pi(vel_hdg - self._heading_rad)
                    self._heading_rad = wrap_pi(self._heading_rad + 0.55 * err)
                    self._heading_source = "velocity_fused"
            elif pose.axis_angle_rad is not None:
                # Sim mode: zero-lag crisp rectangle body orientation resolved to forward hemisphere
                ref_hdg = vel_hdg if vel_hdg is not None else self._heading_rad
                ax, ay = math.cos(pose.axis_angle_rad), math.sin(pose.axis_angle_rad)
                rx, ry = math.cos(ref_hdg), math.sin(ref_hdg)
                aligned = (
                    wrap_pi(pose.axis_angle_rad)
                    if (ax * rx + ay * ry) >= 0.0
                    else wrap_pi(pose.axis_angle_rad + math.pi)
                )
                self._heading_rad = wrap_pi(self._heading_rad + 0.75 * wrap_pi(aligned - self._heading_rad))
                self._heading_source = "velocity_fused" if vel_hdg is not None else "footprint_tangent"
            elif vel_hdg is not None:
                err = wrap_pi(vel_hdg - self._heading_rad)
                self._heading_rad = wrap_pi(self._heading_rad + 0.65 * err)
                self._heading_source = "velocity_fused"

            # Noise-safe backwards-placement guard (ignores jitter < backwards_guard_dist_px)
            if not self._launch_verified and self._launch_xy is not None and self._launch_tangent is not None:
                dx_l = pose.x - self._launch_xy[0]
                dy_l = pose.y - self._launch_xy[1]
                disp = math.hypot(dx_l, dy_l)
                if disp >= self.cfg.backwards_guard_dist_px:
                    ltx, lty = self._launch_tangent
                    dot = (dx_l * ltx + dy_l * lty) / max(1e-6, disp)
                    if dot < -0.35:
                        warn = BACKWARDS_WARNING_REV if self.cfg.gear == "R" else BACKWARDS_WARNING
                        return self.trigger_estop(warn)
                    if dot > 0.35 and disp >= self.cfg.backwards_guard_dist_px * 1.6:
                        self._launch_verified = True

        is_reverse = self.cfg.gear == "R"

        # Kinematic forward prediction along travel direction compensating camera+UDP latency + frame age
        dt_comp = min(0.32, float(self.cfg.latency_comp_s) + min(0.12, frame_age_s))
        speed_px_s = math.hypot(pose.vx, pose.vy)
        raw_omega = (speed_px_s / max(4.0, float(self.cfg.wheelbase_px))) * math.tan(self._last_delta_rad)
        if is_reverse:
            # In reverse (v < 0), Ackermann yaw rate inverts: omega = -(|v| / L) * tan(delta)
            raw_omega = -raw_omega
        omega = float(np.clip(raw_omega, -6.0, 6.0))
        omega_w = 0.45 if self.cfg.live_mode else 0.65
        pred_heading = wrap_pi(self._heading_rad + omega * dt_comp * omega_w)
        pred_x = pose.x + pose.vx * dt_comp
        pred_y = pose.y + pose.vy * dt_comp

        idx_near, cte_px = self._nearest_index_windowed(pred_x, pred_y)
        self._last_path_idx = idx_near
        kappa_ahead = self._max_curvature_ahead(idx_near, self.cfg.lookahead_px * 1.75)

        # Curvature-aware lookahead shortening to prevent inner-border chord-cutting
        # Forward D keeps exact existing gains; Reverse R uses calmer lookahead shortening to prevent jackknifing.
        if is_reverse:
            kappa_scale = 8.0 if self.cfg.live_mode else 12.0
        else:
            kappa_scale = 10.0 if self.cfg.live_mode else 18.0
        if is_reverse and self.cfg.live_mode:
            # Straightness-gated speed-dynamic lookahead (live+R ONLY): calms fast straightaway hunting
            # without dulling hairpin entry (extra_la drops to 0.0 when kappa_ahead >= 0.012).
            straight_factor = max(0.0, 1.0 - kappa_ahead / 0.012)
            extra_la = min(25.0, 0.40 * max(0.0, speed_px_s - 40.0)) * straight_factor
            l_eff = float(
                max(
                    self.cfg.min_lookahead_px,
                    (self.cfg.lookahead_px + extra_la) / (1.0 + kappa_scale * kappa_ahead),
                )
            )
        else:
            l_eff = float(
                np.clip(
                    self.cfg.lookahead_px / (1.0 + kappa_scale * kappa_ahead),
                    self.cfg.min_lookahead_px,
                    self.cfg.lookahead_px,
                )
            )
        if not is_reverse and abs(float(lateral_offset_px)) > 1e-6:
            # Shorten lookahead during active lateral overtake to minimize corner chord-cutting (L^2 / 2R)
            l_eff = min(l_eff, 16.0)
        la_idx, lookahead_pt = self._point_ahead_by_arc(idx_near, l_eff)
        if not is_reverse and abs(float(lateral_offset_px)) > 1e-6 and len(self._path_tangents) > 0:
            # Right-hand unit normal in Y-down image coords: (-ty, tx) -> >0 shifts RIGHT, <0 shifts LEFT
            tx, ty = float(self._path_tangents[la_idx, 0]), float(self._path_tangents[la_idx, 1])
            nx, ny = -ty, tx
            lookahead_pt = (
                float(lookahead_pt[0]) + float(lateral_offset_px) * nx,
                float(lookahead_pt[1]) + float(lateral_offset_px) * ny,
            )

        alpha = wrap_pi(math.atan2(lookahead_pt[1] - pred_y, lookahead_pt[0] - pred_x) - pred_heading)
        d_alpha = wrap_pi(alpha - self._last_alpha)
        if is_new_frame:
            self._last_alpha = alpha

        # Pure-Pursuit Ackermann steering in Y-down image coords:
        # Forward D: alpha > 0 -> right (CW) -> wheel_pct > 50 (Right)
        # Reverse R: alpha > 0 -> rear turns right (CW) -> wheel_pct < 50 (Left, inverted Ackermann sign)
        # Derivative term (0.18 * d_alpha) stays strictly in sim+R; live+R uses 0.0 to avoid camera jitter amplification.
        alpha_eff = wrap_pi(alpha + 0.18 * d_alpha) if (is_reverse and not self.cfg.live_mode) else alpha
        delta_rad = math.atan(
            (2.0 * self.cfg.wheelbase_px * math.sin(alpha_eff)) / max(10.0, l_eff)
        ) * float(self.cfg.steering_gain)
        if is_reverse:
            delta_rad = -delta_rad
        max_steer_rad = math.radians(max(5.0, float(self.cfg.max_steer_deg)))
        raw_wheel = float(np.clip(50.0 + (delta_rad / max_steer_rad) * 50.0, 0.0, 100.0))

        # Steering smoothing + per-frame slew-rate limiter (tighter in Reverse to damp rear-steer oscillation)
        if is_reverse:
            if self.cfg.live_mode:
                smooth_wheel = 0.50 * raw_wheel + 0.50 * self._last_wheel_pct
                max_step = 16.0
            else:
                smooth_wheel = 0.65 * raw_wheel + 0.35 * self._last_wheel_pct
                max_step = 18.0
            wheel_pct = float(
                np.clip(
                    smooth_wheel,
                    self._slew_wheel_pct - max_step,
                    self._slew_wheel_pct + max_step,
                )
            )
            if is_new_frame:
                self._slew_wheel_pct = wheel_pct
        elif self.cfg.live_mode:
            smooth_wheel = 0.55 * raw_wheel + 0.45 * self._last_wheel_pct
            max_step = 22.0
            wheel_pct = float(
                np.clip(
                    smooth_wheel,
                    self._slew_wheel_pct - max_step,
                    self._slew_wheel_pct + max_step,
                )
            )
            if is_new_frame:
                self._slew_wheel_pct = wheel_pct
        else:
            wheel_pct = 0.70 * raw_wheel + 0.30 * self._last_wheel_pct
        self._last_wheel_pct = wheel_pct
        self._last_delta_rad = ((wheel_pct - 50.0) / 50.0) * max_steer_rad

        # Curvature-aware speed modulation strictly clamped <= speed_cap
        # Live physical car uses calibrated motor floor so corners never stall;
        # Sim mode keeps its proportional floor untouched.
        if self.cfg.live_mode:
            floor_base = float(self.cfg.live_corner_floor)
            if self.cfg.speed_cap >= floor_base:
                eff_corner_floor = min(
                    float(self.cfg.speed_cap),
                    max(floor_base, float(self.cfg.speed_cap) * 0.82),
                )
            else:
                eff_corner_floor = float(self.cfg.speed_cap)
        else:
            eff_corner_floor = min(float(self.cfg.corner_speed_floor), float(self.cfg.speed_cap) * 0.72)
        if is_reverse:
            curve_slow = min(1.0, 18.0 * kappa_ahead + 0.85 * abs(alpha))
        else:
            curve_slow = min(1.0, 14.0 * kappa_ahead + 0.65 * abs(alpha))
        speed_mag = eff_corner_floor + (1.0 - curve_slow) * (
            self.cfg.speed_cap - eff_corner_floor
        )
        # Speed-gated steering-drag compensation (live+R ONLY): counters asymmetric steering
        # scrub drag when bogged down in sharp reverse corners without over-accelerating fast turns.
        if is_reverse and self.cfg.live_mode:
            steer_load = float(np.clip((abs(wheel_pct - 50.0) - 20.0) / 30.0, 0.0, 1.0))
            bog_factor = float(np.clip((45.0 - speed_px_s) / 20.0, 0.0, 1.0))
            raw_boost = 1.8 * steer_load * bog_factor
            if is_new_frame:
                self._drag_boost_ema = 0.35 * raw_boost + 0.65 * self._drag_boost_ema
            speed_mag += self._drag_boost_ema
        speed_mag = float(np.clip(speed_mag, 0.0, self.cfg.speed_cap))
        speed_pct = -speed_mag if is_reverse else speed_mag

        arc = self._build_planned_arc(pose.x, pose.y, self._heading_rad, lookahead_pt)
        return DriveControlOutput(
            wheel_pct=round(wheel_pct, 2),
            speed_pct=round(speed_pct, 2),
            gear=self.cfg.gear,
            fsm_state="DRIVING",
            stop_reason="",
            heading_rad=self._heading_rad,
            heading_source=self._heading_source,
            lookahead_point=lookahead_pt,
            planned_arc=arc,
            l_eff=round(l_eff, 2),
            local_curvature=round(kappa_ahead, 5),
            cross_track_err_px=round(cte_px, 2),
        )
