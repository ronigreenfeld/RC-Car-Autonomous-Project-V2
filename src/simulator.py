"""2D Kinematic Bicycle Simulator & Procedural FPV Renderer (Pure NumPy + OpenCV).

Implements:
1. RCVehicle: Ackermann / kinematic bicycle model with first-order motor lag
   and realistic Gaussian steering noise.
2. TrackEnvironment: Procedural 2000x2000 top-down race track generated from
   C1 line/arc segments with periodic B-spline smoothing (matching the
   winding S-curves and hairpins of the physical lab mat).
3. render_fpv(x, y, theta): Warps the forward 2D viewing trapezoid into a
   640x360 low-angle FPV frame compatible with src/vision_core.py.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np


@dataclass
class VehicleConfig:
    """Physical constants for the mini RC car."""

    wheelbase_m: float = 0.10         # L = 0.1 m
    max_steer_deg: float = 19.0       # delta_max = 19 deg (calibrated to physical car)
    max_speed_mps: float = 2.0        # V_max = 2.0 m/s
    speed_lag_tau_s: float = 0.15     # first-order motor lag time constant
    steer_noise_std_pct: float = 1.2  # Gaussian mechanical steering noise (%)
    steer_ema_alpha: float = 0.60     # EMA low-pass filter on steering command
    max_steer_rate_rps: float = 3.2   # RC servo slew-rate limit (rad/s)
    steer_deadband_rad: float = 0.012 # Deadband threshold (~0.69 deg) to kill chatter


class RCVehicle:
    """Kinematic bicycle model for a mini Ackermann-steered RC car."""

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        theta: float = 0.0,
        v: float = 0.0,
        config: Optional[VehicleConfig] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = config or VehicleConfig()
        self.x = float(x)          # meters
        self.y = float(y)          # meters
        self.theta = float(theta)  # radians
        self.v = float(v)          # m/s
        self.delta_rad = 0.0       # current steering angle (radians)
        self._filtered_delta_rad = 0.0
        self._rng = np.random.default_rng(seed)

    def update(self, wheel_pct: float, speed_pct: float, dt: float) -> None:
        """Advance vehicle state by dt seconds given normalized [0..100] commands."""
        if not math.isfinite(dt) or dt <= 0.0:
            return
        noise = (
            float(self._rng.normal(0.0, self.cfg.steer_noise_std_pct))
            if self.cfg.steer_noise_std_pct > 0.0
            else 0.0
        )
        wheel_clipped = float(np.clip(wheel_pct + noise, 0.0, 100.0))
        speed_clipped = float(np.clip(speed_pct, 0.0, 100.0))

        # Map wheel_pct [0..100] (50=straight) -> raw target delta [-max_steer_deg, +max_steer_deg]
        steer_norm = (wheel_clipped - 50.0) / 50.0
        raw_target_delta = math.radians(steer_norm * self.cfg.max_steer_deg)

        # 1. EMA Low-Pass Filter on steering command
        s_alpha = self.cfg.steer_ema_alpha
        self._filtered_delta_rad = (
            s_alpha * raw_target_delta + (1.0 - s_alpha) * self._filtered_delta_rad
        )

        # 2. Deadband: ignore tiny sub-threshold steering chatter
        if abs(self._filtered_delta_rad - self.delta_rad) < self.cfg.steer_deadband_rad:
            target_delta = self.delta_rad
        else:
            target_delta = self._filtered_delta_rad

        # 3. Slew Rate Limiting: realistic RC servo max angular speed (rad/s)
        max_delta = self.cfg.max_steer_rate_rps * dt
        delta_step = max(-max_delta, min(max_delta, target_delta - self.delta_rad))
        self.delta_rad += delta_step

        # Map speed_pct [0..100] -> V_target [0, 2.0] m/s with first-order lag
        v_target = (speed_clipped / 100.0) * self.cfg.max_speed_mps
        alpha = min(1.0, dt / max(1e-4, self.cfg.speed_lag_tau_s))
        self.v = self.v + (v_target - self.v) * alpha

        # Ackermann kinematic bicycle equations
        self.x += self.v * math.cos(self.theta) * dt
        self.y += self.v * math.sin(self.theta) * dt
        wb = max(1e-4, float(self.cfg.wheelbase_m))
        self.theta += (self.v / wb) * math.tan(self.delta_rad) * dt
        self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))


class TrackEnvironment:
    """Procedural 2000x2000 spline-based winding track with FPV renderer."""

    def __init__(
        self,
        map_size_px: int = 2000,
        px_per_meter: float = 210.0,
        road_width_px: int = 140,
        fpv_width: int = 640,
        fpv_height: int = 360,
        horizon_y: int = 182,
        surface_theme: str = "dark_asphalt",
    ) -> None:
        self.map_size_px = map_size_px
        self.px_per_meter = px_per_meter
        self.road_width_px = road_width_px
        self.fpv_width = fpv_width
        self.fpv_height = fpv_height
        self.horizon_y = horizon_y
        self.surface_theme = surface_theme

        self.centerline_px = self._generate_geometric_track(num_samples=1200)
        self.map_img = self._render_topdown_map()
        self._mini_cache: dict[int, np.ndarray] = {}

        # Start/finish line at index 0 (middle of the main straight)
        self._start_pt = self.centerline_px[0].astype(np.float64)
        tangent = self.centerline_px[2] - self.centerline_px[-2]
        self._start_dir = tangent / (np.linalg.norm(tangent) + 1e-9)
        self._prev_signed_dist: Optional[float] = None
        self._lap_armed: bool = False
        self.laps: int = 0
        self.off_track_events: int = 0
        self.off_track_frames: int = 0
        self._was_on_track: bool = True

    def spawn_pose(self) -> tuple[float, float, float]:
        """Return initial (x_m, y_m, theta_rad) on the start/finish straight."""
        sx, sy = self.centerline_px[0]
        nx, ny = self.centerline_px[3]
        theta = math.atan2(float(ny - sy), float(nx - sx))
        return float(sx) / self.px_per_meter, float(sy) / self.px_per_meter, theta

    def _generate_geometric_track(self, num_samples: int = 1200) -> np.ndarray:
        """Construct a C1-continuous closed track from lines and constant-radius arcs.

        Topology matches the physical lab mat: outer loop with folded inner
        S-curves and hairpins. Minimum arc radius is 160 px (>= 85 px) so the
        kinematic bicycle (max steer 19 deg) can physically clear every turn.
        """
        segments: list[np.ndarray] = []

        def add_line(p0: tuple[float, float], p1: tuple[float, float], n: int = 60) -> None:
            t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
            pts = np.array(p0, dtype=np.float64) * (1.0 - t) + np.array(p1, dtype=np.float64) * t
            segments.append(pts)

        def add_arc(
            center: tuple[float, float], radius: float, start_deg: float, end_deg: float, n: int = 60
        ) -> None:
            angles = np.deg2rad(np.linspace(start_deg, end_deg, n, endpoint=False))
            xs = center[0] + radius * np.cos(angles)
            ys = center[1] + radius * np.sin(angles)
            segments.append(np.stack([xs, ys], axis=1))

        # Start at (360, 1000) on the left main straight heading UP (-y)
        add_line((360.0, 1000.0), (360.0, 440.0), n=55)
        add_arc((520.0, 440.0), 160.0, 180.0, 270.0, n=45)        # Top-left 90 deg CW
        add_line((520.0, 280.0), (1480.0, 280.0), n=90)             # Top straight
        add_arc((1480.0, 440.0), 160.0, -90.0, 90.0, n=80)        # Top-right 180 deg hairpin CW
        add_line((1480.0, 600.0), (1020.0, 600.0), n=45)            # Upper S-straight (left)
        add_arc((1020.0, 780.0), 180.0, -90.0, -270.0, n=90)      # Inner S-bend 180 deg CCW
        add_line((1020.0, 960.0), (1480.0, 960.0), n=45)            # Mid S-straight (right)
        add_arc((1480.0, 1140.0), 180.0, -90.0, 0.0, n=45)        # Lower-right 90 deg CW
        add_line((1660.0, 1140.0), (1660.0, 1560.0), n=45)          # Right straight (down)
        add_arc((1500.0, 1560.0), 160.0, 0.0, 90.0, n=45)         # Bottom-right 90 deg CW
        add_line((1500.0, 1720.0), (520.0, 1720.0), n=90)           # Bottom straight (left)
        add_arc((520.0, 1560.0), 160.0, 90.0, 180.0, n=45)        # Bottom-left 90 deg CW
        add_line((360.0, 1560.0), (360.0, 1000.0), n=55)            # Return to start

        dense = np.vstack(segments)
        # 4. Clothoid-like C2 transition smoothing across straight-to-arc joins
        dense = self._smooth_closed_curve(dense, passes=6)
        return self._resample_uniform(dense, num_samples).astype(np.int32)

    @staticmethod
    def _smooth_closed_curve(pts: np.ndarray, passes: int = 6) -> np.ndarray:
        """Apply periodic B-spline kernel smoothing to soften straight-to-arc curvature jumps."""
        out = pts.astype(np.float64).copy()
        for _ in range(passes):
            out = (
                0.25 * np.roll(out, 1, axis=0)
                + 0.50 * out
                + 0.25 * np.roll(out, -1, axis=0)
            )
        return out

    @staticmethod
    def _resample_uniform(pts: np.ndarray, num_samples: int) -> np.ndarray:
        """Resample a closed curve at uniform arc-length intervals."""
        closed = np.vstack([pts, pts[0:1]])
        diffs = np.diff(closed, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = cum_len[-1]

        target_s = np.linspace(0.0, total_len, num_samples, endpoint=False)
        xs = np.interp(target_s, cum_len, closed[:, 0])
        ys = np.interp(target_s, cum_len, closed[:, 1])
        return np.stack([xs, ys], axis=1)

    def _render_topdown_map(self) -> np.ndarray:
        """Render track map using either dark_asphalt or white_black surface theme."""
        S = self.map_size_px
        img = np.zeros((S, S, 3), dtype=np.uint8)
        white_theme = self.surface_theme == "white_black"
        img[:, :] = (90, 90, 90) if white_theme else (0, 120, 0)

        pts = self.centerline_px
        n = len(pts)

        # Unit normals along the dense uniform curve for inner/outer borders
        prev_pts = np.roll(pts, 1, axis=0).astype(np.float64)
        next_pts = np.roll(pts, -1, axis=0).astype(np.float64)
        tangents = next_pts - prev_pts
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-9
        normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)

        half_w = self.road_width_px * 0.5
        if white_theme:
            # Bright white road surface
            cv2.polylines(
                img,
                [pts.reshape((-1, 1, 2))],
                isClosed=True,
                color=(238, 238, 238),
                thickness=self.road_width_px + 8,
                lineType=cv2.LINE_AA,
            )
            # Two continuous black boundary lines
            edge_off = half_w - 2.0
            outer_b = (pts + normals * edge_off).astype(np.int32).reshape((-1, 1, 2))
            inner_b = (pts - normals * edge_off).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [outer_b], isClosed=True, color=(18, 18, 18), thickness=5, lineType=cv2.LINE_AA)
            cv2.polylines(img, [inner_b], isClosed=True, color=(18, 18, 18), thickness=5, lineType=cv2.LINE_AA)
        else:
            curb_offset = half_w + 8.0
            outer_edge = (pts + normals * curb_offset).astype(np.int32)
            inner_edge = (pts - normals * curb_offset).astype(np.int32)

            # Alternating red & white curb blocks
            seg_step = 7
            for i in range(0, n, seg_step):
                j = (i + seg_step) % n
                color = (0, 0, 220) if (i // seg_step) % 2 == 0 else (245, 245, 245)
                cv2.line(img, tuple(outer_edge[i]), tuple(outer_edge[j]), color, 18, cv2.LINE_AA)
                cv2.line(img, tuple(inner_edge[i]), tuple(inner_edge[j]), color, 18, cv2.LINE_AA)

            # Dark-gray asphalt road
            cv2.polylines(
                img,
                [pts.reshape((-1, 1, 2))],
                isClosed=True,
                color=(60, 60, 60),
                thickness=self.road_width_px,
                lineType=cv2.LINE_AA,
            )

        # Dashed centerline (white on dark road, black on white road)
        dash_color = (18, 18, 18) if white_theme else (255, 255, 255)
        dash_thick = 5 if white_theme else 4
        dash_period = 16
        dash_len = 9
        for i in range(0, n, dash_period):
            p0 = tuple(pts[i])
            p1 = tuple(pts[(i + dash_len) % n])
            cv2.line(img, p0, p1, dash_color, dash_thick, cv2.LINE_AA)

        # Checkered start/finish marker at index 0 (subtle light grey on white theme)
        p0 = pts[0].astype(np.float64)
        n0 = normals[0]
        t0 = tangents[0]
        num_checks = 8
        for k in range(num_checks):
            f0 = -half_w + k * (self.road_width_px / num_checks)
            f1 = -half_w + (k + 1) * (self.road_width_px / num_checks)
            c1 = (p0 + n0 * f0 - t0 * 8).astype(np.int32)
            c2 = (p0 + n0 * f1 + t0 * 8).astype(np.int32)
            if white_theme:
                col = (225, 225, 225) if k % 2 == 0 else (180, 180, 180)
            else:
                col = (240, 240, 240) if k % 2 == 0 else (25, 25, 25)
            cv2.line(img, tuple(c1), tuple(c2), col, 14)

        return img

    def render_fpv(self, x: float, y: float, theta: float) -> np.ndarray:
        """Render a 640x360 low-angle FPV camera image from pose (x, y, theta)."""
        x_px = x * self.px_per_meter
        y_px = y * self.px_per_meter

        fwd_x, fwd_y = math.cos(theta), math.sin(theta)
        right_x, right_y = -math.sin(theta), math.cos(theta)

        d_near = 0.14 * self.px_per_meter
        d_far = 2.40 * self.px_per_meter
        w_near = 0.55 * self.px_per_meter
        w_far = 1.85 * self.px_per_meter

        tl = [x_px + fwd_x * d_far - right_x * w_far, y_px + fwd_y * d_far - right_y * w_far]
        tr = [x_px + fwd_x * d_far + right_x * w_far, y_px + fwd_y * d_far + right_y * w_far]
        br = [x_px + fwd_x * d_near + right_x * w_near, y_px + fwd_y * d_near + right_y * w_near]
        bl = [x_px + fwd_x * d_near - right_x * w_near, y_px + fwd_y * d_near - right_y * w_near]

        src_pts = np.float32([tl, tr, br, bl])
        road_h = self.fpv_height - self.horizon_y
        dst_pts = np.float32([
            [0.0, 0.0],
            [float(self.fpv_width), 0.0],
            [float(self.fpv_width), float(road_h)],
            [0.0, float(road_h)],
        ])

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        border_bgr = (90, 90, 90) if self.surface_theme == "white_black" else (0, 120, 0)
        road_view = cv2.warpPerspective(
            self.map_img,
            M,
            (self.fpv_width, road_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_bgr,
        )

        fpv = np.empty((self.fpv_height, self.fpv_width, 3), dtype=np.uint8)
        fpv[:self.horizon_y, :] = (165, 172, 180)
        cv2.line(fpv, (0, self.horizon_y - 2), (self.fpv_width, self.horizon_y - 2), (110, 120, 130), 4)
        fpv[self.horizon_y:, :] = road_view
        return fpv

    def check_state(self, x: float, y: float) -> tuple[bool, int]:
        """Update lap counter and return (is_on_track, total_laps)."""
        pos_px = np.array([x * self.px_per_meter, y * self.px_per_meter], dtype=np.float64)

        dists = np.linalg.norm(self.centerline_px.astype(np.float64) - pos_px, axis=1)
        min_dist = float(np.min(dists))
        on_track = min_dist <= (self.road_width_px * 0.5 + 12.0)
        if not on_track:
            self.off_track_frames += 1
            if self._was_on_track:
                self.off_track_events += 1
        self._was_on_track = on_track

        rel = pos_px - self._start_pt
        signed_d = float(np.dot(rel, self._start_dir))
        lateral_d = float(np.linalg.norm(rel - signed_d * self._start_dir))

        if signed_d > 150.0:
            self._lap_armed = True

        if (
            self._lap_armed
            and self._prev_signed_dist is not None
            and self._prev_signed_dist < 0.0 <= signed_d
            and lateral_d < self.road_width_px
        ):
            self.laps += 1
            self._lap_armed = False

        self._prev_signed_dist = signed_d
        return on_track, self.laps

    def render_global_map(
        self, x: float, y: float, theta: float, size: int = 280
    ) -> np.ndarray:
        """Render a downscaled top-down mini-map with a rotated race-car sprite."""
        scale = size / float(self.map_size_px)
        base = self._mini_cache.get(size)
        if base is None:
            base = cv2.resize(self.map_img, (size, size), interpolation=cv2.INTER_AREA)
            self._mini_cache[size] = base
        vis = base.copy()

        cx = x * self.px_per_meter * scale
        cy = y * self.px_per_meter * scale
        ct, st = math.cos(theta), math.sin(theta)
        # Scale sprite cleanly for both 128px Web PiP and 260px GUI mini-map
        car_s = max(0.55, size / 240.0)

        def to_pts(local_pts: list[tuple[float, float]]) -> np.ndarray:
            arr = [
                [
                    int(round(cx + (fx * ct - ly * st) * car_s)),
                    int(round(cy + (fx * st + ly * ct) * car_s)),
                ]
                for fx, ly in local_pts
            ]
            return np.array(arr, dtype=np.int32)

        # 4 wheels (dark rubber)
        for wf, wl in [(5.5, -5.8), (5.5, 5.8), (-5.5, -5.8), (-5.5, 5.8)]:
            wheel_poly = to_pts([
                (wf + 2.4, wl - 1.3),
                (wf + 2.4, wl + 1.3),
                (wf - 2.4, wl + 1.3),
                (wf - 2.4, wl - 1.3),
            ])
            cv2.fillConvexPoly(vis, wheel_poly, (25, 25, 25), cv2.LINE_AA)

        # Main aerodynamic car body (tapered nose) with crisp white outline
        body_poly = to_pts([
            (10.5, -3.4),
            (10.5, 3.4),
            (4.0, 5.2),
            (-9.5, 5.0),
            (-9.5, -5.0),
            (4.0, -5.2),
        ])
        cv2.fillConvexPoly(vis, body_poly, (35, 65, 245), cv2.LINE_AA)
        cv2.polylines(vis, [body_poly], True, (255, 255, 255), 1, cv2.LINE_AA)

        # Cockpit windshield (dark cyan-tinted glass)
        glass_poly = to_pts([
            (5.0, -3.2),
            (5.0, 3.2),
            (-1.5, 3.6),
            (-1.5, -3.6),
        ])
        cv2.fillConvexPoly(vis, glass_poly, (75, 50, 35), cv2.LINE_AA)

        # Rear spoiler wing
        wing_poly = to_pts([
            (-7.8, -5.6),
            (-7.8, 5.6),
            (-10.2, 5.6),
            (-10.2, -5.6),
        ])
        cv2.fillConvexPoly(vis, wing_poly, (20, 20, 20), cv2.LINE_AA)

        # Front headlights (bright yellow-white)
        for hl_y in (-2.4, 2.4):
            hx = int(round(cx + (9.6 * ct - hl_y * st) * car_s))
            hy = int(round(cy + (9.6 * st + hl_y * ct) * car_s))
            cv2.circle(vis, (hx, hy), max(1, int(round(1.6 * car_s))), (180, 255, 255), -1, cv2.LINE_AA)

        return vis


class LabTrackEnvironment(TrackEnvironment):
    """Geometric track mimicking the physical lab mat (outer loop + inner S-folds).

    Constructed purely from C1-continuous straight lines and constant-radius
    circular arcs (R = 160 px >= 85 px) without splines.
    """

    def _generate_geometric_track(self, num_samples: int = 1600) -> np.ndarray:
        """Build the physical lab mat centerline from lines and 160px-radius arcs."""
        segments: list[np.ndarray] = []

        def add_line(p0: tuple[float, float], p1: tuple[float, float], n: int = 50) -> None:
            t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
            pts = np.array(p0, dtype=np.float64) * (1.0 - t) + np.array(p1, dtype=np.float64) * t
            segments.append(pts)

        def add_arc(
            center: tuple[float, float], radius: float, start_deg: float, end_deg: float, n: int = 50
        ) -> None:
            angles = np.deg2rad(np.linspace(start_deg, end_deg, n, endpoint=False))
            xs = center[0] + radius * np.cos(angles)
            ys = center[1] + radius * np.sin(angles)
            segments.append(np.stack([xs, ys], axis=1))

        R = 160.0
        # Start on the left main straight heading UP (-90 deg)
        add_line((340.0, 1000.0), (340.0, 380.0), n=60)
        add_arc((500.0, 380.0), R, 180.0, 270.0, n=45)         # Top-left 90 deg CW
        add_line((500.0, 220.0), (1500.0, 220.0), n=90)          # Top straight (right)
        add_arc((1500.0, 380.0), R, -90.0, 90.0, n=80)         # Top-right 180 deg CW
        add_line((1500.0, 540.0), (1020.0, 540.0), n=45)         # Fold 1 straight (left)
        add_arc((1020.0, 700.0), R, -90.0, -270.0, n=80)       # Inner 180 deg CCW
        add_line((1020.0, 860.0), (1460.0, 860.0), n=45)         # Fold 2 straight (right)
        add_arc((1460.0, 1020.0), R, -90.0, 90.0, n=80)        # Inner 180 deg CW
        add_line((1460.0, 1180.0), (900.0, 1180.0), n=55)        # Fold 3 straight (left)
        add_arc((900.0, 1340.0), R, -90.0, -180.0, n=45)       # 90 deg CCW (down)
        add_line((740.0, 1340.0), (740.0, 1360.0), n=10)         # Short straight down
        add_arc((900.0, 1360.0), R, 180.0, 90.0, n=45)         # 90 deg CCW (right)
        add_line((900.0, 1520.0), (1500.0, 1520.0), n=55)        # Fold 4 straight (right)
        add_arc((1500.0, 1680.0), R, -90.0, 90.0, n=80)        # Bottom-right 180 deg CW
        add_line((1500.0, 1840.0), (500.0, 1840.0), n=90)        # Bottom straight (left)
        add_arc((500.0, 1680.0), R, 90.0, 180.0, n=45)         # Bottom-left 90 deg CW
        add_line((340.0, 1680.0), (340.0, 1000.0), n=60)         # Return up to start

        dense = np.vstack(segments)
        # 4. Clothoid-like C2 transition smoothing across straight-to-arc joins
        dense = self._smooth_closed_curve(dense, passes=6)
        return self._resample_uniform(dense, num_samples).astype(np.int32)


class WhiteLabTrackEnvironment(TrackEnvironment):
    """Track 3: Light white mat with continuous black borders and dashed black centerline.

    Features 9 turns (39 deg to 98.4 deg, all <= 100 deg) with chicanes and S-curves.
    """

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("surface_theme", "white_black")
        super().__init__(**kwargs)

    def _generate_geometric_track(self, num_samples: int = 1600) -> np.ndarray:
        """Build a closed C2-smoothed 9-turn track with every turn angle <= 100 deg."""
        waypoints = np.array([
            [320.0, 1100.0],
            [320.0, 320.0],
            [880.0, 320.0],
            [1040.0, 740.0],
            [1560.0, 520.0],
            [1700.0, 1060.0],
            [1100.0, 1200.0],
            [1220.0, 1680.0],
            [660.0, 1740.0],
            [320.0, 1520.0],
        ], dtype=np.float64)

        radius = 160.0
        n_wp = len(waypoints)
        segments: list[np.ndarray] = []

        # Compute trimmed straight segments and tangent circular arcs at each corner
        corners: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        for i in range(n_wp):
            p_prev = waypoints[(i - 1) % n_wp]
            p_curr = waypoints[i]
            p_next = waypoints[(i + 1) % n_wp]

            u_in = p_curr - p_prev
            u_out = p_next - p_curr
            u_in /= np.linalg.norm(u_in) + 1e-9
            u_out /= np.linalg.norm(u_out) + 1e-9

            dot = float(np.clip(np.dot(u_in, u_out), -1.0, 1.0))
            turn_rad = math.acos(dot)
            if turn_rad < 1e-3:
                corners.append((p_curr, p_curr, p_curr, 0.0, 0.0))
                continue

            trim = min(radius * math.tan(turn_rad * 0.5), 140.0)
            t_in = p_curr - u_in * trim
            t_out = p_curr + u_out * trim
            cross = float(u_in[0] * u_out[1] - u_in[1] * u_out[0])
            sign = 1.0 if cross >= 0.0 else -1.0

            n_in = np.array([-u_in[1], u_in[0]]) * sign
            r_eff = trim / math.tan(turn_rad * 0.5)
            center = t_in + n_in * r_eff
            a0 = math.atan2(t_in[1] - center[1], t_in[0] - center[0])
            a1 = a0 + sign * turn_rad
            corners.append((t_in, t_out, center, a0, a1))

        for i in range(n_wp):
            t_in, t_out, center, a0, a1 = corners[i]
            next_t_in = corners[(i + 1) % n_wp][0]

            if abs(a1 - a0) > 1e-3:
                angles = np.linspace(a0, a1, 35, endpoint=False)
                r_eff = float(np.linalg.norm(t_in - center))
                arc_pts = np.stack([
                    center[0] + r_eff * np.cos(angles),
                    center[1] + r_eff * np.sin(angles),
                ], axis=1)
                segments.append(arc_pts)

            # Straight from t_out of corner i to t_in of corner i+1
            t = np.linspace(0.0, 1.0, 45, endpoint=False)[:, None]
            line_pts = t_out * (1.0 - t) + next_t_in * t
            segments.append(line_pts)

        dense = np.vstack(segments)
        dense = self._smooth_closed_curve(dense, passes=6)
        return self._resample_uniform(dense, num_samples).astype(np.int32)
