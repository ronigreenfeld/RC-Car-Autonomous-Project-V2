"""Realistic Sim-to-Real RC Car Simulator (25 FPS, FIFO Latency, Asymmetric Kinematics, Live Camera Parity).

Models our physical 1:64 WiFi FPV RC car and three real-world track themes on a unified C-track:
  - `pink_realistic`:  Compact pink vinyl mat ("black_on_pink") with tight U-turns,
                       closely spaced parallel return lanes, and surrounding wood table.
  - `white_realistic`: Compact white Bristol-paper lab track ("black_on_white") with
                       tight corners, adjacent S-bend/parallel lanes, and lab tile floor.
  - `dark_realistic`:  Dark charcoal asphalt track ("white_on_dark") with white dashed
                       centerline, alternating red/white border curbs, and green surround.

Runs directly against `VisionConfig.for_live_camera()` with zero vision/control divergence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Generic, Optional, TypeVar

import cv2
import numpy as np

from src.vision_core import VisionConfig

T = TypeVar("T")


class LatencyQueue(Generic[T]):
    """Strict deterministic FIFO buffer introducing exact N-frame pipeline latency."""

    def __init__(self, delay_frames: int) -> None:
        self.delay_frames = max(0, int(delay_frames))
        self._buf: deque[T] = deque()

    def reset(self) -> None:
        self._buf.clear()

    def push_pop(self, item: T) -> Optional[T]:
        """Push newest item; return oldest item once `delay_frames` have elapsed."""
        if self.delay_frames == 0:
            return item
        self._buf.append(item)
        if len(self._buf) > self.delay_frames:
            return self._buf.popleft()
        return None


@dataclass
class RealisticVehicleConfig:
    """Measured physical constants for the 1:64 WiFi FPV RC car."""

    wheelbase_m: float = 0.040               # 4.0 cm rear-to-front axle
    car_width_m: float = 0.032               # 3.2 cm rear track width
    camera_blind_spot_m: float = 0.088       # 8.8 cm front axle to BEV bottom (y=0.90)
    min_turn_radius_right_m: float = 0.125   # 25 cm diameter full right
    min_turn_radius_left_m: float = 0.180    # 36 cm diameter full left
    lock_to_lock_s: float = 0.20             # finite servo traversal time (full left -> full right)
    speed_lag_tau_s: float = 0.16            # first-order motor acceleration/coasting inertia
    throttle_deadzone_pct: float = 8.5       # below 8.5% motor stalls
    speed_slope_mps_per_pct: float = 0.031   # calibrated: 14%->0.28 m/s, 16%->0.34 m/s, 18%->0.40 m/s
    speed_offset_pct: float = 5.0
    steering_bias_pct: float = 0.0           # optional constant mechanical bias for stress testing
    steer_noise_std_pct: float = 0.0         # optional Gaussian noise (0.0 for deterministic tests)


class RealisticVehicle:
    """Asymmetric Ackermann RC vehicle with finite servo slew rate and throttle inertia."""

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        theta: float = 0.0,
        v: float = 0.0,
        config: Optional[RealisticVehicleConfig] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = config or RealisticVehicleConfig()
        if (
            self.cfg.wheelbase_m <= 0.0
            or self.cfg.min_turn_radius_right_m <= 0.0
            or self.cfg.min_turn_radius_left_m <= 0.0
        ):
            raise ValueError("wheelbase_m and min_turn_radius_*_m must be strictly positive")
        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)
        self.v = float(v)
        self.delta_rad = 0.0
        self._rng = np.random.default_rng(seed)

        # Max physical steering angles from asymmetric turning radii: tan(delta_max) = L / R_min
        self._max_delta_right = math.atan(self.cfg.wheelbase_m / self.cfg.min_turn_radius_right_m)
        self._max_delta_left = math.atan(self.cfg.wheelbase_m / self.cfg.min_turn_radius_left_m)
        full_travel = self._max_delta_right + self._max_delta_left
        self._max_steer_rate_rps = full_travel / max(0.02, self.cfg.lock_to_lock_s)

    def throttle_to_target_speed_mps(self, throttle_pct: float) -> float:
        """Map live throttle percentage [0..100] to physical forward speed (m/s)."""
        thr = float(np.clip(throttle_pct, 0.0, 100.0))
        if thr < self.cfg.throttle_deadzone_pct:
            return 0.0
        return max(0.0, (thr - self.cfg.speed_offset_pct) * self.cfg.speed_slope_mps_per_pct)

    def update(self, wheel_pct: float, throttle_pct: float, dt: float) -> None:
        """Advance vehicle kinematics by dt seconds given live [0..100] wheel & throttle."""
        if not (math.isfinite(dt) and dt > 0.0 and math.isfinite(wheel_pct) and math.isfinite(throttle_pct)):
            return
        noise = (
            float(self._rng.normal(0.0, self.cfg.steer_noise_std_pct))
            if self.cfg.steer_noise_std_pct > 0.0
            else 0.0
        )
        w_eff = float(np.clip(wheel_pct + self.cfg.steering_bias_pct + noise, 0.0, 100.0))
        steer_norm = (w_eff - 50.0) / 50.0  # [-1.0 left .. +1.0 right]

        # Asymmetric curvature mapping: kappa = steer_norm / R_min(side)
        if steer_norm >= 0.0:
            kappa_target = steer_norm / self.cfg.min_turn_radius_right_m
        else:
            kappa_target = steer_norm / self.cfg.min_turn_radius_left_m
        delta_target = math.atan(self.cfg.wheelbase_m * kappa_target)

        # Finite servo slew-rate limit
        max_step = self._max_steer_rate_rps * dt
        self.delta_rad += max(-max_step, min(max_step, delta_target - self.delta_rad))
        self.delta_rad = float(np.clip(self.delta_rad, -self._max_delta_left, self._max_delta_right))

        # First-order motor acceleration & coasting inertia
        v_target = self.throttle_to_target_speed_mps(throttle_pct)
        alpha = min(1.0, dt / max(1e-4, self.cfg.speed_lag_tau_s))
        self.v = self.v + (v_target - self.v) * alpha

        # Rear-axle Ackermann kinematics
        self.x += self.v * math.cos(self.theta) * dt
        self.y += self.v * math.sin(self.theta) * dt
        self.theta += (self.v / self.cfg.wheelbase_m) * math.tan(self.delta_rad) * dt
        self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))


def _build_panorama_strip(width: int = 1920, height: int = 202, style: str = "pink") -> np.ndarray:
    """Create a lightweight 360-deg panoramic room/lab clutter strip above the horizon."""
    pano = np.zeros((height, width, 3), dtype=np.uint8)
    # Soft vertical wall gradient
    wall_top = np.array([128, 134, 132] if style == "pink" else [118, 122, 124], dtype=np.float32)
    wall_bot = np.array([96, 104, 102] if style == "pink" else [88, 92, 94], dtype=np.float32)
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    pano[:] = np.clip(wall_top * (1.0 - t) + wall_bot * t, 0, 255).astype(np.uint8)

    # Wood/dark baseboard near horizon
    cv2.rectangle(pano, (0, height - 18), (width, height), (55, 76, 98), -1)
    cv2.line(pano, (0, height - 18), (width, height - 18), (38, 52, 68), 2)

    # Periodic classroom/lab features: acoustic panels, desks, chair legs, doorway, ceiling lights
    for x0 in range(40, width, 240):
        # Vertical wood wall panel
        cv2.rectangle(pano, (x0, 18), (x0 + 46, height - 38), (68, 95, 124), -1)
        cv2.rectangle(pano, (x0, 18), (x0 + 46, height - 38), (32, 42, 52), 2)
        # Desk / chair silhouette
        cv2.rectangle(pano, (x0 + 95, height - 72), (x0 + 185, height - 18), (44, 48, 54), -1)
        cv2.rectangle(pano, (x0 + 108, height - 96), (x0 + 168, height - 70), (62, 66, 72), -1)
        # Overhead fluorescent light bar near top
        cv2.rectangle(pano, (x0 + 120, 6), (x0 + 178, 18), (225, 232, 238), -1)

    # Doorway opening for distinct yaw landmark
    cv2.rectangle(pano, (760, 26), (880, height - 18), (195, 200, 212), -1)
    cv2.rectangle(pano, (760, 26), (880, height - 18), (58, 74, 96), 4)
    return pano


class RealisticTrackEnvironment:
    """Physical-scale realistic track with exact live-camera IPM geometry parity."""

    def __init__(
        self,
        theme: str = "pink_realistic",
        direction: str = "cw",
        glare: bool = False,
        px_per_meter: float = 500.0,
        live_vision_cfg: Optional[VisionConfig] = None,
        lighting: str = "normal",
        fault_profile: str = "none",
        seed: int = 42,
    ) -> None:
        self.theme = theme
        self.direction = direction.lower()
        self.glare = glare
        self.lighting = str(lighting).lower()
        self.fault_profile = str(fault_profile).lower()
        self.seed = int(seed)
        if self.lighting not in ("normal", "dim", "uneven"):
            raise ValueError(f"Unsupported lighting profile: {lighting}")
        if self.fault_profile not in ("none", "standard"):
            raise ValueError(f"Unsupported fault profile: {fault_profile}")
        self.px_per_meter = float(px_per_meter)
        self.fpv_width = 640
        self.fpv_height = 360
        self.horizon_y = int(round(0.56 * self.fpv_height))  # 202 px

        # Deterministic optical & fault-injection state (isolated RNG, never touches global state)
        self._rng = np.random.default_rng(self.seed)
        self._frame_idx: int = 0
        self._ae_gain: float = 1.0
        self._pitch_deg: float = 0.0
        self._blur_remaining: int = 0
        self._next_blur_frame: int = int(self._rng.integers(70, 125))
        self._next_flicker_frame: int = int(self._rng.integers(60, 110))
        self._noise_remaining: int = 0
        self._noise_side: int = -1
        self._next_noise_frame: int = int(self._rng.integers(55, 100))
        self.last_fault_flags: dict[str, bool | float] = {
            "blur": False,
            "flicker": False,
            "edge_noise": False,
            "pitch_deg": 0.0,
            "ae_gain": 1.0,
        }

        # Physical lane width: 17.2 cm -> half_w = 8.6 cm -> 75.7 px in BEV (matches 76.0 px live)
        self.lane_width_m = 0.172
        self.road_width_px = int(round(self.lane_width_m * self.px_per_meter))
        self.map_w_px = 1400
        self.map_h_px = 1400
        self.map_size_px = self.map_w_px

        # Exact live camera IPM reference parameters
        self._vcfg = live_vision_cfg or VisionConfig.for_live_camera(use_calibration=False)
        pano_style = "pink" if "pink" in theme else ("dark" if "dark" in theme else "white")
        self._pano = _build_panorama_strip(1920, self.horizon_y, style=pano_style)

        self._mat_rect_px: tuple[int, int, int, int] = (200, 120, 1200, 1280)
        self.centerline_px = self._generate_track_centerline()
        if self.direction == "ccw":
            self.centerline_px = self.centerline_px[::-1].copy()

        self.map_img = self._render_topdown_map()
        self._mini_cache: dict[int, np.ndarray] = {}

        # Start/finish gate at index 0 with >=75% checkpoint-progress arming (immune to spawn jitter)
        self._start_pt = self.centerline_px[0].astype(np.float64)
        tangent = self.centerline_px[2] - self.centerline_px[-2]
        self._start_dir = tangent / (np.linalg.norm(tangent) + 1e-9)
        self._start_normal = np.array([-self._start_dir[1], self._start_dir[0]], dtype=np.float64)
        self._prev_signed_dist: Optional[float] = None
        self._checkpoint_bits: int = 0  # bit 0: 25%, bit 1: 50%, bit 2: 75%
        self._lap_armed: bool = False
        self.laps: int = 0
        self.off_track_events: int = 0
        self.off_track_frames: int = 0
        self._was_on_track: bool = True

    def _build_loop_from_segments(
        self, segments: list[np.ndarray], num_samples: int = 1200
    ) -> np.ndarray:
        raw = np.vstack(segments)
        diffs = np.diff(raw, axis=0, append=raw[:1])
        seg_lens = np.linalg.norm(diffs, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg_lens[:-1])])
        total_len = float(np.sum(seg_lens))
        sample_s = np.linspace(0.0, total_len, num_samples, endpoint=False)
        xs = np.interp(sample_s, cum, raw[:, 0])
        ys = np.interp(sample_s, cum, raw[:, 1])
        return np.column_stack([xs, ys]).astype(np.float32)

    def _generate_track_centerline(self) -> np.ndarray:
        """Build unified C1-continuous physical-scale closed track shared by all realistic themes.

        Modeled directly from the pink C-track overhead photo (CW = Track B):
        Left long straight (x=0.72), top-right 180 deg U-turn (R=0.20m), inner C-bends,
        bottom-right 180 deg U-turn (R=0.20m), with closely spaced parallel return lanes.
        """
        ppm = self.px_per_meter
        segments: list[np.ndarray] = []

        def add_line(p0: tuple[float, float], p1: tuple[float, float], n: int = 60) -> None:
            t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
            pts = np.array(p0, dtype=np.float64) * (1.0 - t) + np.array(p1, dtype=np.float64) * t
            segments.append(pts * ppm)

        def add_arc(cx: float, cy: float, r: float, a0_deg: float, a1_deg: float, n: int = 60) -> None:
            ang = np.linspace(math.radians(a0_deg), math.radians(a1_deg), n, endpoint=False)
            pts = np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])
            segments.append(pts * ppm)

        self._mat_rect_px = (
            int(0.56 * ppm),
            int(0.46 * ppm),
            int(2.04 * ppm),
            int(2.34 * ppm),
        )
        add_line((0.72, 1.60), (0.72, 0.80), 80)        # Left straight UP (spawn at index 0)
        add_arc(0.92, 0.80, 0.20, 180, 270, 50)         # Top-left 90 deg RIGHT
        add_line((0.92, 0.60), (1.66, 0.60), 70)        # Top straight RIGHT
        add_arc(1.66, 0.80, 0.20, -90, 90, 80)          # Top-right 180 deg RIGHT U-turn!
        add_line((1.66, 1.00), (1.36, 1.00), 40)        # Upper return straight LEFT (parallel!)
        add_arc(1.36, 1.20, 0.20, -90, -180, 50)        # Inner top 90 deg LEFT
        add_line((1.16, 1.20), (1.16, 1.60), 50)        # Inner vertical straight DOWN (parallel to left straight!)
        add_arc(1.36, 1.60, 0.20, 180, 90, 50)          # Inner bottom 90 deg LEFT
        add_line((1.36, 1.80), (1.66, 1.80), 40)        # Lower outgoing straight RIGHT
        add_arc(1.66, 2.00, 0.20, -90, 90, 80)          # Bottom-right 180 deg RIGHT U-turn!
        add_line((1.66, 2.20), (0.92, 2.20), 70)        # Bottom straight LEFT
        add_arc(0.92, 2.00, 0.20, 90, 180, 50)          # Bottom-left 90 deg RIGHT
        add_line((0.72, 2.00), (0.72, 1.60), 40)        # Close loop

        return self._build_loop_from_segments(segments, num_samples=1200)

    def _render_topdown_map(self) -> np.ndarray:
        """Render textured outer table/floor, mat/asphalt surface, borders/curbs & center dashes."""
        h, w = self.map_h_px, self.map_w_px
        img = np.zeros((h, w, 3), dtype=np.uint8)
        mx0, my0, mx1, my1 = self._mat_rect_px

        pts = self.centerline_px
        n = len(pts)
        tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        norms = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-9
        tangents /= norms
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        half_w = self.road_width_px * 0.5
        left_edge = np.round(pts - normals * half_w).astype(np.int32)
        right_edge = np.round(pts + normals * half_w).astype(np.int32)

        step_dists = np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1)
        cum_px = np.concatenate([[0.0], np.cumsum(step_dists[:-1])])
        dash_len_px = 0.030 * self.px_per_meter
        pitch_px = 0.070 * self.px_per_meter

        if self.theme == "dark_realistic":
            # Dark-green lab turf / floor surround (outside neutral LAB A/B so asphalt segments cleanly)
            img[:] = (26, 94, 30)
            for gx in range(0, w, 120):
                cv2.line(img, (gx, 0), (gx, h - 1), (20, 78, 24), 2)
            for gy in range(0, h, 120):
                cv2.line(img, (0, gy), (w - 1, gy), (20, 78, 24), 2)

            # Alternating red/white border curbs along outer & inner edges of the asphalt band
            curb_thick = 5
            curb_pitch = 0.050 * self.px_per_meter
            curb_off = half_w + 2.0
            left_curb = np.round(pts - normals * curb_off).astype(np.int32)
            right_curb = np.round(pts + normals * curb_off).astype(np.int32)
            for i in range(n):
                j = (i + 1) % n
                is_red = (int(cum_px[i] / curb_pitch) % 2) == 0
                curb_col = (28, 32, 196) if is_red else (232, 232, 232)
                cv2.line(img, tuple(left_curb[i]), tuple(left_curb[j]), curb_col, curb_thick, cv2.LINE_AA)
                cv2.line(img, tuple(right_curb[i]), tuple(right_curb[j]), curb_col, curb_thick, cv2.LINE_AA)

            # Dark charcoal-blue asphalt road surface (BGR=(62, 54, 48) -> LAB L~59 < 95, neutral A/B)
            cv2.polylines(img, [pts.astype(np.int32)], True, (62, 54, 48), self.road_width_px, cv2.LINE_AA)

            # Crisp white dashed centerline (4px thickness so dashes survive BEV morph-open cleanly)
            dash_col = (245, 245, 245)
            for i in range(n):
                if (cum_px[i] % pitch_px) < dash_len_px:
                    p0 = tuple(np.round(pts[i]).astype(int))
                    p1 = tuple(np.round(pts[(i + 1) % n]).astype(int))
                    cv2.line(img, p0, p1, dash_col, 4, cv2.LINE_AA)
        else:
            if self.theme == "pink_realistic":
                # Textured warm wood-grain table outside the pink mat (BGR ~ (78, 102, 124), LAB A~132, B~141)
                base_wood = np.array([76, 101, 124], dtype=np.float32)
                xs = np.arange(w, dtype=np.float32)[None, :]
                ys = np.arange(h, dtype=np.float32)[:, None]
                grain = 9.0 * np.sin(xs * 0.08 + 2.0 * np.sin(ys * 0.015)) + 5.0 * np.sin(xs * 0.23)
                plank = ((xs.astype(np.int32) % 140) < 3).astype(np.float32) * (-18.0)
                wood = np.clip(base_wood[None, None, :] + (grain + plank)[:, :, None], 0, 255).astype(np.uint8)
                img[:] = wood

                # Subtle drop shadow around mat edge
                cv2.rectangle(img, (mx0 - 6, my0 - 6), (mx1 + 6, my1 + 6), (52, 70, 88), -1)
                # Pink vinyl mat surface (BGR=(148, 88, 186) -> LAB L~124, A~165, B~114)
                cv2.rectangle(img, (mx0, my0), (mx1, my1), (148, 88, 186), -1)
            else:
                # Medium-dark lab tile floor outside the white Bristol paper
                img[:] = (92, 98, 95)
                for gx in range(0, w, 120):
                    cv2.line(img, (gx, 0), (gx, h - 1), (74, 80, 78), 2)
                for gy in range(0, h, 120):
                    cv2.line(img, (0, gy), (w - 1, gy), (74, 80, 78), 2)
                # Subtle edge shadow + crisp white Bristol paper mat
                cv2.rectangle(img, (mx0 - 6, my0 - 6), (mx1 + 6, my1 + 6), (62, 66, 65), -1)
                cv2.rectangle(img, (mx0, my0), (mx1, my1), (196, 188, 184), -1)

            # Draw crisp black outer/inner track borders & black dashed centerline
            border_col = (20, 16, 24) if self.theme == "pink_realistic" else (18, 18, 20)
            # Physical Sharpie/tape thickness: ~4mm border (2px @ 500px/m), ~6mm dashes (3px @ 500px/m)
            cv2.polylines(img, [left_edge], True, border_col, 2, cv2.LINE_AA)
            cv2.polylines(img, [right_edge], True, border_col, 2, cv2.LINE_AA)

            # Centerline dashes: physical dash ~3.0 cm, gap ~4.0 cm -> 7.0 cm pitch (~35 px @ 500 px/m)
            for i in range(n):
                if (cum_px[i] % pitch_px) < dash_len_px:
                    p0 = tuple(np.round(pts[i]).astype(int))
                    p1 = tuple(np.round(pts[(i + 1) % n]).astype(int))
                    cv2.line(img, p0, p1, border_col, 3, cv2.LINE_AA)

        if self.lighting == "uneven":
            img = self._apply_uneven_world_lighting(img)

        return img

    def _apply_uneven_world_lighting(self, img: np.ndarray) -> np.ndarray:
        """Bake deterministic room spatial gradient, dim U-turn shadow, and soft glare patch onto map."""
        h, w = img.shape[:2]
        xs = np.linspace(0.0, w / self.px_per_meter, w, dtype=np.float32)[None, :]
        ys = np.linspace(0.0, h / self.px_per_meter, h, dtype=np.float32)[:, None]

        # 1. Gentle left-to-right room illumination gradient (1.03 on left straight -> 0.80 on right U-turns)
        grad = 1.03 - 0.23 * np.clip((xs - 0.56) / 1.48, 0.0, 1.0)

        # 2. Fixed world-space dim corner shadow around top-right U-turn (1.72m, 0.75m)
        d2_shadow = (xs - 1.72) ** 2 + (ys - 0.75) ** 2
        shadow = 1.0 - 0.26 * np.exp(-d2_shadow / (2.0 * 0.34 ** 2))

        # 3. Soft overhead specular highlight patch near inner straight (1.16m, 1.40m)
        d2_glare = (xs - 1.16) ** 2 + (ys - 1.40) ** 2
        glare_bump = 28.0 * np.exp(-d2_glare / (2.0 * 0.22 ** 2))

        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[:, :, 0] = np.clip(lab[:, :, 0] * grad * shadow + glare_bump, 0.0, 255.0)
        # Mild chroma desaturation under the specular highlight patch
        glare_desat = 1.0 - 0.25 * np.exp(-d2_glare / (2.0 * 0.22 ** 2))
        lab[:, :, 1] = np.clip(128.0 + (lab[:, :, 1] - 128.0) * glare_desat, 0.0, 255.0)
        lab[:, :, 2] = np.clip(128.0 + (lab[:, :, 2] - 128.0) * glare_desat, 0.0, 255.0)
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    def _apply_lighting_profile(self, fpv: np.ndarray, dt: float = 0.04) -> np.ndarray:
        """Apply calibrated CIELAB dim or uneven (far-BEV chroma fade + AE lag) lighting."""
        if self.lighting == "normal":
            self.last_fault_flags["ae_gain"] = 1.0
            return fpv

        ground = fpv[self.horizon_y:, :]
        lab = cv2.cvtColor(ground, cv2.COLOR_BGR2LAB).astype(np.float32)

        if self.lighting == "dim":
            # Modeled on run_46/run_47: BEV L~85, pink A~141, A-B~17 (preserving proportional border contrast)
            lab[:, :, 0] = np.clip(lab[:, :, 0] * 0.65, 0.0, 255.0)
            lab[:, :, 1] = np.clip(128.0 + (lab[:, :, 1] - 128.0) * 0.28, 0.0, 255.0)
            lab[:, :, 2] = np.clip(128.0 + (lab[:, :, 2] - 128.0) * 0.28, 0.0, 255.0)
            self.last_fault_flags["ae_gain"] = 0.65
        elif self.lighting == "uneven":
            # Far-BEV chroma fade (grazing indoor light: top of ground desaturates toward run_48 A_top~138-140)
            gh = lab.shape[0]
            y_norm = np.linspace(0.0, 1.0, gh, dtype=np.float32)[:, None]  # 0=horizon (far), 1=bottom (near)
            chroma_scale = 0.21 + 0.30 * (y_norm ** 1.3)
            lab[:, :, 1] = np.clip(128.0 + (lab[:, :, 1] - 128.0) * chroma_scale, 0.0, 255.0)
            lab[:, :, 2] = np.clip(128.0 + (lab[:, :, 2] - 128.0) * chroma_scale, 0.0, 255.0)

            # Auto-Exposure (AE) Lag (~0.4s time constant at 25 FPS)
            mean_l = float(np.mean(lab[:, :, 0]))
            target_gain = float(np.clip(112.0 / max(40.0, mean_l), 0.78, 1.25))
            alpha_ae = dt / (0.40 + dt)
            self._ae_gain = (1.0 - alpha_ae) * self._ae_gain + alpha_ae * target_gain
            lab[:, :, 0] = np.clip(lab[:, :, 0] * self._ae_gain, 0.0, 255.0)
            self.last_fault_flags["ae_gain"] = float(self._ae_gain)

        out = fpv.copy()
        out[self.horizon_y:, :] = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        return out

    def _apply_fault_injection(self, fpv: np.ndarray) -> np.ndarray:
        """Apply deterministic vision faults modeled on run_45 blur, run_49 flicker, run_54 edge noise."""
        blur_active = False
        flicker_active = False
        noise_active = False

        if self.fault_profile == "standard":
            out = fpv.copy()

            # 1. Transient focus blur burst (5-8 frames, modeled on run_45)
            if self._blur_remaining <= 0 and self._frame_idx >= self._next_blur_frame:
                self._blur_remaining = int(self._rng.integers(5, 9))
                self._next_blur_frame = self._frame_idx + int(self._rng.integers(110, 160))
            if self._blur_remaining > 0:
                out = cv2.GaussianBlur(out, (7, 7), 1.8)
                self._blur_remaining -= 1
                blur_active = True

            # 2. Single-frame border contrast flicker (modeled on run_49 walls_px < 800 blips)
            if self._frame_idx >= self._next_flicker_frame:
                ground = out[self.horizon_y:, :].astype(np.float32)
                mean_col = np.mean(ground, axis=(0, 1), keepdims=True)
                out[self.horizon_y:, :] = np.clip(0.42 * ground + 0.58 * mean_col, 0.0, 255.0).astype(np.uint8)
                self._next_flicker_frame = self._frame_idx + int(self._rng.integers(95, 140))
                flicker_active = True

            # 3. Top-edge spurious 2-blob dash noise (1-2 frames, modeled on run_54 f=949)
            if self._noise_remaining <= 0 and self._frame_idx >= self._next_noise_frame:
                self._noise_remaining = int(self._rng.integers(1, 3))
                self._noise_side = -1 if int(self._rng.integers(0, 2)) == 0 else 1
                self._next_noise_frame = self._frame_idx + int(self._rng.integers(85, 130))
            if self._noise_remaining > 0:
                # Inject 2 small high-contrast blobs near extreme top-left or top-right BEV margin
                blob_col = (18, 16, 20)
                bx = 28 if self._noise_side < 0 else (self.fpv_width - 28)
                by1 = self.horizon_y + 18
                by2 = self.horizon_y + 30
                cv2.ellipse(out, (bx, by1), (4, 2), 0, 0, 360, blob_col, -1)
                cv2.ellipse(out, (bx + self._noise_side * 4, by2), (4, 2), 0, 0, 360, blob_col, -1)
                self._noise_remaining -= 1
                noise_active = True

            self.last_fault_flags["blur"] = blur_active
            self.last_fault_flags["flicker"] = flicker_active
            self.last_fault_flags["edge_noise"] = noise_active
            return out

        self.last_fault_flags["blur"] = False
        self.last_fault_flags["flicker"] = False
        self.last_fault_flags["edge_noise"] = False
        return fpv

    def spawn_pose(self) -> tuple[float, float, float]:
        """Return initial (x_m, y_m, theta_rad) on the start straight."""
        sx, sy = self.centerline_px[0]
        nx, ny = self.centerline_px[3]
        theta = math.atan2(float(ny - sy), float(nx - sx))
        return float(sx) / self.px_per_meter, float(sy) / self.px_per_meter, theta

    def _ground_to_fpv_homography(
        self, x: float, y: float, theta: float, pitch_deg: float = 0.0
    ) -> np.ndarray:
        """Compute exact ground-plane -> 640x360 FPV homography matching VisionConfig.for_live_camera()."""
        vcfg = self._vcfg
        pw, ph = float(self.fpv_width), float(self.fpv_height)
        bw, bh = float(vcfg.bev_width), float(vcfg.bev_height)
        margin = float(vcfg.bev_side_margin_px)
        scale = float(vcfg.bev_px_to_meters)

        # World distances from rear axle to BEV bottom (y=0.90) and BEV top (y=0.60)
        d_bot = float(vcfg.wheelbase_m + vcfg.camera_blind_spot_m)
        d_top = d_bot + bh * scale
        half_w_m = ((bw - 2.0 * margin) * 0.5) * scale

        x_px = x * self.px_per_meter
        y_px = y * self.px_per_meter
        fwd_x, fwd_y = math.cos(theta), math.sin(theta)
        right_x, right_y = -math.sin(theta), math.cos(theta)

        def _world_pt(d_m: float, lat_m: float) -> list[float]:
            return [
                x_px + (fwd_x * d_m + right_x * lat_m) * self.px_per_meter,
                y_px + (fwd_y * d_m + right_y * lat_m) * self.px_per_meter,
            ]

        src_world = np.float32([
            _world_pt(d_top, -half_w_m),
            _world_pt(d_top, +half_w_m),
            _world_pt(d_bot, +half_w_m),
            _world_pt(d_bot, -half_w_m),
        ])

        dy_pitch = float(pitch_deg) * (ph / 45.0)
        top_y = vcfg.ipm_top_y_ratio * ph + dy_pitch
        bot_y = vcfg.ipm_bot_y_ratio * ph + dy_pitch
        top_cx = vcfg.ipm_top_cx_ratio * pw
        bot_cx = vcfg.ipm_bot_cx_ratio * pw
        dst_fpv = np.float32([
            [top_cx - vcfg.ipm_top_half_w_ratio * pw, top_y],
            [top_cx + vcfg.ipm_top_half_w_ratio * pw, top_y],
            [bot_cx + vcfg.ipm_bot_half_w_ratio * pw, bot_y],
            [bot_cx - vcfg.ipm_bot_half_w_ratio * pw, bot_y],
        ])
        return cv2.getPerspectiveTransform(src_world, dst_fpv)

    def render_fpv(self, x: float, y: float, theta: float) -> np.ndarray:
        """Render a 640x360 FPV frame with exact live IPM geometry & room clutter above horizon."""
        pitch_deg = 0.0
        if self.fault_profile == "standard":
            # Mild camera pitch micro-jitter (+-1.0 deg AR(1) optical vibration; car physics untouched)
            self._pitch_deg = float(
                np.clip(0.75 * self._pitch_deg + self._rng.normal(0.0, 0.35), -1.0, 1.0)
            )
            pitch_deg = self._pitch_deg
        self.last_fault_flags["pitch_deg"] = pitch_deg

        H = self._ground_to_fpv_homography(x, y, theta, pitch_deg=pitch_deg)
        if self.theme == "pink_realistic":
            border_bgr = (76, 101, 124)
        elif self.theme == "dark_realistic":
            border_bgr = (26, 94, 30)
        else:
            border_bgr = (92, 98, 95)
        fpv = cv2.warpPerspective(
            self.map_img,
            H,
            (self.fpv_width, self.fpv_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_bgr,
        )

        # Optional overhead fluorescent glare band on the mat
        if self.glare:
            gx = int(self.fpv_width * (0.48 + 0.14 * math.sin(theta * 2.0)))
            glare_overlay = np.zeros_like(fpv, dtype=np.float32)
            cv2.line(glare_overlay, (gx, self.horizon_y), (gx - 25, self.fpv_height), (55, 55, 55), 34)
            glare_overlay = cv2.GaussianBlur(glare_overlay, (31, 31), 0)
            fpv[self.horizon_y:, :] = np.clip(
                fpv[self.horizon_y:, :].astype(np.float32) + glare_overlay[self.horizon_y:, :],
                0,
                255,
            ).astype(np.uint8)

        # Apply calibrated lighting profile (normal=no-op, dim, or uneven+AE lag)
        fpv = self._apply_lighting_profile(fpv, dt=0.04)

        # Yaw-scrolling panoramic room/lab clutter above horizon (y < 0.56)
        pano_w = self._pano.shape[1]
        shift = int(((theta % (2.0 * math.pi)) / (2.0 * math.pi)) * pano_w)
        rolled = np.roll(self._pano, -shift, axis=1)
        fpv[:self.horizon_y, :] = rolled[:, :self.fpv_width]

        # Apply deterministic optical fault injection (none=no-op, standard=blur/flicker/edge-noise)
        fpv = self._apply_fault_injection(fpv)
        self._frame_idx += 1
        return fpv

    def render_virtual_a4_frame(self) -> np.ndarray:
        """Render a virtual 21.0cm x 29.7cm A4 sheet 8.8cm ahead of front axle for IPM sanity tests."""
        ppm = self.px_per_meter
        a4_map = np.full((self.map_h_px, self.map_w_px, 3), (45, 50, 55), dtype=np.uint8)
        cx_m, cy_m = 1.0, 1.0
        # Car at (1.0, 1.0) facing +x (theta = 0): A4 starts at rear_axle + 0.128 m
        d_start = self._vcfg.wheelbase_m + self._vcfg.camera_blind_spot_m
        x0 = int(round((cx_m + d_start) * ppm))
        x1 = int(round((cx_m + d_start + 0.297) * ppm))
        y0 = int(round((cy_m - 0.105) * ppm))
        y1 = int(round((cy_m + 0.105) * ppm))
        cv2.rectangle(a4_map, (x0, y0), (x1, y1), (240, 240, 240), -1)

        H = self._ground_to_fpv_homography(cx_m, cy_m, 0.0)
        fpv = cv2.warpPerspective(
            a4_map, H, (self.fpv_width, self.fpv_height), flags=cv2.INTER_LINEAR, borderValue=(45, 50, 55)
        )
        fpv[:self.horizon_y, :] = (70, 75, 80)
        return fpv

    def check_state(self, x: float, y: float) -> tuple[bool, int]:
        """Update lap counter (requiring >=75% sequential loop progress) and return (on_track, laps)."""
        pos_px = np.array([x * self.px_per_meter, y * self.px_per_meter], dtype=np.float64)
        dists = np.linalg.norm(self.centerline_px.astype(np.float64) - pos_px, axis=1)
        nearest_idx = int(np.argmin(dists))
        min_dist = float(dists[nearest_idx])
        on_track = min_dist <= (self.road_width_px * 0.5 + 8.0)
        if not on_track:
            self.off_track_frames += 1
            if self._was_on_track:
                self.off_track_events += 1
        self._was_on_track = on_track

        # Sequential progress checkpoints around the loop (25%, 50%, 75%)
        prog = nearest_idx / float(max(1, len(self.centerline_px)))
        if 0.20 <= prog <= 0.35:
            self._checkpoint_bits |= 0b001
        elif 0.45 <= prog <= 0.60 and (self._checkpoint_bits & 0b001):
            self._checkpoint_bits |= 0b010
        elif 0.70 <= prog <= 0.88 and (self._checkpoint_bits & 0b011) == 0b011:
            self._checkpoint_bits |= 0b100
            self._lap_armed = True

        rel = pos_px - self._start_pt
        signed_d = float(np.dot(rel, self._start_dir))
        lateral_d = float(np.linalg.norm(rel - signed_d * self._start_dir))

        if (
            self._lap_armed
            and self._prev_signed_dist is not None
            and self._prev_signed_dist < 0.0 <= signed_d
            and lateral_d < self.road_width_px
        ):
            self.laps += 1
            self._checkpoint_bits = 0
            self._lap_armed = False
        self._prev_signed_dist = signed_d
        return on_track, self.laps

    def render_global_map(self, x: float, y: float, theta: float, size: int = 260) -> np.ndarray:
        """Render downscaled top-down mini-map with clear start/finish gate and car pose."""
        scale = size / float(self.map_w_px)
        base = self._mini_cache.get(size)
        if base is None:
            base = cv2.resize(self.map_img, (size, size), interpolation=cv2.INTER_AREA)
            # Draw clear green/white start-finish gate on the minimap ONLY (keeps road FPV clean!)
            half_gate = (self.road_width_px * 0.60) * scale
            p_c = self._start_pt * scale
            n_v = self._start_normal
            g0 = tuple(np.round(p_c - n_v * half_gate).astype(int))
            g1 = tuple(np.round(p_c + n_v * half_gate).astype(int))
            cv2.line(base, g0, g1, (0, 235, 110), 4, cv2.LINE_AA)
            cv2.line(base, g0, g1, (255, 255, 255), 1, cv2.LINE_AA)
            self._mini_cache[size] = base
        vis = base.copy()
        cx = int(round(x * self.px_per_meter * scale))
        cy = int(round(y * self.px_per_meter * scale))
        nx = int(round(cx + math.cos(theta) * 10))
        ny = int(round(cy + math.sin(theta) * 10))
        cv2.circle(vis, (cx, cy), 5, (0, 215, 255), -1)
        cv2.line(vis, (cx, cy), (nx, ny), (0, 0, 255), 2)
        return vis
