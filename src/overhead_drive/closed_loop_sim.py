"""Closed-loop tight-hairpin overhead simulator reusing src/simulator.py physics & tracks.

Key guarantees:
- Reuses RCVehicle, VehicleConfig, and TrackEnvironment from src/simulator.py
  without modifying a single line of src/simulator.py.
- Uses strictly isotropic 1:1 letterbox scaling to map the 2000x2000 tight-hairpin
  track mat into a 640x360 overhead canvas with >= 14% outer padding (zero X/Y
  stretching, so curvature and car aspect ratio are invariant at all headings).
- Applies a realistic FIFO command-latency buffer (100-200 ms) and optional
  room-lighting/shadow perturbations.
- Feeds rendered overhead frames directly through the REAL OverheadVisionLayer
  (background subtraction, track mask, centerline extraction, tracker) so the
  driving controller never consumes ground-truth simulator state.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Optional

import cv2
import numpy as np

from src.referee.calibration import compute_padded_homography
from src.referee.types import OverheadWorldState, RefereeConfig
from src.referee.vision_layer import OverheadVisionLayer
from src.overhead_drive.sim_env import RCVehicle, TrackEnvironment, VehicleConfig
from src.sim_scenarios import OverheadSimAdapter, ScenarioEngine


class ClosedLoopOverheadSim:
    """End-to-end closed-loop overhead simulator with tight-hairpin track & latency."""

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        padding_ratio: float = 0.14,
        latency_ms: int = 150,
        lighting_perturb: bool = True,
        perspective_tilt: bool = False,
        draw_aruco_corners: bool = True,
        direction: str = "cw",
        gear: str = "D",
        scenario_id: str = "clean",
        inject_overhead_raw: bool = False,
        seed: int = 42,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.padding_ratio = float(padding_ratio)
        self.latency_ms = max(0, int(latency_ms))
        self.lighting_perturb = bool(lighting_perturb)
        self.perspective_tilt = bool(perspective_tilt)
        self.draw_aruco_corners = bool(draw_aruco_corners)
        self.direction = "ccw" if str(direction).lower() == "ccw" else "cw"
        self.gear = "R" if str(gear).upper() == "R" else "D"
        self.inject_overhead_raw = bool(inject_overhead_raw)
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)

        # Reuse TrackEnvironment (white_black lab mat with tight 180-deg hairpins & S-bends)
        # px_per_meter=500 gives physically feasible tight-hairpin lab-mat scale:
        # ~31 cm road width, ~32 cm hairpin radius (vs 29 cm car min turn radius), ~12.8 m loop.
        self.env = TrackEnvironment(
            map_size_px=2000,
            px_per_meter=500.0,
            road_width_px=155,
            surface_theme="white_black",
        )
        self.veh_cfg = VehicleConfig(
            wheelbase_m=0.062,  # Matches real mini RC car (R_min ~ 0.18 m @ 19 deg)
            max_steer_deg=19.0,
            max_speed_mps=2.0,
            speed_lag_tau_s=0.12,
            steer_noise_std_pct=0.6,
            steer_ema_alpha=0.70,
            max_steer_rate_rps=4.5,
            steer_deadband_rad=0.006,
        )

        # Strictly isotropic 1:1 letterbox scaling of 2000x2000 mat into 640x360 with >= 14% padding
        usable_h = self.height * (1.0 - 2.0 * self.padding_ratio)
        usable_w = self.width * (1.0 - 2.0 * self.padding_ratio)
        self._scale = min(usable_w, usable_h) / float(self.env.map_size_px)  # px_td / px_env
        mat_px = self.env.map_size_px * self._scale
        self._ox = 0.5 * (self.width - mat_px)
        self._oy = 0.5 * (self.height - mat_px)

        self.px_per_meter_td = self.env.px_per_meter * self._scale
        self.wheelbase_td_px = self.veh_cfg.wheelbase_m * self.px_per_meter_td

        # Build clean top-down empty track & exact road mask
        self._bg_topdown, self._track_mask = self._build_overhead_mat()

        # Homography (identity or subtle perspective tilt)
        self._mat_corners_td = np.array(
            [
                [self._ox, self._oy],
                [self._ox + mat_px, self._oy],
                [self._ox + mat_px, self._oy + mat_px],
                [self._ox, self._oy + mat_px],
            ],
            dtype=np.float32,
        )
        if self.perspective_tilt:
            self._mat_corners_raw = np.array(
                [
                    [self._ox + 18.0, self._oy + 10.0],
                    [self._ox + mat_px - 16.0, self._oy + 8.0],
                    [self._ox + mat_px + 10.0, self._oy + mat_px - 6.0],
                    [self._ox - 10.0, self._oy + mat_px - 8.0],
                ],
                dtype=np.float32,
            )
            self._H_raw_to_td = compute_padded_homography(
                [(float(p[0]), float(p[1])) for p in self._mat_corners_raw],
                dst_w=self.width,
                dst_h=self.height,
                padding_ratio=self.padding_ratio,
            )
            self._H_td_to_raw = np.linalg.inv(self._H_raw_to_td)
        else:
            self._mat_corners_raw = self._mat_corners_td.copy()
            self._H_raw_to_td = np.eye(3, dtype=np.float64)
            self._H_td_to_raw = np.eye(3, dtype=np.float64)

        # Real Shared Overhead Vision & Map Layer (Solo FG tracking, zero ground-truth shortcuts)
        self.vision_cfg = RefereeConfig(
            proc_width=self.width,
            proc_height=self.height,
            participant_mode="solo",
            fg_only_single_car=True,
            fg_delta_e_thresh=18.0,
            fg_dilate_px=3,
            min_sticker_area_px=25,
            max_sticker_area_px=2500,
            car_length_px=24.0,
            car_width_px=13.0,
            parallax_margin_px=6,
            off_track_threshold_pct=0.80,
            off_track_debounce_frames=3,
        )
        self.vision = OverheadVisionLayer(self.vision_cfg)
        self.vision.homography = self._H_raw_to_td if self.perspective_tilt else None
        self.vision.set_background_topdown(self._bg_topdown)
        self.vision.set_track_mask(self._track_mask, auto_extract_centerline=True)

        self.car = RCVehicle(config=self.veh_cfg, seed=self._seed)
        self._cmd_queue: deque[tuple[float, float]] = deque()
        self._sim_time_s: float = 0.0
        self._step_idx: int = 0
        self._last_world_state: Optional[OverheadWorldState] = None
        self._last_topdown: Optional[np.ndarray] = None
        self._last_raw_frame: Optional[np.ndarray] = None
        self._sim_laps: int = 0
        self._sim_lap_armed: bool = False
        self._sim_prev_signed_dist: Optional[float] = None
        self._scenario_adapter = OverheadSimAdapter(self)
        self.scenario_engine = ScenarioEngine(
            self._scenario_adapter,
            scenario_id=scenario_id,
            seed=self._seed,
        )
        self.reset(direction=self.direction, gear=self.gear, scenario_id=scenario_id)

    def _env_to_td(self, x_env_px: float, y_env_px: float) -> tuple[float, float]:
        return (self._ox + x_env_px * self._scale, self._oy + y_env_px * self._scale)

    def _m_to_td(self, x_m: float, y_m: float) -> tuple[float, float]:
        return self._env_to_td(x_m * self.env.px_per_meter, y_m * self.env.px_per_meter)

    def _build_overhead_mat(self) -> tuple[np.ndarray, np.ndarray]:
        """Isotropically scale TrackEnvironment's 2000x2000 white-black mat into 640x360."""
        bg = np.full((self.height, self.width, 3), (112, 118, 124), dtype=np.uint8)
        mat_px = int(round(self.env.map_size_px * self._scale))
        x0 = int(round(self._ox))
        y0 = int(round(self._oy))

        # Resize the white_black mat isotropically (1:1 aspect ratio)
        resized_mat = cv2.resize(self.env.map_img, (mat_px, mat_px), interpolation=cv2.INTER_AREA)
        bg[y0 : y0 + mat_px, x0 : x0 + mat_px] = resized_mat

        # Exact binary road mask in topdown coords
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        pts_td = np.stack(
            [
                self._ox + self.env.centerline_px[:, 0].astype(np.float64) * self._scale,
                self._oy + self.env.centerline_px[:, 1].astype(np.float64) * self._scale,
            ],
            axis=1,
        )
        pts_i32 = np.round(pts_td).astype(np.int32).reshape(-1, 1, 2)
        road_w_td = max(12, int(round(self.env.road_width_px * self._scale)))
        cv2.polylines(mask, [pts_i32], isClosed=True, color=255, thickness=road_w_td)

        # Optional ArUco markers at mat corners (strictly outside road mask)
        if self.draw_aruco_corners:
            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            m_size = 24
            half = m_size // 2
            corners = [
                (x0, y0),
                (x0 + mat_px, y0),
                (x0 + mat_px, y0 + mat_px),
                (x0, y0 + mat_px),
            ]
            for mid, (cx, cy) in enumerate(corners):
                marker = cv2.aruco.generateImageMarker(aruco_dict, mid, m_size)
                marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
                q = 3
                x_a = max(0, cx - half - q)
                y_a = max(0, cy - half - q)
                x_b = min(self.width, cx + half + q)
                y_b = min(self.height, cy + half + q)
                cv2.rectangle(bg, (x_a, y_a), (x_b, y_b), (255, 255, 255), -1)
                mx0, my0 = max(0, cx - half), max(0, cy - half)
                mx1, my1 = min(self.width, mx0 + m_size), min(self.height, my0 + m_size)
                bg[my0:my1, mx0:mx1] = marker_bgr[: my1 - my0, : mx1 - mx0]

        return bg, mask

    def reset(
        self,
        direction: Optional[str] = None,
        gear: Optional[str] = None,
        backwards: bool = False,
        scenario_id: Optional[str] = None,
    ) -> OverheadWorldState:
        """Spawn the car on the start straight and return the initial real-vision world state."""
        if direction is not None:
            self.direction = "ccw" if str(direction).lower() == "ccw" else "cw"
        if gear is not None:
            self.gear = "R" if str(gear).upper() == "R" else "D"

        sx, sy, theta = self.env.spawn_pose()
        if self.direction == "ccw":
            theta = math.atan2(math.sin(theta + math.pi), math.cos(theta + math.pi))
        if self.gear == "R":
            # Rear-first spawn: nose points opposite to active CW/CCW travel tangent so v < 0 drives along tangent
            theta = math.atan2(math.sin(theta + math.pi), math.cos(theta + math.pi))
        if backwards:
            theta = math.atan2(math.sin(theta + math.pi), math.cos(theta + math.pi))

        self.car = RCVehicle(x=sx, y=sy, theta=theta, v=0.0, config=self.veh_cfg, seed=self._seed)
        self.env.laps = 0
        self.env.off_track_events = 0
        self.env.off_track_frames = 0
        self.env._prev_signed_dist = None
        self.env._lap_armed = False
        self.env._was_on_track = True
        self._sim_laps = 0
        self._sim_lap_armed = False
        self._sim_prev_signed_dist = None

        self._cmd_queue.clear()
        self._sim_time_s = 0.0
        self._step_idx = 0
        self.vision.tracker.reset_tracks()
        self.scenario_engine.reset(scenario_id=scenario_id)
        self.scenario_engine.step(0.0, self.car.x, self.car.y, self.car.theta)

        # Render frame 0 (stationary) through real OverheadVisionLayer
        return self._render_and_perceive(dt=1.0 / 22.0)

    def _render_frame_bgr(self) -> np.ndarray:
        """Render topdown overhead frame with realistic elongated RC car body, shadow & lighting."""
        frame = self._bg_topdown.copy()
        cx, cy = self._m_to_td(self.car.x, self.car.y)
        angle_deg = math.degrees(self.car.theta)
        car_len = 24.0
        car_wid = 12.0

        # Subtle cast shadow
        shadow_rect = ((cx + 2.5, cy + 2.5), (car_len, car_wid), angle_deg)
        shadow_box = np.int32(np.round(cv2.boxPoints(shadow_rect)))
        ov = frame.copy()
        cv2.fillPoly(ov, [shadow_box], (95, 95, 100))
        cv2.addWeighted(ov, 0.25, frame, 0.75, 0, frame)

        # Dark high-contrast elongated RC car body (no roof stickers needed in Solo mode)
        body_rect = ((cx, cy), (car_len, car_wid), angle_deg)
        body_box = np.int32(np.round(cv2.boxPoints(body_rect)))
        cv2.fillPoly(frame, [body_box], (38, 42, 185))  # Distinct dark red-blue body

        # Subtle room-lighting drift / flicker perturbation
        if self.lighting_perturb:
            drift = 7.0 * math.sin(0.35 * self._sim_time_s)
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[:, :, 0] = np.clip(lab[:, :, 0] + drift, 0.0, 255.0)
            frame = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

        if self.perspective_tilt:
            return cv2.warpPerspective(
                frame,
                self._H_td_to_raw,
                (self.width, self.height),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(90, 95, 100),
            )
        return frame

    def _render_and_perceive(self, dt: float) -> OverheadWorldState:
        raw_frame = self._render_frame_bgr()
        self._last_raw_frame = raw_frame
        topdown, _, world_state = self.vision.step(
            raw_frame_bgr=raw_frame,
            timestamp_s=self._sim_time_s,
            dt=dt,
            source="overhead_sim",
        )
        self._last_topdown = topdown
        self._last_world_state = world_state
        return world_state

    def render_fpv(self) -> np.ndarray:
        """Render the simulated car's FPV camera view with synchronized scenario entities."""
        fpv = self.env.render_fpv(self.car.x, self.car.y, self.car.theta)
        if not self.scenario_engine.is_clean:
            fpv, _ = self.scenario_engine.render_fpv(fpv, self.car.x, self.car.y, self.car.theta)
        return fpv

    def render_scenario_overhead_overlay(self, td_bgr: np.ndarray) -> np.ndarray:
        """Render synchronized scenario entity footprints onto overhead diagnostic overlay."""
        return self.scenario_engine.render_overhead_overlay(td_bgr)

    def _step_reverse_kinematics(self, wheel_pct: float, speed_pct: float, dt: float) -> None:
        """Signed-velocity Ackermann bicycle step for reverse driving (keeps src/simulator.py untouched)."""
        car = self.car
        cfg = car.cfg
        noise = (
            float(car._rng.normal(0.0, cfg.steer_noise_std_pct))
            if cfg.steer_noise_std_pct > 0.0
            else 0.0
        )
        wheel_clipped = float(np.clip(wheel_pct + noise, 0.0, 100.0))
        speed_clipped = float(np.clip(speed_pct, -100.0, 100.0))

        steer_norm = (wheel_clipped - 50.0) / 50.0
        raw_target_delta = math.radians(steer_norm * cfg.max_steer_deg)

        s_alpha = cfg.steer_ema_alpha
        car._filtered_delta_rad = s_alpha * raw_target_delta + (1.0 - s_alpha) * car._filtered_delta_rad
        if abs(car._filtered_delta_rad - car.delta_rad) < cfg.steer_deadband_rad:
            target_delta = car.delta_rad
        else:
            target_delta = car._filtered_delta_rad

        max_delta = cfg.max_steer_rate_rps * dt
        delta_step = max(-max_delta, min(max_delta, target_delta - car.delta_rad))
        car.delta_rad += delta_step

        v_target = (speed_clipped / 100.0) * cfg.max_speed_mps
        alpha = min(1.0, dt / max(1e-4, cfg.speed_lag_tau_s))
        car.v = car.v + (v_target - car.v) * alpha

        car.x += car.v * math.cos(car.theta) * dt
        car.y += car.v * math.sin(car.theta) * dt
        wb = max(1e-4, float(cfg.wheelbase_m))
        car.theta += (car.v / wb) * math.tan(car.delta_rad) * dt
        car.theta = math.atan2(math.sin(car.theta), math.cos(car.theta))

    def _update_bidirectional_lap(self) -> None:
        """Count completed laps cleanly in both CW and CCW without modifying src/simulator.py."""
        pos_px = np.array(
            [self.car.x * self.env.px_per_meter, self.car.y * self.env.px_per_meter],
            dtype=np.float64,
        )
        dir_sign = 1.0 if self.direction == "cw" else -1.0
        rel = pos_px - self.env._start_pt
        signed_d = dir_sign * float(np.dot(rel, self.env._start_dir))
        lateral_d = float(np.linalg.norm(rel - float(np.dot(rel, self.env._start_dir)) * self.env._start_dir))

        if signed_d > 150.0:
            self._sim_lap_armed = True
        if (
            self._sim_lap_armed
            and self._sim_prev_signed_dist is not None
            and self._sim_prev_signed_dist < 0.0 <= signed_d
            and lateral_d < self.env.road_width_px
        ):
            self._sim_laps += 1
            self._sim_lap_armed = False
        self._sim_prev_signed_dist = signed_d

    def step(
        self,
        wheel_pct: float,
        speed_pct: float,
        dt: float = 1.0 / 22.0,
    ) -> OverheadWorldState:
        """Queue command through FIFO latency buffer, step RCVehicle, and perceive via OverheadVisionLayer."""
        delay_steps = max(0, int(round((self.latency_ms / 1000.0) / max(1e-4, dt))))
        self._cmd_queue.append((float(wheel_pct), float(speed_pct)))
        if len(self._cmd_queue) > delay_steps:
            act_w, act_s = self._cmd_queue.popleft()
        else:
            act_w, act_s = 50.0, 0.0

        # Sub-step kinematics for high numerical accuracy
        sub_n = 2
        sub_dt = dt / float(sub_n)
        for _ in range(sub_n):
            if act_s < 0.0 or self.car.v < 0.0:
                self._step_reverse_kinematics(act_w, act_s, sub_dt)
            else:
                self.car.update(act_w, act_s, sub_dt)

        self._sim_time_s += dt
        self._step_idx += 1
        self.env.check_state(self.car.x, self.car.y)
        self._update_bidirectional_lap()
        self.scenario_engine.step(dt, self.car.x, self.car.y, self.car.theta)
        return self._render_and_perceive(dt=dt)

    @property
    def last_world_state(self) -> Optional[OverheadWorldState]:
        return self._last_world_state

    @property
    def last_topdown(self) -> Optional[np.ndarray]:
        return self._last_topdown

    @property
    def last_raw_frame(self) -> Optional[np.ndarray]:
        return self._last_raw_frame

    @property
    def track_mask(self) -> np.ndarray:
        return self._track_mask

    @property
    def sim_time_s(self) -> float:
        return self._sim_time_s

    @property
    def laps(self) -> int:
        return int(self._sim_laps)

    @property
    def off_track_events(self) -> int:
        return int(self.env.off_track_events)

    @property
    def lpm(self) -> float:
        if self._sim_time_s <= 1e-3 or self._sim_laps <= 0:
            return 0.0
        return round(self._sim_laps / (self._sim_time_s / 60.0), 2)
