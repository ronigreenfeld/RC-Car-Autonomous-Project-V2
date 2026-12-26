"""Synthetic overhead camera generator for offline & automated Referee testing.

Generates realistic 640x360 overhead frames of a white lab track mat on a studio
floor with optional perspective warp, subtle lighting drift, shadows, and two
color-stickered RC cars supporting:
- Independent starting positions (for Per-Car Start / Pursuit verification)
- Intentional off-track excursions (for 80%+ foul verification)
- Temporary sticker dropout / motion blur (for 3-5 frame Kalman coasting)
- Stationary car / reverse / jitter edge-case scenarios
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import cv2
import numpy as np

from src.referee.calibration import compute_padded_homography
from src.referee.types import LineGate


@dataclass
class SyntheticCarSpec:
    """Configuration for a simulated overhead RC car."""

    car_id: str
    s_start: float = 0.0  # Normalized progress along closed loop [0..1)
    speed_laps_per_s: float = 0.20  # 5 seconds per lap
    body_bgr: tuple[int, int, int] = (50, 50, 55)
    sticker_bgr: tuple[int, int, int] = (40, 40, 240)  # Bright red
    lane_offset_px: float = 0.0  # Lateral offset from centerline (+ = outward)
    car_length_px: float = 34.0
    car_width_px: float = 18.0
    sticker_radius_px: int = 5
    # Optional test injections
    dropout_frames: set[int] = field(default_factory=set)
    # List of (t_start, t_end, lateral_offset_px) excursions
    excursions: list[tuple[float, float, float]] = field(default_factory=list)
    stationary: bool = False
    reverse_window: Optional[tuple[float, float]] = None  # (t_start, t_end)
    jitter_px: float = 0.0


class SyntheticOverheadSource:
    """Deterministic synthetic overhead camera with ground-truth geometry."""

    def __init__(
        self,
        width: int = 640,
        height: int = 360,
        padding_ratio: float = 0.14,
        road_half_width_px: float = 28.0,
        perspective_tilt: bool = True,
        lighting_drift_l: float = 0.0,
        draw_aruco_corners: bool = False,
        cars: Optional[list[SyntheticCarSpec]] = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.padding_ratio = float(padding_ratio)
        self.road_half_width_px = float(road_half_width_px)
        self.perspective_tilt = bool(perspective_tilt)
        self.lighting_drift_l = float(lighting_drift_l)
        self.draw_aruco_corners = bool(draw_aruco_corners)

        self.cars = cars or [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.96,  # Parked just behind Start/Finish line (s=0.0)
                speed_laps_per_s=0.18,
                body_bgr=(55, 55, 65),
                sticker_bgr=(35, 35, 245),  # Bright red
                lane_offset_px=-4.0,
            ),
            SyntheticCarSpec(
                car_id="Car B",
                s_start=0.42,  # Opposite side for Pursuit (clean margin before S2=0.50); moved near 0.94 in Shared
                speed_laps_per_s=0.165,
                body_bgr=(65, 60, 50),
                sticker_bgr=(40, 235, 50),  # Bright green
                lane_offset_px=4.0,
            ),
        ]
        self._active_car_ids: set[str] = {c.car_id for c in self.cars}

        self._s_pos: dict[str, float] = {c.car_id: c.s_start % 1.0 for c in self.cars}
        self._t_sim: float = 0.0
        self._frame_idx: int = 0
        self._rng = np.random.default_rng(1234)

        self._centerline = self._build_centerline(num_pts=400)
        self._bg_topdown, self._track_mask = self._render_empty_track()

        # Optional synthetic camera perspective warp (topdown -> raw camera)
        pad_x = self.width * self.padding_ratio
        pad_y = self.height * self.padding_ratio
        self._mat_corners_td = np.array(
            [
                [pad_x, pad_y],
                [self.width - pad_x, pad_y],
                [self.width - pad_x, self.height - pad_y],
                [pad_x, self.height - pad_y],
            ],
            dtype=np.float32,
        )
        if self.perspective_tilt:
            self._mat_corners_raw = np.array(
                [
                    [pad_x + 36.0, pad_y + 18.0],
                    [self.width - pad_x - 32.0, pad_y + 14.0],
                    [self.width - pad_x + 18.0, self.height - pad_y - 8.0],
                    [pad_x - 20.0, self.height - pad_y - 10.0],
                ],
                dtype=np.float32,
            )
        else:
            self._mat_corners_raw = self._mat_corners_td.copy()

        # H_raw_to_td maps raw camera frame -> padded topdown canvas
        self._H_raw_to_td = compute_padded_homography(
            [(float(p[0]), float(p[1])) for p in self._mat_corners_raw],
            dst_w=self.width,
            dst_h=self.height,
            padding_ratio=self.padding_ratio,
        )
        self._H_td_to_raw = np.linalg.inv(self._H_raw_to_td)

    def _build_centerline(self, num_pts: int = 400) -> np.ndarray:
        """Build a smooth closed-loop kidney/oval centerline inside the padded mat."""
        cx = self.width * 0.5
        cy = self.height * 0.5
        rx = self.width * (0.5 - self.padding_ratio - 0.11)
        ry = self.height * (0.5 - self.padding_ratio - 0.14)

        ts = np.linspace(0.0, 2.0 * math.pi, num_pts, endpoint=False)
        xs = cx + rx * np.cos(ts)
        # Subtle peanut/chicane indentation on top edge
        ys = cy + ry * np.sin(ts) + 14.0 * np.sin(2.0 * ts)
        return np.stack([xs, ys], axis=1).astype(np.float32)

    def _sample_track_pose(self, s: float, lateral_offset_px: float = 0.0) -> tuple[float, float, float]:
        """Return (x, y, heading_rad) at normalized loop progress s in [0, 1)."""
        n = len(self._centerline)
        f_idx = (s % 1.0) * n
        i0 = int(math.floor(f_idx)) % n
        i1 = (i0 + 1) % n
        frac = f_idx - math.floor(f_idx)

        p0 = self._centerline[i0]
        p1 = self._centerline[i1]
        x = float(p0[0] + frac * (p1[0] - p0[0]))
        y = float(p0[1] + frac * (p1[1] - p0[1]))

        p_prev = self._centerline[(i0 - 1) % n]
        p_next = self._centerline[(i0 + 2) % n]
        tx = float(p_next[0] - p_prev[0])
        ty = float(p_next[1] - p_prev[1])
        norm = max(1e-6, math.hypot(tx, ty))
        ux, uy = tx / norm, ty / norm
        # Outward normal in image coordinates (y downward, clockwise loop)
        nx, ny = uy, -ux
        x += nx * lateral_offset_px
        y += ny * lateral_offset_px
        return x, y, math.atan2(uy, ux)

    def _render_empty_track(self) -> tuple[np.ndarray, np.ndarray]:
        """Render the empty top-down white lab track mat and its exact road mask."""
        bg = np.full((self.height, self.width, 3), (125, 130, 135), dtype=np.uint8)

        # Draw studio floor subtle texture + mat rectangle
        pad_x = int(round(self.width * self.padding_ratio))
        pad_y = int(round(self.height * self.padding_ratio))
        cv2.rectangle(
            bg,
            (pad_x, pad_y),
            (self.width - pad_x, self.height - pad_y),
            (238, 238, 240),
            -1,
        )

        pts = np.round(self._centerline).astype(np.int32).reshape(-1, 1, 2)
        road_w = int(round(self.road_half_width_px * 2.0))
        border_w = road_w + 8

        # Black outer road borders + white road interior
        cv2.polylines(bg, [pts], isClosed=True, color=(35, 35, 35), thickness=border_w, lineType=cv2.LINE_AA)
        cv2.polylines(bg, [pts], isClosed=True, color=(244, 244, 246), thickness=road_w, lineType=cv2.LINE_AA)

        # Dashed black centerline
        n = len(self._centerline)
        for i in range(0, n, 10):
            j = (i + 5) % n
            p0 = tuple(np.round(self._centerline[i]).astype(int))
            p1 = tuple(np.round(self._centerline[j]).astype(int))
            cv2.line(bg, p0, p1, (45, 45, 45), 2, cv2.LINE_AA)

        # Optional 4-corner ArUco markers (DICT_4X4_50, IDs 0=TL, 1=TR, 2=BR, 3=BL)
        if self.draw_aruco_corners:
            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            m_size = 32
            half = m_size // 2
            corner_centers = [
                (pad_x, pad_y),
                (self.width - pad_x, pad_y),
                (self.width - pad_x, self.height - pad_y),
                (pad_x, self.height - pad_y),
            ]
            for mid, (cx, cy) in enumerate(corner_centers):
                marker = cv2.aruco.generateImageMarker(aruco_dict, mid, m_size)
                marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
                # White quiet zone around marker
                q = 4
                cv2.rectangle(
                    bg,
                    (cx - half - q, cy - half - q),
                    (cx + half + q, cy + half + q),
                    (255, 255, 255),
                    -1,
                )
                bg[cy - half : cy + half, cx - half : cx + half] = marker_bgr

        # Exact binary road mask
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv2.polylines(mask, [pts], isClosed=True, color=255, thickness=road_w)
        return bg, mask

    def set_participant_mode(self, participant_mode: str) -> None:
        """Render/step only Car A in 'solo' mode, or all cars in 'head_to_head'."""
        if participant_mode == "solo":
            self._active_car_ids = {"Car A"}
        else:
            self._active_car_ids = {c.car_id for c in self.cars}

    def s_for_gate(self, gate: LineGate) -> float:
        """Project a gate's midpoint onto the synthetic track centerline and return s in [0, 1)."""
        mx = 0.5 * (gate.p1[0] + gate.p2[0])
        my = 0.5 * (gate.p1[1] + gate.p2[1])
        pts = self._centerline
        dists_sq = (pts[:, 0] - mx) ** 2 + (pts[:, 1] - my) ** 2
        best_idx = int(np.argmin(dists_sq))
        return float(best_idx) / float(len(pts))

    def park_behind_start(
        self,
        race_mode: str = "shared",
        shared_finish_line: Optional[LineGate] = None,
    ) -> None:
        """Park active car(s) stationary just behind the currently active start line."""
        self._t_sim = 0.0
        self._frame_idx = 0
        s_ref = self.s_for_gate(shared_finish_line) if shared_finish_line is not None else 0.0
        for car in self.cars:
            if race_mode == "shared":
                if car.car_id == "Car A":
                    self._s_pos[car.car_id] = (s_ref - 0.04) % 1.0
                else:
                    self._s_pos[car.car_id] = (s_ref - 0.06) % 1.0
            else:
                self._s_pos[car.car_id] = car.s_start % 1.0

    def reset(self) -> None:
        self._s_pos = {c.car_id: c.s_start % 1.0 for c in self.cars}
        self._t_sim = 0.0
        self._frame_idx = 0

    def ground_truth_corners_raw(self) -> list[tuple[float, float]]:
        return [(float(p[0]), float(p[1])) for p in self._mat_corners_raw]

    def ground_truth_homography(self) -> np.ndarray:
        return self._H_raw_to_td.copy()

    def ground_truth_bg_topdown(self) -> np.ndarray:
        return self._bg_topdown.copy()

    def ground_truth_bg_raw(self) -> np.ndarray:
        return cv2.warpPerspective(
            self._bg_topdown,
            self._H_td_to_raw,
            (self.width, self.height),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(95, 100, 105),
        )

    def ground_truth_track_mask(self) -> np.ndarray:
        return self._track_mask.copy()

    def ground_truth_sector_gates(self) -> list[LineGate]:
        """Return 3 evenly spaced sector gates perpendicular to the track centerline."""
        gates: list[LineGate] = []
        half_len = self.road_half_width_px + 18.0
        for idx, s in enumerate((0.18, 0.50, 0.82)):
            x, y, heading = self._sample_track_pose(s, 0.0)
            nx, ny = -math.sin(heading), math.cos(heading)
            p1 = (x - nx * half_len, y - ny * half_len)
            p2 = (x + nx * half_len, y + ny * half_len)
            gates.append(LineGate(p1=p1, p2=p2, label=f"S{idx + 1}"))
        return gates

    def ground_truth_shared_finish_line(self) -> LineGate:
        x, y, heading = self._sample_track_pose(0.0, 0.0)
        nx, ny = -math.sin(heading), math.cos(heading)
        half_len = self.road_half_width_px + 18.0
        return LineGate(
            p1=(x - nx * half_len, y - ny * half_len),
            p2=(x + nx * half_len, y + ny * half_len),
            label="Finish",
        )

    def get_car_poses_topdown(self) -> dict[str, tuple[float, float, float]]:
        """Current ground-truth (x, y, heading_rad) for each active car in topdown coords."""
        poses: dict[str, tuple[float, float, float]] = {}
        for car in self.cars:
            if car.car_id not in self._active_car_ids:
                continue
            lat = car.lane_offset_px
            for t0, t1, exc_lat in car.excursions:
                if t0 <= self._t_sim <= t1:
                    lat = exc_lat
                    break
            x, y, hdg = self._sample_track_pose(self._s_pos[car.car_id], lat)
            if car.jitter_px > 0.0:
                x += float(self._rng.uniform(-car.jitter_px, car.jitter_px))
                y += float(self._rng.uniform(-car.jitter_px, car.jitter_px))
            poses[car.car_id] = (x, y, hdg)
        return poses

    def step(self, dt: float = 1.0 / 22.0, return_raw: bool = True) -> tuple[np.ndarray, float]:
        """Advance active cars by dt seconds and render either raw (tilted) or topdown frame."""
        if dt > 0.0:
            for car in self.cars:
                if car.car_id not in self._active_car_ids:
                    continue
                if not car.stationary:
                    direction = 1.0
                    if car.reverse_window is not None:
                        t0, t1 = car.reverse_window
                        if t0 <= self._t_sim <= t1:
                            direction = -1.0
                    self._s_pos[car.car_id] = (
                        self._s_pos[car.car_id] + direction * car.speed_laps_per_s * dt
                    ) % 1.0

            self._t_sim += dt
            self._frame_idx += 1

        frame_td = self._bg_topdown.copy()
        poses = self.get_car_poses_topdown()

        for car in self.cars:
            if car.car_id not in self._active_car_ids:
                continue
            x, y, hdg = poses[car.car_id]
            angle_deg = math.degrees(hdg)

            # Soft cast shadow slightly offset
            shadow_rect = ((x + 4.0, y + 4.0), (car.car_length_px, car.car_width_px), angle_deg)
            shadow_box = np.int32(np.round(cv2.boxPoints(shadow_rect)))
            overlay = frame_td.copy()
            cv2.fillPoly(overlay, [shadow_box], (90, 90, 90))
            cv2.addWeighted(overlay, 0.28, frame_td, 0.72, 0, frame_td)

            # Car body
            body_rect = ((x, y), (car.car_length_px, car.car_width_px), angle_deg)
            body_box = np.int32(np.round(cv2.boxPoints(body_rect)))
            cv2.fillPoly(frame_td, [body_box], car.body_bgr)

            # Colored roof sticker (unless simulating motion-blur dropout on this frame)
            if self._frame_idx not in car.dropout_frames:
                cv2.circle(
                    frame_td,
                    (int(round(x)), int(round(y))),
                    int(car.sticker_radius_px),
                    car.sticker_bgr,
                    -1,
                    cv2.LINE_AA,
                )

        # Optional global lighting drift to test LAB median delta-L compensation
        if abs(self.lighting_drift_l) > 0.1:
            lab = cv2.cvtColor(frame_td, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[:, :, 0] = np.clip(lab[:, :, 0] + self.lighting_drift_l, 0.0, 255.0)
            frame_td = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

        if not return_raw:
            return frame_td, self._t_sim

        raw = cv2.warpPerspective(
            frame_td,
            self._H_td_to_raw,
            (self.width, self.height),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(95, 100, 105),
        )
        return raw, self._t_sim
