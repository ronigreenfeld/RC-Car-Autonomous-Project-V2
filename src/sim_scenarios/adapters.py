"""Track-agnostic Frenet & ground-to-FPV geometry adapters for both simulator pipelines.

- RealisticSimAdapter wraps src/realistic_sim.py strictly externally (0 diff).
- OverheadSimAdapter interfaces with ClosedLoopOverheadSim / src/overhead_drive/sim_env.py.
"""

from __future__ import annotations

import math
from typing import Any, Protocol

import cv2
import numpy as np

from src.sim_scenarios.types import SimPipeline


class TrackAdapter(Protocol):
    """Read-only geometry interface bridging any host simulator to ScenarioEngine."""

    @property
    def sim_pipeline(self) -> SimPipeline: ...

    @property
    def px_per_meter(self) -> float: ...

    @property
    def road_width_px(self) -> float: ...

    @property
    def lane_width_m(self) -> float: ...

    @property
    def total_length_m(self) -> float: ...

    @property
    def fpv_width(self) -> int: ...

    @property
    def fpv_height(self) -> int: ...

    @property
    def horizon_y(self) -> float: ...

    @property
    def camera_height_m(self) -> float: ...

    def frenet_to_world(self, s: float, d: float) -> tuple[float, float, float]:
        """Convert normalized (s in [0,1), d in lane-width units) -> (x_m, y_m, heading_rad)."""
        ...

    def world_to_frenet(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Project world (x_m, y_m) onto active centerline -> (s in [0,1), signed d in lane-widths)."""
        ...

    def ground_to_fpv_homography(
        self, ego_x_m: float, ego_y_m: float, ego_theta: float
    ) -> np.ndarray:
        """Return 3x3 homography mapping map-pixel ground coords -> 640x360 FPV pixel coords."""
        ...


class _BaseCenterlineAdapter:
    """Shared arc-length & Frenet math for any closed-loop centerline polyline in Y-down image coords."""

    def __init__(
        self,
        centerline_px: np.ndarray,
        px_per_meter: float,
        road_width_px: float,
    ) -> None:
        self._px_per_meter = float(px_per_meter)
        self._road_width_px = float(road_width_px)
        self._rebuild_centerline(centerline_px)

    def _rebuild_centerline(self, centerline_px: np.ndarray) -> None:
        pts = np.asarray(centerline_px, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 8:
            raise ValueError("centerline_px must have shape (N >= 8, 2)")
        self._pts_px = pts
        diffs = np.roll(pts, -1, axis=0) - pts
        seg_lens = np.linalg.norm(diffs, axis=1)
        self._total_len_px = float(max(1e-6, np.sum(seg_lens)))
        self._cum_s = np.concatenate([[0.0], np.cumsum(seg_lens[:-1])]) / self._total_len_px

        tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        norms = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-9
        self._tangents = tangents / norms
        # Right-hand normal in Y-down image coordinates: N_right = (-ty, tx)
        self._normals_right = np.column_stack([-self._tangents[:, 1], self._tangents[:, 0]])

    @property
    def px_per_meter(self) -> float:
        return self._px_per_meter

    @property
    def road_width_px(self) -> float:
        return self._road_width_px

    @property
    def lane_width_m(self) -> float:
        return self._road_width_px / self._px_per_meter

    @property
    def total_length_m(self) -> float:
        return self._total_len_px / self._px_per_meter

    def frenet_to_world(self, s: float, d: float) -> tuple[float, float, float]:
        s_mod = float(s) % 1.0
        n = len(self._pts_px)
        idx = int(np.searchsorted(self._cum_s, s_mod, side="right")) - 1
        idx = max(0, min(n - 1, idx))
        nxt = (idx + 1) % n

        s0 = float(self._cum_s[idx])
        s1 = float(self._cum_s[nxt]) if nxt > 0 else 1.0
        frac = (s_mod - s0) / max(1e-9, s1 - s0)
        frac = float(np.clip(frac, 0.0, 1.0))

        p_px = (1.0 - frac) * self._pts_px[idx] + frac * self._pts_px[nxt]
        t_vec = (1.0 - frac) * self._tangents[idx] + frac * self._tangents[nxt]
        t_norm = float(np.linalg.norm(t_vec))
        if t_norm > 1e-9:
            t_vec = t_vec / t_norm
        else:
            t_vec = self._tangents[idx]
        n_right = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)

        world_px = p_px + n_right * (float(d) * self._road_width_px)
        heading_rad = math.atan2(float(t_vec[1]), float(t_vec[0]))
        return (
            float(world_px[0]) / self._px_per_meter,
            float(world_px[1]) / self._px_per_meter,
            heading_rad,
        )

    def world_to_frenet(self, x_m: float, y_m: float) -> tuple[float, float]:
        pos_px = np.array([float(x_m) * self._px_per_meter, float(y_m) * self._px_per_meter], dtype=np.float64)
        dists_sq = np.sum((self._pts_px - pos_px) ** 2, axis=1)
        idx = int(np.argmin(dists_sq))
        rel = pos_px - self._pts_px[idx]
        d_px = float(np.dot(rel, self._normals_right[idx]))
        return float(self._cum_s[idx]), d_px / max(1e-6, self._road_width_px)


class RealisticSimAdapter(_BaseCenterlineAdapter):
    """External read-only adapter for src/realistic_sim.py (0 diff to realistic_sim.py)."""

    def __init__(self, env: Any, camera_height_m: float = 0.032) -> None:
        self._env = env
        self._camera_height_m = float(camera_height_m)
        super().__init__(
            centerline_px=env.centerline_px,
            px_per_meter=float(env.px_per_meter),
            road_width_px=float(env.road_width_px),
        )

    @property
    def sim_pipeline(self) -> SimPipeline:
        return "fpv_only"

    @property
    def fpv_width(self) -> int:
        return int(self._env.fpv_width)

    @property
    def fpv_height(self) -> int:
        return int(self._env.fpv_height)

    @property
    def horizon_y(self) -> float:
        pitch_deg = float(self._env.last_fault_flags.get("pitch_deg", 0.0))
        dy_pitch = pitch_deg * (float(self._env.fpv_height) / 45.0)
        return float(self._env.horizon_y) + dy_pitch

    @property
    def camera_height_m(self) -> float:
        return self._camera_height_m

    def ground_to_fpv_homography(
        self, ego_x_m: float, ego_y_m: float, ego_theta: float
    ) -> np.ndarray:
        """Exact parity with RealisticTrackEnvironment._ground_to_fpv_homography."""
        vcfg = self._env._vcfg
        pw, ph = float(self._env.fpv_width), float(self._env.fpv_height)
        bw, bh = float(vcfg.bev_width), float(vcfg.bev_height)
        margin = float(vcfg.bev_side_margin_px)
        scale = float(vcfg.bev_px_to_meters)

        d_bot = float(vcfg.wheelbase_m + vcfg.camera_blind_spot_m)
        d_top = d_bot + bh * scale
        half_w_m = ((bw - 2.0 * margin) * 0.5) * scale

        ppm = self._px_per_meter
        x_px = float(ego_x_m) * ppm
        y_px = float(ego_y_m) * ppm
        fwd_x, fwd_y = math.cos(ego_theta), math.sin(ego_theta)
        right_x, right_y = -math.sin(ego_theta), math.cos(ego_theta)

        def _world_pt(d_m: float, lat_m: float) -> list[float]:
            return [
                x_px + (fwd_x * d_m + right_x * lat_m) * ppm,
                y_px + (fwd_y * d_m + right_y * lat_m) * ppm,
            ]

        src_world = np.float32([
            _world_pt(d_top, -half_w_m),
            _world_pt(d_top, +half_w_m),
            _world_pt(d_bot, +half_w_m),
            _world_pt(d_bot, -half_w_m),
        ])

        pitch_deg = float(self._env.last_fault_flags.get("pitch_deg", 0.0))
        dy_pitch = pitch_deg * (ph / 45.0)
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


class OverheadSimAdapter(_BaseCenterlineAdapter):
    """Adapter for ClosedLoopOverheadSim (src/overhead_drive/sim_env.py) supporting CW & CCW."""

    def __init__(self, sim: Any, camera_height_m: float = 0.032) -> None:
        self._sim = sim
        self._camera_height_m = float(camera_height_m)
        self._synced_direction = str(sim.direction).lower()
        pts = sim.env.centerline_px[::-1].copy() if self._synced_direction == "ccw" else sim.env.centerline_px
        super().__init__(
            centerline_px=pts,
            px_per_meter=float(sim.env.px_per_meter),
            road_width_px=float(sim.env.road_width_px),
        )

    def sync_direction(self) -> None:
        """Re-align centerline orientation if ClosedLoopOverheadSim flipped CW <-> CCW."""
        cur_dir = str(self._sim.direction).lower()
        if cur_dir != self._synced_direction:
            self._synced_direction = cur_dir
            pts = self._sim.env.centerline_px[::-1].copy() if cur_dir == "ccw" else self._sim.env.centerline_px
            self._rebuild_centerline(pts)

    @property
    def sim_pipeline(self) -> SimPipeline:
        return "overhead_fpv"

    @property
    def fpv_width(self) -> int:
        return int(self._sim.env.fpv_width)

    @property
    def fpv_height(self) -> int:
        return int(self._sim.env.fpv_height)

    @property
    def horizon_y(self) -> float:
        return float(self._sim.env.horizon_y)

    @property
    def camera_height_m(self) -> float:
        return self._camera_height_m

    def world_to_overhead_td(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Map world meters -> 640x360 top-down overhead canvas pixel coordinates."""
        return self._sim._m_to_td(x_m, y_m)

    @property
    def overhead_px_per_meter(self) -> float:
        return float(self._sim.px_per_meter_td)

    def ground_to_fpv_homography(
        self, ego_x_m: float, ego_y_m: float, ego_theta: float
    ) -> np.ndarray:
        """Exact parity with TrackEnvironment.render_fpv shifted into full 640x360 FPV coordinates."""
        env = self._sim.env
        ppm = self._px_per_meter
        x_px = float(ego_x_m) * ppm
        y_px = float(ego_y_m) * ppm

        fwd_x, fwd_y = math.cos(ego_theta), math.sin(ego_theta)
        right_x, right_y = -math.sin(ego_theta), math.cos(ego_theta)

        d_near = 0.14 * ppm
        d_far = 2.40 * ppm
        w_near = 0.55 * ppm
        w_far = 1.85 * ppm

        src_pts = np.float32([
            [x_px + fwd_x * d_far - right_x * w_far, y_px + fwd_y * d_far - right_y * w_far],
            [x_px + fwd_x * d_far + right_x * w_far, y_px + fwd_y * d_far + right_y * w_far],
            [x_px + fwd_x * d_near + right_x * w_near, y_px + fwd_y * d_near + right_y * w_near],
            [x_px + fwd_x * d_near - right_x * w_near, y_px + fwd_y * d_near - right_y * w_near],
        ])
        hy = float(env.horizon_y)
        dst_pts = np.float32([
            [0.0, hy],
            [float(env.fpv_width), hy],
            [float(env.fpv_width), float(env.fpv_height)],
            [0.0, float(env.fpv_height)],
        ])
        return cv2.getPerspectiveTransform(src_pts, dst_pts)
