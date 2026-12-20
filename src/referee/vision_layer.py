"""Shared Overhead Vision & Map Layer emitting read-only OverheadWorldState.

Owns perspective rectification, empty-track background, track surface mask,
ordered centerline geometry, and hybrid/Solo car tracking. Both the Referee
Logic Layer (Issue #2) and future Overhead Autonomous Driving (Issues #3, #4)
consume its immutable OverheadWorldState without duplicating camera ownership.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from src.referee.calibration import (
    compute_padded_homography,
    extract_ordered_centerline,
    warp_topdown,
)
from src.referee.detector_tracker import OverheadCarTracker
from src.referee.types import (
    CarColorProfile,
    CarDetection,
    OverheadWorldState,
    RefereeConfig,
    TrackGeometry,
)


class OverheadVisionLayer:
    """Coordinator for the Shared Overhead Vision & Map Layer."""

    def __init__(self, config: Optional[RefereeConfig] = None) -> None:
        self.cfg = config or RefereeConfig()
        self.tracker = OverheadCarTracker(self.cfg)
        self.corners_src: list[tuple[float, float]] = []
        self.homography: Optional[np.ndarray] = None
        self.aruco_calibrated: bool = False
        self.bg_raw: Optional[np.ndarray] = None
        self.bg_topdown: Optional[np.ndarray] = None
        self.track_mask: Optional[np.ndarray] = None
        self.centerline_waypoints: list[tuple[float, float]] = []
        self.mean_road_half_width_px: float = 28.0
        self.car_colors: dict[str, CarColorProfile] = {}
        self._frame_id: int = 0
        self._last_world_state: Optional[OverheadWorldState] = None

    @property
    def legal_mask(self) -> Optional[np.ndarray]:
        return self.tracker.legal_mask

    @property
    def last_world_state(self) -> Optional[OverheadWorldState]:
        return self._last_world_state

    def update_config(self, config: RefereeConfig) -> None:
        self.cfg = config
        self.tracker.update_config(config)

    def set_background_raw(self, bg_raw: np.ndarray) -> None:
        self.bg_raw = bg_raw.copy()
        if self.homography is not None:
            self.bg_topdown = warp_topdown(
                self.bg_raw, self.homography, self.cfg.proc_width, self.cfg.proc_height
            )
        else:
            self.bg_topdown = self.bg_raw.copy()
        self.tracker.set_background(self.bg_topdown)

    def set_background_topdown(self, bg_topdown: np.ndarray) -> None:
        self.bg_topdown = bg_topdown.copy()
        self.tracker.set_background(self.bg_topdown)

    def set_corners(
        self,
        corners_src: Sequence[tuple[float, float]],
        aruco_calibrated: bool = False,
    ) -> np.ndarray:
        self.corners_src = [(float(p[0]), float(p[1])) for p in corners_src]
        self.homography = compute_padded_homography(
            self.corners_src,
            dst_w=self.cfg.proc_width,
            dst_h=self.cfg.proc_height,
            padding_ratio=self.cfg.homography_padding_ratio,
        )
        self.aruco_calibrated = bool(aruco_calibrated)
        if self.bg_raw is not None:
            self.bg_topdown = warp_topdown(
                self.bg_raw, self.homography, self.cfg.proc_width, self.cfg.proc_height
            )
            self.tracker.set_background(self.bg_topdown)
        return self.homography

    def set_track_mask(
        self,
        track_mask: np.ndarray,
        centerline_waypoints: Optional[Sequence[tuple[float, float]]] = None,
        mean_road_half_width_px: Optional[float] = None,
        auto_extract_centerline: bool = True,
    ) -> None:
        self.track_mask = (track_mask > 0).astype(np.uint8) * 255
        self.tracker.set_track_mask(self.track_mask)
        if centerline_waypoints is not None:
            self.centerline_waypoints = [(float(p[0]), float(p[1])) for p in centerline_waypoints]
            if mean_road_half_width_px is not None:
                self.mean_road_half_width_px = float(mean_road_half_width_px)
        elif auto_extract_centerline:
            wps, hw = extract_ordered_centerline(self.track_mask)
            self.centerline_waypoints = wps
            if hw > 0.0:
                self.mean_road_half_width_px = hw
        if mean_road_half_width_px is not None:
            self.mean_road_half_width_px = float(mean_road_half_width_px)

    def set_car_color(self, car_id: str, profile: CarColorProfile) -> None:
        self.car_colors[car_id] = profile
        self.tracker.set_car_color(car_id, profile)

    def clear_car_colors(self) -> None:
        self.car_colors.clear()
        self.tracker.clear_car_colors()

    def clear_calibration(self) -> None:
        self.corners_src = []
        self.homography = None
        self.aruco_calibrated = False
        self.bg_raw = None
        self.bg_topdown = None
        self.track_mask = None
        self.centerline_waypoints = []
        self.car_colors.clear()
        self.tracker.clear_calibration()

    def reset_tracks(self) -> None:
        self.tracker.reset_tracks()

    def warp(self, raw_frame_bgr: np.ndarray) -> np.ndarray:
        if self.homography is not None:
            return warp_topdown(
                raw_frame_bgr, self.homography, self.cfg.proc_width, self.cfg.proc_height
            )
        return raw_frame_bgr

    def get_track_geometry(self) -> TrackGeometry:
        return TrackGeometry(
            proc_width=self.cfg.proc_width,
            proc_height=self.cfg.proc_height,
            padding_ratio=self.cfg.homography_padding_ratio,
            centerline_waypoints=tuple(self.centerline_waypoints),
            mean_road_half_width_px=self.mean_road_half_width_px,
            has_homography=self.homography is not None,
            has_mask=self.track_mask is not None,
        )

    def step(
        self,
        raw_frame_bgr: np.ndarray,
        timestamp_s: float,
        dt: float,
        source: str,
    ) -> tuple[np.ndarray, dict[str, CarDetection], OverheadWorldState]:
        """Process one raw overhead frame and emit topdown view, detections, and OverheadWorldState."""
        self._frame_id += 1
        topdown = self.warp(raw_frame_bgr)
        detections = self.tracker.process_frame(topdown, dt=dt)

        world_state = OverheadWorldState(
            timestamp_s=float(timestamp_s),
            frame_id=self._frame_id,
            source=source,
            cars={cid: det.to_car_pose() for cid, det in detections.items()},
            track=self.get_track_geometry(),
        )
        self._last_world_state = world_state
        return topdown, detections, world_state

