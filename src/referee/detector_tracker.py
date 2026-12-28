"""Hybrid overhead car detector (Static BG Subtraction + HSV Sticker) & Kalman tracker.

Features:
- Static LAB background subtraction with global luminance drift compensation
  (median delta-L removal) so lighting shifts do not break foreground detection
  and stopped AEB cars are never absorbed into the background.
- Circular HSV color masking per roof sticker, ANDed with dilated foreground,
  preserving distinct Car A / Car B IDs even during close overtakes.
- 2D constant-velocity Kalman filter bridging 3-5 frames of motion blur / flicker.
- Virtual oriented car footprint around the sticker centroid for accurate
  configurable off-track percentage calculation against the parallax legal mask.
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from src.referee.calibration import build_legal_mask
from src.referee.types import CarColorProfile, CarDetection, RefereeConfig


def hsv_inrange_circular(hsv_img: np.ndarray, profile: CarColorProfile) -> np.ndarray:
    """Threshold an HSV image handling OpenCV Hue wrap-around at 0/180."""
    h_low = profile.h_center - profile.h_tol
    h_high = profile.h_center + profile.h_tol
    s_min, s_max = int(profile.s_min), int(profile.s_max)
    v_min, v_max = int(profile.v_min), int(profile.v_max)

    if h_low >= 0 and h_high <= 179:
        return cv2.inRange(
            hsv_img,
            np.array([h_low, s_min, v_min], dtype=np.uint8),
            np.array([h_high, s_max, v_max], dtype=np.uint8),
        )

    if h_low < 0:
        m1 = cv2.inRange(
            hsv_img,
            np.array([0, s_min, v_min], dtype=np.uint8),
            np.array([min(179, h_high), s_max, v_max], dtype=np.uint8),
        )
        m2 = cv2.inRange(
            hsv_img,
            np.array([max(0, 180 + h_low), s_min, v_min], dtype=np.uint8),
            np.array([179, s_max, v_max], dtype=np.uint8),
        )
        return cv2.bitwise_or(m1, m2)

    # h_high > 179
    m1 = cv2.inRange(
        hsv_img,
        np.array([max(0, h_low), s_min, v_min], dtype=np.uint8),
        np.array([179, s_max, v_max], dtype=np.uint8),
    )
    m2 = cv2.inRange(
        hsv_img,
        np.array([0, s_min, v_min], dtype=np.uint8),
        np.array([min(179, h_high - 180), s_max, v_max], dtype=np.uint8),
    )
    return cv2.bitwise_or(m1, m2)


def compute_foreground_mask(
    topdown_bgr: np.ndarray,
    bg_lab_f32: np.ndarray,
    cfg: RefereeConfig,
    roi_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute illumination- and WB-drift-resistant foreground mask against a static LAB background.

    Subtracts per-channel median offsets (delta-L, delta-A, delta-B) computed over
    `roi_mask` (when available) so webcam Auto-Exposure / Auto-WB shifts do not
    turn the entire mat into false foreground. Returns (fg_mask_u8, delta_e_sq_f32).
    """
    curr_lab = cv2.cvtColor(topdown_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dl = curr_lab[:, :, 0] - bg_lab_f32[:, :, 0]
    da = curr_lab[:, :, 1] - bg_lab_f32[:, :, 1]
    db = curr_lab[:, :, 2] - bg_lab_f32[:, :, 2]

    if roi_mask is not None and roi_mask.shape[:2] == dl.shape[:2]:
        roi_sub = roi_mask[::2, ::2] > 0
        if int(np.count_nonzero(roi_sub)) >= 120:
            med_dl = float(np.median(dl[::2, ::2][roi_sub]))
            med_da = float(np.median(da[::2, ::2][roi_sub]))
            med_db = float(np.median(db[::2, ::2][roi_sub]))
        else:
            med_dl = float(np.median(dl[::4, ::4]))
            med_da = float(np.median(da[::4, ::4]))
            med_db = float(np.median(db[::4, ::4]))
    else:
        med_dl = float(np.median(dl[::4, ::4]))
        med_da = float(np.median(da[::4, ::4]))
        med_db = float(np.median(db[::4, ::4]))

    dl_corr = dl - med_dl
    da_corr = da - med_da
    db_corr = db - med_db

    delta_e_sq = (cfg.fg_l_weight * (dl_corr * dl_corr)) + (da_corr * da_corr) + (db_corr * db_corr)
    thresh_sq = float(cfg.fg_delta_e_thresh) ** 2
    fg = (delta_e_sq >= thresh_sq).astype(np.uint8) * 255

    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, open_k)
    return fg, delta_e_sq


def compute_off_track_pct(
    cx: float,
    cy: float,
    heading_rad: float,
    has_heading: bool,
    legal_mask: Optional[np.ndarray],
    car_length_px: float,
    car_width_px: float,
) -> float:
    """Compute fraction [0.0..1.0] of the virtual car footprint outside legal_mask."""
    if legal_mask is None:
        return 0.0

    h, w = legal_mask.shape[:2]
    half_diag = int(math.ceil(0.5 * math.hypot(car_length_px, car_width_px))) + 2
    roi_size = 2 * half_diag + 1

    # Local footprint mask centered at (half_diag, half_diag)
    foot = np.zeros((roi_size, roi_size), dtype=np.uint8)
    if has_heading:
        angle_deg = math.degrees(heading_rad)
        rect = ((float(half_diag), float(half_diag)), (float(car_length_px), float(car_width_px)), angle_deg)
        box = cv2.boxPoints(rect)
        cv2.fillPoly(foot, [np.int32(np.round(box))], 255)
    else:
        eq_r = max(2, int(round(math.sqrt(car_length_px * car_width_px / math.pi))))
        cv2.circle(foot, (half_diag, half_diag), eq_r, 255, -1)

    total_px = int(cv2.countNonZero(foot))
    if total_px <= 0:
        return 0.0

    # Map local ROI to legal_mask coordinates (pixels outside image count as off-track)
    ix = int(round(cx))
    iy = int(round(cy))
    x0 = ix - half_diag
    y0 = iy - half_diag
    x1 = x0 + roi_size
    y1 = y0 + roi_size

    img_x0 = max(0, x0)
    img_y0 = max(0, y0)
    img_x1 = min(w, x1)
    img_y1 = min(h, y1)

    if img_x0 >= img_x1 or img_y0 >= img_y1:
        return 1.0

    roi_x0 = img_x0 - x0
    roi_y0 = img_y0 - y0
    roi_x1 = roi_x0 + (img_x1 - img_x0)
    roi_y1 = roi_y0 + (img_y1 - img_y0)

    legal_patch = legal_mask[img_y0:img_y1, img_x0:img_x1]
    foot_patch = foot[roi_y0:roi_y1, roi_x0:roi_x1]
    inside_px = int(cv2.countNonZero(cv2.bitwise_and(foot_patch, legal_patch)))

    return float(np.clip(1.0 - (inside_px / float(total_px)), 0.0, 1.0))


def extract_long_axis_rad(
    binary_mask: np.ndarray,
    min_aspect_ratio: float = 1.25,
) -> Optional[float]:
    """Return principal long-axis orientation in [0, pi) using version-proof cv2.boxPoints.

    Compares the two adjacent edges of the minimum-area bounding box directly
    (never relying on OpenCV version-specific minAreaRect raw angle conventions).
    Returns None if the blob is too small or nearly circular (< min_aspect_ratio).
    """
    ys, xs = np.nonzero(binary_mask)
    if len(xs) < 12:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)  # shape (4, 2) ordered around perimeter

    e01 = box[1] - box[0]
    e12 = box[2] - box[1]
    len01 = float(math.hypot(float(e01[0]), float(e01[1])))
    len12 = float(math.hypot(float(e12[0]), float(e12[1])))
    long_len = max(len01, len12)
    short_len = min(len01, len12)
    if short_len < 1e-3 or (long_len / short_len) < min_aspect_ratio:
        return None

    long_vec = e01 if len01 >= len12 else e12
    angle = math.atan2(float(long_vec[1]), float(long_vec[0])) % math.pi
    return float(angle)


class _CarKalmanState:
    """Single-car 2D constant-velocity Kalman filter + off-track debounce state."""

    def __init__(self, car_id: str) -> None:
        self.car_id = car_id
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32
        )
        self.kf.processNoiseCov = np.diag([2.0, 2.0, 45.0, 45.0]).astype(np.float32)
        self.kf.measurementNoiseCov = np.diag([4.0, 4.0]).astype(np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 20.0

        self.initialized: bool = False
        self.coast_frames: int = 0
        self.heading_rad: float = 0.0
        self.has_heading: bool = False

        # Off-track debounce & hysteresis
        self.is_off_track: bool = False
        self._off_streak: int = 0
        self._on_streak: int = 0

    def reset(self) -> None:
        self.initialized = False
        self.coast_frames = 0
        self.heading_rad = 0.0
        self.has_heading = False
        self.is_off_track = False
        self._off_streak = 0
        self._on_streak = 0

    def predict(self, dt: float) -> tuple[float, float, float, float]:
        dt_safe = float(np.clip(dt, 0.005, 0.25))
        self.kf.transitionMatrix = np.array(
            [
                [1.0, 0.0, dt_safe, 0.0],
                [0.0, 1.0, 0.0, dt_safe],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        pred = self.kf.predict().reshape(-1)
        return float(pred[0]), float(pred[1]), float(pred[2]), float(pred[3])

    def correct(self, x: float, y: float) -> tuple[float, float, float, float]:
        if not self.initialized:
            self.kf.statePost = np.array([[x], [y], [0.0], [0.0]], dtype=np.float32)
            self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0
            self.initialized = True
            self.coast_frames = 0
            return x, y, 0.0, 0.0

        meas = np.array([[x], [y]], dtype=np.float32)
        est = self.kf.correct(meas).reshape(-1)
        self.coast_frames = 0
        return float(est[0]), float(est[1]), float(est[2]), float(est[3])

    def update_off_track_state(
        self,
        off_track_pct: float,
        threshold: float,
        hysteresis_delta: float,
        debounce_frames: int,
    ) -> tuple[bool, bool]:
        """Return (is_off_track, new_off_track_event)."""
        new_event = False
        deb = max(1, int(debounce_frames))
        exit_thresh = max(0.0, float(threshold) - float(hysteresis_delta))

        if not self.is_off_track:
            if off_track_pct >= threshold:
                self._off_streak += 1
                self._on_streak = 0
                if self._off_streak >= deb:
                    self.is_off_track = True
                    new_event = True
            else:
                self._off_streak = 0
        else:
            if off_track_pct < exit_thresh:
                self._on_streak += 1
                self._off_streak = 0
                if self._on_streak >= deb:
                    self.is_off_track = False
            else:
                self._on_streak = 0

        return self.is_off_track, new_event


class OverheadCarTracker:
    """Tracks up to N cars (Car A, Car B) using hybrid BG subtraction + HSV stickers."""

    def __init__(self, config: Optional[RefereeConfig] = None) -> None:
        self.cfg = config or RefereeConfig()
        self._bg_lab_f32: Optional[np.ndarray] = None
        self._track_mask: Optional[np.ndarray] = None
        self._legal_mask: Optional[np.ndarray] = None
        self._solo_roi_mask: Optional[np.ndarray] = None
        self._car_colors: dict[str, CarColorProfile] = {}
        self._states: dict[str, _CarKalmanState] = {}
        self._last_fg_mask: Optional[np.ndarray] = None

    def set_background(self, bg_topdown_bgr: np.ndarray) -> None:
        self._bg_lab_f32 = cv2.cvtColor(bg_topdown_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    def set_track_mask(self, track_mask: np.ndarray) -> None:
        self._track_mask = (track_mask > 0).astype(np.uint8) * 255
        self._legal_mask = build_legal_mask(self._track_mask, self.cfg.parallax_margin_px)
        self._solo_roi_mask = build_legal_mask(self._track_mask, 22)

    def update_config(self, config: RefereeConfig) -> None:
        old_margin = self.cfg.parallax_margin_px
        self.cfg = config
        if self._track_mask is not None and config.parallax_margin_px != old_margin:
            self._legal_mask = build_legal_mask(self._track_mask, config.parallax_margin_px)

    def set_car_color(self, car_id: str, profile: CarColorProfile) -> None:
        self._car_colors[car_id] = profile
        if car_id not in self._states:
            self._states[car_id] = _CarKalmanState(car_id)

    def clear_car_colors(self) -> None:
        self._car_colors.clear()
        self._states.clear()

    def clear_calibration(self) -> None:
        self._bg_lab_f32 = None
        self._track_mask = None
        self._legal_mask = None
        self._solo_roi_mask = None
        self._last_fg_mask = None
        self._car_colors.clear()
        self._states.clear()

    def reset_tracks(self) -> None:
        for st in self._states.values():
            st.reset()

    @property
    def legal_mask(self) -> Optional[np.ndarray]:
        return self._legal_mask

    @property
    def last_fg_mask(self) -> Optional[np.ndarray]:
        return self._last_fg_mask

    def process_frame(
        self,
        topdown_bgr: np.ndarray,
        dt: float,
    ) -> dict[str, CarDetection]:
        """Detect and track all configured cars on a single top-down frame."""
        use_solo_fg = (self.cfg.participant_mode == "solo") or self.cfg.fg_only_single_car
        if use_solo_fg:
            # In Solo mode, always track Car A via background subtraction without requiring a roof sticker
            prof_a = self._car_colors.get("Car A") or CarColorProfile(
                name="Car A", h_center=22, h_tol=18, display_bgr=(0, 220, 255)
            )
            active_items = [("Car A", prof_a)]
        else:
            if not self._car_colors:
                return {}
            active_items = list(self._car_colors.items())

        hsv = cv2.cvtColor(topdown_bgr, cv2.COLOR_BGR2HSV)
        delta_e_sq: Optional[np.ndarray] = None
        if self._bg_lab_f32 is not None and self._bg_lab_f32.shape[:2] == topdown_bgr.shape[:2]:
            fg_mask, delta_e_sq = compute_foreground_mask(
                topdown_bgr, self._bg_lab_f32, self.cfg, roi_mask=self._track_mask
            )
            k = max(3, int(self.cfg.fg_dilate_px) | 1)
            fg_dilated = cv2.dilate(
                fg_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
            )
            self._last_fg_mask = fg_mask
        else:
            fg_dilated = None
            self._last_fg_mask = None

        results: dict[str, CarDetection] = {}

        for car_id, color_prof in active_items:
            st = self._states.setdefault(car_id, _CarKalmanState(car_id))

            # 1. Predict next state if already initialized
            pred_xy: Optional[tuple[float, float]] = None
            pred_vx, pred_vy = 0.0, 0.0
            if st.initialized:
                px, py, pred_vx, pred_vy = st.predict(dt)
                pred_xy = (px, py)

            # 2. Hybrid sticker mask (HSV AND dilated foreground), or ROI-constrained FG-only in Solo mode
            ideal_car_area = max(180.0, float(self.cfg.car_length_px * self.cfg.car_width_px))
            if use_solo_fg and fg_dilated is not None:
                sticker_mask = fg_dilated
                # Strictly constrain Solo foreground to dilated track_mask (~22px) so off-mat
                # shoes/desk/floor/border artifacts can never hijack the car bounding box.
                if self._solo_roi_mask is not None and self._solo_roi_mask.shape[:2] == sticker_mask.shape[:2]:
                    sticker_mask = cv2.bitwise_and(sticker_mask, self._solo_roi_mask)
                # Scale minimum/maximum area to real car size (~184 px^2 live 34x18, ~94 px^2 sim 24x13)
                # evaluated on UNDILATED raw_area (so 9x9 dilation + LED glow/shadow on a ~1100 px^2 car
                # never trips max_area, while tiny 8x8 artifacts and giant 5500+ px^2 hands are rejected).
                min_area = max(float(self.cfg.min_sticker_area_px), 0.30 * ideal_car_area)
                max_raw_area = max(4.5 * ideal_car_area, 3000.0)
                max_area = max_raw_area * 2.5
            else:
                sticker_mask = hsv_inrange_circular(hsv, color_prof)
                if fg_dilated is not None:
                    sticker_mask = cv2.bitwise_and(sticker_mask, fg_dilated)
                min_area = float(self.cfg.min_sticker_area_px)
                max_raw_area = float(self.cfg.max_sticker_area_px)
                max_area = float(self.cfg.max_sticker_area_px)

            # Clean tiny speckles without erasing small stickers
            num_labels, labels_map, stats, centroids = cv2.connectedComponentsWithStats(
                sticker_mask, connectivity=8
            )

            best_cand: Optional[tuple[float, float, float, int]] = None  # (cx, cy, area, lbl)
            best_score = float("inf")

            for lbl in range(1, num_labels):
                area = float(stats[lbl, cv2.CC_STAT_AREA])
                if area < min_area or area > max_area:
                    continue
                cx = float(centroids[lbl][0])
                cy = float(centroids[lbl][1])

                # Enforce undilated area, solidity, and strong foreground Delta-E contrast on ALL Solo FG
                # candidates (both while TRACKING and when re-acquiring) so tiny dilated 8x8 artifacts or
                # faint empty-mat shadows/lines drop cleanly to LOST.
                fill_ratio = 1.0
                contrast = 30.0
                if use_solo_fg:
                    bx = int(stats[lbl, cv2.CC_STAT_LEFT])
                    by = int(stats[lbl, cv2.CC_STAT_TOP])
                    bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                    roi_lbl = labels_map[by : by + bh, bx : bx + bw] == lbl
                    if self._last_fg_mask is not None and self._last_fg_mask.shape[:2] == sticker_mask.shape[:2]:
                        raw_fg_roi = (self._last_fg_mask[by : by + bh, bx : bx + bw] > 0) & roi_lbl
                        raw_area = float(np.count_nonzero(raw_fg_roi))
                        if raw_area < min_area or raw_area > max_raw_area:
                            continue
                        # True local stroke-thickness check (before dilation) via Euclidean distance transform:
                        # rejects thin 2-4px straight OR curved/diagonal misaligned track-border strips whose
                        # bounding boxes are large, while real RC car blobs (half-thickness ~6.5-9px) survive.
                        raw_u8 = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
                        raw_u8[1:-1, 1:-1] = raw_fg_roi.astype(np.uint8) * 255
                        max_half_thick = float(cv2.distanceTransform(raw_u8, cv2.DIST_L2, 3).max())
                        min_half_thick = max(3.5, 0.25 * float(min(self.cfg.car_length_px, self.cfg.car_width_px)))
                        if max_half_thick < min_half_thick:
                            continue
                        eval_mask = raw_fg_roi
                    else:
                        eval_mask = roi_lbl
                    fill_ratio = area / max(1.0, float(bw * bh))
                    if fill_ratio < 0.35:
                        continue
                    if delta_e_sq is not None:
                        roi_de = delta_e_sq[by : by + bh, bx : bx + bw]
                        if np.any(eval_mask):
                            vals_de = np.sqrt(roi_de[eval_mask])
                            contrast = float(np.mean(vals_de))
                            p75_de = float(np.percentile(vals_de, 75))
                        else:
                            contrast = 0.0
                            p75_de = 0.0
                        min_mean_de = max(float(self.cfg.fg_delta_e_thresh) * 1.15, 22.0)
                        min_p75_de = max(float(self.cfg.fg_delta_e_thresh) * 1.30, 25.0)
                        if contrast < min_mean_de or p75_de < min_p75_de:
                            continue

                if pred_xy is not None and st.coast_frames <= self.cfg.max_coast_frames:
                    dist = math.hypot(cx - pred_xy[0], cy - pred_xy[1])
                    if use_solo_fg:
                        # Tight temporal distance gate while tracking: prevents jumping across the mat
                        # to a distant corner/curve shadow when the car exits the track or is occluded.
                        max_jump_px = min(
                            float(self.cfg.gate_radius_px),
                            max(70.0, 85.0 * (max(0.02, float(dt)) / 0.045)),
                        )
                        max_jump_px = min(max_jump_px, 110.0)
                        if dist > max_jump_px:
                            continue
                    else:
                        if dist > self.cfg.gate_radius_px:
                            continue
                    score = dist
                elif use_solo_fg:
                    # Smart car-sized contrast + compactness score (avoids giant flat glare & faint shadow ghosts)
                    area_ratio_err = abs(math.log(max(area, 1.0) / ideal_car_area))
                    on_road_bonus = 0.0
                    if self._track_mask is not None:
                        ix, iy = int(round(cx)), int(round(cy))
                        if 0 <= iy < self._track_mask.shape[0] and 0 <= ix < self._track_mask.shape[1]:
                            if self._track_mask[iy, ix] > 0:
                                on_road_bonus = -18.0
                    # Lower score is better: reward high contrast, compact fill, ideal car area, on-road center
                    score = (20.0 * area_ratio_err) - (0.8 * contrast) - (12.0 * fill_ratio) + on_road_bonus
                else:
                    # Re-acquisition for HSV sticker mode: prefer largest valid sticker blob
                    score = -area

                if score < best_score:
                    best_score = score
                    best_cand = (cx, cy, area, lbl)

            # 3. Update or coast Kalman filter
            detected = False
            lost = False
            area_px = 0.0
            axis_angle_rad: Optional[float] = None

            if best_cand is not None:
                mx, my, area_px, best_lbl = best_cand
                x, y, vx, vy = st.correct(mx, my)
                detected = True
                # Extract version-proof long-axis orientation from undilated fg_mask around blob
                bx = int(stats[best_lbl, cv2.CC_STAT_LEFT])
                by = int(stats[best_lbl, cv2.CC_STAT_TOP])
                bw = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
                h_img, w_img = sticker_mask.shape[:2]
                pad = 6
                rx0, ry0 = max(0, bx - pad), max(0, by - pad)
                rx1, ry1 = min(w_img, bx + bw + pad), min(h_img, by + bh + pad)
                if self._last_fg_mask is not None and self._last_fg_mask.shape[:2] == (h_img, w_img):
                    roi_fg = self._last_fg_mask[ry0:ry1, rx0:rx1]
                    axis_angle_rad = extract_long_axis_rad(roi_fg)
                if axis_angle_rad is None:
                    comp_roi = (labels_map[ry0:ry1, rx0:rx1] == best_lbl).astype(np.uint8) * 255
                    axis_angle_rad = extract_long_axis_rad(comp_roi)
            elif pred_xy is not None and st.coast_frames < self.cfg.max_coast_frames:
                st.coast_frames += 1
                x, y = pred_xy
                vx, vy = pred_vx, pred_vy
                detected = False
            else:
                st.coast_frames += 1
                lost = True
                if pred_xy is not None:
                    x, y = pred_xy
                    vx, vy = 0.0, 0.0
                else:
                    x, y, vx, vy = 0.0, 0.0, 0.0, 0.0

            speed_px_s = math.hypot(vx, vy)
            is_moving = speed_px_s >= 18.0
            if is_moving and not lost:
                st.heading_rad = math.atan2(vy, vx)
                st.has_heading = True

            # 4. Off-track evaluation against parallax-tolerant legal mask
            if not lost:
                off_pct = compute_off_track_pct(
                    cx=x,
                    cy=y,
                    heading_rad=st.heading_rad,
                    has_heading=st.has_heading,
                    legal_mask=self._legal_mask,
                    car_length_px=self.cfg.car_length_px,
                    car_width_px=self.cfg.car_width_px,
                )
                is_off, off_event = st.update_off_track_state(
                    off_track_pct=off_pct,
                    threshold=self.cfg.off_track_threshold_pct,
                    hysteresis_delta=self.cfg.off_track_hysteresis_delta,
                    debounce_frames=self.cfg.off_track_debounce_frames,
                )
            else:
                off_pct = 0.0
                is_off = st.is_off_track
                off_event = False

            if lost:
                confidence = 0.0
            elif detected:
                confidence = 1.0
            else:
                denom = float(max(1, self.cfg.max_coast_frames + 1))
                confidence = max(0.1, 1.0 - (st.coast_frames / denom))

            results[car_id] = CarDetection(
                car_id=car_id,
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                heading_rad=st.heading_rad,
                is_moving=is_moving,
                detected=detected,
                lost=lost,
                coast_frames=st.coast_frames,
                off_track_pct=off_pct,
                is_off_track=is_off,
                off_track_event=off_event,
                area_px=area_px,
                heading_valid=st.has_heading,
                confidence=confidence,
                axis_angle_rad=axis_angle_rad,
            )

        return results

