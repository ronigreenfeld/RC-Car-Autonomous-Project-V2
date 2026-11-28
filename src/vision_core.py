"""Real-time FPV lane detection and autonomous PID control core (IPM + LAB + Histogram).

Pipeline:
1. Inverse Perspective Mapping (IPM / Bird's-Eye View) via cv2.warpPerspective
2. LAB color-space filtering (high Lightness + strict neutral A/B chroma)
3. Column-wise histogram peak + vertical sliding-window pixel collection
4. 1st-degree linear fit in BEV + EMA smoothing + Minv back-projection
5. Magenta raw-detection overlay, yellow centerline, CTE -> PID Wheel & Speed
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import cv2
import numpy as np


@dataclass
class VisionConfig:
    """Tunable parameters for IPM geometry, LAB thresholds, and PID control."""

    # --- 1. Processing & BEV Dimensions ---
    proc_width: int = 640
    proc_height: int = 360
    bev_width: int = 320
    bev_height: int = 240

    # --- 2. IPM Source Trapezoid (normalized [0..1] on 640x360 FPV frame) ---
    # Adjust these 4 ratios if the camera pitch or height changes:
    #   top_y: just below the horizon (excludes classroom ceiling, doors, people)
    #   bot_y: bottom of the road surface right in front of the car
    ipm_top_y_ratio: float = 0.54
    ipm_bot_y_ratio: float = 0.96
    ipm_top_half_w_ratio: float = 0.22   # half-width at top_y  -> [0.28..0.72]
    ipm_bot_half_w_ratio: float = 0.45   # half-width at bot_y  -> [0.05..0.95]
    bev_side_margin_px: int = 40         # horizontal padding inside BEV rectangle

    # --- 3. LAB Color Space Thresholds for White Dashed Centerline ---
    # L (Lightness): [0..255]. Adaptive floor uses max(lab_l_min, road_median + delta)
    # A (Green-Red): 128 is neutral. [115..140] rejects green grass & red curbs.
    # B (Blue-Yellow): 128 is neutral. [115..140] rejects yellow '0000' zones.
    lab_l_min: int = 115
    lab_l_contrast_delta: int = 26
    lab_a_min: int = 115
    lab_a_max: int = 140
    lab_b_min: int = 115
    lab_b_max: int = 140

    # --- 4. BEV Dash Blob Filtering & RANSAC Parameters ---
    min_bev_dash_area: int = 15
    max_bev_dash_area: int = 450
    max_bev_dash_dim: int = 50
    ransac_inlier_px: float = 16.0
    min_dash_count: int = 2
    asphalt_erode_px: int = 15

    # --- 5. Temporal Smoothing (EMA) & Slope Limits ---
    max_bev_slope: float = 2.2
    line_ema_alpha: float = 0.65
    wheel_ema_alpha: float = 0.55

    # --- 6. Control & Speed ---
    lookahead_from_bottom_ratio: float = 0.48
    sharp_turn_lookahead_ratio: float = 0.25
    sharp_turn_slope_thresh: float = 0.80
    kp: float = 75.0
    ki: float = 0.0
    kd: float = 12.0
    slope_ff_gain: float = 25.0
    integral_limit: float = 1.0
    min_speed: float = 25.0
    max_speed: float = 68.0
    speed_curve_gamma: float = 0.85
    recovery_speed: float = 25.0


@dataclass
class FrameResult:
    """Output of processing a single FPV frame."""

    wheel: float
    speed: float
    overlay_frame: np.ndarray
    confidence: float
    track_lost: bool
    processing_ms: float
    cte: float


class LaneController:
    """Stateful IPM + LAB + Histogram lane detector and PID controller."""

    def __init__(self, config: Optional[VisionConfig] = None) -> None:
        self.cfg = config or VisionConfig()
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._asphalt_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        self._asphalt_erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.cfg.asphalt_erode_px, self.cfg.asphalt_erode_px),
        )
        self._M, self._Minv = self._build_ipm_matrices()
        self.reset()

    def _build_ipm_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute forward (M) and inverse (Minv) perspective matrices."""
        pw, ph = float(self.cfg.proc_width), float(self.cfg.proc_height)
        bw, bh = float(self.cfg.bev_width), float(self.cfg.bev_height)
        margin = float(self.cfg.bev_side_margin_px)

        top_y = self.cfg.ipm_top_y_ratio * ph
        bot_y = self.cfg.ipm_bot_y_ratio * ph
        cx = 0.5 * pw

        src_pts = np.float32([
            [cx - self.cfg.ipm_top_half_w_ratio * pw, top_y],  # top-left
            [cx + self.cfg.ipm_top_half_w_ratio * pw, top_y],  # top-right
            [cx + self.cfg.ipm_bot_half_w_ratio * pw, bot_y],  # bottom-right
            [cx - self.cfg.ipm_bot_half_w_ratio * pw, bot_y],  # bottom-left
        ])
        dst_pts = np.float32([
            [margin, 0.0],
            [bw - margin, 0.0],
            [bw - margin, bh],
            [margin, bh],
        ])

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        Minv = cv2.getPerspectiveTransform(dst_pts, src_pts)
        return M, Minv

    def reset(self) -> None:
        """Reset EMA filters and PID state between runs."""
        self._smooth_line: Optional[tuple[float, float]] = None  # (slope, intercept) in BEV
        self._smooth_wheel: float = 50.0
        self._prev_cte: float = 0.0
        self._has_prev_cte: bool = False
        self._integral_cte: float = 0.0
        self._last_valid_wheel: float = 50.0

    def process_frame(
        self,
        frame: np.ndarray,
        dt: float = 1.0 / 25.0,
        draw_overlay: bool = True,
    ) -> FrameResult:
        """Process one raw BGR frame and return Wheel, Speed, and Overlay."""
        t0 = time.perf_counter()

        orig_h, orig_w = frame.shape[:2]
        pw, ph = self.cfg.proc_width, self.cfg.proc_height
        bw, bh = self.cfg.bev_width, self.cfg.bev_height

        # 1. Resize & Warp to Bird's-Eye View (IPM)
        small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        bev = cv2.warpPerspective(small, self._M, (bw, bh), flags=cv2.INTER_LINEAR)

        # 2. LAB Color Space Filtering (high L + neutral A/B)
        bev_lab = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)
        bev_mask, asphalt_corridor = self._lab_masks(bev_lab)

        # 3. Filter BEV blobs inside primary asphalt corridor + RANSAC collinearity
        inlier_pts = self._detect_bev_dashes_ransac(bev_mask, asphalt_corridor)

        track_lost = len(inlier_pts) < self.cfg.min_dash_count
        confidence = min(1.0, len(inlier_pts) / 4.0) if not track_lost else 0.0

        # 4. Linear Fit in BEV + EMA Smoothing
        xs_px = np.array([p[0] for p in inlier_pts], dtype=np.float64)
        ys_px = np.array([p[1] for p in inlier_pts], dtype=np.float64)
        line_params = self._fit_and_smooth_bev_line(xs_px, ys_px, track_lost)

        if track_lost or line_params is None:
            cte = self._prev_cte
            raw_wheel = self._last_valid_wheel
            speed = self.cfg.recovery_speed
        else:
            slope, intercept = line_params
            # Dynamic Lookahead: pull gaze closer to car nose on sharp turns
            la_ratio = (
                self.cfg.sharp_turn_lookahead_ratio
                if abs(slope) > self.cfg.sharp_turn_slope_thresh
                else self.cfg.lookahead_from_bottom_ratio
            )
            la_y = bh * (1.0 - la_ratio)
            target_x = slope * la_y + intercept
            bev_center_x = bw * 0.5
            cte = float(np.clip((target_x - bev_center_x) / bev_center_x, -1.0, 1.0))

            pid_wheel = self._compute_pid_wheel(cte, dt)
            # Proactive Feed-Forward from BEV line slope (y increases downward)
            raw_wheel = float(np.clip(pid_wheel - self.cfg.slope_ff_gain * slope, 0.0, 100.0))
            self._last_valid_wheel = raw_wheel
            speed = self._compute_speed(raw_wheel)

        alpha_w = self.cfg.wheel_ema_alpha
        self._smooth_wheel = alpha_w * raw_wheel + (1.0 - alpha_w) * self._smooth_wheel
        wheel = float(np.clip(self._smooth_wheel, 0.0, 100.0))
        speed = float(np.clip(speed, 0.0, 100.0))

        # 5. Back-project detections & centerline to original FPV frame
        if draw_overlay:
            overlay = self._render_overlay(
                frame=frame,
                orig_w=orig_w,
                orig_h=orig_h,
                line_params=line_params,
                raw_bev_pts=inlier_pts,
                wheel=wheel,
                speed=speed,
                confidence=confidence,
                track_lost=track_lost,
                dash_count=len(inlier_pts),
            )
        else:
            overlay = frame

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FrameResult(
            wheel=wheel,
            speed=speed,
            overlay_frame=overlay,
            confidence=confidence,
            track_lost=track_lost,
            processing_ms=elapsed_ms,
            cte=cte,
        )

    def _lab_masks(self, bev_lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (white_dash_mask, eroded_primary_asphalt_corridor) in BEV."""
        L, A, B = cv2.split(bev_lab)
        bh, bw = L.shape

        # Adaptive lightness floor handles both shaded corners and doorway glare
        l_median = float(np.median(L))
        l_thresh = min(210, max(self.cfg.lab_l_min, int(l_median + self.cfg.lab_l_contrast_delta)))

        neutral_a = (A >= self.cfg.lab_a_min) & (A <= self.cfg.lab_a_max)
        neutral_b = (B >= self.cfg.lab_b_min) & (B <= self.cfg.lab_b_max)
        bright_l = L >= l_thresh

        white_mask = np.where(bright_l & neutral_a & neutral_b, np.uint8(255), np.uint8(0))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self._open_kernel)

        # Dark neutral asphalt mask, closed over dashes and isolated to current lane
        dark_l = L < max(95, int(l_median + 15))
        asphalt_raw = np.where(dark_l & neutral_a & neutral_b, np.uint8(255), np.uint8(0))
        asphalt_closed = cv2.morphologyEx(asphalt_raw, cv2.MORPH_CLOSE, self._asphalt_close_kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(asphalt_closed, 8)
        corridor = asphalt_closed
        if num_labels > 1:
            anchor = labels[int(bh * 0.65):, int(bw * 0.20):int(bw * 0.80)]
            best_lid, best_score = 0, 0
            for lid in range(1, num_labels):
                area = int(stats[lid, cv2.CC_STAT_AREA])
                if area < 600:
                    continue
                overlap = int(np.count_nonzero(anchor == lid))
                score = overlap * 10 + area
                if overlap > 0 and score > best_score:
                    best_score, best_lid = score, lid
            if best_lid > 0:
                corridor = np.where(labels == best_lid, np.uint8(255), np.uint8(0))
            else:
                corridor = np.zeros_like(asphalt_closed)

        # Erode inward so outer white borders and red-and-white curbs are excluded
        corridor = cv2.erode(corridor, self._asphalt_erode_kernel)
        return white_mask, corridor

    def _detect_bev_dashes_ransac(
        self, bev_mask: np.ndarray, asphalt_corridor: np.ndarray
    ) -> list[tuple[float, float]]:
        """Isolate physical dash-sized blobs inside the asphalt corridor and run RANSAC."""
        bh, bw = bev_mask.shape
        corridor_dashes = cv2.bitwise_and(bev_mask, asphalt_corridor)
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
            corridor_dashes, connectivity=8
        )

        candidates: list[tuple[float, float]] = []
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if area < self.cfg.min_bev_dash_area or area > self.cfg.max_bev_dash_area:
                continue
            if w > self.cfg.max_bev_dash_dim or h > self.cfg.max_bev_dash_dim:
                continue
            candidates.append((float(centroids[idx][0]), float(centroids[idx][1])))

        if len(candidates) < self.cfg.min_dash_count:
            return []

        pts = np.array(candidates, dtype=np.float64)
        n = len(pts)
        best_inliers: list[int] = []
        best_score = -1e9
        half_bw = 0.5 * bw

        for i in range(n):
            for j in range(i + 1, n):
                x1, y1 = pts[i]
                x2, y2 = pts[j]
                dy = y2 - y1
                if abs(dy) < 12.0:
                    continue
                slope = (x2 - x1) / dy
                if abs(slope) > self.cfg.max_bev_slope:
                    continue
                intercept = x1 - slope * y1

                pred_x = slope * pts[:, 1] + intercept
                dists = np.abs(pts[:, 0] - pred_x)
                inlier_idx = np.where(dists <= self.cfg.ransac_inlier_px)[0]
                if len(inlier_idx) < self.cfg.min_dash_count:
                    continue

                mid_x = float(np.mean(pts[inlier_idx, 0]))
                center_dist = abs(mid_x - half_bw) / half_bw
                score = len(inlier_idx) * 10.0 - 2.0 * center_dist
                if score > best_score:
                    best_score = score
                    best_inliers = inlier_idx.tolist()

        if not best_inliers:
            return []

        selected = [(float(pts[k, 0]), float(pts[k, 1])) for k in best_inliers]
        selected.sort(key=lambda p: p[1], reverse=True)
        return selected

    def _fit_and_smooth_bev_line(
        self, xs: np.ndarray, ys: np.ndarray, track_lost: bool
    ) -> Optional[tuple[float, float]]:
        """Fit a 1st-degree line x(y) = slope*y + intercept in BEV and apply EMA."""
        if track_lost or len(xs) < 2:
            return self._smooth_line

        mean_x = float(np.mean(xs))
        mean_y = float(np.mean(ys))
        slope, _ = np.polyfit(ys, xs, deg=1)
        slope = float(np.clip(slope, -self.cfg.max_bev_slope, self.cfg.max_bev_slope))
        # Recompute intercept around (mean_x, mean_y) so slope clipping never shifts the line!
        intercept = mean_x - slope * mean_y

        if self._smooth_line is None:
            self._smooth_line = (slope, intercept)
        else:
            a = self.cfg.line_ema_alpha
            prev_s, prev_b = self._smooth_line
            self._smooth_line = (
                a * slope + (1.0 - a) * prev_s,
                a * intercept + (1.0 - a) * prev_b,
            )

        return self._smooth_line

    def _project_bev_to_orig(
        self, bev_pts: list[tuple[float, float]], orig_w: int, orig_h: int
    ) -> list[tuple[int, int]]:
        """Project BEV (x, y) coordinates back to original FPV frame coordinates."""
        if not bev_pts:
            return []
        arr = np.array(bev_pts, dtype=np.float32).reshape(-1, 1, 2)
        fpv_small = cv2.perspectiveTransform(arr, self._Minv).reshape(-1, 2)

        sx = orig_w / float(self.cfg.proc_width)
        sy = orig_h / float(self.cfg.proc_height)

        out_pts: list[tuple[int, int]] = []
        for x, y in fpv_small:
            px = int(np.clip(round(x * sx), 0, orig_w - 1))
            py = int(np.clip(round(y * sy), 0, orig_h - 1))
            out_pts.append((px, py))
        return out_pts

    def _compute_pid_wheel(self, cte: float, dt: float) -> float:
        """Compute steering percentage [0..100] from normalized CTE [-1..1]."""
        safe_dt = max(dt, 1e-3)
        self._integral_cte = float(
            np.clip(
                self._integral_cte + cte * safe_dt,
                -self.cfg.integral_limit,
                self.cfg.integral_limit,
            )
        )
        derivative = (cte - self._prev_cte) / safe_dt if self._has_prev_cte else 0.0
        self._prev_cte = cte
        self._has_prev_cte = True

        delta = (
            self.cfg.kp * cte
            + self.cfg.ki * self._integral_cte
            + self.cfg.kd * derivative
        )
        return float(np.clip(50.0 + delta, 0.0, 100.0))

    def _compute_speed(self, wheel: float) -> float:
        """Reduce speed smoothly on sharper turns."""
        turn_ratio = abs(wheel - 50.0) / 50.0
        penalty = turn_ratio ** self.cfg.speed_curve_gamma
        speed = self.cfg.max_speed - (self.cfg.max_speed - self.cfg.min_speed) * penalty
        return float(np.clip(speed, self.cfg.min_speed, self.cfg.max_speed))

    def _render_overlay(
        self,
        frame: np.ndarray,
        orig_w: int,
        orig_h: int,
        line_params: Optional[tuple[float, float]],
        raw_bev_pts: list[tuple[float, float]],
        wheel: float,
        speed: float,
        confidence: float,
        track_lost: bool,
        dash_count: int,
    ) -> np.ndarray:
        """Draw magenta raw BEV detections, yellow centerline, and Wheel/Speed HUD."""
        out = frame.copy()
        bh = float(self.cfg.bev_height)

        # Raw detections projected back from BEV (Magenta) — ONLY shown when valid!
        if not track_lost:
            fpv_raw = self._project_bev_to_orig(raw_bev_pts, orig_w, orig_h)
            for px, py in fpv_raw:
                cv2.circle(out, (px, py), max(6, int(orig_w * 0.006)), (255, 0, 255), -1)
                cv2.circle(out, (px, py), max(10, int(orig_w * 0.010)), (255, 110, 255), 2)

        # Computed EMA centerline projected back from BEV (Yellow)
        if line_params is not None and not track_lost:
            slope, intercept = line_params
            bev_line_pts = [
                (slope * (bh - 1.0) + intercept, bh - 1.0),
                (slope * (bh * (1.0 - self.cfg.lookahead_from_bottom_ratio)) + intercept,
                 bh * (1.0 - self.cfg.lookahead_from_bottom_ratio)),
                (slope * 4.0 + intercept, 4.0),
            ]
            fpv_line = self._project_bev_to_orig(bev_line_pts, orig_w, orig_h)
            thickness = max(4, int(orig_w * 0.006))
            cv2.line(out, fpv_line[0], fpv_line[2], (0, 255, 255), thickness, cv2.LINE_AA)
            cv2.circle(out, fpv_line[1], max(6, thickness + 2), (0, 180, 255), -1)

        # Telemetry HUD
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.6, orig_w / 1400.0)
        text_thick = max(2, int(round(scale * 2)))

        box_w = int(orig_w * 0.24)
        box_h = int(orig_h * 0.14)
        x0 = int(orig_w * 0.50 - box_w * 0.5)
        y0 = int(orig_h * 0.80)

        overlay_bg = out.copy()
        cv2.rectangle(overlay_bg, (x0, y0), (x0 + box_w, y0 + box_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay_bg, 0.55, out, 0.45, 0, out)

        hud_color = (0, 255, 120) if not track_lost else (0, 120, 255)
        cv2.putText(
            out,
            f"Wheel: {int(round(wheel))}%",
            (x0 + 18, y0 + int(box_h * 0.40)),
            font,
            scale,
            hud_color,
            text_thick,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"Speed: {int(round(speed))}%",
            (x0 + 18, y0 + int(box_h * 0.78)),
            font,
            scale,
            hud_color,
            text_thick,
            cv2.LINE_AA,
        )

        status_text = (
            "TRACK LOST - RECOVERY"
            if track_lost
            else f"IPM+LAB | CONF: {confidence*100:.0f}% | DASHES: {dash_count}"
        )
        cv2.putText(
            out,
            status_text,
            (20, int(orig_h * 0.06)),
            font,
            scale * 0.65,
            (0, 80, 255) if track_lost else (0, 255, 255),
            max(1, text_thick - 1),
            cv2.LINE_AA,
        )

        return out


_DEFAULT_CONTROLLER = LaneController()


def process_frame(frame: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Stateless-style convenience wrapper returning (overlay_frame, wheel_int, speed_int)."""
    res = _DEFAULT_CONTROLLER.process_frame(frame, draw_overlay=True)
    return res.overlay_frame, int(round(res.wheel)), int(round(res.speed))
