"""Real-time FPV lane detection & Pure Pursuit control core (IPM + LAB + BEV).

Pipeline:
1. Inverse Perspective Mapping (IPM / Bird's-Eye View) with widened FOV
2. LAB color-space filtering + eroded primary asphalt corridor
3. Nearest-Neighbor BEV dash chaining (preserves curved S-bends & hairpins)
4. 2nd-degree polynomial fit x(y) = a*y^2 + b*y + c (deg=1 fallback for 2-3 pts)
   + Asphalt Center-of-Mass fallback before triggering strict RECOVERY
5. Pure Pursuit geometric steering + proactive curvature-based braking
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional

import cv2
import numpy as np


@dataclass
class VisionConfig:
    """Tunable parameters for IPM geometry, LAB filtering, chaining, and Pure Pursuit."""

    # --- 1. Processing & BEV Dimensions ---
    proc_width: int = 640
    proc_height: int = 360
    bev_width: int = 320
    bev_height: int = 240

    # --- 2. IPM Source Trapezoid (widened BEV margin for tight turns) ---
    ipm_top_y_ratio: float = 0.54
    ipm_bot_y_ratio: float = 0.96
    ipm_top_half_w_ratio: float = 0.24
    ipm_bot_half_w_ratio: float = 0.46
    bev_side_margin_px: int = 20

    # --- 3. LAB Color Space Thresholds & Dynamic Track Polarity ---
    track_polarity: str = "auto"  # "auto", "white_on_dark", or "black_on_white"
    lab_l_min: int = 115
    lab_l_contrast_delta: int = 26
    black_l_max: int = 110
    black_l_contrast_delta: int = 34
    white_road_l_min: int = 115
    lab_a_min: int = 115
    lab_a_max: int = 140
    lab_b_min: int = 115
    lab_b_max: int = 140

    # --- 4. BEV Dash Blob Filtering & Nearest-Neighbor Chaining ---
    min_bev_dash_area: int = 12
    max_bev_dash_area: int = 480
    max_bev_dash_dim: int = 55
    asphalt_erode_px: int = 13
    max_chain_dist_px: float = 95.0
    min_dash_count: int = 2
    min_asphalt_fallback_px: int = 220
    default_lane_half_width_px: float = 68.0
    edge_sample_min_y_ratio: float = 0.42
    edge_margin_px: int = 8

    # --- 5. Polynomial Fit & Temporal Smoothing (EMA) ---
    max_poly_curvature_a: float = 0.015
    poly_ema_alpha: float = 0.65
    target_x_ema_alpha: float = 0.72
    wheel_ema_alpha: float = 0.85

    # --- 6. Damped Pure Pursuit Controller & Curvature Braking ---
    wheelbase_m: float = 0.10
    max_steer_deg: float = 30.0
    bev_px_to_meters: float = 1.0 / 320.0
    lookahead_from_bottom_ratio: float = 0.52
    sharp_turn_lookahead_ratio: float = 0.28
    sharp_curvature_thresh: float = 0.0022
    steer_gain: float = 1.45
    kd_cte: float = 6.5
    steering_deadband_pct: float = 0.0

    min_speed: float = 34.0
    max_speed: float = 92.0
    curvature_deadzone_a: float = 0.0018
    curvature_brake_gain: float = 200.0
    speed_curve_gamma: float = 1.75
    recovery_speed: float = 28.0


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
    """Stateful non-linear BEV lane tracker and Pure Pursuit controller."""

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
            [cx - self.cfg.ipm_top_half_w_ratio * pw, top_y],
            [cx + self.cfg.ipm_top_half_w_ratio * pw, top_y],
            [cx + self.cfg.ipm_bot_half_w_ratio * pw, bot_y],
            [cx - self.cfg.ipm_bot_half_w_ratio * pw, bot_y],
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
        """Reset EMA filters and controller state between runs."""
        self._smooth_poly: Optional[tuple[float, float, float]] = None  # (a, b, c)
        self._smooth_target_x: Optional[float] = None
        self._smooth_la_ratio: float = self.cfg.lookahead_from_bottom_ratio
        self._smooth_wheel: float = 50.0
        self._last_cte: float = 0.0
        self._has_prev_cte: bool = False
        self._last_fallback: bool = False
        self._last_valid_wheel: float = 50.0
        self._detected_polarity: Optional[str] = None
        self._polarity_votes: list[str] = []
        self._lane_half_width_ema: float = self.cfg.default_lane_half_width_px

    def _resolve_polarity(self, bev_lab: np.ndarray) -> str:
        """Auto-detect white-on-dark vs black-on-white from initial valid BEV frames."""
        if self.cfg.track_polarity != "auto":
            return self.cfg.track_polarity
        if self._detected_polarity is not None:
            return self._detected_polarity

        L = bev_lab[:, :, 0]
        if float(np.std(L)) < 4.0:
            return "white_on_dark"

        bh, bw = L.shape
        roi_l = L[bh // 2:, bw // 5 : (4 * bw) // 5]
        vote = "black_on_white" if float(np.median(roi_l)) >= 122.0 else "white_on_dark"
        self._polarity_votes.append(vote)
        if len(self._polarity_votes) >= 3:
            bw_votes = self._polarity_votes.count("black_on_white")
            self._detected_polarity = (
                "black_on_white" if bw_votes > len(self._polarity_votes) // 2 else "white_on_dark"
            )
            return self._detected_polarity
        return vote

    def _compute_lookahead_ratio(self, curvature_a: float, using_fallback: bool) -> float:
        """Smoothly blend lookahead ratio by curvature to prevent 1-frame target jumps."""
        if using_fallback:
            raw_ratio = self.cfg.sharp_turn_lookahead_ratio
        else:
            low_a = self.cfg.sharp_curvature_thresh * 0.65
            high_a = self.cfg.sharp_curvature_thresh * 1.45
            t = float(np.clip((abs(curvature_a) - low_a) / max(high_a - low_a, 1e-6), 0.0, 1.0))
            raw_ratio = (
                self.cfg.lookahead_from_bottom_ratio * (1.0 - t)
                + self.cfg.sharp_turn_lookahead_ratio * t
            )
        self._smooth_la_ratio = 0.25 * raw_ratio + 0.75 * self._smooth_la_ratio
        return self._smooth_la_ratio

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

        # 2. LAB Filtering & Primary Road Corridor (+ pre-erosion corridor for edges)
        bev_lab = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)
        bev_mask, asphalt_corridor, raw_corridor = self._lab_masks(bev_lab)

        # 3. Nearest-Neighbor Chaining + Corridor Edge Extraction (Sensor Fusion)
        edge_center_pts, edge_vis_pts, row_bounds = self._extract_corridor_edges(raw_corridor)
        chained_pts = self._chain_bev_dashes(bev_mask, asphalt_corridor)
        if len(chained_pts) >= 3 and row_bounds:
            chained_pts = self._filter_dashes_by_edges(chained_pts, row_bounds)
        dash_count = len(chained_pts)

        using_asphalt_fallback = False
        edge_blend_x: Optional[float] = None
        if dash_count >= 2:
            track_lost = False
            confidence = min(1.0, dash_count / 4.0)
            xs_px = np.array([p[0] for p in chained_pts], dtype=np.float64)
            ys_px = np.array([p[1] for p in chained_pts], dtype=np.float64)
            poly_coeffs = self._fit_and_smooth_bev_poly(xs_px, ys_px)
        elif dash_count == 1 and len(edge_center_pts) >= 2:
            track_lost = False
            using_asphalt_fallback = True
            confidence = 0.60
            ex = np.array([p[0] for p in edge_center_pts], dtype=np.float64)
            ey = np.array([p[1] for p in edge_center_pts], dtype=np.float64)
            poly_coeffs = self._fit_and_smooth_bev_poly(ex, ey)
            edge_blend_x = chained_pts[0][0]
        elif len(edge_center_pts) >= 2:
            track_lost = False
            using_asphalt_fallback = True
            confidence = 0.45
            ex = np.array([p[0] for p in edge_center_pts], dtype=np.float64)
            ey = np.array([p[1] for p in edge_center_pts], dtype=np.float64)
            poly_coeffs = self._fit_and_smooth_bev_poly(ex, ey)
        else:
            # Asphalt Center-of-Mass fallback before going blind
            asphalt_center_x = self._asphalt_mass_center(asphalt_corridor)
            if asphalt_center_x is not None:
                track_lost = False
                using_asphalt_fallback = True
                confidence = 0.25
                poly_coeffs = (0.0, 0.0, asphalt_center_x)
                self._smooth_poly = poly_coeffs
            else:
                track_lost = True
                confidence = 0.0
                poly_coeffs = self._smooth_poly

        # 4. Pure Pursuit Geometric Steering & Proactive Curvature Braking
        if track_lost or poly_coeffs is None:
            cte = self._last_cte
            self._has_prev_cte = False
            raw_wheel = self._last_valid_wheel
            speed = self.cfg.recovery_speed
        else:
            a, b, c = poly_coeffs
            la_ratio = self._compute_lookahead_ratio(a, using_asphalt_fallback)
            la_y = bh * (1.0 - la_ratio)
            raw_target_x = a * (la_y ** 2) + b * la_y + c
            if edge_blend_x is not None:
                raw_target_x = 0.55 * raw_target_x + 0.45 * edge_blend_x

            # Stabilize target X directly so deg=1/deg=2 transitions never jerk steering
            if self._smooth_target_x is None:
                self._smooth_target_x = raw_target_x
            else:
                tx_alpha = self.cfg.target_x_ema_alpha
                self._smooth_target_x = tx_alpha * raw_target_x + (1.0 - tx_alpha) * self._smooth_target_x
            target_x = self._smooth_target_x

            if using_asphalt_fallback != self._last_fallback:
                self._has_prev_cte = False
            self._last_fallback = using_asphalt_fallback

            bev_center_x = bw * 0.5
            cte = float(np.clip((target_x - bev_center_x) / bev_center_x, -1.0, 1.0))
            d_cte = (cte - self._last_cte) / max(dt, 1e-3) if self._has_prev_cte else 0.0
            self._last_cte = cte
            self._has_prev_cte = True

            pp_wheel = self._compute_pure_pursuit_wheel(target_x, la_y)
            d_term = float(np.clip(self.cfg.kd_cte * d_cte, -14.0, 14.0))
            raw_wheel = float(np.clip(pp_wheel + d_term, 0.0, 100.0))
            self._last_valid_wheel = raw_wheel
            speed = self._compute_speed(raw_wheel, curvature_a=a, fallback=using_asphalt_fallback)

        alpha_w = self.cfg.wheel_ema_alpha
        self._smooth_wheel = alpha_w * raw_wheel + (1.0 - alpha_w) * self._smooth_wheel
        wheel = float(np.clip(self._smooth_wheel, 0.0, 100.0))
        speed = float(np.clip(speed, 0.0, 100.0))

        # 5. Back-project detections & curved centerline to original FPV frame
        if draw_overlay:
            overlay = self._render_overlay(
                frame=frame,
                orig_w=orig_w,
                orig_h=orig_h,
                poly_coeffs=poly_coeffs,
                raw_bev_pts=chained_pts,
                wheel=wheel,
                speed=speed,
                confidence=confidence,
                track_lost=track_lost,
                dash_count=dash_count,
                using_fallback=using_asphalt_fallback,
                edge_bev_pts=edge_vis_pts,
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

    @staticmethod
    def _select_anchor_component(
        binary_mask: np.ndarray, anchor_x_range: tuple[float, float] = (0.15, 0.85)
    ) -> np.ndarray:
        """Keep only the connected component overlapping the bottom-center road anchor."""
        bh, bw = binary_mask.shape
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, 8)
        if num_labels <= 1:
            return binary_mask

        ax0 = int(bw * anchor_x_range[0])
        ax1 = int(bw * anchor_x_range[1])
        anchor = labels[int(bh * 0.65):, ax0:ax1]
        best_lid, best_score = 0, 0
        for lid in range(1, num_labels):
            area = int(stats[lid, cv2.CC_STAT_AREA])
            if area < 500:
                continue
            overlap = int(np.count_nonzero(anchor == lid))
            score = overlap * 10 + area
            if overlap > 0 and score > best_score:
                best_score, best_lid = score, lid
        if best_lid > 0:
            return np.where(labels == best_lid, np.uint8(255), np.uint8(0))
        return np.zeros_like(binary_mask)

    def _lab_masks(self, bev_lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (dash_mask, eroded_corridor, raw_corridor) in BEV."""
        L, A, B = cv2.split(bev_lab)

        # Reject completely blank / covered-lens frames
        if float(np.std(L)) < 4.0:
            empty = np.zeros_like(L)
            return empty, empty, empty

        polarity = self._resolve_polarity(bev_lab)
        l_median = float(np.median(L))
        neutral_a = (A >= self.cfg.lab_a_min) & (A <= self.cfg.lab_a_max)
        neutral_b = (B >= self.cfg.lab_b_min) & (B <= self.cfg.lab_b_max)

        if polarity == "black_on_white":
            l_black_thresh = min(
                self.cfg.black_l_max, max(35, int(l_median - self.cfg.black_l_contrast_delta))
            )
            dash_mask = np.where((L <= l_black_thresh) & neutral_a & neutral_b, np.uint8(255), np.uint8(0))
            dash_mask = cv2.morphologyEx(dash_mask, cv2.MORPH_OPEN, self._open_kernel)

            # Continuous black boundary lines act as walls separating adjacent lanes
            l_white_thresh = max(self.cfg.white_road_l_min, int(l_median - 22))
            walls = cv2.dilate(dash_mask, self._open_kernel)
            white_raw = np.where(
                (L >= l_white_thresh) & neutral_a & neutral_b & (walls == 0),
                np.uint8(255),
                np.uint8(0),
            )
            corridor_raw = self._select_anchor_component(white_raw, anchor_x_range=(0.25, 0.75))
            corridor_raw = cv2.morphologyEx(corridor_raw, cv2.MORPH_CLOSE, self._asphalt_close_kernel)
            corridor = cv2.erode(corridor_raw, self._asphalt_erode_kernel)
            return dash_mask, corridor, corridor_raw

        l_thresh = min(210, max(self.cfg.lab_l_min, int(l_median + self.cfg.lab_l_contrast_delta)))
        white_mask = np.where((L >= l_thresh) & neutral_a & neutral_b, np.uint8(255), np.uint8(0))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self._open_kernel)

        dark_l = L < max(95, int(l_median + 15))
        asphalt_raw = np.where(dark_l & neutral_a & neutral_b, np.uint8(255), np.uint8(0))
        asphalt_closed = cv2.morphologyEx(asphalt_raw, cv2.MORPH_CLOSE, self._asphalt_close_kernel)
        corridor_raw = self._select_anchor_component(asphalt_closed, anchor_x_range=(0.15, 0.85))
        corridor = cv2.erode(corridor_raw, self._asphalt_erode_kernel)
        return white_mask, corridor, corridor_raw

    def _extract_corridor_edges(
        self, raw_corridor: np.ndarray
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[tuple[int, int, int]]]:
        """Sample left/right road edges from the primary corridor in the closer BEV zone."""
        bh, bw = raw_corridor.shape
        y_start = int(bh * 0.94)
        y_end = int(bh * self.cfg.edge_sample_min_y_ratio)
        rows = np.linspace(y_start, y_end, 12, dtype=np.int32)
        margin = self.cfg.edge_margin_px

        center_pts: list[tuple[float, float]] = []
        vis_pts: list[tuple[float, float]] = []
        row_bounds: list[tuple[int, int, int]] = []

        for y in rows:
            xs = np.flatnonzero(raw_corridor[y, :] > 0)
            if len(xs) < 18:
                continue
            xl, xr = int(xs[0]), int(xs[-1])
            left_ok = xl > margin
            right_ok = xr < (bw - 1 - margin)

            if left_ok:
                vis_pts.append((float(xl), float(y)))
            if right_ok:
                vis_pts.append((float(xr), float(y)))

            if left_ok and right_ok:
                half_w = 0.5 * (xr - xl)
                if 35.0 <= half_w <= 115.0:
                    self._lane_half_width_ema = 0.15 * half_w + 0.85 * self._lane_half_width_ema
                    center_pts.append((0.5 * (xl + xr), float(y)))
                    row_bounds.append((int(y), xl, xr))
            elif left_ok and y >= int(bh * 0.50):
                center_pts.append((float(xl) + self._lane_half_width_ema, float(y)))
            elif right_ok and y >= int(bh * 0.50):
                center_pts.append((float(xr) - self._lane_half_width_ema, float(y)))

        return center_pts, vis_pts, row_bounds

    @staticmethod
    def _filter_dashes_by_edges(
        chained_pts: list[tuple[float, float]],
        row_bounds: list[tuple[int, int, int]],
    ) -> list[tuple[float, float]]:
        """Drop any chained dash point that drifts onto or outside the road edges."""
        filtered: list[tuple[float, float]] = []
        for dx, dy in chained_pts:
            nearest = min(row_bounds, key=lambda b: abs(b[0] - dy))
            if abs(nearest[0] - dy) <= 22:
                _, xl, xr = nearest
                if dx < xl + 6.0 or dx > xr - 6.0:
                    continue
            filtered.append((dx, dy))
        return filtered if len(filtered) >= 2 else chained_pts

    def _chain_bev_dashes(
        self, bev_mask: np.ndarray, asphalt_corridor: np.ndarray
    ) -> list[tuple[float, float]]:
        """Chain dash blobs upwards via Nearest-Neighbor to preserve hairpin curves."""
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

        if not candidates:
            return []

        # Start at the lowest Y blob (closest to car), preferring closer to center
        half_bw = bw * 0.5
        start_idx = max(
            range(len(candidates)),
            key=lambda i: candidates[i][1] - 0.35 * abs(candidates[i][0] - half_bw),
        )
        chain: list[tuple[float, float]] = [candidates[start_idx]]
        visited = {start_idx}

        curr_x, curr_y = candidates[start_idx]
        max_d2 = self.cfg.max_chain_dist_px ** 2

        while True:
            best_next = -1
            best_d2 = max_d2
            for i, (cx, cy) in enumerate(candidates):
                if i in visited:
                    continue
                # Chain upwards (allowing slight sideways/horizontal motion in hairpins)
                if cy >= curr_y + 10.0:
                    continue
                d2 = (cx - curr_x) ** 2 + (cy - curr_y) ** 2
                if d2 <= best_d2:
                    best_d2 = d2
                    best_next = i
            if best_next == -1:
                break
            visited.add(best_next)
            curr_x, curr_y = candidates[best_next]
            chain.append((curr_x, curr_y))

        return chain

    def _asphalt_mass_center(self, asphalt_corridor: np.ndarray) -> Optional[float]:
        """Fallback: compute geometric X-center of asphalt in bottom half of BEV."""
        bh, _ = asphalt_corridor.shape
        bottom_half = asphalt_corridor[bh // 2:, :]
        _, xs = np.where(bottom_half > 0)
        if len(xs) < self.cfg.min_asphalt_fallback_px:
            return None
        return float(np.mean(xs))

    def _fit_and_smooth_bev_poly(
        self, xs: np.ndarray, ys: np.ndarray
    ) -> Optional[tuple[float, float, float]]:
        """Fit deg=2 parabola (>=4 pts) or deg=1 line (2-3 pts) in BEV + EMA."""
        if len(xs) < 2:
            return self._smooth_poly

        y_span = float(np.max(ys) - np.min(ys))
        if len(xs) >= 4 and y_span >= 35.0:
            a, b, c = np.polyfit(ys, xs, deg=2)
            a = float(np.clip(a, -self.cfg.max_poly_curvature_a, self.cfg.max_poly_curvature_a))
            # Anti-bulge guard: if the parabola's vertex bulges far outside the
            # actual detected dashes' X-range (e.g. 90-deg turn entry), fall back to deg=1.
            ys_chk = np.linspace(float(np.min(ys)), float(np.max(ys)), 10)
            xs_chk = a * (ys_chk ** 2) + b * ys_chk + c
            if np.min(xs_chk) < float(np.min(xs)) - 14.0 or np.max(xs_chk) > float(np.max(xs)) + 14.0:
                b_lin, c_lin = np.polyfit(ys, xs, deg=1)
                coeffs = (0.0, float(b_lin), float(c_lin))
            else:
                coeffs = (a, float(b), float(c))
        else:
            b, c = np.polyfit(ys, xs, deg=1)
            coeffs = (0.0, float(b), float(c))

        if self._smooth_poly is None:
            self._smooth_poly = coeffs
        else:
            alpha = self.cfg.poly_ema_alpha
            pa, pb, pc = self._smooth_poly
            self._smooth_poly = (
                alpha * coeffs[0] + (1.0 - alpha) * pa,
                alpha * coeffs[1] + (1.0 - alpha) * pb,
                alpha * coeffs[2] + (1.0 - alpha) * pc,
            )

        return self._smooth_poly

    def _compute_pure_pursuit_wheel(self, target_x_bev: float, target_y_bev: float) -> float:
        """Compute steering percentage [0..100] using Pure Pursuit geometry."""
        bw = float(self.cfg.bev_width)
        bh = float(self.cfg.bev_height)
        scale = self.cfg.bev_px_to_meters

        # Vehicle coordinates: origin at bottom-center of BEV, +Y forward, +X right
        x_v = (target_x_bev - bw * 0.5) * scale
        y_v = max(0.12, (bh - target_y_bev) * scale)
        l_d_sq = max(0.04, x_v * x_v + y_v * y_v)

        delta_rad = math.atan((2.0 * self.cfg.wheelbase_m * x_v) / l_d_sq)
        max_rad = math.radians(self.cfg.max_steer_deg)
        steer_norm = (delta_rad / max_rad) * self.cfg.steer_gain
        wheel = float(np.clip(50.0 + steer_norm * 50.0, 0.0, 100.0))
        if abs(wheel - 50.0) < self.cfg.steering_deadband_pct:
            return 50.0
        return wheel

    def _compute_speed(
        self, wheel: float, curvature_a: float = 0.0, fallback: bool = False
    ) -> float:
        """Proactively brake only when curvature |a| exceeds mild-curve deadzone."""
        if fallback:
            return self.cfg.min_speed

        turn_ratio = abs(wheel - 50.0) / 50.0
        excess_a = max(0.0, abs(curvature_a) - self.cfg.curvature_deadzone_a)
        curv_penalty = min(1.0, excess_a * self.cfg.curvature_brake_gain)
        combined = max(turn_ratio ** self.cfg.speed_curve_gamma, curv_penalty)
        speed = self.cfg.max_speed - (self.cfg.max_speed - self.cfg.min_speed) * combined
        return float(np.clip(speed, self.cfg.min_speed, self.cfg.max_speed))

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

    def _render_overlay(
        self,
        frame: np.ndarray,
        orig_w: int,
        orig_h: int,
        poly_coeffs: Optional[tuple[float, float, float]],
        raw_bev_pts: list[tuple[float, float]],
        wheel: float,
        speed: float,
        confidence: float,
        track_lost: bool,
        dash_count: int,
        using_fallback: bool,
        edge_bev_pts: Optional[list[tuple[float, float]]] = None,
    ) -> np.ndarray:
        """Draw road-edge markers, magenta dashes, curved yellow centerline, and HUD."""
        out = frame.copy()
        bh = float(self.cfg.bev_height)

        if not track_lost and edge_bev_pts:
            fpv_edges = self._project_bev_to_orig(edge_bev_pts, orig_w, orig_h)
            for px, py in fpv_edges:
                cv2.circle(out, (px, py), max(3, int(orig_w * 0.003)), (255, 220, 0), -1)

        if not track_lost and raw_bev_pts:
            fpv_raw = self._project_bev_to_orig(raw_bev_pts, orig_w, orig_h)
            for px, py in fpv_raw:
                cv2.circle(out, (px, py), max(6, int(orig_w * 0.006)), (255, 0, 255), -1)
                cv2.circle(out, (px, py), max(10, int(orig_w * 0.010)), (255, 110, 255), 2)

        if poly_coeffs is not None and not track_lost:
            a, b, c = poly_coeffs
            ys = np.linspace(bh - 1.0, 4.0, 25)
            bev_curve = [(float(a * (y ** 2) + b * y + c), float(y)) for y in ys]
            fpv_curve = self._project_bev_to_orig(bev_curve, orig_w, orig_h)

            thickness = max(4, int(orig_w * 0.006))
            curve_np = np.array(fpv_curve, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [curve_np], isClosed=False, color=(0, 255, 255), thickness=thickness)

            la_ratio = self._smooth_la_ratio
            la_y = bh * (1.0 - la_ratio)
            la_x = a * (la_y ** 2) + b * la_y + c
            la_fpv = self._project_bev_to_orig([(la_x, la_y)], orig_w, orig_h)[0]
            cv2.circle(out, la_fpv, max(6, thickness + 2), (0, 180, 255), -1)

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

        if track_lost:
            status_text = "TRACK LOST - RECOVERY"
            status_color = (0, 80, 255)
        elif using_fallback:
            status_text = "ASPHALT FALLBACK"
            status_color = (0, 180, 255)
        else:
            status_text = f"PURE PURSUIT | CONF: {confidence*100:.0f}% | DASHES: {dash_count}"
            status_color = (0, 255, 255)

        cv2.putText(
            out,
            status_text,
            (20, int(orig_h * 0.06)),
            font,
            scale * 0.60,
            status_color,
            max(1, text_thick - 1),
            cv2.LINE_AA,
        )

        return out


_DEFAULT_CONTROLLER = LaneController()


def process_frame(frame: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Stateless-style convenience wrapper returning (overlay_frame, wheel_int, speed_int)."""
    res = _DEFAULT_CONTROLLER.process_frame(frame, draw_overlay=True)
    return res.overlay_frame, int(round(res.wheel)), int(round(res.speed))
