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

    # --- 2. IPM Source Trapezoid (below mat horizon; bottom trimmed for purple LED) ---
    ipm_top_y_ratio: float = 0.58
    ipm_bot_y_ratio: float = 0.90
    ipm_top_half_w_ratio: float = 0.23
    ipm_bot_half_w_ratio: float = 0.46
    bev_side_margin_px: int = 20

    # --- 3. LAB Color Space Thresholds & Dynamic Track Polarity ---
    track_polarity: str = "auto"  # "auto", "white_on_dark", or "black_on_white"
    lab_l_min: int = 115
    lab_l_contrast_delta: int = 26
    black_l_max: int = 110
    black_l_contrast_delta: int = 34
    blackhat_thresh: int = 18
    white_road_l_min: int = 110
    lab_a_min: int = 110
    lab_a_max: int = 146
    lab_b_min: int = 110
    lab_b_max: int = 148

    # --- 4. BEV Dash Blob Filtering & Nearest-Neighbor Chaining ---
    min_bev_dash_area: int = 6
    max_bev_dash_area: int = 600
    max_bev_dash_dim: int = 72
    bw_max_dash_area: int = 420
    bw_max_dash_dim: int = 46
    asphalt_erode_px: int = 13
    min_chain_step_px: float = 12.0
    max_chain_dist_px: float = 115.0
    min_dash_count: int = 2
    min_asphalt_fallback_px: int = 220
    default_lane_half_width_px: float = 68.0
    edge_sample_min_y_ratio: float = 0.06
    edge_margin_px: int = 8
    edge_max_row_jump_px: float = 34.0
    edge_temporal_band_px: float = 28.0
    edge_poly_ema_alpha: float = 0.45
    edge_reacquire_patience: int = 3
    edge_swap_guard_px: float = 32.0
    dash_inner_band_ratio: float = 0.17

    # --- 5. Polynomial Fit & Temporal Smoothing (EMA) ---
    max_poly_curvature_a: float = 0.015
    poly_ema_alpha: float = 0.65
    target_x_ema_alpha: float = 0.72
    target_x_max_jump_px: float = 90.0
    wheel_ema_alpha: float = 0.68
    max_wheel_step_pct: float = 22.0
    d_cte_ema_alpha: float = 0.40

    # --- 6. Damped Pure Pursuit Controller & Curvature Braking ---
    wheelbase_m: float = 0.10
    max_steer_deg: float = 19.0
    bev_px_to_meters: float = 1.0 / 320.0
    camera_blind_spot_m: float = 0.14
    straight_lookahead_ratio: float = 0.56
    lookahead_from_bottom_ratio: float = 0.45
    sharp_turn_lookahead_ratio: float = 0.34
    sharp_curvature_thresh: float = 0.0022
    far_lookahead_ratio: float = 0.80
    edge_lane_conf_thresh: float = 0.70
    steer_gain: float = 1.28
    kd_cte: float = 6.5
    near_centering_gain: float = 0.08
    near_centering_max_pct: float = 8.0
    steering_deadband_pct: float = 2.5

    min_speed: float = 45.0
    max_speed: float = 95.0
    curvature_deadzone_a: float = 0.0018
    curvature_brake_gain: float = 200.0
    far_offset_deadzone_px: float = 14.0
    far_offset_brake_gain: float = 0.018
    speed_curve_gamma: float = 1.35
    recovery_speed: float = 28.0

    # --- 7. Virtual Bumper & Anti-Chord-Cutting (injected after D-term) ---
    bumper_margin_pct: float = 0.56
    max_bumper_steer_pct: float = 26.0
    bumper_exponential_k: float = 2.2
    bumper_min_edge_conf: float = 0.45
    apex_outer_shift_ratio: float = 0.14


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
        self._blackhat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._border_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._wall_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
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
        self._target_jump_strikes: int = 0
        self._smooth_la_ratio: float = self.cfg.lookahead_from_bottom_ratio
        self._smooth_wheel: float = 50.0
        self._last_cte: float = 0.0
        self._smooth_d_cte: float = 0.0
        self._has_prev_cte: bool = False
        self._last_fallback: bool = False
        self._last_valid_wheel: float = 50.0
        self._detected_polarity: Optional[str] = None
        self._active_polarity: str = "white_on_dark"
        self._polarity_votes: list[str] = []
        self._lane_half_width_ema: float = self.cfg.default_lane_half_width_px
        self._smooth_left_poly: Optional[tuple[float, float, float]] = None
        self._smooth_right_poly: Optional[tuple[float, float, float]] = None
        self._left_missed: int = 0
        self._right_missed: int = 0
        self._last_left_y_span: Optional[tuple[float, float]] = None
        self._last_right_y_span: Optional[tuple[float, float]] = None
        self._prev_corridor_center_x: Optional[float] = None
        self._corridor_jump_strikes: int = 0
        self._corridor_jump_dir: int = 0
        self._fallback_lock_frames: int = 0
        self._last_overlay_ctx: Optional[dict] = None

    def _resolve_polarity(self, bev_lab: np.ndarray) -> str:
        """Auto-detect white-on-dark vs black-on-white continuously with hysteresis.

        Uses a rolling 15-frame vote window instead of a permanent 3-frame lock so
        picking up the car or aiming at a dark background at startup never locks
        the rest of the run into the wrong polarity.
        """
        if self.cfg.track_polarity != "auto":
            return self.cfg.track_polarity

        L = bev_lab[:, :, 0]
        if float(np.std(L)) < 4.0:
            return self._detected_polarity or "white_on_dark"

        bh, bw = L.shape
        roi_l = L[bh // 2:, bw // 5 : (4 * bw) // 5]
        med_l = float(np.median(roi_l))

        # Hysteresis thresholds prevent flickering near mid-gray transitions
        if self._detected_polarity == "black_on_white":
            vote = "white_on_dark" if med_l <= 110.0 else "black_on_white"
        elif self._detected_polarity == "white_on_dark":
            vote = "black_on_white" if med_l >= 126.0 else "white_on_dark"
        else:
            vote = "black_on_white" if med_l >= 122.0 else "white_on_dark"

        self._polarity_votes.append(vote)
        if len(self._polarity_votes) > 15:
            self._polarity_votes.pop(0)

        if self._detected_polarity is None:
            if len(self._polarity_votes) >= 3:
                bw_votes = self._polarity_votes.count("black_on_white")
                self._detected_polarity = (
                    "black_on_white" if bw_votes > len(self._polarity_votes) // 2 else "white_on_dark"
                )
                return self._detected_polarity
            return vote

        # Switch polarity cleanly if the opposite polarity dominates the rolling window
        opp = "black_on_white" if self._detected_polarity == "white_on_dark" else "white_on_dark"
        if len(self._polarity_votes) >= 10 and self._polarity_votes.count(opp) >= 10:
            self._detected_polarity = opp
            self._smooth_left_poly = None
            self._smooth_right_poly = None
            self._smooth_poly = None
            self._last_left_y_span = None
            self._last_right_y_span = None
            self._prev_corridor_center_x = None
            self._smooth_target_x = None
            self._target_jump_strikes = 0
            self._corridor_jump_strikes = 0
            self._corridor_jump_dir = 0
            self._left_missed = 0
            self._right_missed = 0
            self._has_prev_cte = False
            self._smooth_d_cte = 0.0
            self._fallback_lock_frames = 0

        return self._detected_polarity

    def _compute_lookahead_ratio(
        self, curvature_a: float, using_fallback: bool, far_dx: float = 999.0
    ) -> float:
        """Smoothly blend lookahead: longer on fast straights (anti-zigzag), shorter in sharp turns."""
        if using_fallback:
            raw_ratio = self.cfg.sharp_turn_lookahead_ratio
        elif (
            abs(curvature_a) < self.cfg.curvature_deadzone_a
            and far_dx < self.cfg.far_offset_deadzone_px
        ):
            raw_ratio = self.cfg.straight_lookahead_ratio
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

        # 1. Resize (skip if already proc_width x proc_height) & Warp to Bird's-Eye View (IPM)
        small = (
            frame
            if (orig_w == pw and orig_h == ph)
            else cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        )
        bev = cv2.warpPerspective(small, self._M, (bw, bh), flags=cv2.INTER_LINEAR)

        # 2. LAB Filtering & Primary Road Corridor (+ walls mask for black_on_white raycast)
        bev_lab = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)
        bev_mask, asphalt_corridor, raw_corridor, walls_mask = self._lab_masks(bev_lab)

        # 3. Continuous Spatial/Temporal Edge Tracking + Bidirectional Dash Fusion
        (
            edge_center_pts,
            left_curve_bev,
            right_curve_bev,
            edge_conf,
            road_min_y,
        ) = self._extract_corridor_edges(raw_corridor, walls_mask=walls_mask)

        if edge_conf >= 0.65:
            # Strong borders: strictly gate pink dashes to the central inner band of the road
            chained_pts = self._chain_bev_dashes(
                bev_mask,
                asphalt_corridor,
                left_poly=self._smooth_left_poly,
                right_poly=self._smooth_right_poly,
                strict_inner_band=True,
                road_min_y=road_min_y,
            )
            dash_conf = self._compute_dash_confidence(chained_pts)
        else:
            # Weak or single-sided borders: first inspect unconstrained dashes to see if dashes are strong
            raw_chain = self._chain_bev_dashes(bev_mask, asphalt_corridor)
            dash_conf = self._compute_dash_confidence(raw_chain)
            if dash_conf >= 0.70:
                # Strong dashes validate/reject conflicting borders (prevents parallel-lane lock)
                left_curve_bev, right_curve_bev, edge_center_pts, edge_conf = (
                    self._validate_edges_with_dashes(
                        raw_chain, left_curve_bev, right_curve_bev, edge_center_pts, edge_conf
                    )
                )
                surviving_ys = [p[1] for p in left_curve_bev] + [p[1] for p in right_curve_bev]
                road_min_y = min(surviving_ys) if surviving_ys else None
                chained_pts = self._chain_bev_dashes(
                    bev_mask,
                    asphalt_corridor,
                    left_poly=self._smooth_left_poly,
                    right_poly=self._smooth_right_poly,
                    strict_inner_band=False,
                    road_min_y=road_min_y,
                )
                dash_conf = self._compute_dash_confidence(chained_pts)
            else:
                chained_pts = self._chain_bev_dashes(
                    bev_mask,
                    asphalt_corridor,
                    left_poly=self._smooth_left_poly,
                    right_poly=self._smooth_right_poly,
                    strict_inner_band=False,
                    road_min_y=road_min_y,
                )
                dash_conf = self._compute_dash_confidence(chained_pts)

        dash_count = len(chained_pts)

        # Phase 1: Treat high-confidence corridor edges as a full valid lane (no speed penalty)
        using_edge_lane = edge_conf >= self.cfg.edge_lane_conf_thresh
        using_weak_fallback = (dash_count < 2) and not using_edge_lane

        using_asphalt_fallback = False
        edge_blend_x: Optional[float] = None
        if dash_count >= 2:
            track_lost = False
            confidence = max(min(1.0, dash_count / 4.0), edge_conf * 0.85)
            if edge_conf >= 0.75 and dash_conf < 0.55 and len(edge_center_pts) >= 3:
                # Strong borders + weak/noisy dashes -> fuse edge centers with dashes
                fused_pts = list(chained_pts) + list(edge_center_pts)
                xs_px = np.array([p[0] for p in fused_pts], dtype=np.float64)
                ys_px = np.array([p[1] for p in fused_pts], dtype=np.float64)
            else:
                xs_px = np.array([p[0] for p in chained_pts], dtype=np.float64)
                ys_px = np.array([p[1] for p in chained_pts], dtype=np.float64)
            poly_coeffs = self._fit_and_smooth_bev_poly(xs_px, ys_px)
        elif dash_count == 1 and len(edge_center_pts) >= 2:
            track_lost = False
            using_asphalt_fallback = using_weak_fallback
            confidence = max(0.60, edge_conf * 0.80)
            ex = np.array([p[0] for p in edge_center_pts], dtype=np.float64)
            ey = np.array([p[1] for p in edge_center_pts], dtype=np.float64)
            poly_coeffs = self._fit_and_smooth_bev_poly(ex, ey)
            edge_blend_x = chained_pts[0][0]
        elif len(edge_center_pts) >= 2:
            track_lost = False
            using_asphalt_fallback = using_weak_fallback
            confidence = max(0.45, edge_conf * 0.75)
            ex = np.array([p[0] for p in edge_center_pts], dtype=np.float64)
            ey = np.array([p[1] for p in edge_center_pts], dtype=np.float64)
            poly_coeffs = self._fit_and_smooth_bev_poly(ex, ey)
        else:
            # Asphalt Center-of-Mass fallback before going blind
            asphalt_center_x = self._asphalt_mass_center(asphalt_corridor)
            if asphalt_center_x is not None:
                # Guard: during a sharp turn, never let a low-confidence fallback jump
                # across the outer border onto the bright floor on the opposite side.
                last_turn = self._last_valid_wheel - 50.0
                if (
                    abs(last_turn) >= 20.0
                    and (asphalt_center_x - bw * 0.5) * last_turn < 0.0
                ):
                    if self._prev_corridor_center_x is not None:
                        asphalt_center_x = self._prev_corridor_center_x
                    else:
                        asphalt_center_x = bw * (0.25 if last_turn < 0.0 else 0.75)
                track_lost = False
                using_asphalt_fallback = True
                confidence = 0.25
                poly_coeffs = (0.0, 0.0, asphalt_center_x)
                self._smooth_poly = poly_coeffs
            else:
                track_lost = True
                confidence = 0.0
                poly_coeffs = self._smooth_poly

        # 4. Pure Pursuit Geometric Steering (Near) & Dual-Lookahead Early Braking (Far)
        near_target_bev: Optional[tuple[float, float]] = None
        far_target_bev: Optional[tuple[float, float]] = None
        if track_lost or poly_coeffs is None:
            cte = self._last_cte
            self._has_prev_cte = False
            self._smooth_d_cte = 0.0
            self._fallback_lock_frames += 1
            last_turn = self._last_valid_wheel - 50.0
            if abs(last_turn) >= 15.0 and self._fallback_lock_frames <= 22:
                raw_wheel = 0.0 if last_turn < 0.0 else 100.0
            else:
                raw_wheel = self._last_valid_wheel
            speed = self.cfg.recovery_speed
        else:
            a, b, c = poly_coeffs
            # Estimate far point first so straightaway lookahead can adapt smoothly
            raw_y_far = float(int(bh * (1.0 - self.cfg.far_lookahead_ratio)))
            y_far_pre = max(raw_y_far, float(road_min_y)) if road_min_y is not None else raw_y_far
            y_far_pre = float(np.clip(y_far_pre, 0.0, bh * 0.65))
            x_far_pre = self._eval_poly(poly_coeffs, y_far_pre)
            est_near_x = self._eval_poly(poly_coeffs, bh * (1.0 - self._smooth_la_ratio))

            la_ratio = self._compute_lookahead_ratio(
                a, using_asphalt_fallback, far_dx=abs(x_far_pre - est_near_x)
            )
            la_y = bh * (1.0 - la_ratio)
            raw_target_x = a * (la_y ** 2) + b * la_y + c
            if edge_blend_x is not None:
                raw_target_x = 0.55 * raw_target_x + 0.45 * edge_blend_x

            # Anti-Chord-Cutting: outward shift (<=10px) in sharp turns, NEVER inverting
            # target_x across image center to the opposite side of the upcoming turn.
            if not using_asphalt_fallback and edge_conf >= self.cfg.bumper_min_edge_conf:
                far_dx_signed = x_far_pre - raw_target_x
                if abs(far_dx_signed) > 18.0:
                    turn_strength = min(1.0, (abs(far_dx_signed) - 18.0) / 50.0)
                    max_shift = min(10.0, self._lane_half_width_ema * self.cfg.apex_outer_shift_ratio)
                    shifted_x = raw_target_x - math.copysign(turn_strength * max_shift, far_dx_signed)
                    if (shifted_x - bw * 0.5) * far_dx_signed >= 0.0:
                        raw_target_x = shifted_x
                    elif (raw_target_x - bw * 0.5) * far_dx_signed >= 0.0:
                        raw_target_x = bw * 0.5

            # Temporal jump guard: reject sudden opposite-side target flips (e.g. 2 outlier dots)
            bev_center_x = bw * 0.5
            if self._smooth_target_x is None:
                self._smooth_target_x = raw_target_x
                self._target_jump_strikes = 0
            else:
                cross_flip = (raw_target_x - bev_center_x) * (self._smooth_target_x - bev_center_x) < 0.0
                if (
                    cross_flip
                    and abs(raw_target_x - self._smooth_target_x) > self.cfg.target_x_max_jump_px
                    and self._target_jump_strikes < 3
                ):
                    self._target_jump_strikes += 1
                else:
                    self._target_jump_strikes = 0
                    tx_alpha = self.cfg.target_x_ema_alpha
                    self._smooth_target_x = tx_alpha * raw_target_x + (1.0 - tx_alpha) * self._smooth_target_x
            target_x = self._smooth_target_x
            near_target_bev = (target_x, la_y)

            if using_asphalt_fallback != self._last_fallback:
                self._has_prev_cte = False
                self._smooth_d_cte = 0.0
            self._last_fallback = using_asphalt_fallback

            cte = float(np.clip((target_x - bev_center_x) / bev_center_x, -1.0, 1.0))
            raw_d_cte = (cte - self._last_cte) / max(dt, 1e-3) if self._has_prev_cte else 0.0
            d_alpha = self.cfg.d_cte_ema_alpha
            self._smooth_d_cte = d_alpha * raw_d_cte + (1.0 - d_alpha) * self._smooth_d_cte
            d_cte = self._smooth_d_cte
            self._last_cte = cte
            self._has_prev_cte = True

            # Phase 2: Far-Lookahead braking point (clamped inside observed road)
            y_far = float(np.clip(y_far_pre, 0.0, la_y))
            x_far = self._eval_poly(poly_coeffs, y_far)
            far_target_bev = (x_far, y_far)

            pp_wheel = self._compute_pure_pursuit_wheel(target_x, la_y)
            d_term = float(np.clip(self.cfg.kd_cte * d_cte, -14.0, 14.0))
            bumper_offset = self._compute_virtual_bumper_offset(bw, bh, edge_conf)

            # Near-bumper centering (Stanley-like): steer back toward centerline at y=0.90*bh,
            # but never oppose an upcoming sharp turn indicated by Pure Pursuit or Far-Lookahead.
            y_near = float(int(0.90 * bh))
            x_near_poly = self._eval_poly(poly_coeffs, y_near)
            near_err_px = x_near_poly - (bw * 0.5)
            near_steer_offset = float(
                np.clip(
                    near_err_px * self.cfg.near_centering_gain,
                    -self.cfg.near_centering_max_pct,
                    self.cfg.near_centering_max_pct,
                )
            )
            far_dir = x_far - (bw * 0.5)
            pp_dir = pp_wheel - 50.0
            if (abs(far_dir) > 25.0 and near_steer_offset * far_dir < 0.0) or (
                abs(pp_dir) > 12.0 and near_steer_offset * pp_dir < 0.0
            ):
                near_steer_offset = 0.0
            # Never let Virtual Bumper slam full-lock against a clear opposite-direction exit
            if abs(far_dir) > 30.0 and bumper_offset * far_dir < 0.0:
                bumper_offset *= 0.25

            raw_wheel = float(
                np.clip(
                    pp_wheel + d_term + bumper_offset + near_steer_offset,
                    0.0,
                    100.0,
                )
            )
            # Extreme hairpin commitment: when target_x hits the far left/right edge
            # of the BEV (e.g. horizontal U-turn dashes), commit full lock (0% or 100%)
            # immediately instead of under-steering at ~30%.
            if not using_asphalt_fallback and abs(target_x - bw * 0.5) >= (bw * 0.36):
                raw_wheel = 0.0 if target_x < bw * 0.5 else 100.0

            if using_asphalt_fallback:
                self._fallback_lock_frames += 1
                last_turn = self._last_valid_wheel - 50.0
                # Release old turn lock immediately if the visible curve already reversed onto exit
                exit_reversed = abs(far_dir) > 30.0 and (far_dir * last_turn < 0.0)
                if (
                    not exit_reversed
                    and abs(last_turn) >= 15.0
                    and self._fallback_lock_frames <= 22
                    and (dash_count == 0 or confidence <= 0.35)
                ):
                    raw_wheel = 0.0 if last_turn < 0.0 else 100.0
            else:
                self._fallback_lock_frames = 0
                if dash_count >= 3 or edge_conf >= self.cfg.edge_lane_conf_thresh:
                    self._last_valid_wheel = raw_wheel

            speed = self._compute_speed(
                wheel=raw_wheel,
                curvature_a=a,
                far_dx=abs(x_far - target_x),
                far_dy=max(12.0, la_y - y_far),
                fallback=using_asphalt_fallback,
            )

        prev_wheel = self._smooth_wheel
        alpha_w = self.cfg.wheel_ema_alpha
        ema_wheel = alpha_w * raw_wheel + (1.0 - alpha_w) * prev_wheel
        max_step = float(np.clip(self.cfg.max_wheel_step_pct * (dt * 25.0), 14.0, 32.0))
        slew_wheel = float(np.clip(ema_wheel, prev_wheel - max_step, prev_wheel + max_step))
        self._smooth_wheel = slew_wheel
        wheel = float(np.clip(self._smooth_wheel, 0.0, 100.0))
        speed = float(np.clip(speed, 0.0, 100.0))

        # 5. Store lightweight overlay context so live callers can actuate before drawing
        self._last_overlay_ctx = {
            "orig_w": orig_w,
            "orig_h": orig_h,
            "poly_coeffs": poly_coeffs,
            "raw_bev_pts": chained_pts,
            "wheel": wheel,
            "speed": speed,
            "confidence": confidence,
            "track_lost": track_lost,
            "dash_count": dash_count,
            "using_fallback": using_asphalt_fallback,
            "left_edge_bev": left_curve_bev,
            "right_edge_bev": right_curve_bev,
            "near_target_bev": near_target_bev,
            "far_target_bev": far_target_bev,
        }
        if draw_overlay:
            overlay = self._render_overlay(frame=frame, **self._last_overlay_ctx)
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

    def render_last_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Render the vision overlay for the most recently processed frame."""
        if self._last_overlay_ctx is None:
            return frame.copy()
        return self._render_overlay(frame=frame, **self._last_overlay_ctx)

    @staticmethod
    def _select_anchor_component(
        binary_mask: np.ndarray,
        anchor_x_range: tuple[float, float] = (0.15, 0.85),
        prev_center_x: Optional[float] = None,
    ) -> np.ndarray:
        """Keep only the connected component overlapping the bottom-center road anchor."""
        bh, bw = binary_mask.shape
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, 8)
        if num_labels <= 1:
            return binary_mask

        ax0 = int(bw * anchor_x_range[0])
        ax1 = int(bw * anchor_x_range[1])
        anchor = labels[int(bh * 0.65):, ax0:ax1]
        best_lid, best_score = 0, -1e9
        for lid in range(1, num_labels):
            area = int(stats[lid, cv2.CC_STAT_AREA])
            if area < 500:
                continue
            overlap = int(np.count_nonzero(anchor == lid))
            if overlap <= 0:
                continue
            score = float(overlap * 10 + area)
            if prev_center_x is not None:
                cx = float(centroids[lid][0])
                score -= abs(cx - prev_center_x) * 35.0
            if score > best_score:
                best_score, best_lid = score, lid
        if best_lid > 0:
            return np.where(labels == best_lid, np.uint8(255), np.uint8(0))
        return np.zeros_like(binary_mask)

    def _lab_masks(
        self, bev_lab: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return (dash_mask, eroded_corridor, raw_corridor, walls_mask_or_None) in BEV."""
        L, A, B = cv2.split(bev_lab)

        # Reject completely blank / covered-lens frames
        if float(np.std(L)) < 4.0:
            empty = np.zeros_like(L)
            return empty, empty, empty, None

        polarity = self._resolve_polarity(bev_lab)
        self._active_polarity = polarity
        bh = L.shape[0]
        l_median = float(np.median(L[bh // 2:, :]))
        neutral_a = (A >= self.cfg.lab_a_min) & (A <= self.cfg.lab_a_max)
        neutral_b = (B >= self.cfg.lab_b_min) & (B <= self.cfg.lab_b_max)

        if polarity == "black_on_white":
            # Use 75th-percentile L (the bright white mat itself, immune to dark floor tiles)
            # so motion-blurred grey dashes in turns are never dropped by a low global median.
            l_white_p75 = float(np.percentile(L[bh // 2:, :], 75))
            blackhat = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, self._blackhat_kernel)
            strokes = np.where(
                (blackhat >= self.cfg.blackhat_thresh) & (L <= max(165, int(l_white_p75 - 14))),
                np.uint8(255),
                np.uint8(0),
            )

            # Separate long continuous border walls from short centerline dashes geometrically
            num_l, labels, stats, _ = cv2.connectedComponentsWithStats(strokes, 8)
            border_mask = np.zeros_like(strokes)
            dash_mask = np.zeros_like(strokes)
            for lid in range(1, num_l):
                area = int(stats[lid, cv2.CC_STAT_AREA])
                w = int(stats[lid, cv2.CC_STAT_WIDTH])
                h = int(stats[lid, cv2.CC_STAT_HEIGHT])
                span = max(w, h)
                if span > self.cfg.bw_max_dash_dim or area > self.cfg.bw_max_dash_area:
                    border_mask[labels == lid] = 255
                elif area >= self.cfg.min_bev_dash_area:
                    dash_mask[labels == lid] = 255

            # Seal small 2-4px cracks in continuous borders before dilating into solid walls
            border_sealed = cv2.morphologyEx(border_mask, cv2.MORPH_CLOSE, self._border_close_kernel)
            walls = cv2.dilate(border_sealed, self._wall_dilate_kernel)
            l_white_thresh = max(90, int(l_median - 48))
            white_raw = np.where(
                (L >= l_white_thresh) & neutral_a & neutral_b & (walls == 0),
                np.uint8(255),
                np.uint8(0),
            )
            corridor_raw = self._select_anchor_component(
                white_raw,
                anchor_x_range=(0.25, 0.75),
                prev_center_x=self._prev_corridor_center_x,
            )
            corridor_raw = cv2.morphologyEx(corridor_raw, cv2.MORPH_CLOSE, self._asphalt_close_kernel)
            corridor_raw = self._trim_corridor_leaks(corridor_raw)
            corridor = cv2.erode(corridor_raw, self._asphalt_erode_kernel)
            return dash_mask, corridor, corridor_raw, walls

        l_thresh = min(210, max(self.cfg.lab_l_min, int(l_median + self.cfg.lab_l_contrast_delta)))
        white_mask = np.where((L >= l_thresh) & neutral_a & neutral_b, np.uint8(255), np.uint8(0))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self._open_kernel)

        dark_l = L < max(95, int(l_median + 15))
        asphalt_raw = np.where(dark_l & neutral_a & neutral_b, np.uint8(255), np.uint8(0))
        asphalt_closed = cv2.morphologyEx(asphalt_raw, cv2.MORPH_CLOSE, self._asphalt_close_kernel)
        corridor_raw = self._select_anchor_component(
            asphalt_closed,
            anchor_x_range=(0.15, 0.85),
            prev_center_x=self._prev_corridor_center_x,
        )
        corridor = cv2.erode(corridor_raw, self._asphalt_erode_kernel)
        return white_mask, corridor, corridor_raw, None

    @staticmethod
    def _trim_corridor_leaks(corridor_raw: np.ndarray) -> np.ndarray:
        """Cut upper rows if corridor suddenly widens >1.75x (floor/mat-edge leak guard)."""
        bh, bw = corridor_raw.shape
        widths = np.count_nonzero(corridor_raw > 0, axis=1)
        bot_widths = widths[int(bh * 0.65):]
        valid_bot = bot_widths[bot_widths >= 30]
        if len(valid_bot) < 5:
            return corridor_raw

        base_w = float(np.median(valid_bot))
        max_allowed = min(float(bw) * 0.88, max(base_w * 1.75, base_w + 55.0))
        out = corridor_raw.copy()
        for y in range(int(bh * 0.65) - 1, -1, -1):
            if widths[y] > max_allowed:
                out[: y + 1, :] = 0
                break
        return out

    def _fit_edge_poly(
        self,
        pts: list[tuple[float, float]],
        prev_poly: Optional[tuple[float, float, float]],
    ) -> Optional[tuple[float, float, float]]:
        """Fit a smooth deg=2/deg=1 polynomial to a single continuous road border."""
        if len(pts) < 3:
            return None
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        y_span = float(np.max(ys) - np.min(ys))
        if y_span < 4.0:
            return prev_poly
        if len(pts) >= 5 and y_span >= 40.0:
            a, b, c = np.polyfit(ys, xs, deg=2)
            a_clamped = float(np.clip(a, -0.012, 0.012))
            if a_clamped != a:
                b, c = np.polyfit(ys, xs - a_clamped * (ys ** 2), deg=1)
                a = a_clamped
            coeffs = (float(a), float(b), float(c))
        else:
            b, c = np.polyfit(ys, xs, deg=1)
            coeffs = (0.0, float(b), float(c))

        if prev_poly is None:
            return coeffs
        alpha = self.cfg.edge_poly_ema_alpha
        pa, pb, pc = prev_poly
        return (
            alpha * coeffs[0] + (1.0 - alpha) * pa,
            alpha * coeffs[1] + (1.0 - alpha) * pb,
            alpha * coeffs[2] + (1.0 - alpha) * pc,
        )

    @staticmethod
    def _eval_poly(poly: tuple[float, float, float], y: float) -> float:
        """Evaluate x(y) = a*y^2 + b*y + c."""
        return float(poly[0] * (y ** 2) + poly[1] * y + poly[2])

    def _is_border_swap(
        self,
        pts: list[tuple[float, float]],
        other_prev_poly: Optional[tuple[float, float, float]],
        is_left: bool,
    ) -> bool:
        """Return True if candidate border sits on or across the opposite previous border."""
        if other_prev_poly is None or len(pts) < 3:
            return False
        guard = self.cfg.edge_swap_guard_px
        diffs = [x - self._eval_poly(other_prev_poly, y) for x, y in pts]
        med_diff = float(np.median(diffs))
        if is_left:
            return med_diff >= -guard
        return med_diff <= guard

    def _scan_continuous_edges(
        self,
        raw_corridor: np.ndarray,
        rows: np.ndarray,
        use_prior: bool,
        walls_mask: Optional[np.ndarray] = None,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Scan bottom-to-top enforcing strict spatial continuity and optional temporal band.

        When `walls_mask` is provided (black_on_white mode), raycasts outward left/right
        from the estimated lane center directly onto `walls_mask` so flood-fill leaks in
        sharp turns never erase the road borders.
        """
        _, bw = raw_corridor.shape
        margin = self.cfg.edge_margin_px
        max_jump = self.cfg.edge_max_row_jump_px
        band = self.cfg.edge_temporal_band_px

        left_pts: list[tuple[float, float]] = []
        right_pts: list[tuple[float, float]] = []
        prev_xl: Optional[float] = None
        prev_xr: Optional[float] = None
        left_breaks, right_breaks = 0, 0
        left_stopped, right_stopped = False, False

        for y in rows:
            xl: Optional[float] = None
            xr: Optional[float] = None

            if walls_mask is not None:
                # Raycast outward from estimated lane center on this row.
                # Ignore a stopped side so cx never averages with a stale edge coordinate.
                left_active = (prev_xl is not None) and (not left_stopped)
                right_active = (prev_xr is not None) and (not right_stopped)
                if left_active and right_active:
                    cx = int(np.clip(round(0.5 * (prev_xl + prev_xr)), 12, bw - 13))
                elif left_active:
                    cx = int(np.clip(round(prev_xl + self._lane_half_width_ema), 12, bw - 13))
                elif right_active:
                    cx = int(np.clip(round(prev_xr - self._lane_half_width_ema), 12, bw - 13))
                elif self._smooth_poly is not None:
                    cx = int(np.clip(round(self._eval_poly(self._smooth_poly, float(y))), 12, bw - 13))
                elif self._prev_corridor_center_x is not None:
                    cx = int(np.clip(round(self._prev_corridor_center_x), 12, bw - 13))
                else:
                    cx = bw // 2

                row_w = walls_mask[y, :]
                left_hits = np.flatnonzero(row_w[:cx] > 0)
                if len(left_hits) > 0:
                    cand_xl = float(left_hits[-1])
                    if 10.0 <= (cx - cand_xl) <= 170.0 and cand_xl > margin:
                        xl = cand_xl
                right_hits = np.flatnonzero(row_w[cx:] > 0)
                if len(right_hits) > 0:
                    cand_xr = float(cx + right_hits[0])
                    if 10.0 <= (cand_xr - cx) <= 170.0 and cand_xr < (bw - 1 - margin):
                        xr = cand_xr
                if xl is not None and xr is not None and (xr - xl) < 28.0:
                    xl, xr = None, None
            else:
                xs = np.flatnonzero(raw_corridor[y, :] > 0)
                if len(xs) < 18:
                    if prev_xl is not None:
                        left_breaks += 1
                        if left_breaks >= 2:
                            left_stopped = True
                    if prev_xr is not None:
                        right_breaks += 1
                        if right_breaks >= 2:
                            right_stopped = True
                    continue
                cand_xl, cand_xr = float(xs[0]), float(xs[-1])
                if cand_xr - cand_xl < 24.0:
                    continue
                if cand_xl > margin:
                    xl = cand_xl
                if cand_xr < (bw - 1 - margin):
                    xr = cand_xr

            if not left_stopped and xl is not None:
                ok_l = True
                if use_prior and self._smooth_left_poly is not None:
                    pred_l = self._eval_poly(self._smooth_left_poly, float(y))
                    if abs(xl - pred_l) > band:
                        ok_l = False
                if ok_l and prev_xl is not None:
                    jump_lim = max_jump * (1.35 if left_breaks == 1 else 1.0)
                    if abs(xl - prev_xl) > jump_lim:
                        ok_l = False
                if ok_l:
                    left_pts.append((xl, float(y)))
                    prev_xl = xl
                    left_breaks = 0
                elif prev_xl is not None:
                    left_breaks += 1
                    if left_breaks >= 2:
                        left_stopped = True
            elif not left_stopped and prev_xl is not None:
                left_breaks += 1
                if left_breaks >= 2:
                    left_stopped = True

            if not right_stopped and xr is not None:
                ok_r = True
                if use_prior and self._smooth_right_poly is not None:
                    pred_r = self._eval_poly(self._smooth_right_poly, float(y))
                    if abs(xr - pred_r) > band:
                        ok_r = False
                if ok_r and prev_xr is not None:
                    jump_lim = max_jump * (1.35 if right_breaks == 1 else 1.0)
                    if abs(xr - prev_xr) > jump_lim:
                        ok_r = False
                if ok_r:
                    right_pts.append((xr, float(y)))
                    prev_xr = xr
                    right_breaks = 0
                elif prev_xr is not None:
                    right_breaks += 1
                    if right_breaks >= 2:
                        right_stopped = True
            elif not right_stopped and prev_xr is not None:
                right_breaks += 1
                if right_breaks >= 2:
                    right_stopped = True

        return left_pts, right_pts

    def _build_edge_curves_and_centers(
        self,
        left_pts: list[tuple[float, float]],
        right_pts: list[tuple[float, float]],
        rows: np.ndarray,
        bh: int,
    ) -> tuple[
        list[tuple[float, float]],
        list[tuple[float, float]],
        list[tuple[float, float]],
        Optional[float],
    ]:
        """Build smooth border curves within observed Y spans and derive lane-center points."""
        left_curve: list[tuple[float, float]] = []
        if self._smooth_left_poly is not None and self._last_left_y_span is not None:
            y0, y1 = self._last_left_y_span
            ys_l = np.linspace(y0, y1, 16)
            left_curve = [(self._eval_poly(self._smooth_left_poly, float(y)), float(y)) for y in ys_l]

        right_curve: list[tuple[float, float]] = []
        if self._smooth_right_poly is not None and self._last_right_y_span is not None:
            y0, y1 = self._last_right_y_span
            ys_r = np.linspace(y0, y1, 16)
            right_curve = [(self._eval_poly(self._smooth_right_poly, float(y)), float(y)) for y in ys_r]

        # Prevent curves from ever crossing each other visually
        if left_curve and right_curve and self._smooth_left_poly is not None and self._smooth_right_poly is not None:
            left_curve = [
                (x, y)
                for x, y in left_curve
                if x < self._eval_poly(self._smooth_right_poly, y) - 18.0
            ]
            right_curve = [
                (x, y)
                for x, y in right_curve
                if x > self._eval_poly(self._smooth_left_poly, y) + 18.0
            ]

        min_ys: list[float] = []
        if left_curve:
            min_ys.append(min(p[1] for p in left_curve))
        if right_curve:
            min_ys.append(min(p[1] for p in right_curve))
        road_min_y = min(min_ys) if min_ys else None

        left_by_y = {int(round(y)): x for x, y in left_pts}
        right_by_y = {int(round(y)): x for x, y in right_pts}
        center_pts: list[tuple[float, float]] = []
        for y in rows:
            yi = int(y)
            xl = left_by_y.get(yi)
            xr = right_by_y.get(yi)
            if xl is not None and xr is not None:
                half_w = 0.5 * (xr - xl)
                if 32.0 <= half_w <= 115.0:
                    self._lane_half_width_ema = 0.15 * half_w + 0.85 * self._lane_half_width_ema
                    if yi >= int(bh * 0.35):
                        center_pts.append((0.5 * (xl + xr), float(yi)))
            elif xl is not None and yi >= int(bh * 0.45):
                center_pts.append((xl + self._lane_half_width_ema, float(yi)))
            elif xr is not None and yi >= int(bh * 0.45):
                center_pts.append((xr - self._lane_half_width_ema, float(yi)))

        return center_pts, left_curve, right_curve, road_min_y

    def _extract_corridor_edges(
        self,
        raw_corridor: np.ndarray,
        walls_mask: Optional[np.ndarray] = None,
    ) -> tuple[
        list[tuple[float, float]],
        list[tuple[float, float]],
        list[tuple[float, float]],
        float,
        Optional[float],
    ]:
        """Track continuous left/right road edges with hysteresis & anti-border-swap guard."""
        bh, _ = raw_corridor.shape
        y_start = int(bh * 0.95)
        y_end = int(bh * self.cfg.edge_sample_min_y_ratio)
        rows = np.linspace(y_start, y_end, 20, dtype=np.int32)

        prev_left = self._smooth_left_poly
        prev_right = self._smooth_right_poly
        prev_left_span = self._last_left_y_span
        prev_right_span = self._last_right_y_span
        left_pts, right_pts = self._scan_continuous_edges(
            raw_corridor, rows, use_prior=True, walls_mask=walls_mask
        )

        # --- Left border update with patience hysteresis & anti-swap guard ---
        if len(left_pts) >= 4:
            self._left_missed = 0
            self._smooth_left_poly = self._fit_edge_poly(left_pts, prev_left)
            self._last_left_y_span = (left_pts[0][1], left_pts[-1][1])
        else:
            self._left_missed += 1
            if prev_left is not None and self._left_missed <= self.cfg.edge_reacquire_patience:
                # Coast previous border across 1-3 frame glitches instead of jumping to parallel road
                left_pts = []
            else:
                cand_l, _ = self._scan_continuous_edges(
                    raw_corridor, rows, use_prior=False, walls_mask=walls_mask
                )
                if len(cand_l) >= 4 and not self._is_border_swap(cand_l, prev_right, is_left=True):
                    left_pts = cand_l
                    self._left_missed = 0
                    self._smooth_left_poly = self._fit_edge_poly(cand_l, None)
                    self._last_left_y_span = (cand_l[0][1], cand_l[-1][1])
                else:
                    left_pts = []
                    self._smooth_left_poly = None
                    self._last_left_y_span = None

        # --- Right border update with patience hysteresis & anti-swap guard ---
        if len(right_pts) >= 4:
            self._right_missed = 0
            self._smooth_right_poly = self._fit_edge_poly(right_pts, prev_right)
            self._last_right_y_span = (right_pts[0][1], right_pts[-1][1])
        else:
            self._right_missed += 1
            if prev_right is not None and self._right_missed <= self.cfg.edge_reacquire_patience:
                right_pts = []
            else:
                _, cand_r = self._scan_continuous_edges(
                    raw_corridor, rows, use_prior=False, walls_mask=walls_mask
                )
                if len(cand_r) >= 4 and not self._is_border_swap(cand_r, prev_left, is_left=False):
                    right_pts = cand_r
                    self._right_missed = 0
                    self._smooth_right_poly = self._fit_edge_poly(cand_r, None)
                    self._last_right_y_span = (cand_r[0][1], cand_r[-1][1])
                else:
                    right_pts = []
                    self._smooth_right_poly = None
                    self._last_right_y_span = None

        # Guard against whole-corridor sideways jump onto a parallel lane in 1 frame,
        # with directional strike recovery so a genuine lateral slip never deadlocks.
        if (
            self._smooth_left_poly is not None
            and self._smooth_right_poly is not None
            and self._prev_corridor_center_x is not None
        ):
            y_ref = float(bh) * 0.75
            new_cx = 0.5 * (
                self._eval_poly(self._smooth_left_poly, y_ref)
                + self._eval_poly(self._smooth_right_poly, y_ref)
            )
            delta_cx = new_cx - self._prev_corridor_center_x
            if abs(delta_cx) > self._lane_half_width_ema * 1.35:
                jump_dir = 1 if delta_cx > 0.0 else -1
                if jump_dir == self._corridor_jump_dir:
                    self._corridor_jump_strikes += 1
                else:
                    self._corridor_jump_dir = jump_dir
                    self._corridor_jump_strikes = 1

                if self._corridor_jump_strikes >= 3:
                    self._prev_corridor_center_x = new_cx
                    self._corridor_jump_strikes = 0
                    self._corridor_jump_dir = 0
                elif prev_left is not None and prev_right is not None:
                    self._smooth_left_poly = prev_left
                    self._smooth_right_poly = prev_right
                    self._last_left_y_span = prev_left_span
                    self._last_right_y_span = prev_right_span
                    self._left_missed = self.cfg.edge_reacquire_patience
                    self._right_missed = self.cfg.edge_reacquire_patience
                    left_pts, right_pts = [], []
            elif len(left_pts) >= 4 or len(right_pts) >= 4:
                self._corridor_jump_strikes = 0
                self._corridor_jump_dir = 0

        # Compute border confidence (0.0..1.0)
        left_live = len(left_pts) >= 4
        right_live = len(right_pts) >= 4
        if left_live and right_live:
            coverage = min(1.0, min(len(left_pts), len(right_pts)) / 10.0)
            edge_conf = min(1.0, 0.72 + 0.28 * coverage)
        elif (left_live or right_live) and (
            self._smooth_left_poly is not None and self._smooth_right_poly is not None
        ):
            edge_conf = 0.66
        elif left_live or right_live:
            edge_conf = 0.45
        elif self._smooth_left_poly is not None or self._smooth_right_poly is not None:
            edge_conf = 0.25
        else:
            edge_conf = 0.0

        center_pts, left_curve, right_curve, road_min_y = self._build_edge_curves_and_centers(
            left_pts, right_pts, rows, bh
        )

        # Update smoothed corridor anchor X for next frame's component selection
        if self._smooth_left_poly is not None and self._smooth_right_poly is not None:
            y_ref = float(bh) * 0.75
            cx = 0.5 * (
                self._eval_poly(self._smooth_left_poly, y_ref)
                + self._eval_poly(self._smooth_right_poly, y_ref)
            )
            if self._prev_corridor_center_x is None:
                self._prev_corridor_center_x = cx
            else:
                self._prev_corridor_center_x = 0.35 * cx + 0.65 * self._prev_corridor_center_x
        elif (
            self._smooth_left_poly is None
            and self._smooth_right_poly is None
            and abs(self._last_valid_wheel - 50.0) < 20.0
        ):
            self._prev_corridor_center_x = None

        return center_pts, left_curve, right_curve, edge_conf, road_min_y

    def _get_road_x_bounds(
        self,
        y: float,
        left_poly: Optional[tuple[float, float, float]],
        right_poly: Optional[tuple[float, float, float]],
    ) -> Optional[tuple[float, float]]:
        """Return (left_x, right_x) road bounds at BEV row y from active border polynomials."""
        if left_poly is not None and right_poly is not None:
            xl = self._eval_poly(left_poly, y)
            xr = self._eval_poly(right_poly, y)
            if xr - xl >= 36.0:
                return xl, xr
            return None
        if left_poly is not None:
            xl = self._eval_poly(left_poly, y)
            return xl, xl + 2.0 * self._lane_half_width_ema
        if right_poly is not None:
            xr = self._eval_poly(right_poly, y)
            return xr - 2.0 * self._lane_half_width_ema, xr
        return None

    @staticmethod
    def _compute_dash_confidence(chained_pts: list[tuple[float, float]]) -> float:
        """Score how cleanly the chained dashes form a coherent centerline (0.0..1.0)."""
        n = len(chained_pts)
        if n < 2:
            return 0.0
        xs = np.array([p[0] for p in chained_pts], dtype=np.float64)
        ys = np.array([p[1] for p in chained_pts], dtype=np.float64)
        y_span = float(np.max(ys) - np.min(ys))
        if y_span < 4.0:
            return 0.0
        deg = 2 if (n >= 4 and y_span >= 35.0) else 1
        coeffs = np.polyfit(ys, xs, deg=deg)
        preds = np.polyval(coeffs, ys)
        resid = float(np.mean(np.abs(xs - preds)))
        count_score = min(1.0, n / 4.0)
        span_score = min(1.0, y_span / 55.0)
        fit_score = max(0.0, 1.0 - resid / 18.0)
        return float(count_score * (0.5 * span_score + 0.5 * fit_score))

    def _validate_edges_with_dashes(
        self,
        dash_pts: list[tuple[float, float]],
        left_curve: list[tuple[float, float]],
        right_curve: list[tuple[float, float]],
        edge_center_pts: list[tuple[float, float]],
        edge_conf: float,
    ) -> tuple[
        list[tuple[float, float]],
        list[tuple[float, float]],
        list[tuple[float, float]],
        float,
    ]:
        """When dashes are strong and borders are weak, reject any border contradicting the dashes."""
        xs = np.array([p[0] for p in dash_pts], dtype=np.float64)
        ys = np.array([p[1] for p in dash_pts], dtype=np.float64)
        y_span = float(np.max(ys) - np.min(ys))
        if y_span < 4.0:
            return left_curve, right_curve, edge_center_pts, edge_conf
        deg = 2 if (len(dash_pts) >= 4 and y_span >= 35.0) else 1
        dash_poly = np.polyfit(ys, xs, deg=deg)
        half_w = self._lane_half_width_ema
        rejected_any = False

        if self._smooth_left_poly is not None:
            l_offsets = [
                float(np.polyval(dash_poly, y)) - self._eval_poly(self._smooth_left_poly, float(y))
                for y in ys
            ]
            med_l = float(np.median(l_offsets))
            if not (0.35 * half_w <= med_l <= 1.75 * half_w):
                self._smooth_left_poly = None
                self._last_left_y_span = None
                left_curve = []
                rejected_any = True

        if self._smooth_right_poly is not None:
            r_offsets = [
                self._eval_poly(self._smooth_right_poly, float(y)) - float(np.polyval(dash_poly, y))
                for y in ys
            ]
            med_r = float(np.median(r_offsets))
            if not (0.35 * half_w <= med_r <= 1.75 * half_w):
                self._smooth_right_poly = None
                self._last_right_y_span = None
                right_curve = []
                rejected_any = True

        if rejected_any:
            edge_center_pts = []
            if self._smooth_left_poly is None and self._smooth_right_poly is None:
                edge_conf = 0.0
            else:
                edge_conf = min(edge_conf, 0.45)
        return left_curve, right_curve, edge_center_pts, edge_conf

    def _chain_bev_dashes(
        self,
        bev_mask: np.ndarray,
        asphalt_corridor: np.ndarray,
        left_poly: Optional[tuple[float, float, float]] = None,
        right_poly: Optional[tuple[float, float, float]] = None,
        strict_inner_band: bool = False,
        road_min_y: Optional[float] = None,
    ) -> list[tuple[float, float]]:
        """Chain dash blobs upwards via Nearest-Neighbor, strictly gated inside the road borders."""
        bh, bw = bev_mask.shape
        # In black_on_white mode, once borders are locked, _get_road_x_bounds() already gates
        # dashes strictly inside the lane; do not wipe upper-BEV dashes via trimmed corridor.
        if self._active_polarity == "black_on_white" and (
            left_poly is not None or right_poly is not None
        ):
            corridor_dashes = bev_mask
        else:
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
            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])

            # Never accept pink dashes floating far above the detected road top
            if road_min_y is not None and cy < road_min_y - 24.0:
                continue

            # Reject stray outer-edge fragments in black_on_white when borders aren't locked
            if (
                self._active_polarity == "black_on_white"
                and left_poly is None
                and right_poly is None
                and (cx < 18.0 or cx > bw - 18.0)
            ):
                continue

            # Strictly gate dashes inside the continuous road borders (zero out-of-bounds pink dots)
            bounds = self._get_road_x_bounds(cy, left_poly, right_poly)
            if bounds is not None:
                xl, xr = bounds
                lane_w = xr - xl
                margin = (
                    lane_w * self.cfg.dash_inner_band_ratio
                    if strict_inner_band
                    else max(10.0, lane_w * 0.10)
                )
                if cx < xl + margin or cx > xr - margin:
                    continue

            candidates.append((cx, cy))

        if not candidates:
            return []

        # Start at the lowest Y blob (closest to car), preferring closer to road center
        half_bw = bw * 0.5
        start_idx = max(
            range(len(candidates)),
            key=lambda i: candidates[i][1] - 0.35 * abs(candidates[i][0] - half_bw),
        )
        chain: list[tuple[float, float]] = [candidates[start_idx]]
        visited = {start_idx}

        curr_x, curr_y = candidates[start_idx]
        min_d2 = self.cfg.min_chain_step_px ** 2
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
                if min_d2 <= d2 <= best_d2:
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
        bh, bw = asphalt_corridor.shape
        bottom_half = asphalt_corridor[bh // 2:, :]
        _, xs = np.where(bottom_half > 0)
        if len(xs) < self.cfg.min_asphalt_fallback_px:
            return None
        # Reject open-floor blobs (no borders & >88% of frame width) in black_on_white mode
        if self._active_polarity == "black_on_white":
            row_widths = np.count_nonzero(bottom_half > 0, axis=1)
            valid_rows = row_widths[row_widths > 0]
            if len(valid_rows) > 0 and float(np.median(valid_rows)) > 0.88 * bw:
                return None
        return float(np.mean(xs))

    def _fit_and_smooth_bev_poly(
        self, xs: np.ndarray, ys: np.ndarray
    ) -> Optional[tuple[float, float, float]]:
        """Fit deg=2 parabola (>=4 pts) or deg=1 line (2-3 pts) in BEV + EMA."""
        if len(xs) < 2:
            return self._smooth_poly

        y_span = float(np.max(ys) - np.min(ys))
        if y_span < 4.0:
            coeffs = (0.0, 0.0, float(np.mean(xs)))
        elif len(xs) >= 4 and y_span >= 35.0:
            a, b, c = np.polyfit(ys, xs, deg=2)
            a_clamped = float(np.clip(a, -self.cfg.max_poly_curvature_a, self.cfg.max_poly_curvature_a))
            if a_clamped != a:
                b, c = np.polyfit(ys, xs - a_clamped * (ys ** 2), deg=1)
                a = a_clamped
            # Anti-bulge guard: if the parabola's vertex bulges far outside the
            # actual detected dashes' X-range (e.g. 90-deg turn entry), fall back to deg=1.
            ys_chk = np.linspace(float(np.min(ys)), float(np.max(ys)), 10)
            xs_chk = a * (ys_chk ** 2) + b * ys_chk + c
            if np.min(xs_chk) < float(np.min(xs)) - 14.0 or np.max(xs_chk) > float(np.max(xs)) + 14.0:
                b_lin, c_lin = np.polyfit(ys, xs, deg=1)
                coeffs = (0.0, float(b_lin), float(c_lin))
            else:
                coeffs = (float(a), float(b), float(c))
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

        # Vehicle coordinates: origin at rear axle (accounting for camera blind spot ahead of bumper)
        x_v = (target_x_bev - bw * 0.5) * scale
        y_v = self.cfg.camera_blind_spot_m + max(0.05, (bh - target_y_bev) * scale)
        l_d_sq = max(0.04, x_v * x_v + y_v * y_v)

        delta_rad = math.atan((2.0 * self.cfg.wheelbase_m * x_v) / l_d_sq)
        max_rad = math.radians(self.cfg.max_steer_deg)
        steer_norm = (delta_rad / max_rad) * self.cfg.steer_gain
        wheel = float(np.clip(50.0 + steer_norm * 50.0, 0.0, 100.0))
        if abs(wheel - 50.0) < self.cfg.steering_deadband_pct:
            return 50.0
        return wheel

    def _compute_virtual_bumper_offset(
        self, bw: int, bh: int, edge_conf: float
    ) -> float:
        """Compute smooth exponential steering repulsion when close to a confident road edge."""
        if edge_conf < self.cfg.bumper_min_edge_conf:
            return 0.0

        y_check = float(int(0.88 * bh))
        car_cx = bw * 0.5
        lane_half_width = max(32.0, self._lane_half_width_ema)
        margin_px = max(1.0, lane_half_width * self.cfg.bumper_margin_pct)
        k = self.cfg.bumper_exponential_k
        denom = max(math.exp(k) - 1.0, 1e-6)

        offset = 0.0
        if self._smooth_left_poly is not None:
            x_left = self._eval_poly(self._smooth_left_poly, y_check)
            dist_to_left = car_cx - x_left
            if dist_to_left < margin_px:
                pen = float(np.clip((margin_px - dist_to_left) / margin_px, 0.0, 1.0))
                offset += self.cfg.max_bumper_steer_pct * ((math.exp(k * pen) - 1.0) / denom)

        if self._smooth_right_poly is not None:
            x_right = self._eval_poly(self._smooth_right_poly, y_check)
            dist_to_right = x_right - car_cx
            if dist_to_right < margin_px:
                pen = float(np.clip((margin_px - dist_to_right) / margin_px, 0.0, 1.0))
                offset -= self.cfg.max_bumper_steer_pct * ((math.exp(k * pen) - 1.0) / denom)

        return offset

    def _compute_speed(
        self,
        wheel: float = 50.0,
        curvature_a: float = 0.0,
        far_dx: float = 0.0,
        far_dy: float = 60.0,
        fallback: bool = False,
    ) -> float:
        """Early-braking speed controller with far-lookahead, slope, and steering-based floor."""
        if fallback:
            return self.cfg.min_speed

        gain_a = self.cfg.curvature_brake_gain
        gain_b = self.cfg.far_offset_brake_gain
        curv_sev = max(0.0, abs(curvature_a) - self.cfg.curvature_deadzone_a) * gain_a
        offset_sev = max(0.0, far_dx - self.cfg.far_offset_deadzone_px) * gain_b
        slope_sev = max(0.0, (far_dx / max(far_dy, 12.0)) - 0.35) * 0.90 if far_dx > 6.0 else 0.0
        far_turn_severity = float(np.clip(max(curv_sev, offset_sev, slope_sev), 0.0, 1.0))

        # Steering-based safety floor: never accelerate to max speed while wheel is turned hard.
        # Corner-Exit Boost: only relax steering brake penalty when genuine forward visibility
        # exists (far_dy >= 30 px), not in fallback, and both curvature and far slope are low.
        turn_ratio = abs(wheel - 50.0) / 50.0
        far_slope = far_dx / max(far_dy, 1.0)
        if (
            not fallback
            and far_dy >= 30.0
            and far_dx < 16.0
            and abs(curvature_a) < self.cfg.curvature_deadzone_a * 1.3
            and far_slope < 0.25
        ):
            turn_ratio *= 0.55
        braking_factor = max(
            far_turn_severity ** self.cfg.speed_curve_gamma,
            turn_ratio ** self.cfg.speed_curve_gamma,
        )

        speed = self.cfg.max_speed - (self.cfg.max_speed - self.cfg.min_speed) * braking_factor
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
        left_edge_bev: Optional[list[tuple[float, float]]] = None,
        right_edge_bev: Optional[list[tuple[float, float]]] = None,
        near_target_bev: Optional[tuple[float, float]] = None,
        far_target_bev: Optional[tuple[float, float]] = None,
    ) -> np.ndarray:
        """Draw translucent road layer, continuous cyan borders, magenta dashes, yellow centerline, and HUD."""
        out = frame.copy()
        bh = float(self.cfg.bev_height)

        if not track_lost:
            fpv_left = self._project_bev_to_orig(left_edge_bev, orig_w, orig_h) if left_edge_bev else []
            fpv_right = self._project_bev_to_orig(right_edge_bev, orig_w, orig_h) if right_edge_bev else []

            # Translucent road-surface layer between left & right borders
            if len(fpv_left) >= 2 and len(fpv_right) >= 2:
                poly_pts = np.array(fpv_left + list(reversed(fpv_right)), dtype=np.int32)
                road_layer = out.copy()
                cv2.fillPoly(road_layer, [poly_pts], (180, 210, 40))
                cv2.addWeighted(road_layer, 0.18, out, 0.82, 0, out)

            edge_thick = max(2, int(orig_w * 0.004))
            if len(fpv_left) >= 2:
                cv2.polylines(
                    out,
                    [np.array(fpv_left, dtype=np.int32).reshape((-1, 1, 2))],
                    isClosed=False,
                    color=(255, 220, 0),
                    thickness=edge_thick,
                    lineType=cv2.LINE_AA,
                )
            if len(fpv_right) >= 2:
                cv2.polylines(
                    out,
                    [np.array(fpv_right, dtype=np.int32).reshape((-1, 1, 2))],
                    isClosed=False,
                    color=(255, 220, 0),
                    thickness=edge_thick,
                    lineType=cv2.LINE_AA,
                )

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
            la_x = near_target_bev[0] if near_target_bev is not None else (a * (la_y ** 2) + b * la_y + c)
            la_fpv = self._project_bev_to_orig([(la_x, la_y)], orig_w, orig_h)[0]

            if far_target_bev is not None:
                far_fpv = self._project_bev_to_orig([far_target_bev], orig_w, orig_h)[0]
                cv2.line(out, la_fpv, far_fpv, (0, 230, 80), max(2, thickness // 2), cv2.LINE_AA)
                cv2.circle(out, far_fpv, max(5, thickness + 1), (0, 230, 80), -1)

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
