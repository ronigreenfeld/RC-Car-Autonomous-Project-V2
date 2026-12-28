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
    ipm_top_cx_ratio: float = 0.50
    ipm_bot_cx_ratio: float = 0.50
    ipm_top_half_w_ratio: float = 0.23
    ipm_bot_half_w_ratio: float = 0.46
    bev_side_margin_px: int = 20

    # --- 3. LAB Color Space Thresholds & Dynamic Track Polarity ---
    track_polarity: str = "auto"  # "auto", "white_on_dark", "black_on_white", or "black_on_pink"
    lock_white_polarity: bool = False  # True in live camera profile: never flip black_on_white -> white_on_dark
    lock_pink_polarity: bool = False   # True in live camera profile: once black_on_pink confirmed, never flip to white/dark off-mat
    lab_l_min: int = 115
    lab_l_contrast_delta: int = 26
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
    max_poly_fit_dashes: int = 0  # 0 = use all chained dashes; >0 = cap steering poly to N nearest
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
    min_turn_radius_right_m: float = 0.0  # >0 enables asymmetric physical right turning radius
    min_turn_radius_left_m: float = 0.0   # >0 enables asymmetric physical left turning radius
    bev_px_to_meters: float = 1.0 / 320.0
    camera_blind_spot_m: float = 0.14
    straight_lookahead_ratio: float = 0.56
    lookahead_from_bottom_ratio: float = 0.45
    sharp_turn_lookahead_ratio: float = 0.34
    sharp_curvature_thresh: float = 0.0022
    far_lookahead_ratio: float = 0.80
    edge_lane_conf_thresh: float = 0.70
    steer_gain: float = 1.28
    progressive_steer_alpha: float = 0.0  # >0 enables C1 quadratic boost above |steer_norm|=0.50
    pp_center_soft_gain: float = 1.0  # (0, 1]; smooth C1 center-softening on pp_wheel (1.0 = disabled; 0.70 in live profile)
    kd_cte: float = 6.5
    steering_deadband_pct: float = 2.5

    min_speed: float = 45.0
    max_speed: float = 95.0
    curvature_deadzone_a: float = 0.0018
    curvature_brake_gain: float = 200.0
    far_offset_deadzone_px: float = 14.0
    far_offset_brake_gain: float = 0.018
    speed_curve_gamma: float = 1.35
    crooked_speed_floor_wheel_pct: float = 0.0  # >0 locks min_speed & disables Corner-Exit Boost when |W-50| > thresh (15.0 in live profile)
    recovery_speed: float = 28.0
    wall_hold_max_frames: int = 20          # 0.80s at 25 FPS when no clear wall; off-mat stops on frame 1
    wall_hold_border_max_frames: int = 40   # 1.60s at 25 FPS when on-surface with clear outer wall visible
    wall_hold_min_walls_px: int = 800       # minimum BEV walls_mask pixels to treat horizontal outer wall as clear

    # --- 7. Virtual Bumper (gentle third steering layer after D-term) ---
    bumper_margin_pct: float = 0.56
    max_bumper_steer_pct: float = 26.0
    bumper_exponential_k: float = 2.2
    bumper_min_edge_conf: float = 0.45

    @classmethod
    def for_live_camera(
        cls,
        *,
        use_calibration: bool = False,
        calibration: Optional[object] = None,
        bev_fov_scale: float = 1.25,
        ipm_bot_y_ratio: float = 0.96,
    ) -> VisionConfig:
        """Calibrated IPM & asymmetric Pure Pursuit profile for the real RC car camera.

        By default (`use_calibration=False, calibration=None`) this returns the
        deterministic built-in live defaults so unit tests and offline video
        evaluation are never affected by local `car_calibration.json` files.
        Pass `use_calibration=True` or a `CalibrationProfile` in live-car mode
        to apply per-car calibrated turning radii and optional custom A4 IPM.

        `ipm_bot_y_ratio` (default `0.96`, extended from the `0.90` reference)
        proportionally extends `ipm_bot_half_w_ratio`, `ipm_bot_cx_ratio`,
        `bev_height`, and `camera_blind_spot_m` along the exact calibrated
        pinhole ray so pixels remain isotropic (`bev_px_to_meters = 1/880`).
        `bev_fov_scale` (default `1.25`, `bev_width = 400`) scales width and
        margin together by the exact same factor so A4 scale stays invariant.
        """
        r_right = 0.125
        r_left = 0.180
        ref_top_y = 0.60
        ref_bot_y = 0.90
        top_cx = 0.5137
        bot_cx = 0.4819
        top_hw = 0.22
        bot_hw = 0.86
        px_to_m = 1.0 / 880.0
        wheelbase = 0.040
        blind_spot = 0.088

        cal = calibration
        if cal is None and use_calibration:
            from src.hardware.calibration import load_calibration
            cal = load_calibration(enabled=True)

        if cal is not None:
            r_right = float(getattr(cal, "min_turn_radius_right_m", r_right))
            r_left = float(getattr(cal, "min_turn_radius_left_m", r_left))
            wheelbase = float(getattr(cal, "wheelbase_m", wheelbase))
            blind_spot = float(getattr(cal, "camera_blind_spot_m", blind_spot))
            if bool(getattr(cal, "use_custom_ipm", False)):
                top_cx = float(getattr(cal, "ipm_top_cx_ratio", top_cx))
                bot_cx = float(getattr(cal, "ipm_bot_cx_ratio", bot_cx))
                top_hw = float(getattr(cal, "ipm_top_half_w_ratio", top_hw))
                bot_hw = float(getattr(cal, "ipm_bot_half_w_ratio", bot_hw))
                px_to_m = float(getattr(cal, "bev_px_to_meters", px_to_m))

        # Exact projective extension from the calibrated y_bot=0.90 reference to ipm_bot_y_ratio
        bot_y = float(ipm_bot_y_ratio)
        bev_h = 240
        if abs(bot_y - ref_bot_y) > 1e-6:
            ratio_90 = bot_hw / max(top_hw, 1e-6)
            y_h = (ratio_90 * ref_top_y - ref_bot_y) / max(ratio_90 - 1.0, 1e-6)
            ext_scale = (bot_y - y_h) / max(ref_bot_y - y_h, 1e-6)
            bot_hw *= ext_scale
            bot_cx = top_cx + (bot_cx - top_cx) * ((bot_y - ref_top_y) / (ref_bot_y - ref_top_y))
            z_90 = (240.0 * px_to_m) / max(ratio_90 - 1.0, 1e-6)
            delta_z = z_90 * (1.0 - (ref_bot_y - y_h) / max(bot_y - y_h, 1e-6))
            delta_h = int(round(delta_z / px_to_m))
            bev_h = 240 + delta_h
            blind_spot = max(0.02, blind_spot - delta_h * px_to_m)

        k = max(1.0, float(bev_fov_scale))
        bev_w = int(round(320 * k))
        bev_margin = int(round(20 * k))
        exact_k = (bev_w - 2 * bev_margin) / 280.0
        top_hw *= exact_k
        bot_hw *= exact_k

        return cls(
            bev_width=bev_w,
            bev_height=bev_h,
            ipm_top_y_ratio=ref_top_y,
            ipm_bot_y_ratio=bot_y,
            ipm_top_cx_ratio=top_cx,
            ipm_bot_cx_ratio=bot_cx,
            ipm_top_half_w_ratio=top_hw,
            ipm_bot_half_w_ratio=bot_hw,
            bev_side_margin_px=bev_margin,
            max_poly_fit_dashes=5,
            wheelbase_m=wheelbase,
            min_turn_radius_right_m=r_right,
            min_turn_radius_left_m=r_left,
            bev_px_to_meters=px_to_m,
            camera_blind_spot_m=blind_spot,
            default_lane_half_width_px=76.0,
            min_chain_step_px=18.0,
            straight_lookahead_ratio=0.60,
            lookahead_from_bottom_ratio=0.38,
            sharp_turn_lookahead_ratio=0.25,
            steer_gain=1.25,
            progressive_steer_alpha=3.0,
            pp_center_soft_gain=0.70,
            crooked_speed_floor_wheel_pct=15.0,
            recovery_speed=0.0,
            lock_white_polarity=True,
            lock_pink_polarity=True,
            bumper_margin_pct=0.62,
            max_bumper_steer_pct=18.0,
        )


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
        self._pink_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._pink_border_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._pink_dash_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._pink_halo_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._border_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._glare_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._wall_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._asphalt_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        self._asphalt_erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.cfg.asphalt_erode_px, self.cfg.asphalt_erode_px),
        )
        self._M, self._Minv = self._build_ipm_matrices()
        # Static valid-pixel mask (eroded 3 px inside camera FOV) so wide-trapezoid warp
        # out-of-FOV black triangles never produce fake borders, dashes, or corridor pixels.
        fov_src = np.full((self.cfg.proc_height, self.cfg.proc_width), 255, dtype=np.uint8)
        fov_bev = cv2.warpPerspective(
            fov_src, self._M, (self.cfg.bev_width, self.cfg.bev_height), flags=cv2.INTER_NEAREST
        )
        fov_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        self._bev_valid_mask = cv2.erode(fov_bev, fov_kernel)
        self._bev_valid_bool = self._bev_valid_mask > 0
        self.reset()

    def _build_ipm_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute forward (M) and inverse (Minv) perspective matrices."""
        pw, ph = float(self.cfg.proc_width), float(self.cfg.proc_height)
        bw, bh = float(self.cfg.bev_width), float(self.cfg.bev_height)
        margin = float(self.cfg.bev_side_margin_px)

        top_y = self.cfg.ipm_top_y_ratio * ph
        bot_y = self.cfg.ipm_bot_y_ratio * ph
        top_cx = self.cfg.ipm_top_cx_ratio * pw
        bot_cx = self.cfg.ipm_bot_cx_ratio * pw

        src_pts = np.float32([
            [top_cx - self.cfg.ipm_top_half_w_ratio * pw, top_y],
            [top_cx + self.cfg.ipm_top_half_w_ratio * pw, top_y],
            [bot_cx + self.cfg.ipm_bot_half_w_ratio * pw, bot_y],
            [bot_cx - self.cfg.ipm_bot_half_w_ratio * pw, bot_y],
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
        self._smooth_speed: float = self.cfg.min_speed
        self._last_cte: float = 0.0
        self._smooth_d_cte: float = 0.0
        self._has_prev_cte: bool = False
        self._last_fallback: bool = False
        self._last_track_lost: bool = False
        self._last_valid_wheel: float = 50.0
        self._last_bumper_offset: float = 0.0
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
        self._wall_fallback_hold_frames: int = 0
        self._sharp_turn_streak: int = 0
        self._sharp_turn_dir: int = 0
        self._recent_sharp_turn_wheel: Optional[float] = None
        self._recent_sharp_turn_age: int = 999
        self._low_walls_streak: int = 0
        self._d0_dual_streak: int = 0
        self._has_dash_anchor: bool = False
        self._sharpness_ema: Optional[float] = None
        self._last_blur_d_scale: float = 1.0
        self._last_overlay_ctx: Optional[dict] = None

    @staticmethod
    def _is_dark_lines(polarity: str) -> bool:
        """Return True for dark-markings-on-bright/colored-mat tracks (white or pink)."""
        return polarity in ("black_on_white", "black_on_pink")

    def _clear_sharp_turn_memory(self) -> None:
        """Clear the short 4-frame same-side sharp-turn memory."""
        self._sharp_turn_streak = 0
        self._sharp_turn_dir = 0
        self._recent_sharp_turn_wheel = None
        self._recent_sharp_turn_age = 999

    def _effective_wall_hold_wheel(self) -> float:
        """Return the wheel angle used to check Wall-Hold arming at d<=1 without dual edges.

        Uses `_last_valid_wheel` normally; if it dipped below the 25% arming threshold
        for <=4 frames while remaining on the same side as a sustained sharp turn
        (|W-50| >= 30% for >=2 frames), returns `_recent_sharp_turn_wheel`.
        """
        if abs(self._last_valid_wheel - 50.0) >= 25.0:
            return self._last_valid_wheel
        mem = self._recent_sharp_turn_wheel
        if (
            mem is not None
            and self._recent_sharp_turn_age <= 4
            and abs(mem - 50.0) >= 30.0
            and abs(self._last_valid_wheel - 50.0) > 5.0
            and (self._last_valid_wheel - 50.0) * (mem - 50.0) > 0.0
        ):
            return mem
        return self._last_valid_wheel

    def _reset_polarity_tracking_state(self) -> None:
        """Clear temporal tracking state after a polarity switch."""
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
        self._wall_fallback_hold_frames = 0
        self._clear_sharp_turn_memory()
        self._low_walls_streak = 0
        self._d0_dual_streak = 0
        self._has_dash_anchor = False
        self._sharpness_ema = None
        self._last_blur_d_scale = 1.0

    def _resolve_polarity(self, bev_lab: np.ndarray) -> str:
        """Auto-detect white_on_dark, black_on_white, or black_on_pink with hysteresis.

        Uses a rolling 15-frame vote window instead of a permanent 3-frame lock so
        picking up the car or aiming at a dark background at startup never locks
        the rest of the run into the wrong polarity. Once locked to black_on_pink,
        leaving the pink mat onto a wood table/floor will NOT flip to white_on_dark
        so TRACK LOST safety triggers cleanly.
        """
        if self.cfg.track_polarity != "auto":
            return self.cfg.track_polarity

        if self.cfg.lock_pink_polarity and self._detected_polarity == "black_on_pink":
            return "black_on_pink"

        L = bev_lab[:, :, 0]
        valid = self._bev_valid_bool
        if int(np.count_nonzero(valid)) < 100 or (
            max(float(np.std(L[valid])), float(np.std(bev_lab[:, :, 1][valid]))) < 4.0
            and int(np.ptp(L[valid])) < 30
        ):
            return self._detected_polarity or "white_on_dark"

        bh, bw = L.shape
        roi_slice = (slice(bh // 2, bh), slice(bw // 5, (4 * bw) // 5))
        roi_valid = valid[roi_slice]
        if not bool(np.any(roi_valid)):
            return self._detected_polarity or "white_on_dark"
        roi_l = L[roi_slice][roi_valid]
        roi_a = bev_lab[:, :, 1][roi_slice][roi_valid].astype(np.int16)
        roi_b = bev_lab[:, :, 2][roi_slice][roi_valid].astype(np.int16)
        med_l = float(np.median(roi_l))

        # Illumination-adaptive pink/magenta vote aligned with _lab_masks() so dim/grazing
        # pink mats (L~85, A~138-141, A-B~14-17) cold-start cleanly into black_on_pink while
        # neutral white (A~128, A-B~0) and warm wood/floor (A<=135, A-B<=2) never vote pink.
        l_ref = float(np.percentile(roi_l, 75))
        scale = float(np.clip((l_ref - 55.0) / (130.0 - 55.0), 0.0, 1.0))
        pink_a_min = int(round(133.0 + 3.0 * scale))
        pink_ab_min = int(round(10.0 + 3.0 * scale))
        pink_l_min = int(round(38.0 + 17.0 * scale))
        pink_frac = float(
            np.mean((roi_a >= pink_a_min) & ((roi_a - roi_b) >= pink_ab_min) & (roi_l >= pink_l_min))
        )
        if pink_frac >= 0.18:
            vote = "black_on_pink"
        elif self._detected_polarity == "black_on_pink":
            # Stay locked to black_on_pink unless the surface is genuinely bright neutral white
            # (prevents wood table/floor from flipping polarity to white_on_dark and bypassing TRACK LOST)
            neutral_frac = float(
                np.mean(
                    (roi_a >= self.cfg.lab_a_min)
                    & (roi_a <= self.cfg.lab_a_max)
                    & (roi_b >= self.cfg.lab_b_min)
                    & (roi_b <= self.cfg.lab_b_max)
                )
            )
            vote = "black_on_white" if (med_l >= 140.0 and neutral_frac >= 0.60) else "black_on_pink"
        elif self._detected_polarity == "black_on_white":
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
                best_pol = max(
                    ("black_on_pink", "black_on_white", "white_on_dark"),
                    key=lambda p: self._polarity_votes.count(p),
                )
                self._detected_polarity = best_pol
                return self._detected_polarity
            return vote

        # Switch polarity cleanly if another polarity dominates the rolling window (>=10/15)
        if len(self._polarity_votes) >= 10:
            for cand in ("black_on_pink", "black_on_white", "white_on_dark"):
                if cand == self._detected_polarity:
                    continue
                # Never flip from black_on_pink to white_on_dark (preserves off-mat TRACK LOST safety);
                # in live mode, also lock black_on_white so gray lab floor never fakes dark asphalt.
                if cand == "white_on_dark" and (
                    self._detected_polarity == "black_on_pink"
                    or (self._detected_polarity == "black_on_white" and self.cfg.lock_white_polarity)
                ):
                    continue
                if self._polarity_votes.count(cand) >= 10:
                    self._detected_polarity = cand
                    self._reset_polarity_tracking_state()
                    break

        return self._detected_polarity

    def _compute_lookahead_ratio(
        self,
        curvature_a: float,
        using_fallback: bool,
        far_dx: float = 999.0,
        has_straight_horizon: bool = True,
        dash_count: int = 0,
    ) -> float:
        """Smoothly blend lookahead: longer on fast straights (anti-zigzag), shorter in sharp turns."""
        if using_fallback:
            raw_ratio = self.cfg.sharp_turn_lookahead_ratio
        else:
            low_a = self.cfg.sharp_curvature_thresh * 0.65
            high_a = self.cfg.sharp_curvature_thresh * 1.45
            t_curv = float(np.clip((abs(curvature_a) - low_a) / max(high_a - low_a, 1e-6), 0.0, 1.0))
            corner_ratio = (
                self.cfg.lookahead_from_bottom_ratio * (1.0 - t_curv)
                + self.cfg.sharp_turn_lookahead_ratio * t_curv
            )
            if (
                has_straight_horizon
                and abs(curvature_a) < self.cfg.curvature_deadzone_a
                and far_dx < self.cfg.far_offset_deadzone_px
            ):
                raw_ratio = self.cfg.straight_lookahead_ratio
            elif has_straight_horizon and dash_count >= 2:
                # Continuous, cliff-free straightaway ramp in both far_dx and curvature_a:
                # keeps straightaway la >= 0.45 for mild heading angles (far_dx <= 35 px)
                # and tapers smoothly into corner_ratio without any abrupt step cliff.
                curv_w = float(
                    np.clip(
                        (self.cfg.sharp_curvature_thresh - abs(curvature_a))
                        / max(self.cfg.sharp_curvature_thresh - self.cfg.curvature_deadzone_a, 1e-6),
                        0.0,
                        1.0,
                    )
                )
                str_floor = max(corner_ratio, 0.45)
                if far_dx <= 35.0:
                    t1 = float(
                        np.clip(
                            (far_dx - self.cfg.far_offset_deadzone_px)
                            / max(35.0 - self.cfg.far_offset_deadzone_px, 1.0),
                            0.0,
                            1.0,
                        )
                    )
                    dx_ratio = self.cfg.straight_lookahead_ratio * (1.0 - t1) + str_floor * t1
                else:
                    t2 = float(np.clip((far_dx - 35.0) / 35.0, 0.0, 1.0))
                    dx_ratio = str_floor * (1.0 - t2) + corner_ratio * t2
                raw_ratio = corner_ratio + curv_w * (dx_ratio - corner_ratio)
            else:
                raw_ratio = corner_ratio
        # Asymmetric EMA: fast attack (0.80) when shrinking lookahead into a corner,
        # responsive release (0.30) when expanding back onto straights.
        alpha_la = 0.80 if raw_ratio < self._smooth_la_ratio else 0.30
        self._smooth_la_ratio = alpha_la * raw_ratio + (1.0 - alpha_la) * self._smooth_la_ratio
        return self._smooth_la_ratio

    def process_frame(
        self,
        frame: np.ndarray,
        dt: float = 1.0 / 25.0,
        draw_overlay: bool = True,
    ) -> FrameResult:
        """Process one raw BGR frame and return Wheel, Speed, and Overlay."""
        t0 = time.perf_counter()

        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[0] == 0
            or frame.shape[1] == 0
            or frame.shape[2] != 3
        ):
            blank = np.zeros((self.cfg.proc_height, self.cfg.proc_width, 3), dtype=np.uint8)
            return FrameResult(
                wheel=float(self._smooth_wheel),
                speed=0.0,
                overlay_frame=blank,
                confidence=0.0,
                track_lost=True,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
                cte=self._last_cte,
            )

        if not math.isfinite(dt) or dt <= 0.0:
            dt = 1.0 / 25.0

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
        bev_gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(bev_gray, cv2.CV_64F).var())
        if self._sharpness_ema is None:
            if lap_var >= 20.0:
                self._sharpness_ema = lap_var
            blur_ratio = 1.0
        else:
            blur_ratio = lap_var / max(self._sharpness_ema, 1.0)
            if lap_var >= 0.65 * self._sharpness_ema:
                self._sharpness_ema = 0.04 * lap_var + 0.96 * self._sharpness_ema
        d_scale = float(np.clip((blur_ratio - 0.55) / 0.20, 0.0, 1.0))
        is_blurry = blur_ratio < 0.72
        self._last_blur_d_scale = d_scale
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
                walls_mask=walls_mask,
            )
            dash_conf = self._compute_dash_confidence(chained_pts)
        else:
            # Weak or single-sided borders: first inspect unconstrained dashes to see if dashes are strong
            raw_chain = self._chain_bev_dashes(bev_mask, asphalt_corridor, walls_mask=walls_mask)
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
                    walls_mask=walls_mask,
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
                    walls_mask=walls_mask,
                )
                dash_conf = self._compute_dash_confidence(chained_pts)

        dash_count = len(chained_pts)

        # Phase 1: Treat high-confidence corridor edges as a full valid lane (no speed penalty)
        using_edge_lane = edge_conf >= self.cfg.edge_lane_conf_thresh
        using_weak_fallback = (dash_count < 2) and not using_edge_lane

        using_asphalt_fallback = False
        use_wall_turn_hold = False
        hold_expired_stop = False
        is_horizontal_u_arch = False
        horiz_tangent_origin: Optional[tuple[float, float]] = None
        horiz_unit_tangent: Optional[tuple[float, float]] = None
        edge_blend_x: Optional[float] = None
        poly_min_y: Optional[float] = None
        min_obs_y: Optional[float] = None
        extra_far_dashes: list[tuple[float, float]] = []
        has_dual_border_lock = (
            len(left_curve_bev) >= 2
            and len(right_curve_bev) >= 2
            and edge_conf >= 0.72
        )
        # V3 Dual-Edge Dash Anchor Guard: reject dual-edge (L+R) with dashes == 0
        # immediately on cold entry or when breaking Wall-Hold (prevents empty pink
        # islands from forming CONF 75% live lanes). While actively tracking a
        # dash-anchored lane, tolerate up to 2 consecutive dash-dropout blink frames
        # and reject from the 3rd consecutive frame onward.
        if dash_count == 0 and has_dual_border_lock:
            if self._wall_fallback_hold_frames > 0 or not self._has_dash_anchor:
                has_dual_border_lock = False
                edge_center_pts = []
            else:
                self._d0_dual_streak += 1
                if self._d0_dual_streak >= 3:
                    has_dual_border_lock = False
                    edge_center_pts = []
        elif dash_count >= 1:
            self._d0_dual_streak = 0
        # Unified Wall-Hold cap: 40 frames (1.60s) when on-surface with a clear outer wall
        # (len(edge_center_pts) >= 2 or walls_px >= 800), dropping to 20 frames (0.80s) only
        # after 3 consecutive low-wall frames (0.12s debounce against 1-2 frame glare/lighting blips).
        # Off-surface (empty corridor) always triggers immediate frame-1 TRACK LOST.
        walls_px = int(np.count_nonzero(walls_mask)) if walls_mask is not None else 0
        has_clear_wall_now = (len(edge_center_pts) >= 2) or (walls_px >= self.cfg.wall_hold_min_walls_px)
        if has_clear_wall_now:
            self._low_walls_streak = 0
        else:
            self._low_walls_streak += 1
        has_clear_wall = has_clear_wall_now or (self._low_walls_streak < 3)
        max_hold = (
            self.cfg.wall_hold_border_max_frames
            if has_clear_wall
            else self.cfg.wall_hold_max_frames
        )
        prev_hold = self._wall_fallback_hold_frames
        if dash_count >= 2:
            if prev_hold > 0 or self._last_track_lost:
                # Full state hygiene reset on HOLD/LOST -> PP recovery: clear stale
                # wall-hold polynomial, target_x, and derivative memory so exit never kicks.
                self._smooth_poly = None
                self._smooth_target_x = None
                self._has_prev_cte = False
                self._smooth_d_cte = 0.0
            self._wall_fallback_hold_frames = 0
            track_lost = False
            confidence = max(min(1.0, dash_count / 4.0), edge_conf * 0.85)
            max_fit = self.cfg.max_poly_fit_dashes
            if max_fit > 0 and dash_count > max_fit:
                fit_dashes = chained_pts[:max_fit]
                extra_far_dashes = chained_pts[max_fit:]
                poly_min_y = min(p[1] for p in fit_dashes)
            else:
                fit_dashes = chained_pts

            fit_xs = [p[0] for p in fit_dashes]
            fit_ys = [p[1] for p in fit_dashes]
            y_span_fit = float(max(fit_ys) - min(fit_ys))
            min_obs_y = float(min(fit_ys))
            has_arch_fold = any(
                fit_ys[k + 1] > fit_ys[k] + 1.0 for k in range(len(fit_ys) - 1)
            )

            # Near-horizontal / U-arch dash guard: when dashes lie nearly flat (y_span < 14 px,
            # or y_span < 24 px with <= 3 dashes) or fold downward around a 180-deg U-turn arch
            # (has_arch_fold), x(y) is ill-conditioned; project along the geometric unit tangent
            # of the ordered dash chain when horizontal progression is real (|dx| >= 12 px).
            if y_span_fit < 14.0 or (len(fit_dashes) <= 3 and y_span_fit < 24.0) or has_arch_fold:
                is_horizontal_u_arch = True
                turn_ref = self._smooth_wheel - 50.0
                if abs(turn_ref) < 10.0:
                    turn_ref = self._last_valid_wheel - 50.0
                if turn_ref >= 10.0:
                    lead_x = float(max(fit_xs))
                elif turn_ref <= -10.0:
                    lead_x = float(min(fit_xs))
                else:
                    lead_x = float(fit_dashes[-1][0])
                dx_chain = float(fit_dashes[-1][0] - fit_dashes[0][0])
                dy_fwd = float(fit_dashes[0][1] - fit_dashes[-1][1])
                if abs(dx_chain) >= 12.0:
                    norm = math.hypot(dx_chain, dy_fwd)
                    if norm > 1e-6:
                        horiz_tangent_origin = (float(fit_dashes[-1][0]), float(fit_dashes[-1][1]))
                        horiz_unit_tangent = (dx_chain / norm, -dy_fwd / norm)
                poly_coeffs = (0.0, 0.0, lead_x)
                self._smooth_poly = poly_coeffs
            else:
                if edge_conf >= 0.75 and dash_conf < 0.55 and len(edge_center_pts) >= 3:
                    # Strong borders + weak/noisy dashes -> fuse edge centers with dashes
                    fused_pts = list(fit_dashes) + list(edge_center_pts)
                    xs_px = np.array([p[0] for p in fused_pts], dtype=np.float64)
                    ys_px = np.array([p[1] for p in fused_pts], dtype=np.float64)
                else:
                    xs_px = np.array([p[0] for p in fit_dashes], dtype=np.float64)
                    ys_px = np.array([p[1] for p in fit_dashes], dtype=np.float64)
                min_obs_y = float(np.min(ys_px))
                poly_coeffs = self._fit_and_smooth_bev_poly(xs_px, ys_px)
        elif dash_count == 1 and len(edge_center_pts) >= 2:
            track_lost = False
            using_asphalt_fallback = using_weak_fallback
            confidence = max(0.60, edge_conf * 0.80)
            single_border = bool(left_curve_bev) ^ bool(right_curve_bev)
            ec_dx = float(edge_center_pts[-1][0] - edge_center_pts[0][0])
            ec_dy = max(1e-6, float(edge_center_pts[0][1] - edge_center_pts[-1][1]))
            ec_angle_deg = math.degrees(math.atan2(ec_dx, ec_dy))
            hold_wheel = (
                self._effective_wall_hold_wheel()
                if (self._wall_fallback_hold_frames == 0 and (single_border or not has_dual_border_lock))
                else self._last_valid_wheel
            )
            hold_turn = hold_wheel - 50.0
            still_angled_into_hold_turn = (
                self._wall_fallback_hold_frames > 0
                and abs(hold_turn) >= 25.0
                and abs(ec_angle_deg) >= 38.0
                and (ec_angle_deg * hold_turn) > 0.0
            )
            if has_dual_border_lock and not still_angled_into_hold_turn and not is_blurry:
                self._wall_fallback_hold_frames = 0
            elif still_angled_into_hold_turn:
                # Mirror d==0 slope guard: while centerline still angles >=38 deg into
                # the turn, a single stray dash + dual borders must NOT break Hold early;
                # cap at wall_hold_max_frames - 1 (19) to avoid blind-hold debt.
                self._wall_fallback_hold_frames = min(
                    self._wall_fallback_hold_frames + 1,
                    max(1, self.cfg.wall_hold_max_frames - 1),
                )
                use_wall_turn_hold = True
            elif (
                (self._wall_fallback_hold_frames > 0 or single_border or not has_dual_border_lock)
                and self._wall_fallback_hold_frames < max_hold
                and abs(hold_turn) >= 25.0
            ):
                # Symmetric single-wall Hold: coming from a sharp turn (>=25% from center),
                # a weak single-border/1-dash estimate must NOT straighten steering or
                # overwrite _last_valid_wheel; hold cleanly within the max_hold cap.
                self._last_valid_wheel = hold_wheel
                self._wall_fallback_hold_frames += 1
                use_wall_turn_hold = True
            elif self._wall_fallback_hold_frames >= max_hold:
                # Hold expired without real track re-acquisition (dash_count>=2 or dual borders)
                hold_expired_stop = True
                track_lost = True
                confidence = 0.0
            if hold_expired_stop:
                poly_coeffs = self._smooth_poly
            else:
                if (prev_hold > 0 or self._last_track_lost) and not use_wall_turn_hold:
                    self._smooth_poly = None
                    self._smooth_target_x = None
                    self._has_prev_cte = False
                    self._smooth_d_cte = 0.0
                ex = np.array([p[0] for p in edge_center_pts], dtype=np.float64)
                ey = np.array([p[1] for p in edge_center_pts], dtype=np.float64)
                min_obs_y = float(np.min(ey))
                poly_coeffs = self._fit_and_smooth_bev_poly(ex, ey)
                edge_blend_x = chained_pts[0][0]
        elif len(edge_center_pts) >= 2:
            track_lost = False
            using_asphalt_fallback = using_weak_fallback
            confidence = max(0.45, edge_conf * 0.75)
            single_border = bool(left_curve_bev) ^ bool(right_curve_bev)
            ec_dx = float(edge_center_pts[-1][0] - edge_center_pts[0][0])
            ec_dy = max(1e-6, float(edge_center_pts[0][1] - edge_center_pts[-1][1]))
            ec_angle_deg = math.degrees(math.atan2(ec_dx, ec_dy))
            hold_wheel = (
                self._effective_wall_hold_wheel()
                if (self._wall_fallback_hold_frames == 0 and (single_border or not has_dual_border_lock))
                else self._last_valid_wheel
            )
            hold_turn = hold_wheel - 50.0
            still_angled_into_hold_turn = (
                self._wall_fallback_hold_frames > 0
                and abs(hold_turn) >= 25.0
                and abs(ec_angle_deg) >= 38.0
                and (ec_angle_deg * hold_turn) > 0.0
            )
            if has_dual_border_lock and not still_angled_into_hold_turn and not is_blurry:
                self._wall_fallback_hold_frames = 0
            elif still_angled_into_hold_turn:
                # Dual/edge-center Hold while centerline still angles >=38 deg into the turn:
                # cap at wall_hold_max_frames - 1 (19) so visible angled borders never
                # accumulate blind-hold debt past the 20f low-wall threshold.
                self._wall_fallback_hold_frames = min(
                    self._wall_fallback_hold_frames + 1,
                    max(1, self.cfg.wall_hold_max_frames - 1),
                )
                use_wall_turn_hold = True
            elif (
                (self._wall_fallback_hold_frames > 0 or single_border or not has_dual_border_lock)
                and self._wall_fallback_hold_frames < max_hold
                and abs(hold_turn) >= 25.0
            ):
                # Symmetric single-wall Hold (and dual-border Hold while centerline still
                # angles >=38 deg into the turn): hold cleanly within max_hold cap.
                self._last_valid_wheel = hold_wheel
                self._wall_fallback_hold_frames += 1
                use_wall_turn_hold = True
            elif self._wall_fallback_hold_frames >= max_hold:
                # Hold expired without real track re-acquisition (dash_count>=2 or straightened dual borders)
                hold_expired_stop = True
                track_lost = True
                confidence = 0.0
            if hold_expired_stop:
                poly_coeffs = self._smooth_poly
            else:
                if (prev_hold > 0 or self._last_track_lost) and not use_wall_turn_hold:
                    self._smooth_poly = None
                    self._smooth_target_x = None
                    self._has_prev_cte = False
                    self._smooth_d_cte = 0.0
                ex = np.array([p[0] for p in edge_center_pts], dtype=np.float64)
                ey = np.array([p[1] for p in edge_center_pts], dtype=np.float64)
                min_obs_y = float(np.min(ey))
                poly_coeffs = self._fit_and_smooth_bev_poly(ex, ey)
        else:
            # Asphalt Center-of-Mass fallback before going blind
            asphalt_center_x = self._asphalt_mass_center(asphalt_corridor)
            if asphalt_center_x is not None:
                hold_wheel = (
                    self._effective_wall_hold_wheel()
                    if (self._wall_fallback_hold_frames == 0 and dash_count <= 1)
                    else self._last_valid_wheel
                )
                last_turn = hold_wheel - 50.0
                # Wall-Fallback Turn Hold (asphalt fallback, conf=0.25, d<=1): when facing a
                # horizontal blocking wall immediately after a sharp turn (|last_valid_wheel-50| >= 25%),
                # hold turn direction for at most max_hold consecutive frames (40f w/ clear wall, 20f otherwise)
                # while still on the mat instead of centering straight into the wall.
                if (
                    dash_count <= 1
                    and abs(last_turn) >= 25.0
                    and self._wall_fallback_hold_frames < max_hold
                ):
                    self._last_valid_wheel = hold_wheel
                    self._wall_fallback_hold_frames += 1
                    use_wall_turn_hold = True
                elif self._wall_fallback_hold_frames >= max_hold:
                    # Hard stop: max_hold expired while still in fallback (conf <= 0.25)
                    hold_expired_stop = True
                else:
                    # Guard: during a sharp turn, never let a low-confidence fallback jump
                    # across the outer border onto the bright floor on the opposite side.
                    if (
                        abs(last_turn) >= 20.0
                        and (asphalt_center_x - bw * 0.5) * last_turn < 0.0
                    ):
                        if self._prev_corridor_center_x is not None:
                            asphalt_center_x = self._prev_corridor_center_x
                        else:
                            asphalt_center_x = bw * (0.25 if last_turn < 0.0 else 0.75)
                if hold_expired_stop:
                    track_lost = True
                    using_asphalt_fallback = True
                    confidence = 0.0
                    poly_coeffs = self._smooth_poly
                else:
                    track_lost = False
                    using_asphalt_fallback = True
                    confidence = 0.25
                    poly_coeffs = (0.0, 0.0, asphalt_center_x)
                    self._smooth_poly = poly_coeffs
            else:
                if self._wall_fallback_hold_frames >= max_hold:
                    hold_expired_stop = True
                elif self._wall_fallback_hold_frames > 0:
                    # Do NOT reset active Hold counter on transient None frames;
                    # keep advancing toward max_hold so interleaved glare cannot bypass cap.
                    self._wall_fallback_hold_frames += 1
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
            self._last_bumper_offset = 0.0
            raw_wheel = self._last_valid_wheel
            self._smooth_speed = self.cfg.min_speed
            speed = 0.0 if hold_expired_stop else self.cfg.recovery_speed
        else:
            a, b, c = poly_coeffs
            chain_y_span = (
                float(max(p[1] for p in chained_pts) - min(p[1] for p in chained_pts))
                if len(chained_pts) >= 2
                else 0.0
            )
            # Estimate far point first so straightaway lookahead can adapt smoothly.
            # Never extrapolate a 5-dash steering polynomial past the 5th dash; instead use
            # raw detected dashes 6..8 when present so early braking remains accurate.
            raw_y_far = float(int(bh * (1.0 - self.cfg.far_lookahead_ratio)))
            y_far_pre = max(raw_y_far, float(road_min_y)) if road_min_y is not None else raw_y_far
            if poly_min_y is not None:
                y_far_pre = max(y_far_pre, float(poly_min_y))
            y_far_pre = float(np.clip(y_far_pre, 0.0, bh * 0.65))
            x_far_pre = self._eval_poly(poly_coeffs, y_far_pre)
            est_near_y = bh * (1.0 - self._smooth_la_ratio)
            est_near_x = self._eval_poly(poly_coeffs, est_near_y)
            pre_far_dx = abs(x_far_pre - est_near_x)
            pre_far_dy = max(12.0, est_near_y - y_far_pre)
            if extra_far_dashes:
                raw_far_pt = max(extra_far_dashes, key=lambda p: abs(p[0] - est_near_x))
                pre_far_dx = max(pre_far_dx, abs(raw_far_pt[0] - est_near_x))

            has_pre_horizon = (pre_far_dy >= 35.0) or (dash_count >= 3 and chain_y_span >= 55.0)
            la_ratio = self._compute_lookahead_ratio(
                a,
                using_asphalt_fallback,
                far_dx=pre_far_dx,
                has_straight_horizon=has_pre_horizon,
                dash_count=dash_count,
            )
            la_y = bh * (1.0 - la_ratio)
            # Hard clamp: never extrapolate >40 px above highest observed dash/edge
            # (prevents -539 px blow-ups while keeping diagonal turn-entry tangents intact).
            if min_obs_y is not None:
                la_y = max(la_y, min_obs_y - 40.0)
            if horiz_tangent_origin is not None and horiz_unit_tangent is not None:
                arc_len = max(0.0, horiz_tangent_origin[1] - la_y)
                raw_target_x = float(
                    np.clip(
                        horiz_tangent_origin[0] + horiz_unit_tangent[0] * arc_len,
                        -40.0,
                        bw + 40.0,
                    )
                )
            else:
                raw_target_x = float(np.clip(a * (la_y ** 2) + b * la_y + c, -40.0, bw + 40.0))
            if edge_blend_x is not None:
                raw_target_x = 0.55 * raw_target_x + 0.45 * edge_blend_x

            # Temporal jump guard: reject single-frame opposite-side target glitches on weak locks,
            # but never freeze genuine S/U-bend transitions when >=3 dashes confirm the new turn.
            bev_center_x = bw * 0.5
            if self._smooth_target_x is None:
                self._smooth_target_x = raw_target_x
                self._target_jump_strikes = 0
            else:
                confirmed_multi_dash = dash_count >= 3 and confidence >= 0.75
                cross_flip = (raw_target_x - bev_center_x) * (self._smooth_target_x - bev_center_x) < 0.0
                if (
                    not confirmed_multi_dash
                    and cross_flip
                    and abs(raw_target_x - self._smooth_target_x) > self.cfg.target_x_max_jump_px
                    and self._target_jump_strikes < 1
                ):
                    self._target_jump_strikes += 1
                else:
                    self._target_jump_strikes = 0
                    tx_alpha = self.cfg.target_x_ema_alpha
                    self._smooth_target_x = tx_alpha * raw_target_x + (1.0 - tx_alpha) * self._smooth_target_x
            target_x = self._smooth_target_x
            near_target_bev = (target_x, la_y)

            if (
                using_asphalt_fallback != self._last_fallback
                or (prev_hold > 0 and not use_wall_turn_hold)
                or self._last_track_lost
            ):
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

            # Phase 2: Far-Lookahead braking point (clamped to supported observed vertical span
            # so deg=2 parabola never extrapolates wildly above top dash; augmented by raw dashes 6+)
            y_far_min = float(min_obs_y) if min_obs_y is not None else 0.0
            y_far = float(np.clip(max(y_far_pre, y_far_min), 0.0, la_y))
            x_far = float(np.clip(self._eval_poly(poly_coeffs, y_far), -40.0, bw + 40.0))
            if extra_far_dashes:
                raw_brake_pt = max(extra_far_dashes, key=lambda p: abs(p[0] - target_x))
                if abs(raw_brake_pt[0] - target_x) > abs(x_far - target_x):
                    x_far = float(np.clip(raw_brake_pt[0], -40.0, bw + 40.0))
                    y_far = min(la_y, raw_brake_pt[1])
            far_target_bev = (x_far, y_far)

            # Strictly 3 clean active steering layers: Pure Pursuit + D-term + gentle Virtual Bumper
            is_bend_guard = False
            if use_wall_turn_hold:
                bumper_offset = 0.0
                self._last_bumper_offset = 0.0
                raw_wheel = float(np.clip(self._last_valid_wheel, 0.0, 100.0))
            else:
                # Symmetric Continuous C0 Bend / Cross-Center Entry Guard (PP mode, d >= 3):
                # smoothly ramps guard_alpha in [0.0, 1.0] across |bend_dx| in [30, 52] px
                # (or cross-center |far_err| in [10, 32] px) so there is zero step chatter
                # while strong opposite bends (>=52 px) clamp eff_tx to center, zero opposing
                # dT/bumper, and lock speed to corner floor (guard_alpha >= 0.5).
                near_err = target_x - bev_center_x
                far_err = x_far - bev_center_x
                bend_dx = x_far - target_x
                guard_alpha = 0.0
                if not using_asphalt_fallback and dash_count >= 3 and abs(near_err) >= 8.0:
                    if (bend_dx * near_err) < 0.0:
                        guard_alpha = max(
                            guard_alpha,
                            float(np.clip((abs(bend_dx) - 30.0) / 22.0, 0.0, 1.0)),
                        )
                    if (near_err * far_err) < 0.0:
                        guard_alpha = max(
                            guard_alpha,
                            float(np.clip((abs(far_err) - 10.0) / 22.0, 0.0, 1.0)),
                        )
                is_bend_guard = guard_alpha >= 0.5
                if guard_alpha > 0.0:
                    bend_target_x = (
                        max(x_far, bev_center_x) if bend_dx > 0.0 else min(x_far, bev_center_x)
                    )
                    eff_tx = (1.0 - guard_alpha) * target_x + guard_alpha * bend_target_x
                    eff_y = (1.0 - guard_alpha) * la_y + guard_alpha * y_far
                    pp_wheel = self._apply_pp_center_softening(
                        self._compute_pure_pursuit_wheel(eff_tx, eff_y)
                    )
                else:
                    pp_wheel = self._apply_pp_center_softening(
                        self._compute_pure_pursuit_wheel(target_x, la_y)
                    )
                d_term = float(np.clip(self.cfg.kd_cte * d_cte, -14.0, 14.0)) * d_scale
                if guard_alpha > 0.0 and (d_term * bend_dx) < 0.0:
                    d_term *= (1.0 - guard_alpha)
                bumper_offset = self._compute_virtual_bumper_offset(bw, bh, edge_conf)
                # Return-aware Virtual Bumper: keep full wall repulsion while drifting
                # toward a border, but smoothly suppress it when d_cte shows the car is
                # already returning toward the centerline (prevents 0%/100% over-pinning
                # and straightaway limit-cycle throws under RTSP latency).
                if bumper_offset != 0.0 and (bumper_offset * d_cte) < 0.0:
                    ret_rate = abs(d_cte)
                    if ret_rate > 0.15:
                        bmp_scale = float(np.clip((0.55 - ret_rate) / 0.40, 0.0, 1.0))
                        bumper_offset *= bmp_scale
                if guard_alpha > 0.0 and (bumper_offset * near_err) > 0.0:
                    bumper_offset *= (1.0 - guard_alpha)
                self._last_bumper_offset = bumper_offset

                raw_wheel = float(
                    np.clip(
                        pp_wheel + d_term + bumper_offset,
                        0.0,
                        100.0,
                    )
                )
                # H6 guard: during an active sharp-turn Hold (|lastW - 50| >= 25%),
                # reversing to the opposite side of center requires confirmed lock
                # (d >= 3 or dual borders). Weak d == 2 blobs without dual borders
                # (e.g. run28 f=1203, run54 f=949) must stay in Hold instead of flipping.
                if (
                    prev_hold > 0
                    and abs(self._last_valid_wheel - 50.0) >= 25.0
                    and dash_count == 2
                    and not has_dual_border_lock
                    and (raw_wheel - 50.0) * (self._last_valid_wheel - 50.0) < 0.0
                ):
                    if prev_hold < max_hold:
                        self._wall_fallback_hold_frames = prev_hold + 1
                        use_wall_turn_hold = True
                        bumper_offset = 0.0
                        self._last_bumper_offset = 0.0
                        raw_wheel = float(np.clip(self._last_valid_wheel, 0.0, 100.0))
                    else:
                        hold_expired_stop = True
                        track_lost = True
                        confidence = 0.0
                        bumper_offset = 0.0
                        self._last_bumper_offset = 0.0
                        raw_wheel = float(np.clip(self._last_valid_wheel, 0.0, 100.0))
            if not track_lost and not use_wall_turn_hold and confidence >= 0.45:
                self._last_valid_wheel = raw_wheel

            if hold_expired_stop:
                self._smooth_speed = self.cfg.min_speed
                speed = 0.0
            else:
                # Evaluate speed bend/offset across a guaranteed >=40 px vertical span
                # so high straightaway la (0.49-0.60) never collapses far_dy to 12 px and
                # produces a fake far_dx=0 surge right before a turn (e.g. run60 f=99..101).
                y_spd_ref = min(float(bh - 1), max(la_y, y_far + 40.0))
                x_spd_ref = float(np.clip(self._eval_poly(poly_coeffs, y_spd_ref), -40.0, bw + 40.0))
                spd_far_dy = max(12.0, y_spd_ref - y_far)
                spd_far_dx = max(abs(x_far - target_x), abs(x_far - x_spd_ref))
                far_dy_actual = max(12.0, la_y - y_far)
                # Relax straightaway horizon from 0.42*bh to 0.48*bh ONLY when all
                # 4 straightness gates pass simultaneously (prevents pre-turn surges).
                is_genuinely_straight = (
                    abs(raw_wheel - 50.0) <= 15.0
                    and spd_far_dx < 12.0
                    and abs(a) < 0.0015
                    and not is_bend_guard
                )
                horizon_y_limit = (0.48 if is_genuinely_straight else 0.42) * float(bh)
                reaches_forward_horizon = max(y_far, y_far_min) <= horizon_y_limit
                has_spd_horizon = reaches_forward_horizon and (
                    (far_dy_actual >= 35.0)
                    or (spd_far_dy >= 35.0 and dash_count >= 4 and chain_y_span >= 85.0)
                    or (
                        is_genuinely_straight
                        and spd_far_dy >= 35.0
                        and dash_count >= 3
                        and chain_y_span >= 70.0
                    )
                )
                raw_speed = self._compute_speed(
                    wheel=raw_wheel,
                    curvature_a=a,
                    far_dx=spd_far_dx,
                    far_dy=spd_far_dy,
                    fallback=(
                        using_asphalt_fallback
                        or is_horizontal_u_arch
                        or use_wall_turn_hold
                        or is_bend_guard
                    ),
                    has_straight_horizon=has_spd_horizon,
                )
                # Asymmetric speed slew: immediate braking (fast-attack), smooth acceleration
                # (slow-release, alpha=0.22) so brief 1-2 frame d=3 dips cannot inject throttle pulses.
                if raw_speed < self._smooth_speed:
                    self._smooth_speed = raw_speed
                else:
                    self._smooth_speed = 0.22 * raw_speed + 0.78 * self._smooth_speed
                speed = self._smooth_speed

        if not track_lost and not use_wall_turn_hold and not using_asphalt_fallback and dash_count >= 1:
            self._has_dash_anchor = True
            self._d0_dual_streak = 0
        elif track_lost or use_wall_turn_hold or using_asphalt_fallback:
            self._has_dash_anchor = False
            self._d0_dual_streak = 0

        self._last_track_lost = track_lost
        prev_wheel = self._smooth_wheel
        alpha_w = self.cfg.wheel_ema_alpha
        ema_wheel = alpha_w * raw_wheel + (1.0 - alpha_w) * prev_wheel
        max_step = float(np.clip(self.cfg.max_wheel_step_pct * (dt * 25.0), 14.0, 32.0))
        slew_wheel = float(np.clip(ema_wheel, prev_wheel - max_step, prev_wheel + max_step))
        self._smooth_wheel = slew_wheel
        wheel = float(np.clip(self._smooth_wheel, 0.0, 100.0))
        speed = float(np.clip(speed, 0.0, 100.0))

        # Update conservative 4-frame same-side sharp-turn memory (PP mode only)
        if (prev_hold > 0 and not use_wall_turn_hold) or track_lost:
            self._clear_sharp_turn_memory()
        elif not use_wall_turn_hold:
            if not using_asphalt_fallback and confidence >= 0.45:
                if 45.0 <= wheel <= 55.0:
                    self._clear_sharp_turn_memory()
                elif abs(wheel - 50.0) >= 30.0:
                    cur_dir = 1 if wheel > 50.0 else -1
                    if cur_dir != self._sharp_turn_dir:
                        self._sharp_turn_dir = cur_dir
                        self._sharp_turn_streak = 1
                        self._recent_sharp_turn_wheel = None
                        self._recent_sharp_turn_age = 999
                    else:
                        self._sharp_turn_streak += 1
                    if self._sharp_turn_streak >= 2:
                        self._recent_sharp_turn_wheel = wheel
                        self._recent_sharp_turn_age = 0
                else:
                    cur_dir = 1 if wheel > 50.0 else -1
                    if self._recent_sharp_turn_wheel is not None:
                        mem_dir = 1 if self._recent_sharp_turn_wheel > 50.0 else -1
                        if cur_dir != mem_dir:
                            self._clear_sharp_turn_memory()
                        else:
                            self._sharp_turn_streak = 0
                            self._recent_sharp_turn_age += 1
                            if self._recent_sharp_turn_age > 4:
                                self._clear_sharp_turn_memory()
                    else:
                        self._sharp_turn_streak = 0
                        self._sharp_turn_dir = 0
            elif self._recent_sharp_turn_wheel is not None:
                self._recent_sharp_turn_age += 1
                if self._recent_sharp_turn_age > 4:
                    self._clear_sharp_turn_memory()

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
        valid = self._bev_valid_bool

        # Reject completely blank / covered-lens frames (evaluating valid FOV pixels only)
        if int(np.count_nonzero(valid)) < 100 or (
            max(float(np.std(L[valid])), float(np.std(A[valid]))) < 4.0
            and int(np.ptp(L[valid])) < 30
        ):
            empty = np.zeros_like(L)
            return empty, empty, empty, None

        polarity = self._resolve_polarity(bev_lab)
        self._active_polarity = polarity
        bh = L.shape[0]
        valid_bot = valid[bh // 2:, :]
        bot_l_valid = L[bh // 2:, :][valid_bot]
        l_median = float(np.median(bot_l_valid)) if bot_l_valid.size > 0 else float(np.median(L[valid]))
        neutral_a = (A >= self.cfg.lab_a_min) & (A <= self.cfg.lab_a_max)
        neutral_b = (B >= self.cfg.lab_b_min) & (B <= self.cfg.lab_b_max)

        if self._is_dark_lines(polarity):
            if polarity == "black_on_pink":
                Ai = A.astype(np.int16)
                Bi = B.astype(np.int16)
                l_ref = float(np.percentile(L[valid], 75)) if np.any(valid) else 130.0
                scale = float(np.clip((l_ref - 55.0) / (130.0 - 55.0), 0.0, 1.0))
                a_min = int(round(133.0 + 3.0 * scale))
                ab_min = int(round(10.0 + 3.0 * scale))
                l_min = int(round(38.0 + 17.0 * scale))
                glare_l_min = int(round(95.0 + 40.0 * scale))
                bh_thresh = max(12, int(round(self.cfg.blackhat_thresh * (0.65 + 0.35 * scale))))

                pink_core = (Ai >= a_min) & ((Ai - Bi) >= ab_min) & (L >= l_min) & valid
                pink_glare = (L >= glare_l_min) & (Ai >= 130) & (Bi <= 130) & valid
                if int(np.count_nonzero(pink_core)) < 400:
                    # Car left the pink mat (e.g. wood table/floor) -> trigger TRACK LOST safely
                    empty = np.zeros_like(L)
                    return empty, empty, empty, empty

                pink_surf = pink_core | pink_glare
                mat_raw = np.where(
                    pink_surf,
                    np.uint8(255),
                    np.uint8(0),
                )
                mat_mask = cv2.morphologyEx(mat_raw, cv2.MORPH_CLOSE, self._pink_close_kernel)
                mat_mask = cv2.bitwise_and(mat_mask, self._bev_valid_mask)
                # Minimal 1px erosion protects outer borders near the mat edge;
                # slightly stronger 3px erosion for dashes rejects jagged mat-edge artifacts.
                mat_border_mask = cv2.erode(mat_mask, self._pink_border_erode_kernel)
                mat_dash_mask = cv2.erode(mat_mask, self._pink_dash_erode_kernel)

                l_pink_p75 = float(np.percentile(L[pink_core], 75))
                # Fill out-of-FOV triangles with surface L before blackhat so the FOV diagonal
                # boundary never creates a false dark-stroke step edge.
                l_for_bh = np.where(valid, L, np.uint8(round(l_pink_p75)))
                blackhat = cv2.morphologyEx(l_for_bh, cv2.MORPH_BLACKHAT, self._blackhat_kernel)
                # Suppress glare-adjacent saturated pink false strokes (high A + moderate L)
                glare_side_pink = (Ai >= 154) & (L >= 78)
                strokes = np.where(
                    (blackhat >= bh_thresh)
                    & (L <= max(105, int(l_pink_p75 - 16)))
                    & (~glare_side_pink)
                    & (mat_border_mask > 0)
                    & valid,
                    np.uint8(255),
                    np.uint8(0),
                )
            else:
                mat_mask = None
                mat_dash_mask = None
                pink_surf = None
                # Use 75th-percentile L over valid FOV pixels (immune to dark floor tiles and
                # out-of-FOV black triangles) so motion-blurred grey dashes in turns stay visible.
                l_white_p75 = (
                    float(np.percentile(bot_l_valid, 75))
                    if bot_l_valid.size > 0
                    else float(np.percentile(L[valid], 75))
                )
                if self.cfg.lock_white_polarity and l_white_p75 < float(self.cfg.white_road_l_min):
                    # Car left the white mat onto darker lab floor -> trigger TRACK LOST safely
                    empty = np.zeros_like(L)
                    return empty, empty, empty, empty
                l_for_bh = np.where(valid, L, np.uint8(round(l_white_p75)))
                blackhat = cv2.morphologyEx(l_for_bh, cv2.MORPH_BLACKHAT, self._blackhat_kernel)
                strokes = np.where(
                    (blackhat >= self.cfg.blackhat_thresh)
                    & (L <= max(165, int(l_white_p75 - 14)))
                    & valid,
                    np.uint8(255),
                    np.uint8(0),
                )

            # Seal narrow glare cracks ONLY for border-vs-dash connected-component classification;
            # keep original un-closed `strokes` pixels for exact dash centroids and border edges.
            strokes_closed = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, self._glare_close_kernel)
            num_c, labels_c, stats_c, _ = cv2.connectedComponentsWithStats(strokes_closed, 8)
            border_region = np.zeros_like(strokes)
            for cid in range(1, num_c):
                area_c = int(stats_c[cid, cv2.CC_STAT_AREA])
                w_c = int(stats_c[cid, cv2.CC_STAT_WIDTH])
                h_c = int(stats_c[cid, cv2.CC_STAT_HEIGHT])
                span_c = max(w_c, h_c)
                if (span_c > self.cfg.bw_max_dash_dim and area_c >= 30) or area_c > self.cfg.bw_max_dash_area:
                    border_region[labels_c == cid] = 255

            border_mask = cv2.bitwise_and(strokes, border_region)
            rem_strokes = cv2.bitwise_and(strokes, cv2.bitwise_not(border_region))
            num_d, labels_d, stats_d, _ = cv2.connectedComponentsWithStats(rem_strokes, 8)
            dash_mask = np.zeros_like(strokes)
            for did in range(1, num_d):
                if int(stats_d[did, cv2.CC_STAT_AREA]) >= self.cfg.min_bev_dash_area:
                    dash_mask[labels_d == did] = 255

            if mat_dash_mask is not None:
                dash_mask = cv2.bitwise_and(dash_mask, mat_dash_mask)
            dash_mask = cv2.bitwise_and(dash_mask, self._bev_valid_mask)

            # Guard 1 (black_on_pink): Road-surface pink halo check.
            # Genuine centerline dashes sit directly on saturated pink vinyl; decorative
            # sign interiors (white/gray/red) or mat-edge clutter fail the halo check.
            if pink_surf is not None and np.any(dash_mask):
                bh_m, bw_m = dash_mask.shape
                num_h, labels_h, stats_h, _ = cv2.connectedComponentsWithStats(dash_mask, 8)
                for hid in range(1, num_h):
                    x0 = max(0, int(stats_h[hid, cv2.CC_STAT_LEFT]) - 5)
                    y0 = max(0, int(stats_h[hid, cv2.CC_STAT_TOP]) - 5)
                    x1 = min(bw_m, int(stats_h[hid, cv2.CC_STAT_LEFT] + stats_h[hid, cv2.CC_STAT_WIDTH]) + 5)
                    y1 = min(bh_m, int(stats_h[hid, cv2.CC_STAT_TOP] + stats_h[hid, cv2.CC_STAT_HEIGHT]) + 5)
                    comp_roi = (labels_h[y0:y1, x0:x1] == hid).astype(np.uint8) * 255
                    dil_roi = cv2.dilate(comp_roi, self._pink_halo_kernel)
                    ring_roi = (
                        (dil_roi > 0)
                        & (comp_roi == 0)
                        & valid[y0:y1, x0:x1]
                        & (strokes[y0:y1, x0:x1] == 0)
                    )
                    n_ring = int(np.count_nonzero(ring_roi))
                    if n_ring >= 5:
                        pink_ratio = float(np.count_nonzero(ring_roi & pink_surf[y0:y1, x0:x1])) / n_ring
                        if pink_ratio < 0.70:
                            dash_mask[y0:y1, x0:x1][labels_h[y0:y1, x0:x1] == hid] = 0

            # Seal small 2-4px cracks in continuous borders before dilating into solid walls
            border_sealed = cv2.morphologyEx(border_mask, cv2.MORPH_CLOSE, self._border_close_kernel)
            walls = cv2.dilate(border_sealed, self._wall_dilate_kernel)
            walls = cv2.bitwise_and(walls, self._bev_valid_mask)
            if mat_mask is not None:
                surface_raw = np.where((mat_mask > 0) & (walls == 0) & valid, np.uint8(255), np.uint8(0))
            else:
                l_white_thresh = max(90, int(l_median - 48))
                surface_raw = np.where(
                    (L >= l_white_thresh) & neutral_a & neutral_b & (walls == 0) & valid,
                    np.uint8(255),
                    np.uint8(0),
                )
            corridor_raw = self._select_anchor_component(
                surface_raw,
                anchor_x_range=(0.25, 0.75),
                prev_center_x=self._prev_corridor_center_x,
            )
            corridor_raw = cv2.morphologyEx(corridor_raw, cv2.MORPH_CLOSE, self._asphalt_close_kernel)
            corridor_raw = cv2.bitwise_and(corridor_raw, self._bev_valid_mask)
            corridor_raw = self._trim_corridor_leaks(corridor_raw)
            corridor = cv2.erode(corridor_raw, self._asphalt_erode_kernel)
            corridor = cv2.bitwise_and(corridor, self._bev_valid_mask)
            return dash_mask, corridor, corridor_raw, walls

        l_thresh = min(210, max(self.cfg.lab_l_min, int(l_median + self.cfg.lab_l_contrast_delta)))
        white_mask = np.where((L >= l_thresh) & neutral_a & neutral_b & valid, np.uint8(255), np.uint8(0))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self._open_kernel)
        white_mask = cv2.bitwise_and(white_mask, self._bev_valid_mask)

        dark_l = L < max(95, int(l_median + 15))
        asphalt_raw = np.where(dark_l & neutral_a & neutral_b & valid, np.uint8(255), np.uint8(0))
        asphalt_closed = cv2.morphologyEx(asphalt_raw, cv2.MORPH_CLOSE, self._asphalt_close_kernel)
        asphalt_closed = cv2.bitwise_and(asphalt_closed, self._bev_valid_mask)
        corridor_raw = self._select_anchor_component(
            asphalt_closed,
            anchor_x_range=(0.15, 0.85),
            prev_center_x=self._prev_corridor_center_x,
        )
        corridor = cv2.erode(corridor_raw, self._asphalt_erode_kernel)
        corridor = cv2.bitwise_and(corridor, self._bev_valid_mask)

        # Build curb/border walls_mask strictly outside the inner asphalt body:
        # red curbs + outer white curbs + thin asphalt boundary rim, explicitly excluding
        # interior white centerline dashes (which sit inside `corridor`).
        red_curb = (A >= 148) & (L >= 45) & valid
        outer_white_curb = (white_mask > 0) & (corridor == 0)
        corridor_outer = cv2.dilate(corridor_raw, self._wall_dilate_kernel)
        asphalt_rim = (corridor_outer > 0) & (corridor_raw == 0) & valid
        curb_raw = np.where(red_curb | outer_white_curb | asphalt_rim, np.uint8(255), np.uint8(0))
        walls = cv2.morphologyEx(curb_raw, cv2.MORPH_CLOSE, self._border_close_kernel)
        walls = cv2.bitwise_and(walls, cv2.bitwise_not(corridor))
        walls = cv2.bitwise_and(walls, self._bev_valid_mask)
        return white_mask, corridor, corridor_raw, walls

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

        # Arch-closing guard: when left and right borders converge (< 35 px gap),
        # they are two halves of ONE blocking horizontal U-turn arch — do not synthesize
        # fake corridor center points driving straight through the black border wall.
        arch_min_gap = max(35.0, 0.60 * self._lane_half_width_ema)
        arch_closed = False
        if (
            self._smooth_left_poly is not None
            and self._smooth_right_poly is not None
            and self._last_left_y_span is not None
            and self._last_right_y_span is not None
        ):
            yl_max, yl_min = max(self._last_left_y_span), min(self._last_left_y_span)
            yr_max, yr_min = max(self._last_right_y_span), min(self._last_right_y_span)
            ov_top = max(yl_min, yr_min)
            ov_bot = min(yl_max, yr_max)
            if ov_bot >= ov_top:
                for y_chk in np.linspace(ov_top, ov_bot, 8):
                    gap = self._eval_poly(self._smooth_right_poly, float(y_chk)) - self._eval_poly(
                        self._smooth_left_poly, float(y_chk)
                    )
                    if gap < arch_min_gap:
                        arch_closed = True
                        break

        # Prevent curves from ever crossing each other visually; if >4 of 16 samples cross/converge,
        # the two borders are actually ONE horizontal blocking arch closing in front of the car.
        if left_curve and right_curve and self._smooth_left_poly is not None and self._smooth_right_poly is not None:
            orig_l_len, orig_r_len = len(left_curve), len(right_curve)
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
            if (orig_l_len - len(left_curve) >= 4) or (orig_r_len - len(right_curve) >= 4):
                arch_closed = True

        min_ys: list[float] = []
        if left_curve:
            min_ys.append(min(p[1] for p in left_curve))
        if right_curve:
            min_ys.append(min(p[1] for p in right_curve))
        road_min_y = min(min_ys) if min_ys else None

        left_by_y = {int(round(y)): x for x, y in left_pts}
        right_by_y = {int(round(y)): x for x, y in right_pts}
        for yi, xl in left_by_y.items():
            xr = right_by_y.get(yi)
            if xr is not None and (xr - xl) < arch_min_gap:
                arch_closed = True
                break

        if arch_closed:
            return [], left_curve, right_curve, road_min_y

        center_pts: list[tuple[float, float]] = []
        default_hw = self.cfg.default_lane_half_width_px
        min_half_w = max(32.0, 0.62 * default_hw)
        max_meas_hw = 1.25 * default_hw
        ema_lo = 0.75 * default_hw
        ema_hi = 1.15 * default_hw
        for y in rows:
            yi = int(y)
            xl = left_by_y.get(yi)
            xr = right_by_y.get(yi)
            if xl is not None and xr is not None:
                half_w = 0.5 * (xr - xl)
                if min_half_w <= half_w <= max_meas_hw:
                    self._lane_half_width_ema = float(
                        np.clip(
                            0.15 * half_w + 0.85 * self._lane_half_width_ema,
                            ema_lo,
                            ema_hi,
                        )
                    )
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

        # --- Left border update with per-frame anti-swap lock & patience hysteresis ---
        if len(left_pts) >= 4:
            if self._is_border_swap(left_pts, prev_right, is_left=True):
                left_pts = []
                self._smooth_left_poly = None
                self._last_left_y_span = None
                self._left_missed = self.cfg.edge_reacquire_patience + 1
            else:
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

        # --- Right border update with per-frame anti-swap lock & patience hysteresis ---
        if len(right_pts) >= 4:
            if self._is_border_swap(right_pts, prev_left, is_left=False):
                right_pts = []
                self._smooth_right_poly = None
                self._last_right_y_span = None
                self._right_missed = self.cfg.edge_reacquire_patience + 1
            else:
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
        if not center_pts and (left_live or right_live):
            # Arch closed (< 35 px): downgrade edge_conf so fake corridor never masks fallback
            edge_conf = min(edge_conf, 0.30)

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
            return xl, xl + 2.45 * self._lane_half_width_ema
        if right_poly is not None:
            xr = self._eval_poly(right_poly, y)
            return xr - 2.45 * self._lane_half_width_ema, xr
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

    @staticmethod
    def _segment_crosses_wall(
        walls_mask: np.ndarray, x0: float, y0: float, x1: float, y1: float
    ) -> bool:
        """Return True if the straight segment (x0,y0)->(x1,y1) crosses a solid border wall."""
        bh, bw = walls_mask.shape
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(8, int(dist / 3.0))
        for step in range(1, steps):
            t = step / float(steps)
            ix = int(round(x0 + (x1 - x0) * t))
            iy = int(round(y0 + (y1 - y0) * t))
            if 0 <= ix < bw and 0 <= iy < bh and walls_mask[iy, ix] > 0:
                return True
        return False

    def _chain_bev_dashes(
        self,
        bev_mask: np.ndarray,
        asphalt_corridor: np.ndarray,
        left_poly: Optional[tuple[float, float, float]] = None,
        right_poly: Optional[tuple[float, float, float]] = None,
        strict_inner_band: bool = False,
        road_min_y: Optional[float] = None,
        walls_mask: Optional[np.ndarray] = None,
    ) -> list[tuple[float, float]]:
        """Chain dash blobs upwards via Nearest-Neighbor, strictly gated inside the road borders."""
        bh, bw = bev_mask.shape
        # In dark-lines modes (black_on_white / black_on_pink), once borders are locked,
        # _get_road_x_bounds() already gates dashes strictly inside the lane.
        if self._is_dark_lines(self._active_polarity) and (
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

            # Reject stray outer-edge fragments in dark-lines modes when borders aren't locked
            if (
                self._is_dark_lines(self._active_polarity)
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

        # Guard 2: Reject dense 2D icon/sign clusters (a 3-clique where all 3 pairwise
        # distances between 3 candidate blobs are <= 36 px). A 1D dashed centerline
        # (~48 px median pitch) has dist(A, C) ~ 2*pitch >> 36 px and is NEVER rejected,
        # whereas 2D decorative signs shatter into tight triangular clusters <= 36 px.
        if len(candidates) >= 3:
            clique_r2 = 36.0 * 36.0
            n_cand = len(candidates)
            adj = [
                [
                    j
                    for j in range(n_cand)
                    if j != i
                    and (candidates[i][0] - candidates[j][0]) ** 2
                    + (candidates[i][1] - candidates[j][1]) ** 2
                    <= clique_r2
                ]
                for i in range(n_cand)
            ]
            in_2d_cluster = [False] * n_cand
            for i in range(n_cand):
                nbrs = adj[i]
                if len(nbrs) < 2:
                    continue
                for a_idx in range(len(nbrs)):
                    u = nbrs[a_idx]
                    for b_idx in range(a_idx + 1, len(nbrs)):
                        v = nbrs[b_idx]
                        if (
                            (candidates[u][0] - candidates[v][0]) ** 2
                            + (candidates[u][1] - candidates[v][1]) ** 2
                            <= clique_r2
                        ):
                            in_2d_cluster[i] = True
                            in_2d_cluster[u] = True
                            in_2d_cluster[v] = True
            candidates = [c for idx, c in enumerate(candidates) if not in_2d_cluster[idx]]
            if not candidates:
                return []

        # Start at the lowest Y blob (closest to car), using mild 0.15 centering tie-break
        # so a slightly more-centered farther dash cannot steal the seed and chain backward.
        half_bw = bw * 0.5
        start_idx = max(
            range(len(candidates)),
            key=lambda i: candidates[i][1] - 0.15 * abs(candidates[i][0] - half_bw),
        )
        chain: list[tuple[float, float]] = [candidates[start_idx]]
        visited = {start_idx}

        curr_x, curr_y = candidates[start_idx]
        min_d2 = self.cfg.min_chain_step_px ** 2
        max_d2 = self.cfg.max_chain_dist_px ** 2

        while True:
            best_next = -1
            best_d2 = max_d2
            prev_dx = (curr_x - chain[-2][0]) if len(chain) >= 2 else 0.0
            prev_dy = (curr_y - chain[-2][1]) if len(chain) >= 2 else 0.0
            # Never launch step 1 backward toward the car (cy > curr_y + 2.0);
            # allow slight downward arch progression (+10.0) only after step 1 establishes direction.
            max_down_step = 2.0 if len(chain) == 1 else 10.0
            for i, (cx, cy) in enumerate(candidates):
                if i in visited:
                    continue
                if cy >= curr_y + max_down_step:
                    continue
                dx = cx - curr_x
                dy = cy - curr_y
                if len(chain) >= 2:
                    # Enforce forward curve progression on horizontal segments (no >90 deg fold-back)
                    is_horiz_step = abs(dx) > 2.0 * abs(dy)
                    was_horiz = abs(prev_dx) > 2.0 * abs(prev_dy)
                    if (is_horiz_step or was_horiz) and (dx * prev_dx + dy * prev_dy < 0.0):
                        continue

                d2 = dx * dx + dy * dy
                if min_d2 <= d2 <= best_d2:
                    if walls_mask is not None and self._segment_crosses_wall(
                        walls_mask, curr_x, curr_y, cx, cy
                    ):
                        continue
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
        # Reject open-floor blobs (no borders & wider than a physical lane) in dark-lines modes
        if self._is_dark_lines(self._active_polarity):
            row_widths = np.count_nonzero(bottom_half > 0, axis=1)
            valid_rows = row_widths[row_widths > 0]
            max_open_w = min(0.88 * bw, 281.6)
            if len(valid_rows) > 0 and float(np.median(valid_rows)) > max_open_w:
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

        # Vehicle coordinates: origin at rear axle
        x_v = (target_x_bev - bw * 0.5) * scale
        dy_bev_m = max(0.05, (bh - target_y_bev) * scale)

        # Asymmetric physical turning radii mode (live RC car: R_right=0.125m vs R_left=0.180m)
        # Rear-axle-to-BEV-bottom distance = wheelbase_m (0.040m) + camera_blind_spot_m (0.088m) = 0.128m
        if self.cfg.min_turn_radius_right_m > 0.0 and self.cfg.min_turn_radius_left_m > 0.0:
            y_v = self.cfg.wheelbase_m + self.cfg.camera_blind_spot_m + dy_bev_m
            l_d_sq = max(0.015, x_v * x_v + y_v * y_v)
            kappa = (2.0 * x_v) / l_d_sq
            r_min = self.cfg.min_turn_radius_right_m if kappa >= 0.0 else self.cfg.min_turn_radius_left_m
            steer_norm = (kappa * r_min) * self.cfg.steer_gain
            if self.cfg.progressive_steer_alpha > 0.0:
                abs_s = abs(steer_norm)
                if abs_s > 0.50:
                    excess = abs_s - 0.50
                    boosted = min(1.0, abs_s + self.cfg.progressive_steer_alpha * (excess * excess))
                    steer_norm = boosted if steer_norm >= 0.0 else -boosted
        else:
            y_v = self.cfg.camera_blind_spot_m + dy_bev_m
            l_d_sq = max(0.04, x_v * x_v + y_v * y_v)
            delta_rad = math.atan((2.0 * self.cfg.wheelbase_m * x_v) / l_d_sq)
            max_rad = math.radians(self.cfg.max_steer_deg)
            if max_rad <= 1e-6:
                return 50.0
            steer_norm = (delta_rad / max_rad) * self.cfg.steer_gain

        wheel = float(np.clip(50.0 + steer_norm * 50.0, 0.0, 100.0))
        if abs(wheel - 50.0) < self.cfg.steering_deadband_pct:
            return 50.0
        return wheel

    def _apply_pp_center_softening(self, pp_wheel: float) -> float:
        """Localized C1 smoothstep center-softening (|u| < 0.35) preserving exact 1.0x turn-in."""
        c = float(np.clip(self.cfg.pp_center_soft_gain, 1e-3, 1.0))
        if c >= 1.0:
            return pp_wheel
        u = (pp_wheel - 50.0) / 50.0
        au = abs(u)
        if au >= 0.35:
            return pp_wheel
        t = au / 0.35
        s = t * t * (3.0 - 2.0 * t)
        gain = c + (1.0 - c) * s
        return float(np.clip(50.0 + 50.0 * (u * gain), 0.0, 100.0))

    def _compute_virtual_bumper_offset(
        self, bw: int, bh: int, edge_conf: float
    ) -> float:
        """Compute smooth exponential steering repulsion at the lowest observed BEV row.

        Checks `0.96 * bh` first, and only steps upward (down to `0.85 * bh` max) when
        a border has actually exited the bottom of the BEV. Zero downward extrapolation.
        """
        if edge_conf < self.cfg.bumper_min_edge_conf:
            return 0.0

        y_bot = float(int(0.96 * bh))
        y_top_limit = float(int(0.85 * bh))
        car_cx = bw * 0.5
        lane_half_width = max(32.0, self._lane_half_width_ema)
        margin_px = max(1.0, lane_half_width * self.cfg.bumper_margin_pct)
        k = self.cfg.bumper_exponential_k
        denom = max(math.exp(k) - 1.0, 1e-6)

        offset = 0.0
        if self._smooth_left_poly is not None:
            y_l: Optional[float] = y_bot
            if self._last_left_y_span is not None:
                obs_bot = float(max(self._last_left_y_span))
                y_l = min(y_bot, obs_bot) if obs_bot >= y_top_limit else None
            if y_l is not None:
                x_left = self._eval_poly(self._smooth_left_poly, y_l)
                dist_to_left = car_cx - x_left
                if dist_to_left < margin_px:
                    pen = float(np.clip((margin_px - dist_to_left) / margin_px, 0.0, 1.0))
                    offset += self.cfg.max_bumper_steer_pct * ((math.exp(k * pen) - 1.0) / denom)

        if self._smooth_right_poly is not None:
            y_r: Optional[float] = y_bot
            if self._last_right_y_span is not None:
                obs_bot = float(max(self._last_right_y_span))
                y_r = min(y_bot, obs_bot) if obs_bot >= y_top_limit else None
            if y_r is not None:
                x_right = self._eval_poly(self._smooth_right_poly, y_r)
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
        has_straight_horizon: bool = True,
    ) -> float:
        """Early-braking speed controller with far-lookahead, slope, and steering-based floor."""
        if fallback or not has_straight_horizon:
            return self.cfg.min_speed
        if (
            self.cfg.crooked_speed_floor_wheel_pct > 0.0
            and abs(wheel - 50.0) > self.cfg.crooked_speed_floor_wheel_pct
        ):
            return self.cfg.min_speed

        gain_a = self.cfg.curvature_brake_gain
        gain_b = self.cfg.far_offset_brake_gain
        curv_sev = max(0.0, abs(curvature_a) - self.cfg.curvature_deadzone_a) * gain_a
        offset_sev = max(0.0, far_dx - self.cfg.far_offset_deadzone_px) * gain_b
        slope_sev = max(0.0, (far_dx / max(far_dy, 12.0)) - 0.35) * 0.90 if far_dx > 6.0 else 0.0
        far_turn_severity = float(np.clip(max(curv_sev, offset_sev, slope_sev), 0.0, 1.0))

        # Steering-based safety floor: sharp steering (|wheel-50| >= 30% -> <=20% or >=80%)
        # brakes all the way down to min_speed (live corner floor, default 14.8%).
        # Corner-Exit Boost: only relax steering brake penalty when genuine forward visibility
        # exists (far_dy >= 30 px), not in fallback, and both curvature and far slope are low.
        turn_ratio = min(1.0, abs(wheel - 50.0) / 30.0)
        far_slope = far_dx / max(far_dy, 1.0)
        if (
            far_dy >= 30.0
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
        finite_pts = [
            (float(bx), float(by))
            for bx, by in bev_pts
            if math.isfinite(float(bx)) and math.isfinite(float(by))
        ]
        if not finite_pts:
            return []
        arr = np.array(finite_pts, dtype=np.float32).reshape(-1, 1, 2)
        fpv_small = cv2.perspectiveTransform(arr, self._Minv).reshape(-1, 2)

        sx = orig_w / float(self.cfg.proc_width)
        sy = orig_h / float(self.cfg.proc_height)

        out_pts: list[tuple[int, int]] = []
        for x, y in fpv_small:
            if not (math.isfinite(float(x)) and math.isfinite(float(y))):
                continue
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
            if len(fpv_curve) >= 2:
                curve_np = np.array(fpv_curve, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [curve_np], isClosed=False, color=(0, 255, 255), thickness=thickness)

            la_ratio = self._smooth_la_ratio
            if near_target_bev is not None:
                la_x, la_y = near_target_bev
            else:
                la_y = bh * (1.0 - la_ratio)
                la_x = a * (la_y ** 2) + b * la_y + c
            la_fpv_list = self._project_bev_to_orig([(la_x, la_y)], orig_w, orig_h)
            if la_fpv_list:
                la_fpv = la_fpv_list[0]
                if far_target_bev is not None:
                    far_fpv_list = self._project_bev_to_orig([far_target_bev], orig_w, orig_h)
                    if far_fpv_list:
                        far_fpv = far_fpv_list[0]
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


_DEFAULT_CONTROLLER: Optional[LaneController] = None


def process_frame(frame: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Stateless-style convenience wrapper returning (overlay_frame, wheel_int, speed_int)."""
    global _DEFAULT_CONTROLLER
    if _DEFAULT_CONTROLLER is None:
        _DEFAULT_CONTROLLER = LaneController()
    res = _DEFAULT_CONTROLLER.process_frame(frame, draw_overlay=True)
    return res.overlay_frame, int(round(res.wheel)), int(round(res.speed))
