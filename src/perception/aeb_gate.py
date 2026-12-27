"""Camera-aware Feet-in-Corridor ROI, PedestrianAebGate FSM & diagnostic FPV overlay."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from src.perception.types import AebConfig, AebDecision, AebState, DetectedObject


def corridor_polygon(
    frame_w: int,
    frame_h: int,
    cfg: AebConfig,
) -> np.ndarray:
    """Return 4-point forward road corridor trapezoid [(tl), (tr), (br), (bl)] in pixel coords."""
    y_top = float(np.clip(cfg.horizon_y + cfg.corridor_top_y_offset_px, 0.0, frame_h - 10.0))
    y_bot = float(frame_h - 1)
    cx = 0.5 * float(frame_w)
    hw_top = cfg.corridor_top_half_w_frac * float(frame_w)
    hw_bot = cfg.corridor_bot_half_w_frac * float(frame_w)
    return np.array(
        [
            [cx - hw_top, y_top],
            [cx + hw_top, y_top],
            [cx + hw_bot, y_bot],
            [cx - hw_bot, y_bot],
        ],
        dtype=np.float32,
    )


def evaluate_feet_in_corridor(
    feet_xy: tuple[float, float],
    frame_w: int,
    frame_h: int,
    cfg: AebConfig,
) -> tuple[bool, float]:
    """Check if ground-contact feet fall inside the forward road corridor; return (in_corridor, depth_norm)."""
    fx, fy = float(feet_xy[0]), float(feet_xy[1])
    y_hor = float(cfg.horizon_y)
    y_top = y_hor + float(cfg.corridor_top_y_offset_px)
    denom = max(1.0, float(frame_h) - y_hor)
    depth_norm = (fy - y_hor) / denom
    if fy < y_top or depth_norm < 0.0:
        return False, depth_norm
    denom_top = max(1.0, float(frame_h) - y_top)
    t = float(np.clip((fy - y_top) / denom_top, 0.0, 1.0))
    cx = 0.5 * float(frame_w)
    half_w = (
        cfg.corridor_top_half_w_frac * (1.0 - t) + cfg.corridor_bot_half_w_frac * t
    ) * float(frame_w)
    in_corr = abs(fx - cx) <= half_w
    return in_corr, depth_norm


class PedestrianAebGate:
    """Deterministic Yield-to-Pedestrian AEB FSM (CLEAR -> SLOWING -> YIELD_STOP -> auto-resume)."""

    def __init__(self, config: Optional[AebConfig] = None) -> None:
        self.cfg = config or AebConfig()
        self._state: AebState = "CLEAR"
        self._clear_since_s: Optional[float] = None
        self._stop_confirm_ticks: int = 0
        self._slow_confirm_ticks: int = 0
        self._last_eval_ts_s: Optional[float] = None
        self._last_decision = AebDecision(state="CLEAR")

    @property
    def state(self) -> AebState:
        return self._state

    @property
    def last_decision(self) -> AebDecision:
        return self._last_decision

    def reset(self) -> None:
        self._state = "CLEAR"
        self._clear_since_s = None
        self._stop_confirm_ticks = 0
        self._slow_confirm_ticks = 0
        self._last_eval_ts_s = None
        self._last_decision = AebDecision(state="CLEAR")

    def update(
        self,
        detections: list[DetectedObject],
        frame_w: int,
        frame_h: int,
        now_s: float,
        gear: str = "D",
        result_ts_s: Optional[float] = None,
    ) -> AebDecision:
        """Evaluate pedestrian detections against forward road corridor and advance AEB FSM."""
        if not self.cfg.enabled:
            self._state = "CLEAR"
            self._clear_since_s = None
            self._stop_confirm_ticks = 0
            self._slow_confirm_ticks = 0
            dec = AebDecision(state="CLEAR", speed_scale=1.0, detections=detections, reason="AEB disabled")
            self._last_decision = dec
            return dec

        if str(gear).upper() == "R":
            self._state = "BYPASSED_R"
            self._clear_since_s = None
            self._stop_confirm_ticks = 0
            self._slow_confirm_ticks = 0
            dec = AebDecision(
                state="BYPASSED_R",
                speed_scale=1.0,
                hold_neutral_steer=False,
                detections=detections,
                reason="Bypassed in Reverse (R)",
            )
            self._last_decision = dec
            return dec

        # Expire stale async perception results cleanly
        active_dets = detections
        if result_ts_s is not None and result_ts_s > 0.0 and (now_s - result_ts_s) > self.cfg.max_result_age_s:
            active_dets = []

        # Track whether this call carries a genuinely new inference result (never double-count cached ticks)
        is_new_result = (result_ts_s is None) or (self._last_eval_ts_s is None) or (result_ts_s != self._last_eval_ts_s)
        if result_ts_s is not None:
            self._last_eval_ts_s = float(result_ts_s)

        evaluated: list[DetectedObject] = []
        ped_count = 0
        in_corr_count = 0
        max_conf = 0.0
        max_depth = -1.0
        max_stop_h = 0
        max_slow_h = 0

        min_slow_h = max(24, int(round(self.cfg.min_stop_height_px * 0.65)))

        for det in active_dets:
            if det.kind != "pedestrian":
                evaluated.append(det)
                continue
            bw = max(1, int(det.bbox[2] - det.bbox[0]))
            bh = max(1, int(det.bbox[3] - det.bbox[1]))
            aspect_ok = (float(bh) / float(bw)) >= self.cfg.min_aspect_ratio
            in_corr, depth = evaluate_feet_in_corridor(det.mask_bottom_xy, frame_w, frame_h, self.cfg)
            # Exclude tall background humans standing off-mat behind far edge:
            # (a) top clipped near frame top (y1<=4) with feet near horizon (depth<0.16), OR
            # (b) full-height human standing behind mat (depth<0.14 yet bbox height > 125px;
            #     on-track Playmobil figures at depth<0.14 are <= 75px tall).
            is_bg_room_human = (
                (int(det.bbox[1]) <= 4 and depth < 0.16)
                or (depth < 0.14 and bh > 125)
            )
            eff_in_corr = in_corr and aspect_ok and (not is_bg_room_human)
            d_copy = DetectedObject(
                kind=det.kind,
                label=det.label,
                confidence=det.confidence,
                bbox=det.bbox,
                mask_bottom_xy=det.mask_bottom_xy,
                mask_contour=det.mask_contour,
                in_corridor=eff_in_corr,
                corridor_depth_norm=depth,
            )
            evaluated.append(d_copy)
            # Keep strict conf_thresh (0.35) for entry; allow exit hysteresis down to 0.22 when already YIELD_STOP
            # on an ultra-close pedestrian (depth >= 0.45) so it never hands off to Obstacle Overtake.
            ultra_close_hold = (
                self._state == "YIELD_STOP"
                and eff_in_corr
                and depth >= 0.45
                and det.confidence >= 0.22
            )
            if (det.confidence >= self.cfg.conf_thresh and aspect_ok and not is_bg_room_human) or ultra_close_hold:
                ped_count += 1
                if eff_in_corr:
                    in_corr_count += 1
                    max_conf = max(max_conf, det.confidence)
                    max_depth = max(max_depth, depth)
                    if depth >= self.cfg.stop_depth_thresh:
                        max_stop_h = max(max_stop_h, bh)
                    if depth >= self.cfg.slow_depth_thresh:
                        max_slow_h = max(max_slow_h, bh)

        # Determine instantaneous hazard severity (with height & upright geometry gates)
        raw_want_stop = (
            in_corr_count > 0
            and max_depth >= self.cfg.stop_depth_thresh
            and max_stop_h >= self.cfg.min_stop_height_px
        )
        raw_want_slow = (
            in_corr_count > 0
            and max_depth >= self.cfg.slow_depth_thresh
            and max_slow_h >= min_slow_h
        )

        req_ticks = max(1, int(self.cfg.entry_confirm_ticks))
        if is_new_result:
            if raw_want_stop:
                self._stop_confirm_ticks = min(req_ticks + 2, self._stop_confirm_ticks + 1)
                self._slow_confirm_ticks = min(req_ticks + 2, self._slow_confirm_ticks + 1)
            elif raw_want_slow:
                self._stop_confirm_ticks = 0
                self._slow_confirm_ticks = min(req_ticks + 2, self._slow_confirm_ticks + 1)
            else:
                self._stop_confirm_ticks = 0
                self._slow_confirm_ticks = 0

        want_stop = raw_want_stop and (
            self._state == "YIELD_STOP" or self._stop_confirm_ticks >= req_ticks
        )
        want_slow = raw_want_slow and (
            self._state in ("SLOWING", "YIELD_STOP") or self._slow_confirm_ticks >= req_ticks
        )

        countdown = 0.0
        if want_stop:
            self._state = "YIELD_STOP"
            self._clear_since_s = None
        elif self._state == "YIELD_STOP":
            # Hold full stop until corridor stays continuously clear for resume_clear_s (1.0s)
            if in_corr_count > 0:
                self._clear_since_s = None
                countdown = self.cfg.resume_clear_s
            else:
                if self._clear_since_s is None:
                    self._clear_since_s = float(now_s)
                elapsed_clear = max(0.0, float(now_s) - self._clear_since_s)
                if elapsed_clear >= self.cfg.resume_clear_s:
                    self._state = "CLEAR"
                    self._clear_since_s = None
                else:
                    countdown = max(0.0, self.cfg.resume_clear_s - elapsed_clear)
        elif want_slow:
            self._state = "SLOWING"
            self._clear_since_s = None
        else:
            self._state = "CLEAR"
            self._clear_since_s = None

        if self._state == "YIELD_STOP":
            scale = 0.0
            hold_neutral = True
            reason = (
                f"YIELD: PEDESTRIAN ({max_conf:.2f})"
                if in_corr_count > 0
                else f"Resuming in {countdown:.1f}s..."
            )
        elif self._state == "SLOWING":
            scale = self.cfg.slow_speed_scale
            hold_neutral = False
            reason = f"PED AHEAD ({max_conf:.2f}) — SLOWING"
        else:
            scale = 1.0
            hold_neutral = False
            reason = "Corridor clear"

        dec = AebDecision(
            state=self._state,
            speed_scale=scale,
            hold_neutral_steer=hold_neutral,
            clear_countdown_s=countdown,
            pedestrian_count=ped_count,
            in_corridor_count=in_corr_count,
            max_confidence=max_conf,
            max_depth_norm=max(0.0, max_depth),
            detections=evaluated,
            reason=reason,
        )
        self._last_decision = dec
        return dec


def render_pedestrian_overlay(
    frame_bgr: np.ndarray,
    decision: AebDecision,
    cfg: AebConfig,
    override_hud_cmd: Optional[tuple[float, float]] = None,
) -> np.ndarray:
    """Draw road-aligned corridor trapezoid, all PED detections (SIDE/FAR/SLOW/YIELD), banner & post-AEB HUD."""
    if not cfg.enabled and decision.state == "CLEAR":
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # 1. Road-aligned forward corridor trapezoid
    poly = np.round(corridor_polygon(w, h, cfg)).astype(np.int32)
    if decision.state == "YIELD_STOP":
        corr_col = (55, 55, 255)
    elif decision.state == "SLOWING":
        corr_col = (30, 185, 255)
    elif decision.state == "BYPASSED_R":
        corr_col = (120, 130, 145)
    else:
        corr_col = (90, 215, 135)
    cv2.polylines(out, [poly], isClosed=True, color=corr_col, thickness=1, lineType=cv2.LINE_AA)

    # 2. Draw ALL detected pedestrians (including outside-corridor SIDE & far/awareness FAR)
    for det in decision.detections:
        if det.kind != "pedestrian":
            continue
        x1, y1, x2, y2 = det.bbox
        is_braking_conf = det.confidence >= cfg.conf_thresh
        if det.in_corridor and is_braking_conf and det.corridor_depth_norm >= cfg.stop_depth_thresh:
            col = (45, 55, 255)  # Red: YIELD_STOP
            thick = 2
            tag_suffix = ""
            draw_mask = True
        elif det.in_corridor and is_braking_conf and det.corridor_depth_norm >= cfg.slow_depth_thresh:
            col = (25, 175, 255)  # Amber: SLOWING
            thick = 2
            tag_suffix = ""
            draw_mask = True
        else:
            col = (205, 195, 135)  # Muted cyan-slate: awareness only (no braking)
            thick = 1
            tag_suffix = " (SIDE)" if not det.in_corridor else " (FAR)"
            draw_mask = False

        if draw_mask and len(det.mask_contour) >= 3:
            pts = np.array(det.mask_contour, dtype=np.int32)
            ov = out.copy()
            cv2.fillPoly(ov, [pts], col)
            cv2.addWeighted(ov, 0.28, out, 0.72, 0, out)
            cv2.polylines(out, [pts], isClosed=True, color=col, thickness=1, lineType=cv2.LINE_AA)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)
        fx, fy = int(round(det.mask_bottom_xy[0])), int(round(det.mask_bottom_xy[1]))
        cv2.circle(out, (fx, fy), 3, (0, 255, 255) if det.in_corridor else (180, 185, 195), -1)

        # Clean filled pill label positioned so it never collides with top YIELD banner (y=34..66)
        lbl = f"PED {det.confidence:.2f}{tag_suffix}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(lbl, font, 0.40, 1)
        pad_x, pad_y = 4, 3
        pw, ph = tw + 2 * pad_x, th + 2 * pad_y
        lx1 = int(np.clip(x1, 4, w - pw - 4))
        if y1 - ph - 4 >= 72:
            ly1 = y1 - ph - 4
        elif y2 + 4 + ph <= h - 4:
            ly1 = y2 + 4
        else:
            ly1 = max(72, min(h - ph - 4, y1 + 4))
        cv2.rectangle(out, (lx1, ly1), (lx1 + pw, ly1 + ph), (18, 22, 30), -1)
        cv2.rectangle(out, (lx1, ly1), (lx1 + pw, ly1 + ph), col, 1, cv2.LINE_AA)
        cv2.putText(out, lbl, (lx1 + pad_x, ly1 + ph - pad_y), font, 0.40, (245, 248, 255), 1, cv2.LINE_AA)

    # 3. Prominent YIELD: PEDESTRIAN + AEB STOP: 0% / BYPASSED (R) banner
    if decision.state == "YIELD_STOP":
        banner_txt = (
            f"YIELD: PEDESTRIAN ({decision.clear_countdown_s:.1f}s) | AEB STOP: 0%"
            if decision.clear_countdown_s > 0.05
            else "YIELD: PEDESTRIAN | AEB STOP: 0%"
        )
        (bw, _), _ = cv2.getTextSize(banner_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
        bx1 = max(6, w // 2 - bw // 2 - 12)
        bx2 = min(w - 6, w // 2 + bw // 2 + 12)
        cv2.rectangle(out, (bx1, 34), (bx2, 62), (24, 24, 215), -1)
        cv2.rectangle(out, (bx1, 34), (bx2, 62), (180, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(out, banner_txt, (bx1 + 10, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
    elif decision.state == "SLOWING":
        cv2.rectangle(out, (w // 2 - 115, 34), (w // 2 + 115, 58), (20, 115, 220), -1)
        cv2.putText(out, "PED AHEAD - SLOWING", (w // 2 - 98, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    elif decision.state == "BYPASSED_R":
        cv2.rectangle(out, (8, 34), (156, 54), (36, 40, 52), -1)
        cv2.putText(out, "AEB: BYPASSED (R)", (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 185, 80), 1, cv2.LINE_AA)

    # 4. Opaque post-AEB readout card cleanly covering vision_core's pre-AEB bottom-center Wheel/Speed box
    if override_hud_cmd is not None and decision.state in ("YIELD_STOP", "SLOWING"):
        ov_wheel, ov_speed = override_hud_cmd
        box_w = int(w * 0.24)
        box_h = int(h * 0.14)
        x0 = int(w * 0.50 - box_w * 0.5)
        y0 = int(h * 0.80)
        card_bg = (22, 22, 130) if decision.state == "YIELD_STOP" else (20, 78, 145)
        card_bdr = (80, 95, 255) if decision.state == "YIELD_STOP" else (60, 195, 255)
        cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + box_w + 18, y0 + box_h + 2), card_bg, -1)
        cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + box_w + 18, y0 + box_h + 2), card_bdr, 1, cv2.LINE_AA)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            out,
            f"Wheel: {int(round(ov_wheel))}%",
            (x0 + 10, y0 + int(box_h * 0.42)),
            font,
            0.52,
            (245, 248, 255),
            2,
            cv2.LINE_AA,
        )
        spd_lbl = (
            f"Speed: {int(round(ov_speed))}% (AEB)"
            if decision.state == "YIELD_STOP"
            else f"Speed: {int(round(ov_speed))}% (SLOW)"
        )
        cv2.putText(
            out,
            spd_lbl,
            (x0 + 10, y0 + int(box_h * 0.82)),
            font,
            0.48,
            (255, 235, 210),
            2,
            cv2.LINE_AA,
        )

    return out
