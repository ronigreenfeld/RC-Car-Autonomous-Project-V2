"""Adaptive Cruise Control (ACC / Stop-and-Go) Planner & Diagnostic Overlay (Issue #9).

Deterministic, sim-time-aware (`now_s`) longitudinal speed-scale planner:
  - Consumes only camera-derived `DetectedObject(kind="lead_vehicle")` from `LeadVehicleDetector`.
  - Modulates longitudinal throttle scale (`0.0..1.0`) while leaving steering strictly to
    `vision_core` (FPV Drive) or `OverheadPurePursuitController` (Overhead Drive).
  - Enforces multi-frame entry confirmation, `FOLLOW <-> STOP_AND_GO` hysteresis + stop hold,
    smooth rate-limited curve-loss recovery, and automatic `BYPASSED_R` in Reverse (`R`) gear.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import cv2
import numpy as np

from src.perception.types import DetectedObject

AccState = Literal["CRUISE", "FOLLOW", "STOP_AND_GO", "BYPASSED_R"]


@dataclass
class AccConfig:
    """Camera-aware longitudinal ACC thresholds and continuous PI/PD gap-control parameters."""

    enabled: bool = True
    entry_confirm_ticks: int = 2  # Distinct frames required to leave CRUISE (0 phantom activations)
    follow_depth_norm: float = 0.07  # Corridor depth where continuous FOLLOW gap control engages
    target_depth_norm: float = 0.14  # Comfortable steady-state following gap (keeps center dashes visible to vision_core)
    stop_depth_norm: float = 0.27  # Corridor depth where full STOP_AND_GO (0%) triggers (200ms latency margin)
    resume_depth_norm: float = 0.21  # Hysteresis depth to resume FOLLOW from STOP_AND_GO
    min_follow_speed_scale: float = 0.05  # Low floor lets PI/PD match slow lead speeds without stopping
    kp_gap: float = 3.2  # Proportional gap gain (scales down smoothly as depth exceeds target)
    ki_gap: float = 1.4  # Integral speed-matching gain (learns lead vehicle steady speed)
    kd_rate: float = 0.55  # Damping gain on positive closing rate d(depth)/dt
    stop_hold_s: float = 0.45  # Minimum hold duration in STOP_AND_GO to prevent stop-go chatter
    close_loss_hold_s: float = 0.80  # Hold low/zero speed if close lead drops out (prevents bumper surge)
    curve_loss_hold_s: float = 0.45  # Hold FOLLOW speed briefly if lead exits left/right corridor edge in turn
    loss_ramp_s: float = 0.60  # Smooth ramp window back to CRUISE when lead disappears on a curve
    max_scale_rate_per_s: float = 1.40  # Smooth acceleration rate limit ONLY (braking is always instant)

    @classmethod
    def for_live_fpv(cls, enabled: bool = True) -> "AccConfig":
        """Calibrated to physical RC car FPV depths (CAR_TEST: ~50cm=0.25-0.42, ~22cm=0.57, bumper=0.95+)."""
        return cls(
            enabled=enabled,
            entry_confirm_ticks=2,
            follow_depth_norm=0.46,  # Far detections (0.24-0.44) stay visible as LEAD (FAR) in CRUISE at 100%
            target_depth_norm=0.58,  # Comfortable physical following gap (~22-25cm)
            stop_depth_norm=0.74,  # Stop cleanly ~14-16cm behind bumper (never braking 50cm away)
            resume_depth_norm=0.64,
            min_follow_speed_scale=0.65,  # Keep FOLLOW smoothly above motor deadband; only STOP_AND_GO outputs 0%
            kp_gap=2.2,
            ki_gap=1.0,
            kd_rate=0.35,
            stop_hold_s=0.20,  # Snappy release when physical lead car pulls away
            close_loss_hold_s=0.30,
            curve_loss_hold_s=0.25,
            loss_ramp_s=0.35,
            max_scale_rate_per_s=2.60,
        )

    @classmethod
    def for_overhead_sim(cls, enabled: bool = True) -> "AccConfig":
        """Calibrated to ClosedLoopOverheadSim nose FPV PiP (horizon_y=115)."""
        return cls(
            enabled=enabled,
            entry_confirm_ticks=2,
            follow_depth_norm=0.46,
            target_depth_norm=0.66,
            stop_depth_norm=0.84,
            resume_depth_norm=0.76,
            min_follow_speed_scale=0.05,
            kp_gap=2.8,
            ki_gap=1.6,
            kd_rate=0.55,
            stop_hold_s=0.45,
            loss_ramp_s=0.60,
            max_scale_rate_per_s=1.20,
        )


@dataclass
class AccDecision:
    """Single-tick output of AccPlanner."""

    state: AccState = "CRUISE"
    speed_scale: float = 1.0  # 0.0 in STOP_AND_GO, (0..1) in FOLLOW, 1.0 in CRUISE/BYPASSED_R
    gap_depth_norm: float = 0.0
    lead_count: int = 0
    active_lead: Optional[DetectedObject] = None
    detections: list[DetectedObject] = field(default_factory=list)
    reason: str = "Cruise clear"

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "speed_scale": round(float(self.speed_scale), 3),
            "gap_depth_norm": round(float(self.gap_depth_norm), 3),
            "lead_count": int(self.lead_count),
            "reason": self.reason,
        }


class AccPlanner:
    """Deterministic longitudinal Adaptive Cruise Control FSM (`CRUISE -> FOLLOW -> STOP_AND_GO`)."""

    def __init__(self, config: Optional[AccConfig] = None) -> None:
        self.cfg = config or AccConfig()
        self._state: AccState = "CRUISE"
        self._current_scale: float = 1.0
        self._confirm_count: int = 0
        self._stop_enter_s: Optional[float] = None
        self._loss_since_s: Optional[float] = None
        self._last_now_s: Optional[float] = None
        self._prev_depth: Optional[float] = None
        self._depth_rate_ema: float = 0.0
        self._i_term: float = 0.0
        self._last_seen_depth: float = 0.0
        self._last_seen_lateral_zone: str = "center"
        self._last_decision = AccDecision()

    def reset(self) -> None:
        """Reset all FSM timers, confirmation counters, PI/PD integrators, and scale state."""
        self._state = "CRUISE"
        self._current_scale = 1.0
        self._confirm_count = 0
        self._stop_enter_s = None
        self._loss_since_s = None
        self._last_now_s = None
        self._prev_depth = None
        self._depth_rate_ema = 0.0
        self._i_term = 0.0
        self._last_seen_depth = 0.0
        self._last_seen_lateral_zone = "center"
        self._last_decision = AccDecision()

    @property
    def last_decision(self) -> AccDecision:
        return self._last_decision

    def _compute_static_follow_scale(self, depth: float) -> float:
        cfg = self.cfg
        d_lo = float(cfg.follow_depth_norm)
        d_hi = max(d_lo + 1e-3, float(cfg.stop_depth_norm))
        t = float(np.clip((depth - d_lo) / (d_hi - d_lo), 0.0, 1.0))
        scale = 1.0 - t * (1.0 - float(cfg.min_follow_speed_scale))
        return float(np.clip(scale, float(cfg.min_follow_speed_scale), 1.0))

    def _compute_continuous_follow_scale(self, depth: float, dt: float) -> float:
        """Smooth PI+D gap controller matching lead-vehicle speed without stop-sprint-stop cycling."""
        cfg = self.cfg
        # Keep target strictly inside (follow_depth_norm, stop_depth_norm) even if caller customized thresholds
        target_d = float(
            np.clip(
                float(cfg.target_depth_norm),
                float(cfg.follow_depth_norm) + 0.02,
                float(cfg.stop_depth_norm) - 0.04,
            )
        )
        err = target_d - depth  # <0 when closer than target (slow down), >0 when farther (speed up)

        if self._prev_depth is not None and dt > 1e-4:
            raw_rate = float(np.clip((depth - self._prev_depth) / dt, -2.0, 2.0))
            self._depth_rate_ema = 0.35 * raw_rate + 0.65 * self._depth_rate_ema
        self._prev_depth = depth

        # Bumpless PI update with fast negative-integral bleed-off when lead car opens a gap (err > 0.008)
        if dt > 0.0:
            if err > 0.008 and self._i_term < 0.0:
                bleed = max(0.55, 3.0 * float(cfg.ki_gap) * err) * dt
                self._i_term = min(0.0, self._i_term + bleed)
            else:
                self._i_term = float(np.clip(self._i_term + float(cfg.ki_gap) * err * dt, -0.50, 0.40))

        base_scale = self._compute_static_follow_scale(depth)
        raw_out = base_scale + 0.35 * float(cfg.kp_gap) * err + self._i_term - float(cfg.kd_rate) * max(0.0, self._depth_rate_ema)
        return float(np.clip(raw_out, float(cfg.min_follow_speed_scale), 1.0))

    def _apply_rate_limit(self, target_scale: float, dt: float, rate_scale: float = 1.0) -> float:
        """Asymmetric rate limiter: braking is ALWAYS immediate (zero lag); acceleration is rate-limited."""
        target = float(np.clip(target_scale, 0.0, 1.0))
        if target <= self._current_scale:
            self._current_scale = target
        else:
            max_step = float(self.cfg.max_scale_rate_per_s) * max(0.1, float(rate_scale)) * max(0.0, dt)
            self._current_scale = min(target, self._current_scale + max_step)
        return self._current_scale

    def update(
        self,
        leads: Sequence[DetectedObject],
        now_s: float,
        gear: str = "D",
        is_new_frame: bool = True,
    ) -> AccDecision:
        """Advance ACC FSM using explicit simulation/monotonic timestamp `now_s`."""
        # 1. Reverse gear bypass (zero residual state)
        if str(gear).upper() == "R":
            self.reset()
            self._state = "BYPASSED_R"
            dec = AccDecision(state="BYPASSED_R", speed_scale=1.0, reason="Bypassed in Reverse (R)")
            self._last_decision = dec
            return dec

        # 2. Disabled toggle (zero residual state)
        if not self.cfg.enabled:
            self.reset()
            dec = AccDecision(state="CRUISE", speed_scale=1.0, reason="ACC disabled")
            self._last_decision = dec
            return dec

        # Recover cleanly if returning from BYPASSED_R
        if self._state == "BYPASSED_R":
            self.reset()

        now = float(now_s)
        dt = 0.0 if self._last_now_s is None else float(np.clip(now - self._last_now_s, 0.0, 0.25))
        self._last_now_s = now

        lead_list = [d for d in leads if d.kind == "lead_vehicle" and d.in_corridor]
        lead_list.sort(key=lambda d: d.corridor_depth_norm, reverse=True)
        primary = lead_list[0] if lead_list else None
        depth = float(primary.corridor_depth_norm) if primary is not None else 0.0
        if primary is not None:
            self._last_seen_depth = depth
            self._last_seen_lateral_zone = str(primary.lateral_zone or "center")

        cfg = self.cfg

        if self._state == "CRUISE":
            self._stop_enter_s = None
            self._loss_since_s = None
            if primary is not None and depth >= float(cfg.follow_depth_norm):
                if is_new_frame:
                    self._confirm_count += 1
                if self._confirm_count >= int(cfg.entry_confirm_ticks):
                    self._prev_depth = depth
                    self._depth_rate_ema = 0.0
                    self._i_term = 0.0
                    if depth >= float(cfg.stop_depth_norm):
                        self._state = "STOP_AND_GO"
                        self._stop_enter_s = now
                        self._current_scale = 0.0
                    else:
                        self._state = "FOLLOW"
                        self._apply_rate_limit(self._compute_continuous_follow_scale(depth, dt), dt)
                else:
                    self._apply_rate_limit(1.0, dt)
            else:
                if is_new_frame:
                    self._confirm_count = 0
                self._prev_depth = None
                self._depth_rate_ema = 0.0
                self._i_term = 0.0
                self._apply_rate_limit(1.0, dt)

        elif self._state == "FOLLOW":
            if primary is not None and depth >= float(cfg.stop_depth_norm):
                self._state = "STOP_AND_GO"
                self._stop_enter_s = now
                self._loss_since_s = None
                self._current_scale = 0.0
            elif primary is not None and depth >= float(cfg.follow_depth_norm):
                self._loss_since_s = None
                self._apply_rate_limit(self._compute_continuous_follow_scale(depth, dt), dt)
            elif primary is not None:
                # Lead vehicle is CLEARLY VISIBLE and far ahead (< follow_depth_norm):
                # NOT a dropout — bleed negative integral and ramp smoothly back to CRUISE immediately.
                self._loss_since_s = None
                self._prev_depth = depth
                self._depth_rate_ema = 0.0
                if self._i_term < 0.0 and dt > 0.0:
                    self._i_term = min(0.0, self._i_term + 0.85 * dt)
                self._apply_rate_limit(1.0, dt, rate_scale=1.0)
                if self._current_scale >= 0.99:
                    self._state = "CRUISE"
                    self._confirm_count = 0
                    self._i_term = 0.0
                    self._current_scale = 1.0
            else:
                # True dropout (primary is None): apply close-range or curve-exit hold before conservative ramp
                if self._loss_since_s is None:
                    self._loss_since_s = now
                self._prev_depth = None
                self._depth_rate_ema = 0.0
                elapsed_loss = now - self._loss_since_s

                is_close_dropout = self._last_seen_depth >= (float(cfg.stop_depth_norm) * 0.85)
                is_curve_dropout = self._last_seen_lateral_zone in ("left", "right")
                hold_s = float(cfg.close_loss_hold_s) if is_close_dropout else (float(cfg.curve_loss_hold_s) if is_curve_dropout else 0.0)

                if elapsed_loss < hold_s:
                    # Hold current low/FOLLOW speed_scale — never surge into a close bumper or blind turn
                    pass
                else:
                    ramp_rate = 0.50 if (is_close_dropout or is_curve_dropout) else 1.0
                    self._apply_rate_limit(1.0, dt, rate_scale=ramp_rate)
                    if (elapsed_loss - hold_s) >= float(cfg.loss_ramp_s) and self._current_scale >= 0.99:
                        self._state = "CRUISE"
                        self._confirm_count = 0
                        self._loss_since_s = None
                        self._i_term = 0.0
                        self._last_seen_depth = 0.0
                        self._last_seen_lateral_zone = "center"
                        self._current_scale = 1.0

        elif self._state == "STOP_AND_GO":
            if self._stop_enter_s is None:
                self._stop_enter_s = now
            held_s = now - self._stop_enter_s

            if primary is not None and depth >= float(cfg.stop_depth_norm):
                # Still too close — refresh stop hold
                self._stop_enter_s = now
                self._loss_since_s = None
                self._current_scale = 0.0
            elif primary is None:
                # Close-range dropout from STOP_AND_GO: hold 0.0 for full close_loss_hold_s before slow ramp
                if self._loss_since_s is None:
                    self._loss_since_s = now
                if (now - self._loss_since_s) < float(cfg.close_loss_hold_s) or held_s < float(cfg.stop_hold_s):
                    self._current_scale = 0.0
                else:
                    self._state = "FOLLOW"
                    self._stop_enter_s = None
                    self._prev_depth = None
                    self._depth_rate_ema = 0.0
                    self._i_term = -0.15
                    self._apply_rate_limit(1.0, dt, rate_scale=0.50)
            elif held_s < float(cfg.stop_hold_s):
                # Enforce minimum hold to eliminate stop/go throttle chatter
                self._current_scale = 0.0
            elif depth > float(cfg.resume_depth_norm):
                # Inside hysteresis band (resume_depth_norm < depth < stop_depth_norm): stay stopped
                self._current_scale = 0.0
            else:
                # Safe gap restored with visible lead — transition to FOLLOW and ramp smoothly from 0.0
                self._state = "FOLLOW"
                self._stop_enter_s = None
                self._loss_since_s = None
                self._prev_depth = depth
                self._depth_rate_ema = 0.0
                self._i_term = -0.15
                if depth >= float(cfg.follow_depth_norm):
                    self._apply_rate_limit(self._compute_continuous_follow_scale(depth, dt), dt)
                else:
                    self._loss_since_s = now
                    self._apply_rate_limit(1.0, dt)

        # Build concise diagnostic reason
        if self._state == "STOP_AND_GO":
            reason = f"LEAD STOP (gap={depth:.2f})"
        elif self._state == "FOLLOW":
            if primary is None:
                reason = f"FOLLOW RECOVERY ({int(round(self._current_scale * 100))}%)"
            else:
                reason = f"FOLLOW LEAD (gap={depth:.2f}, {int(round(self._current_scale * 100))}%)"
        else:
            reason = "Cruise clear"

        dec = AccDecision(
            state=self._state,
            speed_scale=float(self._current_scale),
            gap_depth_norm=depth,
            lead_count=len(lead_list),
            active_lead=primary,
            detections=lead_list,
            reason=reason,
        )
        self._last_decision = dec
        return dec


def render_acc_overlay(
    frame_bgr: np.ndarray,
    decision: AccDecision,
    aeb_state: str = "CLEAR",
    overtake_state: str = "LANE_KEEP",
    override_hud_cmd: Optional[tuple[float, float]] = None,
) -> np.ndarray:
    """Draw teal/cyan LEAD box, non-overlapping ACC badge, and opaque Speed: 0% (ACC) HUD card."""
    if not decision.detections and decision.state in ("CRUISE", "BYPASSED_R"):
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 1. Draw ALL detected lead-vehicle boxes (including far-range detections while in CRUISE)
    for det in decision.detections:
        if det.kind != "lead_vehicle":
            continue
        x1, y1, x2, y2 = det.bbox
        is_stop = decision.state == "STOP_AND_GO"
        is_far = decision.state == "CRUISE"
        if is_stop:
            col = (40, 85, 255)  # Red-orange on STOP_AND_GO
            thick = 2
            lbl = f"LEAD {det.corridor_depth_norm:.2f}"
        elif is_far:
            col = (175, 165, 65)  # Muted cyan/teal for far awareness box
            thick = 1
            lbl = "LEAD (FAR)"
        else:
            col = (230, 215, 45)  # Bright cyan/teal on active FOLLOW
            thick = 2
            lbl = f"LEAD {det.corridor_depth_norm:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)

        (tw, th), _ = cv2.getTextSize(lbl, font, 0.38, 1)
        pw, ph = tw + 8, th + 6
        lx1 = int(np.clip(x1, 4, w - pw - 4))
        ly1 = max(64, y1 - ph - 4) if y1 - ph - 4 >= 64 else min(h - ph - 4, y2 + 4)
        cv2.rectangle(out, (lx1, ly1), (lx1 + pw, ly1 + ph), (16, 24, 32), -1)
        cv2.rectangle(out, (lx1, ly1), (lx1 + pw, ly1 + ph), col, 1, cv2.LINE_AA)
        cv2.putText(out, lbl, (lx1 + 4, ly1 + ph - 3), font, 0.38, (245, 250, 255), 1, cv2.LINE_AA)

    # 2. Compact ACC badge (never overlaps Pedestrian AEB or Overtake banners)
    aeb_active = aeb_state in ("YIELD_STOP", "SLOWING")
    ovt_active = overtake_state in ("SHIFT_OUT", "PASS_HOLD", "RETURN_CENTER", "BLOCKED")
    if decision.state in ("FOLLOW", "STOP_AND_GO") and not aeb_active:
        if decision.state == "STOP_AND_GO":
            btxt = "ACC: STOP-AND-GO | 0%"
            bg_col = (25, 35, 195)
        else:
            btxt = f"ACC: FOLLOW {int(round(decision.speed_scale * 100))}%"
            bg_col = (140, 115, 20)
        (bw, _), _ = cv2.getTextSize(btxt, font, 0.46, 2)
        bx1 = max(6, w // 2 - bw // 2 - 10)
        bx2 = min(w - 6, w // 2 + bw // 2 + 10)
        by1 = 62 if ovt_active else 34
        by2 = by1 + 24
        cv2.rectangle(out, (bx1, by1), (bx2, by2), bg_col, -1)
        cv2.rectangle(out, (bx1, by1), (bx2, by2), (210, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(out, btxt, (bx1 + 8, by1 + 17), font, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    # 3. Opaque bottom-center HUD override card on STOP_AND_GO (never contradicts 0% speedometer)
    if override_hud_cmd is not None and decision.state == "STOP_AND_GO" and not aeb_active:
        ov_wheel, ov_speed = override_hud_cmd
        box_w = int(w * 0.24)
        box_h = int(h * 0.14)
        x0 = int(w * 0.50 - box_w * 0.5)
        y0 = int(h * 0.80)
        cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + box_w + 18, y0 + box_h + 2), (24, 34, 130), -1)
        cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + box_w + 18, y0 + box_h + 2), (110, 215, 255), 1, cv2.LINE_AA)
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
        cv2.putText(
            out,
            f"Speed: {int(round(ov_speed))}% (ACC)",
            (x0 + 10, y0 + int(box_h * 0.82)),
            font,
            0.48,
            (215, 245, 255),
            2,
            cv2.LINE_AA,
        )

    return out
