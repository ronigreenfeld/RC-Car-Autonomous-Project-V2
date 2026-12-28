"""Adaptive Left-or-Right Obstacle Overtaking Planner & Diagnostic FPV Overlay.

Deterministic, sim-time-aware state machine shared by FPV Drive and Overhead Drive:
  LANE_KEEP -> SHIFT_OUT -> PASS_HOLD -> RETURN_CENTER  (+ BLOCKED, BYPASSED_R)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import cv2
import numpy as np

from src.perception.types import DetectedObject

OvertakeState = Literal["LANE_KEEP", "SHIFT_OUT", "PASS_HOLD", "RETURN_CENTER", "BLOCKED", "BYPASSED_R"]
PassSide = Optional[Literal["left", "right"]]


@dataclass
class OvertakeConfig:
    """Tunable thresholds for adaptive left-or-right obstacle overtaking."""

    enabled: bool = True
    entry_confirm_ticks: int = 2  # Require >=2 distinct ticks to prevent phantom swerves on clean tracks
    trigger_depth_norm: float = 0.08  # Start shifting slightly earlier before cone reaches bumper (0.60 in OverheadSim)
    min_pass_clearance_frac: float = 0.34  # Minimum free corridor fraction on chosen passing side
    approach_slowdown_depth_norm: float = 0.14  # Early approach slowdown before SHIFT_OUT (bleeds inertia without 0% pulse)
    internal_gap_min_width_frac: float = 0.40  # Min internal gap between 2 obstacles (~6cm on 15cm lane for 4cm car + margin)
    internal_gap_max_bias_pct: float = 16.0  # Gentle proportional steering cap when threading an off-center internal gap
    internal_gap_bias_gain: float = 70.0  # Proportional wheel_pct gain on (gap_center - 0.50)
    side_tie_margin: float = 0.06  # Prefer LEFT when left/right clearance are nearly equal
    fpv_steer_bias_pct: float = 28.0  # Bounded wheel_pct delta during SHIFT_OUT
    fpv_hold_bias_frac: float = 0.45  # Softer hold fraction during PASS_HOLD to avoid outer-wall exit drift
    fpv_return_bias_pct: float = 4.0  # Gentle return nudge (vision_core already re-centers smoothly without overshoot)
    pass_speed_scale: float = 0.72  # Conservative passing speed multiplier
    overhead_offset_px: float = 7.5  # Pure Pursuit lateral offset (~34% of 22px topdown lane width -> inside +-0.50 border)
    overhead_offset_rate_px_s: float = 40.0  # Snappy smooth ramp rate (px/s) under 150ms latency
    shift_min_s: float = 0.45
    shift_max_s: float = 1.60  # Keep full SHIFT_OUT bias while cone is still visible ahead (capped safely)
    pass_hold_s: float = 0.48  # Tightened hold for clean exit & 2-cone slalom re-centering while clearing rear axle
    return_s: float = 0.65
    blocked_clear_s: float = 0.80
    slalom_switch_margin: float = 0.20  # Opposite-side clearance advantage to unlock PASS_HOLD for 2nd cone
    slalom_switch_confirm_ticks: int = 2  # Distinct ticks required before flipping side mid-PASS_HOLD
    active_slice_depth_band: float = 0.18  # Longitudinal depth band near primary obstacle for side-by-side gap analysis

    @classmethod
    def for_overhead_sim(cls, enabled: bool = True) -> "OvertakeConfig":
        """Calibrated to ClosedLoopOverheadSim FPV PiP depth curve (horizon_y=115)."""
        return cls(
            enabled=enabled,
            trigger_depth_norm=0.60,  # Start shifting early enough for 150ms FIFO latency
            pass_hold_s=0.75,
            overhead_offset_px=9.5,
            overhead_offset_rate_px_s=55.0,
        )


@dataclass
class OvertakeDecision:
    """Single-tick output of AdaptiveOvertakePlanner."""

    state: OvertakeState = "LANE_KEEP"
    pass_side: PassSide = None
    fpv_steer_bias: float = 0.0  # Signed wheel_pct delta (<0 left, >0 right)
    speed_cap_scale: float = 1.0  # 0.0 in BLOCKED, <1.0 during overtake
    overhead_lateral_offset_px: float = 0.0  # Signed lateral offset (<0 left, >0 right)
    obstacle_count: int = 0
    active_obstacle: Optional[DetectedObject] = None
    detections: list[DetectedObject] = field(default_factory=list)
    side_reason: str = "none"  # "left_clearance" | "right_clearance" | "tie_default_left" | "locked_hysteresis" | "blocked" | "none"
    reason: str = "Lane clear"

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "pass_side": self.pass_side,
            "side_reason": self.side_reason,
            "fpv_steer_bias": round(float(self.fpv_steer_bias), 2),
            "speed_cap_scale": round(float(self.speed_cap_scale), 2),
            "overhead_lateral_offset_px": round(float(self.overhead_lateral_offset_px), 2),
            "obstacle_count": int(self.obstacle_count),
            "reason": self.reason,
        }


class AdaptiveOvertakePlanner:
    """Track-preserving adaptive LEFT/RIGHT overtaking FSM with hysteresis & blind-spot hold."""

    def __init__(self, config: Optional[OvertakeConfig] = None) -> None:
        self.cfg = config or OvertakeConfig()
        self._state: OvertakeState = "LANE_KEEP"
        self._pass_side: PassSide = None
        self._side_reason: str = "none"
        self._confirm_ticks: int = 0
        self._opp_confirm_ticks: int = 0
        self._state_enter_s: float = 0.0
        self._last_seen_s: float = -1e9
        self._blocked_clear_since_s: Optional[float] = None
        self._last_update_s: Optional[float] = None
        self._cur_offset_px: float = 0.0
        self._internal_gap_center: float = 0.5
        self._last_decision = OvertakeDecision()

    @property
    def state(self) -> OvertakeState:
        return self._state

    @property
    def last_decision(self) -> OvertakeDecision:
        return self._last_decision

    def reset(self) -> None:
        """Clear all state, timers, and residual lateral/steering offsets immediately."""
        self._state = "LANE_KEEP"
        self._pass_side = None
        self._side_reason = "none"
        self._confirm_ticks = 0
        self._opp_confirm_ticks = 0
        self._state_enter_s = 0.0
        self._last_seen_s = -1e9
        self._blocked_clear_since_s = None
        self._last_update_s = None
        self._cur_offset_px = 0.0
        self._internal_gap_center = 0.5
        self._last_decision = OvertakeDecision()

    def _active_threat_slice(self, threats: Sequence[DetectedObject]) -> list[DetectedObject]:
        """Return all in-corridor threats within the active longitudinal slice near the closest obstacle."""
        if not threats:
            return []
        primary_depth = float(threats[0].corridor_depth_norm)
        min_depth = max(float(self.cfg.trigger_depth_norm), primary_depth - float(self.cfg.active_slice_depth_band))
        return [d for d in threats if float(d.corridor_depth_norm) >= min_depth]

    @staticmethod
    def _analyze_corridor_gaps(
        active_threats: Sequence[DetectedObject],
    ) -> tuple[float, float, list[tuple[float, float]]]:
        """Project all obstacles in the active slice into normalized corridor [0..1], merge blocked intervals,
        and return (best_left_gap_w, best_right_gap_w, free_gaps)."""
        intervals: list[tuple[float, float]] = []
        for obs in active_threats:
            x1 = float(np.clip(obs.left_clearance_frac, 0.0, 1.0))
            x2 = float(np.clip(1.0 - float(obs.right_clearance_frac), 0.0, 1.0))
            if x2 < x1:
                x1, x2 = x2, x1
            intervals.append((x1, x2))

        if not intervals:
            return 1.0, 1.0, [(0.0, 1.0)]

        intervals.sort(key=lambda iv: iv[0])
        merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
        for s, e in intervals[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])

        free_gaps: list[tuple[float, float]] = []
        cursor = 0.0
        for s, e in merged:
            if s > cursor:
                free_gaps.append((cursor, s))
            cursor = max(cursor, e)
        if cursor < 1.0:
            free_gaps.append((cursor, 1.0))

        best_left = 0.0
        best_right = 0.0
        for g0, g1 in free_gaps:
            gw = g1 - g0
            gc = 0.5 * (g0 + g1)
            if gc < 0.5:
                best_left = max(best_left, gw)
            elif gc > 0.5:
                best_right = max(best_right, gw)
            else:
                best_left = max(best_left, gw)
                best_right = max(best_right, gw)
        return best_left, best_right, free_gaps

    def _choose_pass_side(self, active_threats: Sequence[DetectedObject]) -> tuple[PassSide, bool, str]:
        """Select widest safe passing side across all obstacles in the active longitudinal slice.

        Returns `(pass_side, is_blocked, reason)`. Prioritizes a passable internal gap (`>= 0.40`
        between two obstacles) so the car threads cleanly between cones with gentle proportional
        steering instead of veering toward an outer track border.
        """
        min_cl = float(self.cfg.min_pass_clearance_frac)
        l_cl, r_cl, free_gaps = self._analyze_corridor_gaps(active_threats)

        # Prioritize widest passable internal gap strictly between two obstacles (g0 > 0 and g1 < 1)
        min_ig_w = float(self.cfg.internal_gap_min_width_frac)
        best_ig: Optional[tuple[float, float]] = None
        best_ig_w = 0.0
        for g0, g1 in free_gaps:
            if g0 > 0.0 and g1 < 1.0:
                gw = g1 - g0
                if gw >= min_ig_w and gw > best_ig_w:
                    best_ig = (g0, g1)
                    best_ig_w = gw
        if best_ig is not None:
            self._internal_gap_center = 0.5 * (best_ig[0] + best_ig[1])
            return None, False, "center_gap_clear"

        self._internal_gap_center = 0.5
        left_ok = l_cl >= min_cl
        right_ok = r_cl >= min_cl
        if not left_ok and not right_ok:
            return None, True, "blocked"
        if left_ok and not right_ok:
            return "left", False, "left_clearance"
        if right_ok and not left_ok:
            return "right", False, "right_clearance"
        # Both sides meet minimum clearance -> pick wider side, preferring LEFT on near-equal ties
        if r_cl > l_cl + float(self.cfg.side_tie_margin):
            return "right", False, "right_clearance"
        if l_cl > r_cl + float(self.cfg.side_tie_margin):
            return "left", False, "left_clearance"
        return "left", False, "tie_default_left"

    def _ramp_offset(self, target_px: float, dt: float) -> float:
        max_step = max(0.5, float(self.cfg.overhead_offset_rate_px_s) * max(0.01, dt))
        delta = float(target_px) - self._cur_offset_px
        if abs(delta) <= max_step:
            self._cur_offset_px = float(target_px)
        else:
            self._cur_offset_px += max_step if delta > 0.0 else -max_step
        return self._cur_offset_px

    def update(
        self,
        obstacles: Sequence[DetectedObject],
        now_s: float,
        gear: str = "D",
        is_new_frame: bool = True,
    ) -> OvertakeDecision:
        """Advance adaptive overtaking FSM using explicit timestamp now_s."""
        obs_list = [d for d in obstacles if d.kind == "obstacle"]

        if not self.cfg.enabled:
            self.reset()
            dec = OvertakeDecision(state="LANE_KEEP", detections=obs_list, reason="Overtake disabled")
            self._last_decision = dec
            return dec

        if str(gear).upper() == "R":
            # Strictly zero residual lateral/steering offset in Reverse (R)
            self.reset()
            self._state = "BYPASSED_R"
            dec = OvertakeDecision(
                state="BYPASSED_R",
                pass_side=None,
                fpv_steer_bias=0.0,
                speed_cap_scale=1.0,
                overhead_lateral_offset_px=0.0,
                obstacle_count=len(obs_list),
                detections=obs_list,
                reason="Bypassed in Reverse (R)",
            )
            self._last_decision = dec
            return dec

        if self._state == "BYPASSED_R":
            self._state = "LANE_KEEP"

        dt = 0.04 if self._last_update_s is None else max(0.005, min(0.25, float(now_s) - self._last_update_s))
        self._last_update_s = float(now_s)

        # Find closest threatening obstacle inside trigger depth (+ early approach slowdown check)
        has_approach_obs = any(
            d.in_corridor and float(d.corridor_depth_norm) >= float(self.cfg.approach_slowdown_depth_norm)
            for d in obs_list
        )
        threats = [
            d for d in obs_list
            if d.in_corridor and float(d.corridor_depth_norm) >= float(self.cfg.trigger_depth_norm)
        ]
        threats.sort(key=lambda d: d.corridor_depth_norm, reverse=True)
        active_threats = self._active_threat_slice(threats)
        primary = active_threats[0] if active_threats else None

        if primary is not None:
            self._last_seen_s = float(now_s)
            if is_new_frame:
                self._confirm_ticks = min(self.cfg.entry_confirm_ticks + 2, self._confirm_ticks + 1)
        elif is_new_frame:
            self._confirm_ticks = 0

        req_ticks = max(1, int(self.cfg.entry_confirm_ticks))

        # State transitions
        if self._state == "LANE_KEEP":
            self._pass_side = None
            self._side_reason = "none"
            if primary is not None and self._confirm_ticks >= req_ticks:
                side, blocked, s_reason = self._choose_pass_side(active_threats)
                self._side_reason = s_reason
                if blocked:
                    self._state = "BLOCKED"
                    self._pass_side = None
                    self._state_enter_s = float(now_s)
                    self._blocked_clear_since_s = None
                elif side is None:
                    # Safe center gate between 2 obstacles -> hold LANE_KEEP with zero lateral bias
                    self._state = "LANE_KEEP"
                    self._pass_side = None
                else:
                    self._state = "SHIFT_OUT"
                    self._pass_side = side
                    self._state_enter_s = float(now_s)

        elif self._state == "BLOCKED":
            if primary is not None:
                side, still_blocked, s_reason = self._choose_pass_side(active_threats)
                self._side_reason = s_reason
                if not still_blocked and side is not None:
                    self._state = "SHIFT_OUT"
                    self._pass_side = side
                    self._state_enter_s = float(now_s)
                    self._blocked_clear_since_s = None
                elif not still_blocked and side is None:
                    self._state = "LANE_KEEP"
                    self._pass_side = None
                    self._blocked_clear_since_s = None
                else:
                    self._blocked_clear_since_s = None
            else:
                if self._blocked_clear_since_s is None:
                    self._blocked_clear_since_s = float(now_s)
                if (float(now_s) - self._blocked_clear_since_s) >= float(self.cfg.blocked_clear_s):
                    self._state = "LANE_KEEP"
                    self._pass_side = None
                    self._side_reason = "none"
                    self._blocked_clear_since_s = None

        elif self._state == "SHIFT_OUT":
            # Check if path became completely blocked mid-shift; otherwise lock side with hysteresis
            if primary is not None:
                _, blocked, _ = self._choose_pass_side(active_threats)
                if blocked:
                    self._state = "BLOCKED"
                    self._pass_side = None
                    self._side_reason = "blocked"
                    self._state_enter_s = float(now_s)
                    self._blocked_clear_since_s = None
            if self._state == "SHIFT_OUT":
                elapsed = float(now_s) - self._state_enter_s
                # Keep full SHIFT_OUT bias while the cone is still ahead of the bumper (up to shift_max_s),
                # transitioning to PASS_HOLD once cone clears into the blind spot or shift_max_s elapses.
                if (primary is None and elapsed >= float(self.cfg.shift_min_s)) or elapsed >= float(self.cfg.shift_max_s):
                    self._state = "PASS_HOLD"
                    self._side_reason = "locked_hysteresis"
                    self._state_enter_s = float(now_s)
                elif primary is None and elapsed >= 0.08:
                    self._state = "PASS_HOLD"
                    self._side_reason = "locked_hysteresis"
                    self._state_enter_s = float(now_s)

        elif self._state == "PASS_HOLD":
            self._side_reason = "locked_hysteresis"
            # Slalom 2-cone unlock: evaluate combined 1D free-space gaps in active slice; flip on >=2 opposite ticks
            switched = False
            if primary is not None and self._pass_side in ("left", "right"):
                l_gap, r_gap, _ = self._analyze_corridor_gaps(active_threats)
                if self._pass_side == "left":
                    opp_cl = r_gap
                    lock_cl = l_gap
                    opp_side: PassSide = "right"
                    opp_reason = "right_clearance"
                else:
                    opp_cl = l_gap
                    lock_cl = r_gap
                    opp_side = "left"
                    opp_reason = "left_clearance"
                if (opp_cl - lock_cl) >= float(self.cfg.slalom_switch_margin) and opp_cl >= float(self.cfg.min_pass_clearance_frac):
                    if is_new_frame:
                        self._opp_confirm_ticks += 1
                    if self._opp_confirm_ticks >= max(1, int(self.cfg.slalom_switch_confirm_ticks)):
                        self._state = "SHIFT_OUT"
                        self._pass_side = opp_side
                        self._side_reason = opp_reason
                        self._state_enter_s = float(now_s)
                        self._opp_confirm_ticks = 0
                        switched = True
                elif is_new_frame:
                    self._opp_confirm_ticks = 0
            elif is_new_frame:
                self._opp_confirm_ticks = 0

            if not switched:
                since_seen = float(now_s) - self._last_seen_s
                if primary is None and since_seen >= float(self.cfg.pass_hold_s):
                    self._state = "RETURN_CENTER"
                    self._state_enter_s = float(now_s)
                    self._opp_confirm_ticks = 0

        elif self._state == "RETURN_CENTER":
            # If a new obstacle appears while returning, immediately handle it
            if primary is not None and self._confirm_ticks >= req_ticks:
                side, blocked, s_reason = self._choose_pass_side(active_threats)
                self._side_reason = s_reason
                if blocked:
                    self._state = "BLOCKED"
                    self._pass_side = None
                    self._state_enter_s = float(now_s)
                    self._blocked_clear_since_s = None
                elif side is None:
                    # Safe center gate between 2 obstacles -> hold LANE_KEEP with zero lateral bias
                    self._state = "LANE_KEEP"
                    self._pass_side = None
                else:
                    self._state = "SHIFT_OUT"
                    self._pass_side = side
                    self._state_enter_s = float(now_s)
            elif (float(now_s) - self._state_enter_s) >= float(self.cfg.return_s):
                self._state = "LANE_KEEP"
                self._pass_side = None
                self._side_reason = "none"

        # Compute actuation outputs
        side_sign = -1.0 if self._pass_side == "left" else (1.0 if self._pass_side == "right" else 0.0)

        if self._state == "BLOCKED":
            fpv_bias = 0.0
            spd_scale = 0.0
            oh_off = self._ramp_offset(0.0, dt)
            reason = "OBSTACLE BLOCKED — STOPPING"
        elif self._state == "SHIFT_OUT":
            fpv_bias = side_sign * float(self.cfg.fpv_steer_bias_pct)
            spd_scale = float(self.cfg.pass_speed_scale)
            oh_off = self._ramp_offset(side_sign * float(self.cfg.overhead_offset_px), dt)
            reason = f"PASS {'LEFT' if self._pass_side == 'left' else 'RIGHT'} ({self._side_reason})"
        elif self._state == "PASS_HOLD":
            # Hold lateral margin across blind spot so vision_core doesn't pull back into cone
            fpv_bias = side_sign * (float(self.cfg.fpv_hold_bias_frac) * float(self.cfg.fpv_steer_bias_pct))
            spd_scale = float(self.cfg.pass_speed_scale)
            oh_off = self._ramp_offset(side_sign * float(self.cfg.overhead_offset_px), dt)
            reason = f"PASS {'LEFT' if self._pass_side == 'left' else 'RIGHT'} ({self._side_reason})"
        elif self._state == "RETURN_CENTER":
            # Gentle return nudge (vision_core already re-centers smoothly without overshoot)
            fpv_bias = -side_sign * float(self.cfg.fpv_return_bias_pct)
            spd_scale = 0.85
            oh_off = self._ramp_offset(0.0, dt)
            reason = "RETURNING TO CENTER"
        else:
            if self._side_reason == "center_gap_clear":
                err = self._internal_gap_center - 0.5
                if abs(err) <= 0.04:
                    fpv_bias = 0.0
                    oh_off = self._ramp_offset(0.0, dt)
                else:
                    max_b = float(self.cfg.internal_gap_max_bias_pct)
                    fpv_bias = float(np.clip(err * float(self.cfg.internal_gap_bias_gain), -max_b, max_b))
                    max_oh = float(self.cfg.overhead_offset_px)
                    oh_off = self._ramp_offset(float(np.clip(err * 2.0 * max_oh, -max_oh, max_oh)), dt)
                spd_scale = float(self.cfg.pass_speed_scale)
                reason = "CENTER GAP CLEAR — PASSING BETWEEN"
            elif has_approach_obs:
                fpv_bias = 0.0
                oh_off = self._ramp_offset(0.0, dt)
                spd_scale = float(self.cfg.pass_speed_scale)
                reason = "APPROACHING OBSTACLE — SLOWING"
            else:
                fpv_bias = 0.0
                oh_off = self._ramp_offset(0.0, dt)
                spd_scale = 1.0
                reason = "Lane clear"

        dec = OvertakeDecision(
            state=self._state,
            pass_side=self._pass_side,
            fpv_steer_bias=fpv_bias,
            speed_cap_scale=spd_scale,
            overhead_lateral_offset_px=oh_off,
            obstacle_count=len(obs_list),
            active_obstacle=primary,
            detections=obs_list,
            side_reason=self._side_reason,
            reason=reason,
        )
        self._last_decision = dec
        return dec


def render_obstacle_overtake_overlay(
    frame_bgr: np.ndarray,
    decision: OvertakeDecision,
    aeb_state: str = "CLEAR",
    override_hud_cmd: Optional[tuple[float, float]] = None,
) -> np.ndarray:
    """Draw amber/cyan OBS boxes, lateral tags (OBS R/L/C), compact overtake badge & BLOCKED HUD card."""
    if not decision.detections and decision.state in ("LANE_KEEP", "BYPASSED_R"):
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 1. Draw obstacle boxes + lateral tags
    for det in decision.detections:
        if det.kind != "obstacle":
            continue
        x1, y1, x2, y2 = det.bbox
        is_active = decision.active_obstacle is not None and det.bbox == decision.active_obstacle.bbox
        col = (0, 175, 255) if is_active else (225, 210, 60)  # Amber for active threat, cyan-gold otherwise
        thick = 2 if is_active else 1
        if len(det.mask_contour) >= 3:
            pts = np.array(det.mask_contour, dtype=np.int32)
            ov = out.copy()
            cv2.fillPoly(ov, [pts], col)
            cv2.addWeighted(ov, 0.22, out, 0.78, 0, out)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick, cv2.LINE_AA)

        z_char = "R" if det.lateral_zone == "right" else ("L" if det.lateral_zone == "left" else "C")
        lbl = f"OBS {z_char} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, font, 0.38, 1)
        pw, ph = tw + 8, th + 6
        lx1 = int(np.clip(x1, 4, w - pw - 4))
        ly1 = max(72, y1 - ph - 4) if y1 - ph - 4 >= 72 else min(h - ph - 4, y2 + 4)
        cv2.rectangle(out, (lx1, ly1), (lx1 + pw, ly1 + ph), (18, 22, 30), -1)
        cv2.rectangle(out, (lx1, ly1), (lx1 + pw, ly1 + ph), col, 1, cv2.LINE_AA)
        cv2.putText(out, lbl, (lx1 + 4, ly1 + ph - 3), font, 0.38, (245, 248, 255), 1, cv2.LINE_AA)

    # 2. Compact overtake badge (only when AEB banner is not occupying top center)
    if decision.state in ("SHIFT_OUT", "PASS_HOLD", "RETURN_CENTER", "BLOCKED") and aeb_state not in ("YIELD_STOP", "SLOWING"):
        if decision.state == "BLOCKED":
            btxt = "OBSTACLE BLOCKED | STOP: 0%"
            bg_col = (24, 24, 200)
        elif decision.state == "RETURN_CENTER":
            btxt = "OVT: RETURN TO CENTER"
            bg_col = (145, 95, 20)
        else:
            side_lbl = "LEFT" if decision.pass_side == "left" else "RIGHT"
            rsn_tag = decision.side_reason if decision.side_reason not in ("none", "") else ""
            btxt = f"OVT: PASS {side_lbl} [{rsn_tag}]" if rsn_tag else f"OVT: PASS {side_lbl}"
            bg_col = (20, 125, 195)
        (bw, _), _ = cv2.getTextSize(btxt, font, 0.46, 2)
        bx1 = max(6, w // 2 - bw // 2 - 10)
        bx2 = min(w - 6, w // 2 + bw // 2 + 10)
        cv2.rectangle(out, (bx1, 34), (bx2, 58), bg_col, -1)
        cv2.rectangle(out, (bx1, 34), (bx2, 58), (200, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(out, btxt, (bx1 + 8, 51), font, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    # 3. Opaque bottom-center HUD override card on BLOCKED (matches AEB HUD override; never contradicts 0% gauge)
    if override_hud_cmd is not None and decision.state == "BLOCKED" and aeb_state not in ("YIELD_STOP", "SLOWING"):
        ov_wheel, ov_speed = override_hud_cmd
        box_w = int(w * 0.24)
        box_h = int(h * 0.14)
        x0 = int(w * 0.50 - box_w * 0.5)
        y0 = int(h * 0.80)
        cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + box_w + 18, y0 + box_h + 2), (22, 22, 130), -1)
        cv2.rectangle(out, (x0 - 2, y0 - 2), (x0 + box_w + 18, y0 + box_h + 2), (80, 130, 255), 1, cv2.LINE_AA)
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
            f"Speed: {int(round(ov_speed))}% (OBS)",
            (x0 + 10, y0 + int(box_h * 0.82)),
            font,
            0.48,
            (255, 235, 210),
            2,
            cv2.LINE_AA,
        )

    return out
