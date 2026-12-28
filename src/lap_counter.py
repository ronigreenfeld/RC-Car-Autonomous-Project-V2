"""Standalone, read-only hybrid lap counter for autonomous RC car runs.

Combines turn-telemetry progress gating with a moving-launch visual start-line
anchor gallery (normalized grayscale + Sobel edge blend matched via
``cv2.TM_CCOEFF_NORMED`` with horizontal shift tolerance).

Design guarantees:
- Zero dependency on ``src.vision_core``, ``src.hardware``, or track mat markers.
- Read-only inputs per frame; never alters control commands.
- Low CPU overhead (< 0.35 ms/frame average): visual matching is skipped while
  disarmed and subsampled every 2nd frame while armed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


@dataclass
class LapCounterConfig:
    """Configuration for :class:`HybridLapCounter`."""

    # Moving start-line visual anchor gallery
    anchor_count: int = 3
    anchor_spacing_s: float = 0.20
    roi_y_start: float = 0.25
    roi_y_end: float = 0.94
    desc_w: int = 64
    desc_h: int = 48
    tmpl_margin_x: int = 6  # Horizontal shift tolerance (+/-6 px on 64-px width)
    edge_weight: float = 0.35

    # Turn-telemetry arming gate & cooldown
    min_lap_s: float = 10.5
    cooldown_s: float = 10.5
    wheel_ema_alpha: float = 0.35
    right_turn_enter_pct: float = 65.0
    right_turn_exit_pct: float = 58.0
    left_turn_enter_pct: float = 35.0
    left_turn_exit_pct: float = 42.0
    min_turn_phase_s: float = 0.25
    min_right_turns: int = 2
    min_left_turns: int = 1
    min_turn_excursion: float = 260.0  # integral(|W - 50| * dt)

    # Armed visual matching & peak lock
    match_subsample: int = 2
    match_threshold: float = 0.65
    peak_drop_margin: float = 0.025
    peak_hold_checks: int = 3


@dataclass
class LapState:
    """Read-only telemetry snapshot returned by :meth:`HybridLapCounter.update`."""

    lap_count: int = 0
    current_lap_s: float = 0.0
    last_lap_s: Optional[float] = None
    best_lap_s: Optional[float] = None
    lap_times: list[float] = field(default_factory=list)
    armed: bool = False
    anchor_ready: bool = False
    match_score: float = 0.0
    just_completed_lap: bool = False


class HybridLapCounter:
    """Read-only lap counter combining turn-telemetry gating and visual anchor lock."""

    def __init__(self, cfg: Optional[LapCounterConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else LapCounterConfig()
        self.reset()

    def reset(self) -> None:
        """Clear all anchors, turn counters, peak trackers, and lap timers."""
        self._anchors: list[np.ndarray] = []
        self._launch_t: Optional[float] = None
        self._last_anchor_t: Optional[float] = None
        self._lap_start_t: Optional[float] = None
        self._prev_t: Optional[float] = None

        self._lap_count: int = 0
        self._lap_times: list[float] = []
        self._last_lap_s: Optional[float] = None
        self._best_lap_s: Optional[float] = None
        self._cooldown_until_t: float = -1e9

        # Turn-telemetry state for current lap
        self._lap_moving_s: float = 0.0
        self._smooth_wheel: float = 50.0
        self._turn_excursion: float = 0.0
        self._right_turns: int = 0
        self._left_turns: int = 0
        self._active_turn_dir: int = 0  # -1 left, 0 neutral, +1 right
        self._active_turn_dur_s: float = 0.0
        self._active_turn_counted: bool = False

        # Visual peak detector state
        self._armed: bool = False
        self._armed_frame_idx: int = 0
        self._last_match_score: float = 0.0
        self._in_peak: bool = False
        self._peak_score: float = 0.0
        self._peak_t: float = 0.0
        self._checks_since_peak: int = 0

    def _compute_descriptor(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Compute illumination-robust 64x48 float32 descriptor (norm gray + Sobel)."""
        if frame_bgr is None or frame_bgr.ndim < 2 or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        if h < 16 or w < 16:
            return None
        y0 = max(0, min(h - 2, int(round(h * self.cfg.roi_y_start))))
        y1 = max(y0 + 2, min(h, int(round(h * self.cfg.roi_y_end))))
        roi = frame_bgr[y0:y1, :]
        small = cv2.resize(roi, (self.cfg.desc_w, self.cfg.desc_h), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            gray = small.astype(np.float32)

        g_mean = float(gray.mean())
        g_std = float(gray.std())
        g_norm = (gray - g_mean) / (g_std + 1e-5)

        ew = float(self.cfg.edge_weight)
        if ew <= 0.0:
            return g_norm

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        m_mean = float(mag.mean())
        m_std = float(mag.std())
        m_norm = (mag - m_mean) / (m_std + 1e-5)
        return (1.0 - ew) * g_norm + ew * m_norm

    def _make_template(self, desc: np.ndarray) -> np.ndarray:
        """Crop horizontal margin from a 64x48 descriptor for shift-tolerant matching."""
        mx = max(0, min(self.cfg.tmpl_margin_x, (self.cfg.desc_w - 16) // 2))
        if mx == 0:
            return desc
        return np.ascontiguousarray(desc[:, mx : self.cfg.desc_w - mx])

    def _match_gallery(self, desc: np.ndarray) -> float:
        """Return max TM_CCOEFF_NORMED similarity against the start-line anchor gallery."""
        if not self._anchors:
            return 0.0
        best = -1.0
        for tmpl in self._anchors:
            res = cv2.matchTemplate(desc, tmpl, cv2.TM_CCOEFF_NORMED)
            score = float(res.max())
            if score > best:
                best = score
        return max(0.0, best)

    def _reset_lap_progress(self) -> None:
        """Reset turn-progress and peak-tracking state after completing a lap."""
        self._lap_moving_s = 0.0
        self._turn_excursion = 0.0
        self._right_turns = 0
        self._left_turns = 0
        self._active_turn_dir = 0
        self._active_turn_dur_s = 0.0
        self._active_turn_counted = False
        self._armed = False
        self._armed_frame_idx = 0
        self._in_peak = False
        self._peak_score = 0.0
        self._peak_t = 0.0
        self._checks_since_peak = 0

    def _update_turn_progress(self, wheel_pct: float, dt: float) -> None:
        """Update smoothed steering, sustained turn phases, and cumulative excursion."""
        a = self.cfg.wheel_ema_alpha
        self._smooth_wheel = a * float(wheel_pct) + (1.0 - a) * self._smooth_wheel
        self._lap_moving_s += dt
        self._turn_excursion += abs(self._smooth_wheel - 50.0) * dt

        w = self._smooth_wheel
        prev_dir = self._active_turn_dir
        if prev_dir == 1:
            new_dir = 1 if w >= self.cfg.right_turn_exit_pct else (-1 if w <= self.cfg.left_turn_enter_pct else 0)
        elif prev_dir == -1:
            new_dir = -1 if w <= self.cfg.left_turn_exit_pct else (1 if w >= self.cfg.right_turn_enter_pct else 0)
        else:
            if w >= self.cfg.right_turn_enter_pct:
                new_dir = 1
            elif w <= self.cfg.left_turn_enter_pct:
                new_dir = -1
            else:
                new_dir = 0

        if new_dir != prev_dir:
            self._active_turn_dir = new_dir
            self._active_turn_dur_s = dt if new_dir != 0 else 0.0
            self._active_turn_counted = False
        elif new_dir != 0:
            self._active_turn_dur_s += dt

        if (
            self._active_turn_dir != 0
            and not self._active_turn_counted
            and self._active_turn_dur_s >= self.cfg.min_turn_phase_s
        ):
            self._active_turn_counted = True
            if self._active_turn_dir == 1:
                self._right_turns += 1
            else:
                self._left_turns += 1

    def _complete_lap(self, peak_t: float, now_t: float) -> None:
        """Record a completed lap, update best/last times, disarm, and enforce cooldown."""
        start_t = self._lap_start_t if self._lap_start_t is not None else (self._launch_t or 0.0)
        lap_dur = max(0.1, float(peak_t - start_t))
        self._lap_count += 1
        self._last_lap_s = round(lap_dur, 2)
        self._lap_times.append(self._last_lap_s)
        if self._best_lap_s is None or self._last_lap_s < self._best_lap_s:
            self._best_lap_s = self._last_lap_s
        self._lap_start_t = float(peak_t)
        self._cooldown_until_t = float(now_t) + self.cfg.cooldown_s
        self._reset_lap_progress()

    def get_state(self, t_s: Optional[float] = None, just_completed: bool = False) -> LapState:
        """Return a snapshot of the current lap-counter state."""
        cur_s = 0.0
        if self._lap_start_t is not None and t_s is not None:
            cur_s = max(0.0, float(t_s - self._lap_start_t))
        elif self._lap_start_t is not None and self._prev_t is not None:
            cur_s = max(0.0, float(self._prev_t - self._lap_start_t))
        return LapState(
            lap_count=self._lap_count,
            current_lap_s=round(cur_s, 1),
            last_lap_s=self._last_lap_s,
            best_lap_s=self._best_lap_s,
            lap_times=list(self._lap_times),
            armed=self._armed,
            anchor_ready=len(self._anchors) >= self.cfg.anchor_count,
            match_score=round(self._last_match_score, 3),
            just_completed_lap=just_completed,
        )

    def update(
        self,
        frame_bgr: Optional[np.ndarray],
        t_s: float,
        wheel_pct: float,
        out_speed_pct: float,
        track_lost: bool,
    ) -> LapState:
        """Process one read-only frame and return the updated :class:`LapState`."""
        t_now = float(t_s)
        dt = 0.0 if self._prev_t is None else max(0.0, min(0.5, t_now - self._prev_t))
        self._prev_t = t_now

        moving = (float(out_speed_pct) > 0.0) and (not bool(track_lost))
        just_completed = False

        # 1. Moving start-line visual anchor gallery capture (skip stationary frames)
        if moving and len(self._anchors) < self.cfg.anchor_count:
            if self._launch_t is None:
                desc = self._compute_descriptor(frame_bgr)
                if desc is not None:
                    self._launch_t = t_now
                    self._lap_start_t = t_now
                    self._last_anchor_t = t_now
                    self._anchors.append(self._make_template(desc))
            elif (t_now - (self._last_anchor_t or 0.0)) >= self.cfg.anchor_spacing_s:
                desc = self._compute_descriptor(frame_bgr)
                if desc is not None:
                    self._last_anchor_t = t_now
                    self._anchors.append(self._make_template(desc))

        # 2. Turn-telemetry progress gating (active moving frames only)
        if moving and self._launch_t is not None:
            self._update_turn_progress(wheel_pct, dt)
            turn_progress_ok = (
                (self._right_turns >= self.cfg.min_right_turns and self._left_turns >= self.cfg.min_left_turns)
                or (self._turn_excursion >= self.cfg.min_turn_excursion)
            )
            if (
                not self._armed
                and len(self._anchors) >= self.cfg.anchor_count
                and t_now >= self._cooldown_until_t
                and self._lap_moving_s >= self.cfg.min_lap_s
                and turn_progress_ok
            ):
                self._armed = True
                self._armed_frame_idx = 0

        # 3. Armed visual finish-line peak lock (subsampled every 2nd frame)
        if self._armed and moving and frame_bgr is not None:
            self._armed_frame_idx += 1
            if (self._armed_frame_idx % max(1, self.cfg.match_subsample)) == 0:
                desc = self._compute_descriptor(frame_bgr)
                if desc is not None:
                    score = self._match_gallery(desc)
                    self._last_match_score = score
                    if score >= self.cfg.match_threshold:
                        if not self._in_peak:
                            self._in_peak = True
                            self._peak_score = score
                            self._peak_t = t_now
                            self._checks_since_peak = 0
                        elif score > self._peak_score:
                            self._peak_score = score
                            self._peak_t = t_now
                            self._checks_since_peak = 0
                        else:
                            self._checks_since_peak += 1
                            if (
                                (self._peak_score - score) >= self.cfg.peak_drop_margin
                                or self._checks_since_peak >= self.cfg.peak_hold_checks
                            ):
                                self._complete_lap(self._peak_t, t_now)
                                just_completed = True
                    elif self._in_peak:
                        # Score fell back below threshold after peaking -> confirm lap at peak_t
                        self._complete_lap(self._peak_t, t_now)
                        just_completed = True
        else:
            self._last_match_score = 0.0

        return self.get_state(t_s=t_now, just_completed=just_completed)
