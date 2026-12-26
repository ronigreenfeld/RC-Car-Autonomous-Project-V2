"""Race timing, 3-sector lap validation, Per-Car Start (Pursuit), and head-to-head referee engine.

Key guarantees:
- Direction-agnostic 3-sector cyclic state machine (works CW and CCW without
  static direction configuration) with consecutive duplicate-sector filtering so
  jitter on a sector line never corrupts direction locking.
- Per-Car Start (Pursuit) mode: builds each car's personal finish line F_i
  perpendicular to its initial motion vector v_init (after >= 20 px displacement),
  sized to local road width + parallax margin (capped to avoid adjacent loops).
- Shared Start/Finish Line mode: single finish line for both cars.
- Both cars share the exact same t_race_start when Start Race is triggered.
- Sub-frame linear interpolation for exact lap times and Photo-Finish resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from src.referee.types import CarDetection, CarRaceTelemetry, FoulEvent, LineGate, RefereeConfig


def _cross2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def segment_intersection_alpha(
    p_prev: tuple[float, float],
    p_curr: tuple[float, float],
    g1: tuple[float, float],
    g2: tuple[float, float],
) -> Optional[float]:
    """Return alpha in [0, 1] along p_prev->p_curr if it intersects segment g1->g2."""
    rx = p_curr[0] - p_prev[0]
    ry = p_curr[1] - p_prev[1]
    sx = g2[0] - g1[0]
    sy = g2[1] - g1[1]

    denom = _cross2d(rx, ry, sx, sy)
    if abs(denom) < 1e-9:
        return None

    qpx = g1[0] - p_prev[0]
    qpy = g1[1] - p_prev[1]
    t = _cross2d(qpx, qpy, sx, sy) / denom
    u = _cross2d(qpx, qpy, rx, ry) / denom

    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return float(t)
    return None


def build_personal_finish_line(
    p0: tuple[float, float],
    v_init: tuple[float, float],
    track_mask: Optional[np.ndarray],
    parallax_margin_px: int = 10,
    min_half_len_px: float = 28.0,
    max_half_len_px: float = 55.0,
    label: str = "F",
) -> tuple[LineGate, tuple[float, float]]:
    """Construct a car's personal finish line perpendicular to its initial motion vector.

    Probes track_mask laterally from p0 to adapt to road width + parallax margin,
    clamped to [min_half_len_px, max_half_len_px] so it never spans an adjacent loop.
    Returns (LineGate, unit_forward_normal).
    """
    norm = math.hypot(v_init[0], v_init[1])
    if norm < 1e-6:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = v_init[0] / norm, v_init[1] / norm

    # Perpendicular unit vector
    px, py = -uy, ux

    def _probe_side(sign: float) -> float:
        if track_mask is None:
            return min(max_half_len_px, max(min_half_len_px, 38.0))
        h, w = track_mask.shape[:2]
        road_dist = 0.0
        for step in range(1, int(max_half_len_px) + 1):
            sx = int(round(p0[0] + sign * px * step))
            sy = int(round(p0[1] + sign * py * step))
            if sx < 0 or sx >= w or sy < 0 or sy >= h:
                break
            if track_mask[sy, sx] > 0:
                road_dist = float(step)
            elif road_dist > 0.0:
                # Hit edge of track surface
                break
        extended = road_dist + float(parallax_margin_px) + 8.0
        return float(np.clip(extended, min_half_len_px, max_half_len_px))

    d_pos = _probe_side(+1.0)
    d_neg = _probe_side(-1.0)

    p1 = (p0[0] - px * d_neg, p0[1] - py * d_neg)
    p2 = (p0[0] + px * d_pos, p0[1] + py * d_pos)
    return LineGate(p1=p1, p2=p2, label=label), (ux, uy)


@dataclass
class _CarRaceState:
    """Internal per-car race progress state."""

    car_id: str
    telemetry: CarRaceTelemetry
    prev_xy: Optional[tuple[float, float]] = None
    prev_t: Optional[float] = None

    # Per-car start line state
    start_p0: Optional[tuple[float, float]] = None
    finish_gate: Optional[LineGate] = None
    finish_normal: Optional[tuple[float, float]] = None

    # 3-sector cyclic state machine
    first_sector: Optional[int] = None
    last_sector: Optional[int] = None
    cyclic_dir: Optional[int] = None  # +1 or -1 (mod 3)
    sectors_visited: int = 0
    lap_armed: bool = False


class RaceEngine:
    """Passive head-to-head race referee supporting Pursuit and Shared-Line modes."""

    def __init__(self, config: Optional[RefereeConfig] = None) -> None:
        self.cfg = config or RefereeConfig()
        self.sector_gates: list[LineGate] = []
        self.shared_finish_line: Optional[LineGate] = None
        self._track_mask: Optional[np.ndarray] = None

        self.race_state: str = "IDLE"  # "IDLE" | "ARMED" | "RACING" | "FINISHED"
        self.t_race_start: Optional[float] = None
        self.race_elapsed_s: float = 0.0
        self.winner: Optional[str] = None
        self.win_gap_s: Optional[float] = None
        self.win_reason: str = ""
        self._cars: dict[str, _CarRaceState] = {}

    def configure(
        self,
        config: RefereeConfig,
        sector_gates: Optional[list[LineGate]] = None,
        shared_finish_line: Optional[LineGate] = None,
        track_mask: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg = config
        if sector_gates is not None:
            self.sector_gates = list(sector_gates)
        if shared_finish_line is not None:
            self.shared_finish_line = shared_finish_line
        if track_mask is not None:
            self._track_mask = track_mask

    def reset(self) -> None:
        self.race_state = "IDLE"
        self.t_race_start = None
        self.race_elapsed_s = 0.0
        self.winner = None
        self.win_gap_s = None
        self.win_reason = ""
        self._cars.clear()

    def start_race(
        self,
        t_now: float,
        car_ids: list[str],
        initial_positions: Optional[dict[str, tuple[float, float]]] = None,
        armed: bool = False,
    ) -> None:
        """Start a new race (optionally ARMED until first forward Start/Finish crossing)."""
        self.reset()
        if armed:
            self.race_state = "ARMED"
            self.t_race_start = None
        else:
            self.race_state = "RACING"
            self.t_race_start = float(t_now)
        self.race_elapsed_s = 0.0

        active_ids = ["Car A"] if self.cfg.participant_mode == "solo" else list(car_ids)
        init_pos = initial_positions or {}
        for cid in active_ids:
            tel = CarRaceTelemetry(car_id=cid, status="TRACKING" if cid in init_pos else "LOST")
            st = _CarRaceState(car_id=cid, telemetry=tel)
            if cid in init_pos:
                p0 = init_pos[cid]
                st.start_p0 = p0
                st.prev_xy = p0
                st.prev_t = float(t_now)
                tel.x, tel.y = p0[0], p0[1]

            if self.cfg.race_mode == "shared" and self.shared_finish_line is not None:
                st.finish_gate = self.shared_finish_line
                st.finish_normal = None  # Locked dynamically on first armed crossing
            self._cars[cid] = st

    def _ensure_car(self, cid: str) -> _CarRaceState:
        if cid not in self._cars:
            tel = CarRaceTelemetry(car_id=cid)
            st = _CarRaceState(car_id=cid, telemetry=tel)
            if self.cfg.race_mode == "shared" and self.shared_finish_line is not None:
                st.finish_gate = self.shared_finish_line
            self._cars[cid] = st
        return self._cars[cid]

    def _update_sectors(
        self,
        st: _CarRaceState,
        p_prev: tuple[float, float],
        p_curr: tuple[float, float],
    ) -> None:
        """Advance the direction-agnostic 3-sector cyclic state machine."""
        n_gates = len(self.sector_gates)
        if n_gates == 0:
            return

        # Find all sector gates crossed in this frame segment, ordered by alpha
        crossed: list[tuple[float, int]] = []
        for idx, gate in enumerate(self.sector_gates):
            alpha = segment_intersection_alpha(p_prev, p_curr, gate.p1, gate.p2)
            if alpha is not None:
                crossed.append((alpha, idx))
        crossed.sort(key=lambda item: item[0])

        for _, idx in crossed:
            # Filter consecutive duplicate crossings of the same sector (jitter protection)
            if st.last_sector is not None and idx == st.last_sector:
                continue

            if st.first_sector is None:
                st.first_sector = idx
                st.last_sector = idx
                st.sectors_visited = 1
            elif st.cyclic_dir is None:
                if n_gates == 3:
                    step = (idx - st.last_sector) % 3
                    if step in (1, 2):
                        st.cyclic_dir = 1 if step == 1 else -1
                        st.last_sector = idx
                        st.sectors_visited = 2
                else:
                    st.cyclic_dir = 1
                    st.last_sector = idx
                    st.sectors_visited += 1
            else:
                expected = (st.last_sector + st.cyclic_dir) % n_gates
                if idx == expected:
                    st.last_sector = idx
                    st.sectors_visited += 1

            if st.sectors_visited >= n_gates:
                st.lap_armed = True

        st.telemetry.sectors_visited = min(st.sectors_visited, n_gates)
        st.telemetry.lap_armed = st.lap_armed

    def _check_finish_crossing(
        self,
        st: _CarRaceState,
        p_prev: tuple[float, float],
        p_curr: tuple[float, float],
        t_prev: float,
        t_curr: float,
    ) -> None:
        """Check forward crossing of personal/shared finish line with sub-frame interpolation."""
        if not st.lap_armed or st.finish_gate is None or self.t_race_start is None:
            return

        gate = st.finish_gate
        alpha = segment_intersection_alpha(p_prev, p_curr, gate.p1, gate.p2)
        if alpha is None:
            return

        dx = p_curr[0] - p_prev[0]
        dy = p_curr[1] - p_prev[1]

        # Lock forward normal for shared line on first armed crossing
        if st.finish_normal is None:
            gx = gate.p2[0] - gate.p1[0]
            gy = gate.p2[1] - gate.p1[1]
            glen = math.hypot(gx, gy)
            if glen < 1e-6:
                return
            nx, ny = -gy / glen, gx / glen
            if dx * nx + dy * ny < 0.0:
                nx, ny = -nx, -ny
            st.finish_normal = (nx, ny)

        nx, ny = st.finish_normal
        # Signed distance to finish line along forward normal
        d_prev = (p_prev[0] - gate.p1[0]) * nx + (p_prev[1] - gate.p1[1]) * ny
        d_curr = (p_curr[0] - gate.p1[0]) * nx + (p_curr[1] - gate.p1[1]) * ny

        # Must cross strictly forward (reject reverse crossings)
        if not (d_prev < 0.0 and d_curr >= 0.0 and (dx * nx + dy * ny) > 0.0):
            return

        # Exact sub-frame linear interpolation
        denom = d_curr - d_prev
        sub_alpha = float(np.clip(-d_prev / denom, 0.0, 1.0)) if abs(denom) > 1e-9 else alpha
        t_cross = t_prev + sub_alpha * (t_curr - t_prev)

        # Cooldown guard against double counts
        last_t = st.telemetry.last_cross_t
        if last_t is not None and (t_cross - last_t) < self.cfg.min_lap_cooldown_s:
            return

        prev_ref = last_t if last_t is not None else self.t_race_start
        lap_time = max(0.01, t_cross - prev_ref)

        st.telemetry.laps += 1
        st.telemetry.last_lap_s = round(lap_time, 4)
        if st.telemetry.best_lap_s is None or lap_time < st.telemetry.best_lap_s:
            st.telemetry.best_lap_s = round(lap_time, 4)
        st.telemetry.last_cross_t = t_cross
        completed_elapsed_s = max(0.01, t_cross - self.t_race_start)
        st.telemetry.total_race_s = round(completed_elapsed_s, 4)
        # Stable LPM computed from completed laps only (zero inter-lap jitter)
        st.telemetry.lpm = round(st.telemetry.laps / (completed_elapsed_s / 60.0), 2)

        # Consume armed state & reset sectors for next lap
        st.first_sector = None
        st.last_sector = None
        st.cyclic_dir = None
        st.sectors_visited = 0
        st.lap_armed = False
        st.telemetry.sectors_visited = 0
        st.telemetry.lap_armed = False

        if self.cfg.win_condition == "laps" and st.telemetry.laps >= self.cfg.target_laps:
            st.telemetry.finished = True
            st.telemetry.finish_time_s = round(t_cross - self.t_race_start, 4)

    def _evaluate_winner(self) -> None:
        if self.race_state != "RACING" or not self._cars:
            return

        if self.cfg.win_condition == "laps":
            finishers = [
                st.telemetry for st in self._cars.values()
                if st.telemetry.finished and st.telemetry.finish_time_s is not None
            ]
            if finishers:
                finishers.sort(key=lambda t: float(t.finish_time_s))  # type: ignore[arg-type]
                w = finishers[0]
                self.winner = w.car_id
                self.race_state = "FINISHED"
                for st in self._cars.values():
                    st.telemetry.final_lpm = st.telemetry.lpm
                if len(finishers) >= 2:
                    gap = float(finishers[1].finish_time_s) - float(w.finish_time_s)  # type: ignore[arg-type]
                    self.win_gap_s = round(gap, 4)
                    self.win_reason = f"{w.car_id} reached {self.cfg.target_laps} laps first (+{gap:.3f}s)"
                else:
                    self.win_gap_s = None
                    self.win_reason = f"{w.car_id} reached {self.cfg.target_laps} laps in {w.finish_time_s:.3f}s"

        elif self.cfg.win_condition == "timed":
            if self.race_elapsed_s >= self.cfg.race_duration_s:
                ranked = sorted(
                    [st.telemetry for st in self._cars.values()],
                    key=lambda t: (
                        -t.laps,
                        -t.sectors_visited,
                        t.last_cross_t if t.last_cross_t is not None else float("inf"),
                    ),
                )
                self.race_state = "FINISHED"
                dur_min = max(0.01, float(self.cfg.race_duration_s)) / 60.0
                for st in self._cars.values():
                    st.telemetry.final_lpm = round(st.telemetry.laps / dur_min, 2)
                if ranked:
                    w = ranked[0]
                    self.winner = w.car_id
                    if len(ranked) >= 2 and ranked[0].laps == ranked[1].laps:
                        if ranked[0].last_cross_t is not None and ranked[1].last_cross_t is not None:
                            self.win_gap_s = round(abs(ranked[1].last_cross_t - ranked[0].last_cross_t), 4)
                    self.win_reason = f"Time up ({self.cfg.race_duration_s:.0f}s): {w.car_id} won with {w.laps} laps"

    def update(
        self,
        t_now: float,
        detections: dict[str, CarDetection],
    ) -> dict[str, CarRaceTelemetry]:
        """Advance race logic for one frame and return updated per-car telemetry."""
        if self.race_state == "RACING" and self.t_race_start is not None:
            self.race_elapsed_s = max(0.0, float(t_now) - self.t_race_start)
        elif self.race_state == "ARMED":
            self.race_elapsed_s = 0.0

        # Prune Car B if switched to solo mode
        if self.cfg.participant_mode == "solo" and len(self._cars) > 1:
            self._cars = {k: v for k, v in self._cars.items() if k == "Car A"}

        for cid, det in detections.items():
            if self.cfg.participant_mode == "solo" and cid != "Car A":
                continue
            st = self._ensure_car(cid)
            tel = st.telemetry

            tel.x = round(det.x, 1)
            tel.y = round(det.y, 1)
            tel.off_track_pct = round(det.off_track_pct, 3)
            tel.is_off_track = det.is_off_track
            if det.lost:
                tel.status = "LOST"
            elif det.detected:
                tel.status = "TRACKING"
            else:
                tel.status = "COASTING"

            if self.race_state not in ("ARMED", "RACING"):
                if not det.lost:
                    st.prev_xy = (det.x, det.y)
                    st.prev_t = float(t_now)
                continue

            if self.race_state == "ARMED":
                if det.lost:
                    continue
                curr_xy = (det.x, det.y)
                if self.cfg.race_mode == "shared" and self.shared_finish_line is not None:
                    st.finish_gate = self.shared_finish_line
                    if st.prev_xy is not None and st.prev_t is not None:
                        gate = st.finish_gate
                        alpha = segment_intersection_alpha(st.prev_xy, curr_xy, gate.p1, gate.p2)
                        if alpha is not None:
                            dx = curr_xy[0] - st.prev_xy[0]
                            dy = curr_xy[1] - st.prev_xy[1]
                            gx = gate.p2[0] - gate.p1[0]
                            gy = gate.p2[1] - gate.p1[1]
                            glen = math.hypot(gx, gy)
                            if glen >= 1e-6 and math.hypot(dx, dy) > 1e-6:
                                nx, ny = -gy / glen, gx / glen
                                if dx * nx + dy * ny < 0.0:
                                    nx, ny = -nx, -ny
                                st.finish_normal = (nx, ny)
                                for other in self._cars.values():
                                    if other.finish_normal is None:
                                        other.finish_normal = (nx, ny)
                                d_prev = (st.prev_xy[0] - gate.p1[0]) * nx + (st.prev_xy[1] - gate.p1[1]) * ny
                                d_curr = (curr_xy[0] - gate.p1[0]) * nx + (curr_xy[1] - gate.p1[1]) * ny
                                denom = d_curr - d_prev
                                sub_alpha = (
                                    float(np.clip(-d_prev / denom, 0.0, 1.0)) if abs(denom) > 1e-9 else alpha
                                )
                                t_cross = st.prev_t + sub_alpha * (float(t_now) - st.prev_t)
                                self.race_state = "RACING"
                                self.t_race_start = t_cross
                                self.race_elapsed_s = max(0.0, float(t_now) - t_cross)
                                tel.last_cross_t = t_cross
                                tel.total_race_s = round(self.race_elapsed_s, 3)
                                st.first_sector = None
                                st.last_sector = None
                                st.cyclic_dir = None
                                st.sectors_visited = 0
                                st.lap_armed = False
                                tel.sectors_visited = 0
                                tel.lap_armed = False
                elif self.cfg.race_mode == "pursuit":
                    if st.prev_xy is not None:
                        self._update_sectors(st, st.prev_xy, curr_xy)
                    if st.start_p0 is None:
                        st.start_p0 = curr_xy
                    else:
                        v_init = (curr_xy[0] - st.start_p0[0], curr_xy[1] - st.start_p0[1])
                        if math.hypot(v_init[0], v_init[1]) >= self.cfg.per_car_init_move_px:
                            gate, normal = build_personal_finish_line(
                                p0=st.start_p0,
                                v_init=v_init,
                                track_mask=self._track_mask,
                                parallax_margin_px=self.cfg.parallax_margin_px,
                                min_half_len_px=self.cfg.personal_line_min_half_len_px,
                                max_half_len_px=self.cfg.personal_line_max_half_len_px,
                                label=f"{cid} Finish",
                            )
                            st.finish_gate = gate
                            st.finish_normal = normal
                            tel.personal_line = [
                                [round(gate.p1[0], 1), round(gate.p1[1], 1)],
                                [round(gate.p2[0], 1), round(gate.p2[1], 1)],
                            ]
                            self.race_state = "RACING"
                            self.t_race_start = float(t_now)
                            self.race_elapsed_s = 0.0
                            tel.last_cross_t = float(t_now)
                            tel.total_race_s = 0.0
                st.prev_xy = curr_xy
                st.prev_t = float(t_now)
                continue

            if det.off_track_event:
                tel.fouls += 1
                tel.foul_events.append(
                    FoulEvent(
                        car_id=cid,
                        foul_type="off_track",
                        race_elapsed_s=self.race_elapsed_s,
                        value=det.off_track_pct,
                        penalty_s=0.0,
                    ).to_dict()
                )
            elif det.is_off_track and tel.foul_events:
                # Track peak off_track_pct during the active excursion
                last_ev = tel.foul_events[-1]
                if last_ev.get("foul_type") == "off_track":
                    last_ev["value"] = round(max(float(last_ev.get("value", 0.0)), det.off_track_pct), 3)

            if det.lost:
                continue

            curr_xy = (det.x, det.y)

            # In pursuit mode, lock personal finish line once car moves >= per_car_init_move_px
            if self.cfg.race_mode == "pursuit":
                if st.start_p0 is None:
                    st.start_p0 = curr_xy
                elif st.finish_gate is None:
                    v_init = (curr_xy[0] - st.start_p0[0], curr_xy[1] - st.start_p0[1])
                    if math.hypot(v_init[0], v_init[1]) >= self.cfg.per_car_init_move_px:
                        gate, normal = build_personal_finish_line(
                            p0=st.start_p0,
                            v_init=v_init,
                            track_mask=self._track_mask,
                            parallax_margin_px=self.cfg.parallax_margin_px,
                            min_half_len_px=self.cfg.personal_line_min_half_len_px,
                            max_half_len_px=self.cfg.personal_line_max_half_len_px,
                            label=f"{cid} Finish",
                        )
                        st.finish_gate = gate
                        st.finish_normal = normal
                        tel.personal_line = [
                            [round(gate.p1[0], 1), round(gate.p1[1], 1)],
                            [round(gate.p2[0], 1), round(gate.p2[1], 1)],
                        ]
            elif self.cfg.race_mode == "shared" and st.finish_gate is None:
                st.finish_gate = self.shared_finish_line

            if st.prev_xy is not None and st.prev_t is not None:
                self._update_sectors(st, st.prev_xy, curr_xy)
                self._check_finish_crossing(st, st.prev_xy, curr_xy, st.prev_t, float(t_now))

            st.prev_xy = curr_xy
            st.prev_t = float(t_now)
            if self.t_race_start is not None and not tel.finished:
                tel.total_race_s = round(float(t_now) - self.t_race_start, 3)

        self._evaluate_winner()
        return {cid: st.telemetry for cid, st in self._cars.items()}

    def get_telemetry(self) -> dict[str, CarRaceTelemetry]:
        return {cid: st.telemetry for cid, st in self._cars.items()}

