"""Unified track-agnostic ScenarioEngine (Frenet stepping, FSMs, collisions & parking metrics)."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from src.sim_scenarios.adapters import OverheadSimAdapter, TrackAdapter
from src.sim_scenarios.presets import build_preset_entities
from src.sim_scenarios.types import (
    FpvProjectionTruth,
    ScenarioEntity,
    ScenarioId,
    ScenarioTickMetrics,
    normalize_scenario_id,
)

# Physical ego RC car half-radius for conservative contact checks (meters)
EGO_CONTACT_RADIUS_M = 0.024


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _forward_arc_distance_m(s_ego: float, s_ent: float, total_len_m: float) -> float:
    """Shortest forward arc-length from ego s to entity s along travel direction."""
    ds = (s_ent - s_ego) % 1.0
    return ds * total_len_m


class ScenarioEngine:
    """Track-agnostic scenario world simulator, ground-truth evaluator, and renderer facade."""

    def __init__(
        self,
        adapter: TrackAdapter,
        scenario_id: str = "clean",
        seed: int = 42,
    ) -> None:
        self.adapter = adapter
        self._seed = int(seed)
        self._scenario_id: ScenarioId = (normalize_scenario_id(scenario_id) or "clean")  # type: ignore[assignment]
        self._entities: list[ScenarioEntity] = []
        self._sim_time_s: float = 0.0
        self._collision_count: int = 0
        self._collisions_by_kind: dict[str, int] = {
            "pedestrian": 0,
            "obstacle": 0,
            "lead_vehicle": 0,
        }
        self._last_metrics = ScenarioTickMetrics(
            sim_pipeline=self.adapter.sim_pipeline,
            scenario_id=self._scenario_id,
        )
        self._renderer = None  # Lazy init in renderer.py to avoid circular import
        self.reset(self._scenario_id)

    @property
    def scenario_id(self) -> ScenarioId:
        return self._scenario_id

    @property
    def entities(self) -> list[ScenarioEntity]:
        return self._entities

    @property
    def last_metrics(self) -> ScenarioTickMetrics:
        return self._last_metrics

    @property
    def is_clean(self) -> bool:
        return self._scenario_id == "clean" or len(self._entities) == 0

    def _get_renderer(self):
        if self._renderer is None:
            from src.sim_scenarios.renderer import ScenarioRenderer

            self._renderer = ScenarioRenderer()
        return self._renderer

    def reset(self, scenario_id: Optional[str] = None) -> ScenarioTickMetrics:
        """Reset scenario entities, timers, and collision counters."""
        if scenario_id is not None:
            norm = normalize_scenario_id(scenario_id)
            if norm is None:
                raise ValueError(f"Unsupported scenario_id: {scenario_id}")
            self._scenario_id = norm  # type: ignore[assignment]

        if isinstance(self.adapter, OverheadSimAdapter):
            self.adapter.sync_direction()

        self._entities = build_preset_entities(self._scenario_id)
        for ent in self._entities:
            if ent.kind == "pedestrian" and ent.crossing_mode == "triggered_crossing":
                ent.d = ent.d_start
                ent.phase = "idle"
                ent.phase_timer_s = 0.0
            ent.in_contact = False
            ent.x_m, ent.y_m, ent.heading_rad = self.adapter.frenet_to_world(ent.s, ent.d)

        self._sim_time_s = 0.0
        self._collision_count = 0
        self._collisions_by_kind = {"pedestrian": 0, "obstacle": 0, "lead_vehicle": 0}
        self._last_metrics = ScenarioTickMetrics(
            sim_pipeline=self.adapter.sim_pipeline,
            scenario_id=self._scenario_id,
        )
        return self._last_metrics

    def _step_pedestrian(self, ent: ScenarioEntity, dt: float, ego_s: float) -> None:
        if ent.crossing_mode != "triggered_crossing":
            return

        total_len = self.adapter.total_length_m
        lane_w = max(0.05, self.adapter.lane_width_m)
        fwd_dist_m = _forward_arc_distance_m(ego_s, ent.s, total_len)

        if ent.phase == "idle":
            ent.d = ent.d_start
            if fwd_dist_m <= ent.trigger_dist_m:
                ent.phase = "entering"
                ent.phase_timer_s = 0.0
        elif ent.phase == "entering":
            step_d = (ent.cross_speed_mps * dt) / lane_w
            diff = ent.d_target - ent.d
            if abs(diff) <= step_d:
                ent.d = ent.d_target
                ent.phase = "pausing"
                ent.phase_timer_s = 0.0
            else:
                ent.d += math.copysign(step_d, diff)
        elif ent.phase == "pausing":
            ent.phase_timer_s += dt
            if ent.phase_timer_s >= ent.pause_duration_s:
                ent.phase = "exiting"
                ent.phase_timer_s = 0.0
        elif ent.phase == "exiting":
            step_d = (ent.cross_speed_mps * dt) / lane_w
            diff = ent.d_end - ent.d
            if abs(diff) <= step_d:
                ent.d = ent.d_end
                ent.phase = "done"
                ent.phase_timer_s = 0.0
            else:
                ent.d += math.copysign(step_d, diff)
        elif ent.phase == "done":
            # Re-arm cleanly once ego has moved >35% of the loop past the pedestrian
            passed_frac = (ego_s - ent.s) % 1.0
            if 0.35 <= passed_frac <= 0.65:
                ent.d = ent.d_start
                ent.phase = "idle"
                ent.phase_timer_s = 0.0

    def _step_lead_vehicle(self, ent: ScenarioEntity, dt: float) -> None:
        t = self._sim_time_s
        if ent.lead_profile == "steady_slow":
            v = ent.base_speed_mps
        elif ent.lead_profile == "periodic_slowdown":
            v = ent.base_speed_mps * (0.65 + 0.35 * math.cos(2.0 * math.pi * t / 6.0))
        elif ent.lead_profile == "stop_and_go":
            cyc = t % 7.0
            if cyc < 4.0:
                v = ent.base_speed_mps
            elif cyc < 4.5:
                v = ent.base_speed_mps * (1.0 - (cyc - 4.0) / 0.5)
            elif cyc < 6.5:
                v = 0.0
            else:
                v = ent.base_speed_mps * ((cyc - 6.5) / 0.5)
        else:
            v = ent.base_speed_mps

        ent.current_speed_mps = max(0.0, float(v))
        ds = (ent.current_speed_mps * dt) / max(1e-6, self.adapter.total_length_m)
        ent.s = (ent.s + ds) % 1.0

    def step(
        self,
        dt: float,
        ego_x_m: float,
        ego_y_m: float,
        ego_theta: float,
    ) -> ScenarioTickMetrics:
        """Advance scenario entities by dt and compute deterministic world ground-truth metrics."""
        if self.is_clean:
            self._sim_time_s += max(0.0, float(dt))
            self._last_metrics = ScenarioTickMetrics(
                sim_pipeline=self.adapter.sim_pipeline,
                scenario_id=self._scenario_id,
            )
            return self._last_metrics

        if isinstance(self.adapter, OverheadSimAdapter):
            self.adapter.sync_direction()

        dt_pos = max(0.0, float(dt))
        self._sim_time_s += dt_pos
        ego_s, _ = self.adapter.world_to_frenet(ego_x_m, ego_y_m)
        ppm = self.adapter.px_per_meter
        total_len_m = self.adapter.total_length_m

        nearest_ped_px: Optional[float] = None
        nearest_obs_px: Optional[float] = None
        lead_gap_px: Optional[float] = None
        in_bay = False
        best_bay_err_deg: Optional[float] = None
        best_bay_dist_m = float("inf")

        for ent in self._entities:
            if ent.kind == "pedestrian":
                self._step_pedestrian(ent, dt_pos, ego_s)
            elif ent.kind == "lead_vehicle":
                self._step_lead_vehicle(ent, dt_pos)

            ent.x_m, ent.y_m, ent.heading_rad = self.adapter.frenet_to_world(ent.s, ent.d)

            dist_m = math.hypot(ent.x_m - ego_x_m, ent.y_m - ego_y_m)
            dist_px = dist_m * ppm

            if ent.kind == "pedestrian":
                if nearest_ped_px is None or dist_px < nearest_ped_px:
                    nearest_ped_px = dist_px
            elif ent.kind == "obstacle":
                if nearest_obs_px is None or dist_px < nearest_obs_px:
                    nearest_obs_px = dist_px
            elif ent.kind == "lead_vehicle":
                fwd_gap_m = _forward_arc_distance_m(ego_s, ent.s, total_len_m)
                gap_px = min(dist_px, fwd_gap_m * ppm)
                if lead_gap_px is None or gap_px < lead_gap_px:
                    lead_gap_px = gap_px
            elif ent.kind == "parking_bay":
                # Local frame aligned with bay axis
                dx = ego_x_m - ent.x_m
                dy = ego_y_m - ent.y_m
                ch, sh = math.cos(ent.heading_rad), math.sin(ent.heading_rad)
                long_m = dx * ch + dy * sh
                lat_m = -dx * sh + dy * ch
                inside = (abs(long_m) <= 0.5 * ent.length_m) and (abs(lat_m) <= 0.5 * ent.width_m)
                if inside:
                    in_bay = True
                # Axis-modulo-180 heading error: parallel forward (0) OR reverse (180) -> 0 deg
                diff = abs(_wrap_pi(ego_theta - ent.heading_rad))
                axis_err_deg = math.degrees(min(diff, abs(math.pi - diff)))
                if dist_m < best_bay_dist_m:
                    best_bay_dist_m = dist_m
                    best_bay_err_deg = axis_err_deg

            # Debounced typed collision check (non-bay solid entities)
            if ent.kind in ("pedestrian", "obstacle", "lead_vehicle"):
                hit_thresh_m = EGO_CONTACT_RADIUS_M + ent.radius_m
                if dist_m <= hit_thresh_m:
                    if not ent.in_contact:
                        ent.in_contact = True
                        self._collision_count += 1
                        self._collisions_by_kind[ent.kind] = (
                            self._collisions_by_kind.get(ent.kind, 0) + 1
                        )
                elif dist_m > hit_thresh_m * 1.45:
                    # Hysteresis release prevents jitter double-counting
                    ent.in_contact = False

        self._last_metrics = ScenarioTickMetrics(
            sim_pipeline=self.adapter.sim_pipeline,
            scenario_id=self._scenario_id,
            nearest_pedestrian_dist_px=nearest_ped_px,
            nearest_obstacle_dist_px=nearest_obs_px,
            lead_vehicle_gap_px=lead_gap_px,
            collision_count=self._collision_count,
            collisions_by_kind=dict(self._collisions_by_kind),
            in_parking_bay=in_bay,
            parking_heading_err_deg=best_bay_err_deg,
            fpv_visible=[],
        )
        return self._last_metrics

    def render_fpv(
        self,
        fpv_bgr: np.ndarray,
        ego_x_m: float,
        ego_y_m: float,
        ego_theta: float,
    ) -> tuple[np.ndarray, list[FpvProjectionTruth]]:
        """Composite scenario entities onto 640x360 FPV frame and populate fpv_visible ground truth."""
        if self.is_clean:
            self._last_metrics.fpv_visible = []
            return fpv_bgr, []

        out, visible = self._get_renderer().render_fpv(
            fpv_bgr=fpv_bgr,
            adapter=self.adapter,
            entities=self._entities,
            ego_x_m=ego_x_m,
            ego_y_m=ego_y_m,
            ego_theta=ego_theta,
        )
        self._last_metrics.fpv_visible = visible
        return out, visible

    def render_overhead_overlay(self, td_bgr: np.ndarray) -> np.ndarray:
        """Render synchronized top-down entity footprints & parking bay on overhead diagnostic frame."""
        if self.is_clean or not isinstance(self.adapter, OverheadSimAdapter):
            return td_bgr
        return self._get_renderer().render_overhead_overlay(
            td_bgr=td_bgr,
            adapter=self.adapter,
            entities=self._entities,
        )

    def render_minimap_overlay(self, mini_bgr: np.ndarray, map_size_px: float) -> np.ndarray:
        """Render synchronized entity markers & parking bay on realistic_sim minimap."""
        if self.is_clean:
            return mini_bgr
        return self._get_renderer().render_minimap_overlay(
            mini_bgr=mini_bgr,
            adapter=self.adapter,
            entities=self._entities,
            map_size_px=map_size_px,
        )
