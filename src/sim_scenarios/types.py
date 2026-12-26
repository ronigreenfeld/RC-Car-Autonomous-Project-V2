"""Core enumerations, physical dimensions, and ground-truth schemas for Unified Scenario Simulator.

Canonical field definitions follow specs/004-unified-scenario-simulator/data-model.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

SimPipeline = Literal["fpv_only", "overhead_fpv"]
ScenarioId = Literal[
    "clean",
    "pedestrian_crossing",
    "static_obstacles",
    "lead_vehicle",
    "parking_bay",
    "mixed_traffic",
]
EntityKind = Literal["pedestrian", "obstacle", "lead_vehicle", "parking_bay"]
EntitySubtype = Literal[
    "playmobil_adult",
    "playmobil_child",
    "cone",
    "block",
    "rc_car",
    "bay",
]
LeadProfile = Literal["steady_slow", "periodic_slowdown", "stop_and_go"]

VALID_SCENARIO_IDS: tuple[str, ...] = (
    "clean",
    "pedestrian_crossing",
    "static_obstacles",
    "lead_vehicle",
    "parking_bay",
    "mixed_traffic",
)

SCENARIO_LABELS: dict[str, str] = {
    "clean": "Clean Track",
    "pedestrian_crossing": "Pedestrian Crossing",
    "static_obstacles": "Static Obstacles",
    "lead_vehicle": "Lead Vehicle",
    "parking_bay": "Parking Bay",
    "mixed_traffic": "Mixed Traffic",
}

# Default 1:64 physical dimensions in meters (height_m, width_m, length_m, radius_m)
DEFAULT_ENTITY_DIMS_M: dict[str, tuple[float, float, float, float]] = {
    "playmobil_adult": (0.075, 0.032, 0.024, 0.020),
    "playmobil_child": (0.055, 0.026, 0.020, 0.016),
    "cone": (0.035, 0.024, 0.024, 0.015),
    "block": (0.032, 0.038, 0.038, 0.022),
    "rc_car": (0.036, 0.034, 0.068, 0.026),
    "bay": (0.002, 0.075, 0.140, 0.050),
}

# Scale-consistent visual ground width as a fraction of host simulator lane_width_m
DEFAULT_WIDTH_LANE_FRAC: dict[str, float] = {
    "playmobil_adult": 0.20,
    "playmobil_child": 0.16,
    "cone": 0.15,
    "block": 0.18,
    "rc_car": 0.40,
}


def normalize_scenario_id(value: Optional[str]) -> Optional[str]:
    """Validate and normalize a scenario identifier; return None if invalid."""
    if value is None:
        return None
    s = str(value).strip().lower()
    return s if s in VALID_SCENARIO_IDS else None


@dataclass
class ScenarioEntity:
    """Unified Frenet-anchored world entity (pedestrian, obstacle, lead car, or parking bay)."""

    id: str
    kind: EntityKind
    subtype: EntitySubtype
    s: float  # Normalized arc-length progress in [0.0, 1.0)
    d: float  # Signed lateral offset in lane-width units (+right, -left)
    height_m: float
    width_m: float
    length_m: float = 0.03
    radius_m: float = 0.02
    # Resolved world pose (updated each tick via TrackAdapter)
    x_m: float = 0.0
    y_m: float = 0.0
    heading_rad: float = 0.0
    # Pedestrian crossing state machine
    crossing_mode: str = "stationary"  # "stationary" | "triggered_crossing"
    trigger_dist_m: float = 0.55
    d_start: float = 0.70
    d_target: float = -0.05
    d_end: float = -0.75
    cross_speed_mps: float = 0.14
    pause_duration_s: float = 1.2
    phase: str = "idle"  # "idle" | "entering" | "pausing" | "exiting" | "done"
    phase_timer_s: float = 0.0
    # Lead vehicle speed profile
    lead_profile: LeadProfile = "steady_slow"
    base_speed_mps: float = 0.22
    current_speed_mps: float = 0.0
    # Debounced collision contact latch
    in_contact: bool = False


@dataclass(frozen=True)
class FpvProjectionTruth:
    """Per-frame FPV projection ground truth for one visible scenario entity."""

    id: str
    kind: EntityKind
    subtype: EntitySubtype
    fpv_bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) clipped to [0..640, 0..360]
    feet_xy: tuple[float, float]  # Exact projected ground-contact pixel (u, v)
    distance_m: float  # Forward depth z_cam in meters
    distance_px: float  # World Euclidean distance in host map pixels

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "subtype": self.subtype,
            "fpv_bbox": list(self.fpv_bbox),
            "feet_xy": [round(self.feet_xy[0], 1), round(self.feet_xy[1], 1)],
            "distance_m": round(self.distance_m, 4),
            "distance_px": round(self.distance_px, 1),
        }


@dataclass
class ScenarioTickMetrics:
    """Deterministic per-tick world & FPV ground-truth telemetry."""

    sim_pipeline: SimPipeline
    scenario_id: ScenarioId = "clean"
    nearest_pedestrian_dist_px: Optional[float] = None
    nearest_obstacle_dist_px: Optional[float] = None
    lead_vehicle_gap_px: Optional[float] = None
    collision_count: int = 0
    collisions_by_kind: dict[str, int] = field(
        default_factory=lambda: {"pedestrian": 0, "obstacle": 0, "lead_vehicle": 0}
    )
    in_parking_bay: bool = False
    parking_heading_err_deg: Optional[float] = None
    fpv_visible: list[FpvProjectionTruth] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact JSON-serializable summary suitable for frequent UI status polling."""
        return {
            "sim_pipeline": self.sim_pipeline,
            "scenario_id": self.scenario_id,
            "nearest_pedestrian_dist_px": (
                round(self.nearest_pedestrian_dist_px, 1)
                if self.nearest_pedestrian_dist_px is not None
                else None
            ),
            "nearest_obstacle_dist_px": (
                round(self.nearest_obstacle_dist_px, 1)
                if self.nearest_obstacle_dist_px is not None
                else None
            ),
            "lead_vehicle_gap_px": (
                round(self.lead_vehicle_gap_px, 1)
                if self.lead_vehicle_gap_px is not None
                else None
            ),
            "collision_count": int(self.collision_count),
            "collisions_by_kind": dict(self.collisions_by_kind),
            "in_parking_bay": bool(self.in_parking_bay),
            "parking_heading_err_deg": (
                round(self.parking_heading_err_deg, 1)
                if self.parking_heading_err_deg is not None
                else None
            ),
            "fpv_visible_count": len(self.fpv_visible),
        }
