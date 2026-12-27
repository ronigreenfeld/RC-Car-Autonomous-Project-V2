"""Deterministic built-in scenario presets in track-agnostic Frenet coordinates (s, d)."""

from __future__ import annotations

from src.sim_scenarios.types import DEFAULT_ENTITY_DIMS_M, ScenarioEntity, normalize_scenario_id

# Reverse gear (R) in Overhead Drive supports only Clean Track and Reverse Parking Bay
OVERHEAD_REVERSE_ALLOWED_SCENARIOS: frozenset[str] = frozenset({"clean", "parking_bay"})


def _make_entity(
    eid: str,
    kind: str,
    subtype: str,
    s: float,
    d: float,
    **kwargs,
) -> ScenarioEntity:
    h_m, w_m, l_m, r_m = DEFAULT_ENTITY_DIMS_M[subtype]
    return ScenarioEntity(
        id=eid,
        kind=kind,  # type: ignore[arg-type]
        subtype=subtype,  # type: ignore[arg-type]
        s=float(s) % 1.0,
        d=float(d),
        height_m=float(kwargs.pop("height_m", h_m)),
        width_m=float(kwargs.pop("width_m", w_m)),
        length_m=float(kwargs.pop("length_m", l_m)),
        radius_m=float(kwargs.pop("radius_m", r_m)),
        **kwargs,
    )


def build_preset_entities(scenario_id: str) -> list[ScenarioEntity]:
    """Return fresh deterministic entities for one of the 6 built-in scenario presets."""
    sid = normalize_scenario_id(scenario_id) or "clean"
    if sid == "clean":
        return []

    if sid == "pedestrian_crossing":
        return [
            # Adult Playmobil down the opening straight (~2-3s approach runway, crosses fully off road)
            _make_entity(
                "ped_adult_1",
                "pedestrian",
                "playmobil_adult",
                s=0.105,
                d=0.0,
                crossing_mode="triggered_crossing",
                trigger_dist_m=1.45,
                d_start=0.72,
                d_target=0.0,
                d_end=-1.25,
                cross_speed_mps=0.22,
                pause_duration_s=1.0,
            ),
            # Child Playmobil further along the loop — ALSO a full crossing pedestrian (never deadlocks!)
            _make_entity(
                "ped_child_2",
                "pedestrian",
                "playmobil_child",
                s=0.52,
                d=0.0,
                crossing_mode="triggered_crossing",
                trigger_dist_m=1.25,
                d_start=-0.72,
                d_target=0.0,
                d_end=1.25,
                cross_speed_mps=0.22,
                pause_duration_s=1.0,
            ),
        ]

    if sid == "static_obstacles":
        # Alternating 2 right-side + 2 left-side cones/blocks with clean approach runway & opposite-side clearance
        return [
            _make_entity("cone_1", "obstacle", "cone", s=0.10, d=0.26),
            _make_entity("block_1", "obstacle", "block", s=0.28, d=-0.24),
            _make_entity("cone_2", "obstacle", "cone", s=0.56, d=0.24),
            _make_entity("block_2", "obstacle", "block", s=0.78, d=-0.22),
        ]

    if sid == "lead_vehicle":
        return [
            _make_entity(
                "lead_car_1",
                "lead_vehicle",
                "rc_car",
                s=0.11,
                d=0.0,
                lead_profile="periodic_slowdown",
                base_speed_mps=0.22,
            ),
        ]

    if sid == "parking_bay":
        # Parallel roadside parking bay aligned cleanly along the opening straight segment
        return [
            _make_entity(
                "park_bay_1",
                "parking_bay",
                "bay",
                s=0.10,
                d=0.82,
            ),
        ]

    if sid == "mixed_traffic":
        return [
            _make_entity(
                "ped_adult_mix",
                "pedestrian",
                "playmobil_adult",
                s=0.105,
                d=0.0,
                crossing_mode="triggered_crossing",
                trigger_dist_m=0.85,
                d_start=0.60,
                d_target=0.0,
                d_end=-0.72,
                cross_speed_mps=0.18,
                pause_duration_s=1.2,
            ),
            _make_entity("cone_mix", "obstacle", "cone", s=0.28, d=0.26),
            _make_entity("block_mix", "obstacle", "block", s=0.52, d=0.22),
            _make_entity(
                "lead_car_mix",
                "lead_vehicle",
                "rc_car",
                s=0.72,
                d=0.0,
                lead_profile="stop_and_go",
                base_speed_mps=0.20,
            ),
            _make_entity("park_bay_mix", "parking_bay", "bay", s=0.88, d=0.82),
        ]

    return []
