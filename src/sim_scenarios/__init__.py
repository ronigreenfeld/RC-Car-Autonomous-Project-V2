"""Incremental Unified Scenario Simulator package (Issue #6)."""

from src.sim_scenarios.adapters import OverheadSimAdapter, RealisticSimAdapter, TrackAdapter
from src.sim_scenarios.engine import ScenarioEngine
from src.sim_scenarios.presets import build_preset_entities
from src.sim_scenarios.renderer import ScenarioRenderer
from src.sim_scenarios.types import (
    DEFAULT_ENTITY_DIMS_M,
    SCENARIO_LABELS,
    VALID_SCENARIO_IDS,
    EntityKind,
    EntitySubtype,
    FpvProjectionTruth,
    LeadProfile,
    ScenarioEntity,
    ScenarioId,
    ScenarioTickMetrics,
    SimPipeline,
    normalize_scenario_id,
)

__all__ = [
    "DEFAULT_ENTITY_DIMS_M",
    "EntityKind",
    "EntitySubtype",
    "FpvProjectionTruth",
    "LeadProfile",
    "OverheadSimAdapter",
    "RealisticSimAdapter",
    "SCENARIO_LABELS",
    "ScenarioEngine",
    "ScenarioEntity",
    "ScenarioId",
    "ScenarioRenderer",
    "ScenarioTickMetrics",
    "SimPipeline",
    "TrackAdapter",
    "VALID_SCENARIO_IDS",
    "build_preset_entities",
    "normalize_scenario_id",
]
