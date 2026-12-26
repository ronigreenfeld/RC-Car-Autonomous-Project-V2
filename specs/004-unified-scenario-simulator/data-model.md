# Data Model: Unified Scenario Simulator (Issue #6)

## 1. Core Enumerations & Constants (`src/sim_scenarios/types.py`)

| Symbol | Values | Notes |
| :--- | :--- | :--- |
| `SimPipeline` | `"fpv_only"` \| `"overhead_fpv"` | Identifies which simulator host is active |
| `ScenarioId` | `"clean"` \| `"pedestrian_crossing"` \| `"static_obstacles"` \| `"lead_vehicle"` \| `"parking_bay"` \| `"mixed_traffic"` | `"clean"` is the mandatory zero-regression default |
| `EntityKind` | `"pedestrian"` \| `"obstacle"` \| `"lead_vehicle"` \| `"parking_bay"` | Core entity category |
| `EntitySubtype` | `"playmobil_adult"` \| `"playmobil_child"` \| `"cone"` \| `"block"` \| `"rc_car"` \| `"bay"` | Selects sprite asset & default physical dimensions |
| `LeadProfile` | `"steady_slow"` \| `"periodic_slowdown"` \| `"stop_and_go"` | Speed profile for `lead_vehicle` |

### Default Physical Dimensions (Meters, 1:64 Scale Parity)
- `playmobil_adult`: `height_m = 0.075`, `width_m = 0.032`, `radius_m = 0.020`
- `playmobil_child`: `height_m = 0.055`, `width_m = 0.026`, `radius_m = 0.016`
- `cone`: `height_m = 0.035`, `width_m = 0.024`, `radius_m = 0.015`
- `block`: `height_m = 0.032`, `width_m = 0.038`, `radius_m = 0.022`
- `rc_car` (lead vehicle): `height_m = 0.036`, `width_m = 0.034`, `length_m = 0.068`, `radius_m = 0.026`
- `bay` (parking bay): `length_m = 0.140`, `width_m = 0.075` (aligned parallel to a straight segment at `d ≈ +0.85` right roadside)

---

## 2. World Entities & State Machines

### `ScenarioEntity`
```python
@dataclass
class ScenarioEntity:
    id: str
    kind: EntityKind
    subtype: EntitySubtype
    s: float                     # Normalized arc-length in [0.0, 1.0)
    d: float                     # Signed lateral offset in lane-width units (+right, -left)
    height_m: float
    width_m: float
    length_m: float = 0.03
    radius_m: float = 0.02
    # Resolved world pose (updated each tick via TrackAdapter)
    x_m: float = 0.0
    y_m: float = 0.0
    heading_rad: float = 0.0
    # Pedestrian crossing behavior
    crossing_mode: str = "stationary"   # "stationary" | "triggered_crossing"
    trigger_dist_m: float = 0.55
    d_start: float = 0.70
    d_target: float = -0.10
    d_end: float = -0.75
    cross_speed_mps: float = 0.14
    pause_duration_s: float = 1.2
    phase: str = "idle"                 # "idle" | "entering" | "pausing" | "exiting" | "done"
    phase_timer_s: float = 0.0
    # Lead vehicle behavior
    lead_profile: str = "steady_slow"   # "steady_slow" | "periodic_slowdown" | "stop_and_go"
    base_speed_mps: float = 0.22
    current_speed_mps: float = 0.0
    # Debounced collision latch (prevents counting consecutive contact frames twice)
    in_contact: bool = False
```

#### Pedestrian Crossing State Transitions
`idle` --(ego forward arc-distance `<= trigger_dist_m`)--> `entering` (moves `d_start -> d_target` at `cross_speed_mps`) --(reached `d_target`)--> `pausing` (waits `pause_duration_s` inside lane) --(timer elapsed)--> `exiting` (moves `d_target -> d_end`) --(reached `d_end`)--> `done` (resets to `idle` after ego passes > 0.35 lap away so multi-lap runs can re-trigger cleanly).

#### Lead Vehicle Speed Profiles (Deterministic Function of `sim_time_s`)
- `steady_slow`: constant `base_speed_mps` (`0.22 m/s`, slower than ego's `~0.35–0.45 m/s` cruise).
- `periodic_slowdown`: smooth sinusoidal modulation `base_speed_mps * (0.65 + 0.35 * cos(2π * t / 6.0))`.
- `stop_and_go`: repeats 7.0 s cycle — cruises 4.0 s at `base_speed_mps`, brakes smoothly to `0.0 m/s` for 2.0 s, resumes.

---

## 3. Per-Frame Ground-Truth Structures

### `FpvProjectionTruth`
```python
@dataclass(frozen=True)
class FpvProjectionTruth:
    id: str
    kind: EntityKind             # "pedestrian" | "obstacle" | "lead_vehicle" | "parking_bay"
    subtype: EntitySubtype
    fpv_bbox: tuple[int, int, int, int]   # (x1, y1, x2, y2) clipped to [0..640, 0..360]
    feet_xy: tuple[float, float]          # Exact projected ground-contact pixel (u, v)
    distance_m: float                     # Forward depth z_cam in meters
    distance_px: float                    # World Euclidean distance in host map pixels
```

### `ScenarioTickMetrics`
```python
@dataclass
class ScenarioTickMetrics:
    sim_pipeline: SimPipeline             # "fpv_only" | "overhead_fpv"
    scenario_id: ScenarioId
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
```

---

## 4. Backward-Compatible Export Schema Additions

All existing CSV columns remain at their exact prior indices; scenario fields are **appended at the end only**:
- **`OverheadDriveService` `telemetry.csv`**: append `sim_pipeline,scenario_id,collision_count,nearest_ped_px,nearest_obs_px,lead_gap_px,in_parking_bay` after existing `gear` column.
- **`OverheadDriveService` `summary.csv` & `summary.json`**: append `sim_pipeline`, `scenario_id`, `collision_count`, `collisions_by_kind`, `in_parking_bay`.
- **`FPV Drive` `summary.json` / status**: include `sim_pipeline: "fpv_only"`, `scenario_id`, and compact `scenario_metrics` dict (keeping existing `telemetry.csv` untouched or appending only when non-clean — wait: keep existing `app.py` `telemetry.csv` 4 columns untouched so `tests/test_system.py` CSV assertions stay 100% intact, and expose scenario metrics via `/status` and `summary` JSON).
