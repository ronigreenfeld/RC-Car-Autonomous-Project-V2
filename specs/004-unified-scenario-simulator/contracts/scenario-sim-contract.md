# Contracts: Unified Scenario Simulator (Issue #6)

## 1. Python Internal Interface (`src/sim_scenarios/`)

### `TrackAdapter` Protocol (`src/sim_scenarios/adapters.py`)
```python
class TrackAdapter(Protocol):
    @property
    def sim_pipeline(self) -> SimPipeline: ...
    @property
    def px_per_meter(self) -> float: ...
    @property
    def lane_width_m(self) -> float: ...
    @property
    def total_length_m(self) -> float: ...
    @property
    def fpv_width(self) -> int: ...
    @property
    def fpv_height(self) -> int: ...
    @property
    def horizon_y(self) -> float: ...

    def frenet_to_world(self, s: float, d: float) -> tuple[float, float, float]:
        """Convert normalized (s in [0,1), d in lane-widths) to (x_m, y_m, heading_rad)."""
        ...
    def world_to_frenet(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Project world (x_m, y_m) onto centerline -> (s in [0,1), signed d in lane-widths)."""
        ...
    def ground_to_fpv_homography(self, ego_x_m: float, ego_y_m: float, ego_theta: float) -> np.ndarray:
        """Return 3x3 homography mapping map-pixel ground coords -> 640x360 FPV pixel coords."""
        ...
```

- `RealisticSimAdapter(env: RealisticTrackEnvironment)`: Read-only external wrapper around `src/realistic_sim.py` (`0` diff to `realistic_sim.py`). Reads `env.centerline_px`, `env.px_per_meter`, `env.lane_width_m`, `env.horizon_y`, `env._vcfg`, `env.last_fault_flags["pitch_deg"]`.
- `OverheadSimAdapter(sim: ClosedLoopOverheadSim)`: Interfaces with `sim.env` (`TrackEnvironment`) and `sim.direction` (`cw`/`ccw`), plus provides `world_to_overhead_td(x_m, y_m)` for synchronized overhead overlay rendering.

### `ScenarioEngine` (`src/sim_scenarios/engine.py`)
- `ScenarioEngine(adapter: TrackAdapter, scenario_id: str = "clean", seed: int = 42)`
- `reset(scenario_id: Optional[str] = None) -> ScenarioTickMetrics`
- `step(dt: float, ego_x_m: float, ego_y_m: float, ego_theta: float) -> ScenarioTickMetrics`
- `render_fpv(fpv_bgr: np.ndarray, ego_x_m: float, ego_y_m: float, ego_theta: float) -> tuple[np.ndarray, list[FpvProjectionTruth]]`
  - Fast-path no-op when `scenario_id == "clean"` (returns input frame untouched, empty `fpv_visible`).
- `render_overhead_overlay(td_bgr: np.ndarray) -> np.ndarray` (draws synchronized footprints & parking bay on `640×360` top-down overlay).
- `render_minimap_overlay(mini_bgr: np.ndarray, map_size_px: float) -> np.ndarray` (draws entity markers & parking bay on `realistic_sim` minimap).

---

## 2. HTTP API Contracts

### A. `FPV Drive` (`SIM · FPV ONLY` in `src/app.py`)
- **`POST /options`** (backward-compatible optional field):
  ```json
  { "scenario": "pedestrian_crossing" }
  ```
  - Valid values: `"clean"`, `"pedestrian_crossing"`, `"static_obstacles"`, `"lead_vehicle"`, `"parking_bay"`, `"mixed_traffic"`.
  - Invalid values return HTTP `400` or are ignored with `ok: false`.
  - When changed while running, cleanly resets or rejects if running (`running == True` -> rejected cleanly with message, or allowed when `running == False`).
- **`GET /status`** (backward-compatible additive fields):
  ```json
  {
    "sim_pipeline": "fpv_only",
    "scenario_id": "pedestrian_crossing",
    "scenario_metrics": {
      "sim_pipeline": "fpv_only",
      "scenario_id": "pedestrian_crossing",
      "nearest_pedestrian_dist_px": 142.5,
      "nearest_obstacle_dist_px": null,
      "lead_vehicle_gap_px": null,
      "collision_count": 0,
      "collisions_by_kind": {"pedestrian": 0, "obstacle": 0, "lead_vehicle": 0},
      "in_parking_bay": false,
      "parking_heading_err_deg": null,
      "fpv_visible_count": 1
    }
  }
  ```

### B. `Overhead Drive` (`SIM · OVERHEAD + FPV` in `src/overhead_drive/router.py`)
- **`POST /api/overhead_drive/config`** (backward-compatible optional field):
  ```json
  { "config": { "scenario_id": "parking_bay" } }
  ```
  - Allowed in `IDLE` or `E_STOP`; rejected with `{"ok": true, "rejected": true, "message": "Change scenario only while stopped (IDLE/E-STOP)"}` when `DRIVING` or `SAFETY_PAUSE`.
  - On valid change in `sim` mode, resets the simulator cleanly so the new scenario entities render immediately on the parked frame.
- **`GET /api/overhead_drive/status`** (backward-compatible additive fields):
  ```json
  {
    "sim_pipeline": "overhead_fpv",
    "scenario_id": "parking_bay",
    "scenario_metrics": {
      "sim_pipeline": "overhead_fpv",
      "scenario_id": "parking_bay",
      "nearest_pedestrian_dist_px": null,
      "nearest_obstacle_dist_px": null,
      "lead_vehicle_gap_px": null,
      "collision_count": 0,
      "collisions_by_kind": {"pedestrian": 0, "obstacle": 0, "lead_vehicle": 0},
      "in_parking_bay": false,
      "parking_heading_err_deg": 4.2,
      "fpv_visible_count": 1
    }
  }
  ```

---

## 3. Pit-Wall UI Contracts (`src/static/index.html`, `v2_tabs.css`, `v2_tabs.js`)

| Tab | DOM Elements | Visibility Rule | Pipeline Badge |
| :--- | :--- | :--- | :--- |
| **`🎥 FPV Drive`** (`#panelSim`) | `#fpvScenarioSel` (`<select>`), `#fpvScenarioGtPill` | Visible **only** inside `#panelSim` (auto-hidden in `Live Car` and `Video` modes) | `SIM · FPV ONLY · <THEME> <DIR>` |
| **`🧭 Overhead Drive`** (`#odSimScenarioBox`) | `#odScenarioSel` (`<select>`), `#odScenarioGtPill` | Visible **only** when `odMode === 'sim'` (hidden in `Live Overhead` mode) | `SIM · OH+FPV · <GEAR> · <DIR>` |

- Both tabs MUST maintain `100vh` with zero vertical scrollbar and zero top-header overlap at `1280×720+`.
- Preserves all existing DOM IDs (`odGearShifter`, `odBtnStart`, `refSource`, etc.) so `D39` and `R8b` remain 100% green.
