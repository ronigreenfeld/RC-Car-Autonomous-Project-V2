# Data Model: Overhead Smart Referee Completion

**Feature**: `specs/001-overhead-smart-referee/spec.md` (GitHub Issue `#2`)  
**Date**: 2026-12-18

---

## 1. Shared Overhead Vision & Map Layer Entities

### `CarPose` (Read-Only Snapshot per Car)
Represents a tracked vehicle emitted by the Shared Overhead Vision & Map Layer for consumption by both the Referee Logic Layer and future Overhead Autonomous Driving (`#3`, `#4`).

| Field | Type | Constraints / Notes |
| :--- | :--- | :--- |
| `car_id` | `str` | `"Car A"` (Solo & H2H) or `"Car B"` (H2H only) |
| `x` | `float` | Top-down pixel X (`0..proc_width`) |
| `y` | `float` | Top-down pixel Y (`0..proc_height`) |
| `heading_rad` | `Optional[float]` | Vehicle heading in radians (`[-pi, pi]`), or `None` when stationary/unknown at startup |
| `heading_valid` | `bool` | `True` only after valid motion heading is established (prevents future controllers assuming `0.0 rad` while stationary) |
| `vx` | `float` | Top-down X velocity (`px/s`) |
| `vy` | `float` | Top-down Y velocity (`px/s`) |
| `confidence` | `float` | `[0.0, 1.0]` (`1.0` detected, decaying during Kalman coasting, `0.0` when `LOST`) |
| `status` | `str` | `"TRACKING" \| "COASTING" \| "LOST"` |
| `is_moving` | `bool` | `True` when speed exceeds stationary threshold |
| `off_track_pct` | `float` | `[0.0, 1.0]` fraction of virtual car footprint outside `legal_mask` |
| `is_off_track` | `bool` | Debounced off-track state |
| `off_track_event` | `bool` | `True` on the single rising-edge frame of a new off-track excursion |

### `TrackGeometry` (Calibrated Map Geometry)
| Field | Type | Constraints / Notes |
| :--- | :--- | :--- |
| `proc_width` | `int` | Default `640` |
| `proc_height` | `int` | Default `360` |
| `padding_ratio` | `float` | Default `0.14` (14% outer padding) |
| `centerline_waypoints` | `list[tuple[float, float]]` | Ordered closed-loop `(x, y)` points (`N ≈ 200`, evenly spaced by arc length) |
| `mean_road_half_width_px` | `float` | Estimated mean half-width of the drivable track |
| `has_homography` | `bool` | `True` once 4-corner manual or ArUco homography is active |
| `has_mask` | `bool` | `True` once track mask is populated |

### `OverheadWorldState` (Immutable Per-Frame Shared Layer Contract)
| Field | Type | Constraints / Notes |
| :--- | :--- | :--- |
| `timestamp_s` | `float` | Monotonic capture timestamp (`perf_counter`) |
| `frame_id` | `int` | Strictly increasing frame counter |
| `source` | `str` | `"synthetic"`, `"usb:<idx>"`, or `"video:<filename>"` |
| `cars` | `dict[str, CarPose]` | Active tracked cars (`{"Car A"}` in Solo, `{"Car A", "Car B"}` in H2H) |
| `track` | `TrackGeometry` | Calibrated map and ordered centerline waypoints |

---

## 2. Referee Logic Layer Entities

### `FoulEvent` (Extensible Typed Infraction Record)
| Field | Type | Constraints / Notes |
| :--- | :--- | :--- |
| `car_id` | `str` | Offending participant ID |
| `foul_type` | `str` | `"off_track"` for Issue `#2` (extensible for future `"collision"`, `"pedestrian"`, `"lane_cross"`) |
| `race_elapsed_s` | `float` | Race clock timestamp when debounced foul triggered |
| `value` | `float` | Measurement at trigger (e.g., `off_track_pct = 0.87`) |
| `penalty_s` | `float` | Default `0.0` (informational only in `#2`; ready for optional future time penalties) |

### `CarRaceTelemetry` (Extended)
Retains all existing fields and adds:

| New / Updated Field | Type | Constraints / Notes |
| :--- | :--- | :--- |
| `lpm` | `float` | Stable Laps Per Minute: `0.0` if `laps == 0`; else `laps / (completed_laps_elapsed_s / 60.0)` |
| `final_lpm` | `Optional[float]` | Computed at race end (for timed races: `laps / (race_duration_s / 60.0)`) |
| `foul_events` | `list[dict]` | Serialized `FoulEvent` list (length equals `fouls`) |

### `RefereeConfig` (Extended)
Retains all existing fields and adds:

| New Field | Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `participant_mode` | `str` | `"solo"` | `"solo"` (Car A via FG-only, Car B hidden) or `"head_to_head"` (Car A & B via roof stickers) |
| `record_race` | `bool` | `True` | Toggle isolated `raw_overhead.mp4` + `overlay_overhead.mp4` + summary export |

### `TrackProfile` (Extended, Backwards-Compatible JSON)
Retains all existing fields (`name`, `corners_src`, `homography`, `sector_gates`, `shared_finish_line`, `car_colors`, `config`) and adds optional fields with safe defaults for loading older profiles:
- `centerline_waypoints: list[list[float]] = []`
- `aruco_calibrated: bool = False`

---

## 3. State Transitions

### Race Session Lifecycle
```text
IDLE ──(start_race)──► RACING ──(target_laps reached OR elapsed >= race_duration_s)──► FINISHED
  ▲                      │                                                               │
  └──────────────────────┴───────────────────────(reset_race)────────────────────────────┘
```
- On `IDLE -> RACING`: `t_race_start` locked uniformly for all active participants; if `record_race=True`, `RaceArtifactRecorder` opens a fresh `runs/referee/<timestamp>_<mode>/` session.
- On `RACING -> FINISHED`: final LPM and winner/Photo-Finish gap are finalized; `RaceArtifactRecorder` flushes and closes `raw_overhead.mp4` and `overlay_overhead.mp4` and writes `summary.json` + `summary.csv`.
- On `reset_race` while `RACING`: closes any active recording cleanly without losing already-flushed partial artifacts if requested, and resets telemetry to `IDLE`.

### Calibration Readiness State
Each calibration step exposes a boolean readiness flag in `RefereeSnapshot`:
- `has_bg`, `has_homography`, `has_mask`, `has_centerline`, `sector_count` (`== 3`), `has_shared_line` (required only when `race_mode == "shared"`), `sampled_cars` (required only when `participant_mode == "head_to_head"`).

