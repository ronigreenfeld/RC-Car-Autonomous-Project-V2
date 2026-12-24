# Data Model: Overhead Autonomous Driving in Reverse

**Feature**: `specs/003-overhead-reverse-driving` (GitHub Issue `#4`)
**Date**: 2026-12-24

## 1. Extended Configuration & State Contracts (`src/overhead_drive/types.py`)

### `OverheadDriveConfig`
Add one field (backward-compatible default `"D"`):
- `gear: str = "D"` — Validated to `"R"` if `str(val).upper() == "R"` else `"D"`.

### Per-`(mode, gear)` Default Profiles
Independent default profiles prevent Reverse tuning from ever mutating Forward `D` defaults:

| Profile | `speed_cap` | `corner_speed_floor` / `live_corner_floor` | `lookahead_px` | `min_lookahead_px` | `steering_gain` | `latency_comp_s` |
|---------|-------------|--------------------------------------------|----------------|--------------------|-----------------|------------------|
| `sim + D` (unchanged) | `28.0%` | `11.0%` | `44.0 px` | `24.0 px` | `1.70` | `0.15 s` |
| `sim + R` (new) | `18.0%` | `10.0%` | `46.0 px` | `28.0 px` | `0.95` | `0.15 s` |
| `live + D` (unchanged) | `16.0%` | `14.8%` (from calibration) | `75.0 px` | `50.0 px` | `0.65` | `0.14 s` |
| `live + R` (new, conservative) | `14.0%` | `12.0%` | `78.0 px` | `54.0 px` | `0.50` | `0.14 s` |

*Note*: `sim + R` parameters will be verified and fine-tuned during Wave 1 closed-loop simulation testing to comfortably exceed `>= 2.5 LPM` with `0` off-track exits in both `CW` and `CCW`. `sim + D` and `live + D` remain **100% identical** to Issue `#3`.

### `DriveControlOutput`
- `wheel_pct: float` — Physical front-wheel steering command `[0..100]` (`50 = straight`, `< 50 = left`, `> 50 = right`).
- `speed_pct: float` — Signed throttle command:
  - In `D`: `[0.0 .. +speed_cap]`
  - In `R`: `[-speed_cap .. 0.0]`
- `gear: str = "D"` — Active gear (`"D"` | `"R"`).

### `DriveOverlayHint`
- Add `gear: str = "D"` so `src/referee/worker.py` renders `OVERHEAD DRIVE | R | CW | ...` with distinct amber/red `R` badge styling when reversing.

### `OverheadDriveState`
- Add `gear: str = "D"` exposed on `/api/overhead_drive/status`.

## 2. Gear & FSM State Transition Rules

| Current `fsm_state` | Action | Allowed? | Resulting State / Effect |
|---------------------|--------|----------|--------------------------|
| `IDLE` | Shift `D <-> R` (UI or `G`) | **YES** | Updates `cfg.gear`, loads `(mode, gear)` profile defaults, re-spawns sim car (rear-first in `R`, nose-first in `D`), invalidates stale heading lock |
| `E_STOP` | Shift `D <-> R` (UI or `G`) | **YES** | Updates `cfg.gear` and loads `(mode, gear)` profile defaults; remains latched in `E_STOP` until explicitly cleared |
| `DRIVING` | Shift `D <-> R` (UI or `G`) | **NO** | Rejected cleanly; `gear` unchanged; `last_message` reports `"Cannot shift gear while driving — stop first"` |
| `SAFETY_PAUSE` | Shift `D <-> R` (UI or `G`) | **NO** | Rejected cleanly; `gear` unchanged; `last_message` reports `"Cannot shift gear while paused — stop first"` |
| Any | `connect(mode)` / Page Load | — | Always initializes `gear = "D"` with `(mode, "D")` defaults |
| Any | `reset()` (`R` hotkey) | — | Resets FSM to `IDLE`, re-parks sim car in current `(direction, gear)`, **preserves** active `gear` (`D` or `R`) |

## 3. Telemetry & Export Schema Extensions

- **`telemetry.csv`**: Append `"gear"` as the final column (`... , frame_age_ms, gear`). `speed_pct` is signed (`<= 0.0` in `R`, `>= 0.0` in `D`).
- **`summary.json`**: Add `"gear": "D" | "R"` at top level.
- **`summary.csv`**: Append `"gear"` as the final column (`... , off_track_events, gear`).
