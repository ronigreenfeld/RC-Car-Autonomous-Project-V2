# Interface & API Contracts: Overhead Autonomous Driving in Reverse

**Feature**: `specs/003-overhead-reverse-driving` (GitHub Issue `#4`)
**Date**: 2026-12-24

## 1. HTTP API Contract (`src/overhead_drive/router.py`)

All existing endpoints remain backward-compatible; `gear` is carried seamlessly inside existing config and status payloads:

### `POST /api/overhead_drive/config`
- **Request**:
  ```json
  { "config": { "gear": "R" } }
  ```
- **Behavior**:
  - When `config.gear` differs from active gear:
    - If `fsm_state in ("DRIVING", "SAFETY_PAUSE")`: reject the gear change, keep existing `gear` and tuning unchanged, set `last_message = "Cannot shift gear while driving — stop first"`, and return `{"ok": false, "rejected": true, "message": "...", "config": {...}}` (or HTTP 200 with `"ok": false` so UI displays the message cleanly without console errors).
    - If `fsm_state in ("IDLE", "E_STOP")`: apply `gear`, load the active `(mode, gear)` safe default tuning profile (automatically switching `direction` to `"ccw"` on shift to `R` and `"cw"` on shift to `D` unless `direction` is explicitly provided in the same payload, while preserving user recording flags and sim latency/speed_mult), re-park simulator if in `sim` mode, and return `{"ok": true, "config": {...}}`.
  - When `config` updates sliders (`speed_cap`, `lookahead_px`, `steering_gain`, etc.) without changing `gear`, update only those fields as before.

### `GET /api/overhead_drive/status`
- Includes `"gear": "D" | "R"` at top level AND inside `"config": { ..., "gear": "D" | "R" }`.
- `commanded_speed` is signed (`<= 0.0` in `R`, `>= 0.0` in `D`).

### `POST /api/overhead_drive/connect`
- Always resets `gear` to `"D"` and loads `(mode, "D")` defaults.

### `POST /api/overhead_drive/reset`
- Resets FSM to `IDLE`, clears latched `E_STOP` if any, re-parks simulator in the current `(direction, gear)` orientation, and **preserves** `gear` (`D` or `R`).

## 2. IPC Overlay Contract (`DriveOverlayHint` -> `src/referee/worker.py`)

- `DriveOverlayHint.to_dict()` includes `"gear": "D" | "R"`.
- Both `render_sim_drive_overlay()` (`service.py`) and `_draw_drive_overlay()` (`worker.py`) render:
  - In `D`: `OVERHEAD DRIVE | D | CW | ...` (standard green/cyan accent).
  - In `R`: `OVERHEAD DRIVE | R | CW | ...` with a distinct amber/red `[REV]` accent pill in the top HUD bar.

## 3. UI Cockpit Contract (`#tab-overhead-drive` in `src/app.py`)

- **Mechanical Gear Shifter Widget**:
  - Compact vertical gated track placed cleanly inside the right control column (adjacent to `CW`/`CCW` selector) with zero vertical page overflow (`100vh`).
  - Two clickable detent slots (`D` top, `R` bottom) with a sliding metallic lever knob:
    - Active `D`: cyan/emerald glow (`#34d399` / `#22d3ee`).
    - Active `R`: amber/red warning glow (`#f59e0b` / `#ef4444`).
    - Locked visual state (dimmed cursor / `disabled` visual feedback) during `DRIVING` and `SAFETY_PAUSE`.
- **Keyboard Shortcut (`G`)**:
  - Scoped strictly to active `#tab-overhead-drive`, ignored when focus is inside `<input>`, `<textarea>`, or `<select>`.
  - Toggles `D <-> R` via `POST /api/overhead_drive/config` (respecting `IDLE`/`E_STOP` interlock).
  - Added to the bottom keyboard shortcuts legend:
    `Enter Start · SPACE E-STOP/Clear · R Reset · ESC Finish · G Gear (D/R) · +/- Speed Cap (±1%) · X 1x/2x (Sim) · D CW/CCW`
- **`SPEED` KPI Card**:
  - Shows a crisp amber/red `REV` badge and signed negative speed (e.g., `-14.0% / 14%`) when `gear === "R"`.
- **`Defaults` Button (Advanced Tuning Drawer)**:
  - Restores the default tuning profile for the **currently active `(mode, gear)`** (`sim+D`, `sim+R`, `live+D`, or `live+R`).
