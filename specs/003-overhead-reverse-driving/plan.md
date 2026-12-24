# Implementation Plan: Overhead Autonomous Driving in Reverse

**Branch**: `v2-platform` (`specs/003-overhead-reverse-driving`, GitHub Issue `#4`) | **Date**: 2026-12-24 | **Spec**: [spec.md](file:///c:/Users/ronig/Desktop/RC-Car-Platform-V2/specs/003-overhead-reverse-driving/spec.md)

**Input**: Feature specification from `specs/003-overhead-reverse-driving/spec.md`

## Summary

Extend the completed Issue `#3` `Overhead Drive` stack on branch `v2-platform` to support autonomous track-following in **Reverse (`R`)** in both `CW` and `CCW` directions across the closed-loop tight-hairpin simulator and the physical Wi-Fi RC car. The implementation introduces:
1. Travel-direction reverse Pure-Pursuit control with inverted Ackermann steering sign, inverted kinematic latency compensation ($\omega = -(|v|/L)\tan(\delta)$), rear-steer anti-jackknife damping, per-`(mode, gear)` tuning profiles, and a reverse-aware backwards-placement guard inside `src/overhead_drive/controller.py`.
2. True reverse bicycle kinematics (`v <= 0`) and bidirectional (`CW`/`CCW`) lap counting inside `src/overhead_drive/closed_loop_sim.py` without touching `src/simulator.py`.
3. A tactile vertical gated mechanical-style `D`/`R` gear shifter inside `#tab-overhead-drive` (`src/app.py`) preserving `100vh` with zero vertical scrolling, `IDLE`/`E_STOP`-only shift interlocks, scoped `G` hotkey, `Reset` gear preservation, and unmistakable `REV` HUD/KPI/export indicators.

## Technical Context

**Language/Version**: Python 3.11+ (backend) + Vanilla HTML/CSS/JS (single-file FastAPI dashboard in `src/app.py`)
**Primary Dependencies**: `opencv-python`, `numpy`, `fastapi`, `uvicorn` (zero new dependencies)
**Storage**: Local gitignored run exports (`runs/overhead_drive/<run_id>/`) and calibration profiles (`profiles/`)
**Testing**: Python `unittest` (`python -m unittest discover -s tests -v`)
**Target Platform**: Windows 10/11 CPU-only laptop + USB overhead webcam + Tech FPV WiFi RC Car (`172.16.11.1:23458`, UDP 40 Hz)
**Project Type**: Real-time robotics control & web dashboard extension
**Performance Goals**: Closed-loop tight-hairpin simulator in `R` achieves `>= 2.5 LPM` with `0` off-track exits in both `CW` and `CCW` at `150 ms` latency; Forward `D` retains `>= 4.0 LPM` (`D4`); `E-STOP` & `SAFETY_PAUSE` reaction `<= 50 ms`; zero UDP flooding (`~22 Hz` distinct-frame dispatch)
**Constraints**: Strictly `0` diff in `src/vision_core.py`, `src/hardware/*`, and `src/simulator.py`; `#tab-overhead-drive` strictly `100vh` with zero vertical scrolling; branch `v2-platform` only
**Scale/Scope**: Solo vehicle reverse track-following (no obstacles, pedestrians, or parking — tracked in separate Issues)

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Pre-Design Status | Post-Design Status | Notes |
|-----------|-------------------|--------------------|-------|
| **I. Strict Separation from Main FPV Baseline** | PASS | PASS | `0` diff in `src/vision_core.py`, `src/hardware/*`, `src/simulator.py`; minimal modular UI additions in `#tab-overhead-drive` only. |
| **II. Single Control Authority & Fail-Safe Priority** | PASS | PASS | `ControlAuthorityLock`, `20 ms` watchdog (`<= 50 ms` stop), latched `E-STOP`, and `Speed Cap` clamping apply identically in `R` (`-speed_cap <= speed_pct <= 0`). |
| **III. CPU-Only Real-Time Isolation** | PASS | PASS | Reuses existing isolated `RefereeProcessManager` worker and non-blocking `OverheadWorldState`; zero added threads or heavy compute. |
| **IV. Simulation-First Verification & Regression Gates** | PASS | PASS | Closed-loop reverse simulator (`CW` & `CCW`, `150 ms` latency, real `OverheadVisionLayer`) + automated tests `D32–D39` run before any physical-car test; all `142` existing tests preserved. |
| **V. Simplicity, Modularity & Documentation Hygiene** | PASS | PASS | Zero new dependencies; clean per-`(mode, gear)` profile table; English-only repo files/docs. |

## Project Structure

### Documentation (this feature)

```text
specs/003-overhead-reverse-driving/
├── spec.md                              # Feature specification (approved)
├── checklists/
│   └── requirements.md                  # Spec quality validation checklist
├── plan.md                              # This file
├── research.md                          # Phase 0 engineering decisions
├── data-model.md                        # Phase 1 entities, profiles & FSM rules
├── quickstart.md                        # Phase 1 validation guide
├── contracts/
│   └── reverse-drive-contract.md        # Phase 1 API, IPC, UI & export contracts
└── tasks.md                             # Phase 2 output (/speckit-tasks — next step)
```

### Source Code (repository root)

```text
src/
├── overhead_drive/
│   ├── types.py              # Add gear ("D"|"R") to Config, Output, OverlayHint, State
│   ├── controller.py         # Reverse travel-heading law, inverted steering/omega, anti-jackknife damping, reverse backwards guard
│   ├── closed_loop_sim.py    # Rear-first spawn, negative-v bicycle physics helper, bidirectional CW/CCW lap counter
│   ├── service.py            # Per-(mode, gear) defaults, gear interlock, Reset preservation, HUD & CSV/JSON gear export
│   └── router.py             # Surface gear-shift interlock rejection cleanly in /api/overhead_drive/config
├── referee/
│   └── worker.py             # Render gear ("D"|"R") + amber/red [REV] badge in live overhead HUD banner
└── app.py                    # Mechanical D/R gear shifter widget, G hotkey, REV KPI badge, Defaults sync inside #tab-overhead-drive

tests/
└── test_overhead_drive.py    # Add D32–D39 reverse unit, closed-loop CW/CCW sim, interlock, safety & export tests

# STRICTLY UNTOUCHED (0 diff vs origin/main):
# - src/vision_core.py
# - src/hardware/*
# - src/simulator.py
```

**Structure Decision**: Evolve the existing `src/overhead_drive/` package cleanly in place rather than creating a parallel reverse package, keeping all reverse kinematics, profiles, and tests co-located with Forward `D` so shared safety mechanisms (`ControlAuthorityLock`, watchdog, non-flooding UDP, recording/ZIP export) cannot diverge.

## Detailed Technical Design

### 1. Reverse Control Law & Anti-Jackknife Stabilization (`src/overhead_drive/controller.py`)
- **Zero-Impact Forward Guard**: Every forward `D` branch (`self.cfg.gear != "R"`) retains its exact current arithmetic and defaults.
- **Travel-Direction Framing (`gear == "R"`)**:
  - `self._heading_rad` represents the **travel direction** $\theta_{\text{travel}}$ (matching the local `CW`/`CCW` centerline tangent), so:
    - At `t = 0` and after `SAFETY_PAUSE` / reposition, `_lock_stationary_heading(pose.axis_angle_rad, tang)` works identically in `D` and `R` — aligning the elongated blob axis with the local `CW`/`CCW` travel tangent!
    - Once moving in `live_mode`, multi-frame displacement `atan2(dy, dx)` directly measures $\theta_{\text{travel}}$ (completely ignoring noisy `axis_angle_rad`).
    - Once moving in `sim` mode (`live_mode == False`), `pose.axis_angle_rad` is resolved into the travel hemisphere (`ref_hdg`) without lag.
  - **Inverted Kinematic Latency Compensation**:
    - Predict forward along $\theta_{\text{travel}}$:
      $$x_{\text{pred}} = x + v_{\text{travel}}\cos(\theta_{\text{travel}}) t_{\text{comp}}, \quad y_{\text{pred}} = y + v_{\text{travel}}\sin(\theta_{\text{travel}}) t_{\text{comp}}$$
    - Yaw-rate sign flips in reverse:
      $$\omega_{\text{travel}} = \begin{cases} +\frac{v_{\text{travel}}}{L}\tan(\delta_{\text{last}}) & \text{if } D \\ -\frac{v_{\text{travel}}}{L}\tan(\delta_{\text{last}}) & \text{if } R \end{cases}$$
      clamped to `[-6.0, 6.0] rad/s`, updating $\theta_{\text{pred}} = \text{wrap}(\theta_{\text{travel}} + \omega_{\text{travel}} t_{\text{comp}})$.
  - **Inverted Pure-Pursuit Steering + Anti-Jackknife Damping**:
    - Compute lookahead angle error $\alpha_{\text{travel}} = \text{wrap}(\text{atan2}(y_{\text{la}} - y_{\text{pred}}, x_{\text{la}} - x_{\text{pred}}) - \theta_{\text{pred}})$.
    - Pure-Pursuit curvature $\kappa_{\text{pp}} = \frac{2\sin(\alpha_{\text{travel}})}{L_{\text{eff}}}$ and raw wheel angle $\delta_{\text{raw}} = \text{atan}(L \cdot \kappa_{\text{pp}}) \cdot g_{\text{steer}}$.
    - In `R`, invert steering sign: $\delta_{\text{cmd}} = -\delta_{\text{raw}}$, so $\alpha_{\text{travel}} > 0$ (rear needs to turn right/CW) yields $\delta_{\text{cmd}} < 0$ (`wheel_pct < 50`, front wheels steered LEFT).
    - **Anti-Jackknife Damping (`R` only)**:
      - Tighter steering slew-rate limiter (`max_step = 16.0%/frame` in `R` vs `22.0%/frame` in `D`) to prevent rapid rear-steer reversals from exciting oscillations.
      - Mild heading-rate / error damping (blending a small proportional damp term on $\Delta\alpha_{\text{travel}}$ or capping large $|\alpha_{\text{travel}}|$ cleanly with pre-hairpin curvature speed reduction) to keep rear swing bounded through tight 180-degree hairpins.
  - **Signed Throttle Output**:
    - Compute positive target magnitude `mag_speed` clamped to `[corner_floor, speed_cap]`.
    - Output `speed_pct = -mag_speed` when `gear == "R"` (strictly `-speed_cap <= speed_pct <= 0.0`), else `+mag_speed`.
  - **Reverse-Aware Backwards-Placement Guard**:
    - Because `_launch_tangent` points along `CW`/`CCW`, if the user places the car nose-first along the arrows in `R`, reversing moves opposite to `_launch_tangent` (`dot < -0.35` over `disp >= backwards_guard_dist_px`), immediately latching `E_STOP` with `BACKWARDS_WARNING_REV`.
  - **Gear Interlock**:
    - Inside `update_config(config)`, if `config.gear != old_gear` and `self.fsm_state in ("DRIVING", "SAFETY_PAUSE")`, revert `config.gear = old_gear` (mirroring the `direction` lock).

### 2. Reverse Closed-Loop Simulator (`src/overhead_drive/closed_loop_sim.py`)
- Add `gear: str = "D"` to `__init__` and `reset(direction=None, gear=None, backwards=False)`.
- **Rear-First Spawn**: When `gear == "R"`, rotate initial `self.car.theta` by $+\pi$ so the car's rear faces along the active `CW`/`CCW` tangent (and `backwards=True` flips it nose-first along the arrows to test the reverse backwards guard).
- **Zero-Diff Reverse Physics Helper**:
  - In `step()`, when `act_s >= 0.0` and `self.car.v >= 0.0`, call `self.car.update(act_w, act_s, sub_dt)` unchanged.
  - When `act_s < 0.0` or `self.car.v < 0.0`, run `_step_reverse_kinematics(act_w, act_s, sub_dt)` using the exact `VehicleConfig` steering noise, EMA, deadband, servo slew rate, first-order motor lag (`speed_clipped = np.clip(act_s, -100.0, 100.0)`), and Ackermann equations ($\dot{x} = v\cos\theta$, $\dot{y} = v\sin\theta$, $\dot{\theta} = (v/L)\tan(\delta)$).
- **Bidirectional Lap Counter (`CW` & `CCW`)**:
  - Track `_sim_laps`, `_sim_lap_armed`, and `_sim_prev_signed_d` inside `ClosedLoopOverheadSim` using `dir_sign = +1.0 if self.direction == "cw" else -1.0`, counting laps cleanly in both `CW` and `CCW` while still calling `self.env.check_state(self.car.x, self.car.y)` for off-track detection.
- **Receding FPV PiP**: `render_fpv()` unchanged — renders from nose angle `self.car.theta`, naturally showing the receding track behind the reversing car.

### 3. Service, Overlay, Router & UI (`service.py`, `worker.py`, `router.py`, `app.py`)
- **`service.py`**:
  - Define `_profile_defaults(mode, gear)` returning exact defaults for `sim+D`, `sim+R`, `live+D`, `live+R` (reading `live_corner_floor` dynamically from calibration for `live+D`).
  - `connect(mode)` always resets `gear = "D"` and applies `_profile_defaults(mode, "D")`.
  - `update_config(partial)` checks gear-shift interlock (`DRIVING`/`SAFETY_PAUSE` -> reject with clear message); on valid gear shift in `IDLE`/`E_STOP`, loads `_profile_defaults(self._mode, new_gear)` (preserving user `direction`, recording flags, sim latency/speed_mult) and re-spawns sim if `mode == "sim"`.
  - `reset()` preserves active `gear` and `direction` while resetting FSM to `IDLE` and re-parking sim.
  - Append `gear` to `TELEMETRY_CSV_HEADER`, `summary.csv`, and `summary.json`.
  - Render `D` / `R` + `[REV]` accent in `render_sim_drive_overlay()` and forward `gear` in `DriveOverlayHint`.
- **`worker.py`**:
  - Render `gear` (`D` / `R`) + amber/red `[REV]` badge in `_draw_drive_overlay()`.
- **`app.py` (`#tab-overhead-drive`)**:
  - Add compact vertical gated mechanical gear shifter (`D` / `R`) next to `CW`/`CCW` in the right panel (strictly `100vh`, zero vertical scrolling).
  - Add scoped `G` shortcut + legend update, `REV` badge on `SPEED` KPI card, and `(mode, gear)`-aware `Defaults` reset button.

## Implementation Waves & Test Plan

- **Wave 1 — Core Reverse Control, Sim Physics & Unit/Sim Benchmarks (`T001–T006`)**:
  - Update `types.py`, `controller.py`, `closed_loop_sim.py`.
  - Add tests `D32–D35` in `tests/test_overhead_drive.py`:
    - `D32`: Reverse steering sign (`alpha > 0 -> wheel < 50`), negative throttle clamping, inverted bicycle yaw rate.
    - `D33`: 60s closed-loop tight-hairpin sim in `R` (`CW`, `150 ms` latency, real `OverheadVisionLayer`) `>= 2.5 LPM`, `0` off-track.
    - `D34`: 60s closed-loop tight-hairpin sim in `R` (`CCW`, `150 ms` latency, real `OverheadVisionLayer`) `>= 2.5 LPM`, `0` off-track.
    - `D35`: Reverse backwards-placement guard (ignores jitter, latches `E_STOP` with reverse warning when nose-first along arrows) + gear interlock in controller.
- **Wave 2 — Service Profiles, Safety Parity, Worker HUD, Mechanical Shifter UI & Export Tests (`T007–T013`)**:
  - Update `service.py`, `router.py`, `worker.py`, `src/app.py`.
  - Add tests `D36–D39` in `tests/test_overhead_drive.py`:
    - `D36`: Gear interlock via service/API (`IDLE`/`E_STOP` allowed, `DRIVING`/`SAFETY_PAUSE` rejected), default `D` on `connect()`, gear preserved across `reset()`, per-`(mode, gear)` defaults restored cleanly.
    - `D37`: Watchdog `SAFETY_PAUSE` (`<= 50 ms`), distinct `frame_id` auto-resume (`>= 4` frames), latched `E_STOP` (`<= 50 ms`), and non-flooding distinct-frame UDP dispatch in `R`.
    - `D38`: Post-`Finish` reverse ZIP export (`summary.json` `gear="R"`, `summary.csv` `gear="R"`, `telemetry.csv` `gear="R"` + negative `speed_pct`, readable `raw_overhead.mp4` & `overlay_overhead.mp4`).
    - `D39`: Zero Forward `D` regression check (`D` defaults untouched after `D -> R -> D` cycle) + UI HTML/JS contract verification (`G` shortcut, mechanical shifter IDs, `REV` indicator).

## Complexity Tracking

No Constitution violations — zero new dependencies, zero edits to protected `main` files, and clean single-package evolution inside `src/overhead_drive/`.
