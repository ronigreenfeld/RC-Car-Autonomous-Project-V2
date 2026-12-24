# Research & Engineering Decisions: Overhead Autonomous Driving in Reverse

**Feature**: `specs/003-overhead-reverse-driving` (GitHub Issue `#4`)
**Date**: 2026-12-24

## 1. Physical Hardware Reverse Support (`src/hardware/car_control.py`)

- **Decision**: Reuse `CarController.drive(throttle_pct, steering_pct)` directly with negative `throttle_pct` (`[-100.0, 0.0]`) and **zero edits** to `src/hardware/*`.
- **Rationale**: Read-only inspection of `src/hardware/car_control.py` and `src/hardware/car_config.py` confirmed:
  - `throttle_pct_to_raw()` maps `0.0` to `0x80` (`128`), positive `pct` linearly to `0xFF` (`255`), and negative `pct` linearly from `0x80` down to `0x00` (`0`) with `throttle_deadzone_raw = 0`.
  - Reverse engages immediately on the first UDP packet (no double-tap brake sequence).
  - The built-in `0.50s` command-age watchdog checks `self._throttle_pct != 0.0` and `_estop_latched` zeroes throttle to `0.0` (`0x80`), providing full hardware safety for reverse commands.
- **Alternatives Considered**: Creating a separate reverse UDP driver — rejected as unnecessary duplication that violates Constitution Principle I and II.

## 2. Reverse Kinematics & Anti-Jackknife Control Law (`src/overhead_drive/controller.py`)

- **Decision**: Frame reverse tracking strictly in **travel-direction coordinates** $\theta_{\text{travel}} = \text{wrap}(\theta_{\text{nose}} + \pi)$ with inverted Ackermann steering sign and dedicated rear-steer anti-jackknife stabilization.
- **Rationale**:
  - In image coordinates (`Y` downward), the Ackermann bicycle model is:
    $$\dot{x} = v\cos(\theta_{\text{nose}}), \quad \dot{y} = v\sin(\theta_{\text{nose}}), \quad \dot{\theta}_{\text{nose}} = \frac{v}{L}\tan(\delta)$$
  - When reversing ($v = -|v| < 0$):
    - The car moves along $\theta_{\text{travel}} = \text{wrap}(\theta_{\text{nose}} + \pi)$ at positive travel speed $v_{\text{travel}} = |v|$.
    - The yaw rate of both the chassis and the travel vector is $\dot{\theta}_{\text{travel}} = \dot{\theta}_{\text{nose}} = -\frac{|v|}{L}\tan(\delta)$.
    - Therefore, to turn the rear travel path **right/CW** ($\alpha_{\text{travel}} > 0$, positive $\dot{\theta}_{\text{travel}}$), $\delta$ must be **negative** (`wheel_pct < 50`, front wheels steered LEFT).
    - Conversely, to turn the rear travel path **left/CCW** ($\alpha_{\text{travel}} < 0$), $\delta$ must be **positive** (`wheel_pct > 50`, front wheels steered RIGHT).
  - **Countering Rear-Steer (Forklift) Instability**:
    - Unlike forward driving (where steering sits ahead of the center of mass and naturally damps heading error), reversing places the steerable axle behind the direction of motion. Under `140–150 ms` latency, standard forward gains amplify overshoot into jackknife oscillations.
    - Mitigation stack (active **only** when `gear == "R"`, leaving `gear == "D"` 100% untouched):
      1. **Inverted Kinematic Latency Compensation**: Predict $(x_{\text{pred}}, y_{\text{pred}}, \theta_{\text{travel,pred}})$ forward along $\theta_{\text{travel}}$ over `t_comp = latency_comp_s + min(frame_age_s, 0.15)` using $\omega = -\text{clamp}((|v|/L)\tan(\delta_{\text{last}}), -6.0, 6.0)$.
      2. **Gentle Reverse Gain & Bounded Lookahead**: Separate `(mode, gear)` defaults (`sim+R` and `live+R`) with gentler `steering_gain`, slightly longer `min_lookahead_px` relative to speed, and stronger pre-hairpin curvature slowdown so the car enters tight hairpins at a controllable yaw rate.
      3. **Soft Heading-Error & Slew-Rate Damping**: Apply tighter per-frame steering slew-rate limiting in `R` (e.g., `<= 16%/frame` vs `22%/frame` in `D`) plus mild yaw-rate/heading-rate damping to suppress limit-cycle weaving on straights and hairpin exits.
      4. **Windowed Path Progress Tracking**: Preserve `_nearest_index_windowed` (`-10..+35` waypoints) so tight reverse turns never jump to an adjacent hairpin lane.
- **Alternatives Considered**: Reusing forward `D` gains with only a sign flip — rejected because `150 ms` latency under rear-steer Ackermann dynamics induces severe overshoot and jackknifing in tight 180-degree hairpins.

## 3. Closed-Loop Reverse Simulator Without Modifying `src/simulator.py`

- **Decision**: Implement a thin reverse-physics step helper (`_step_vehicle_kinematics`) and a bidirectional (`CW`/`CCW`) lap counter inside `src/overhead_drive/closed_loop_sim.py`, keeping `src/simulator.py` at **`0` diff**.
- **Rationale**:
  - Read-only audit of `src/simulator.py` revealed two constraints:
    1. `RCVehicle.update()` clamps `speed_pct` to `[0.0, 100.0]`, blocking negative reverse velocity.
    2. `TrackEnvironment.check_state()` counts laps only on `CW` start-line crossings (`_prev_signed_dist < 0.0 <= signed_d`).
  - In `ClosedLoopOverheadSim`:
    - When `gear == "D"`, continue calling `self.car.update(act_w, act_s, sub_dt)` directly so Forward `D` simulation (`D4`) is bit-for-bit unchanged.
    - When `gear == "R"`, spawn `self.car` **rear-first** along the selected `CW`/`CCW` tangent ($\theta_{\text{nose}} = \text{wrap}(\theta_{\text{tangent}} + \pi)$) and integrate the exact `RCVehicle` equations (Gaussian steer noise, EMA low-pass, deadband, servo slew rate, first-order motor lag, Ackermann bicycle kinematics) with `speed_clipped = np.clip(act_s, -100.0, 100.0)` so `self.car.v <= 0`.
    - Track laps bidirectionally using signed start-line crossings aligned with the active `direction` (`+1` for `CW`, `-1` for `CCW`), while continuing to reuse `self.env.check_state()` for off-track detection (`min_dist <= road_width_px * 0.5 + 12.0`).
    - `render_fpv()` continues calling `self.env.render_fpv(self.car.x, self.car.y, self.car.theta)` — since `self.car.theta` is the nose angle facing opposite to travel in `R`, the FPV PiP naturally renders the receding track behind the reversing car!
- **Alternatives Considered**: Modifying `src/simulator.py` — strictly prohibited by Constitution Principle I and Issue `#4` isolation rules.

## 4. Mechanical Gear Shifter UX & `Reset` Gear Preservation

- **Decision**: Build a compact vertical gated mechanical gear shifter (`D` top slot, `R` bottom slot, sliding metallic knob in a dark gated channel) inside the right-hand control panel of `#tab-overhead-drive`, defaulting to `D` on page load / `connect()`, **preserving** the active gear (`D` or `R`) across `Reset`, and enforcing an `IDLE`/`E_STOP`-only interlock on both UI clicks and scoped keyboard shortcut `G`.
- **Rationale**:
  - Keeping the shifter inline next to the `CW`/`CCW` direction buttons fits comfortably inside the existing `100vh` layout with zero vertical scrolling.
  - Preserving active gear across `Reset` (mirroring `CW`/`CCW` preservation) avoids frustrating extra clicks during repeated reverse tuning runs, while always defaulting to `D` on initial load and `connect()` ensures safe startup.
- **Alternatives Considered**: Separate dropdown `<select>` — rejected because a tactile illuminated vertical shifter provides instant peripheral visual awareness of `R` (amber/red glow) vs `D` (cyan/green glow).

## 5. Backward-Compatible Export & Telemetry Schema

- **Decision**: Append `gear` as the **last column** of `telemetry.csv` and `summary.csv`, and add `"gear": "D" | "R"` to `summary.json`.
- **Rationale**: Appending to the end of CSV headers preserves positional compatibility with any existing scripts/tests while making `gear` immediately available via `csv.DictReader` and JSON loaders.
