# Quickstart & Validation Guide: Overhead Autonomous Driving in Reverse

**Feature**: `specs/003-overhead-reverse-driving` (GitHub Issue `#4`)
**Date**: 2026-12-24

## 1. Automated Verification (Simulation-First Gate)

Run the full test suite from the repository root (`v2-platform` branch):

```powershell
python -m unittest discover -s tests -v
```

Expected results:
- All baseline `main` tests (`tests/test_system.py`) pass with zero regressions.
- All Overhead Smart Referee tests (`tests/test_referee.py`, `R1–R21`) pass.
- All Forward Overhead Drive tests (`tests/test_overhead_drive.py`, `D1–D31`, including `D4 >= 4.0 LPM` with `0` exits) pass.
- All new Reverse Overhead Drive tests (`D32–D39`) pass:
  - Reverse steering sign & negative throttle (`v < 0`, inverted yaw rate).
  - 60-second closed-loop tight-hairpin simulator in `R` (`CW` and `CCW`) achieving `>= 2.5 LPM` with `0` off-track exits at `150 ms` latency through real `OverheadVisionLayer`.
  - Gear shift interlocks (`IDLE`/`E_STOP` allowed, `DRIVING`/`SAFETY_PAUSE` rejected, default `D` on connect, preserved across `Reset`).
  - Reverse backwards-placement guard (`E_STOP` latched when placed nose-first along arrows in `R`).
  - `SAFETY_PAUSE` / `E-STOP` / non-flooding UDP parity in `R`.
  - Post-`Finish` ZIP export containing `gear="R"` and signed negative `speed_pct`.

Verify zero diff on protected `main` files:

```powershell
git diff origin/main -- src/vision_core.py src/hardware src/simulator.py
```

Expected output: empty (`0` diff).

## 2. Interactive Browser Verification (`Simulator` Mode)

1. Start the dashboard: `python -m src.app` and open `http://localhost:8000`.
2. Switch to the **Overhead Drive** tab (verify `100vh`, zero vertical scrollbar, gear defaults to `D`).
3. Click `R` on the mechanical gear shifter (or press `G`):
   - Verify the lever slides to `R` with amber/red `REV` glow, the `SPEED` KPI shows `REV`, the HUD banner shows `OVERHEAD DRIVE | R | CW`, the sim car re-spawns rear-first, and the FPV PiP shows the track behind the car.
4. Press `Enter` (`Start`):
   - Verify pressing `G` or clicking `D` while driving is rejected with a clear status message.
   - Verify smooth reverse laps with `0` off-track exits and negative speed display.
   - Toggle `X` (`1x / 2x`) and verify stable lap progression.
5. Press `ESC` (`Finish`) and click `Download ZIP`:
   - Verify `summary.json`, `summary.csv`, `telemetry.csv` (`gear=R`, negative `speed_pct`), `raw_overhead.mp4`, and `overlay_overhead.mp4` are present and valid.
6. Press `R` (`Reset`) and verify gear stays on `R`; flip to `CCW` (`D` hotkey) and repeat a quick reverse run.

## 3. Physical RC Car Live Verification (`Live Overhead` Mode)

1. Calibrate the mat in **Overhead Referee** (`4C`, `BG`, `Mask`, `Save`).
2. Switch to **Overhead Drive** → `Live Overhead` (gear defaults to `D`).
3. Shift to `R` (`G`), place the RC car **rear-first** along the `CW` arrows on the mat, and confirm conservative `Speed Cap` (`14%`, adjustable in `1%` steps via `+/-`).
4. Keep a hand on `SPACE` (`E-STOP`), press `Enter` to start, and verify smooth reverse tracking and instant `<= 50 ms` `SPACE` stop.
