# Quickstart: Overhead Autonomous Driving

**Feature**: `specs/002-overhead-autonomous-driving` (GitHub Issue `#3`)

## 1. Run Automated Verification Suite (Simulation-First Gate)

```powershell
python -m unittest discover -s tests -v
```

Verifies:
- All 66 baseline FPV tests (`tests/test_system.py`) — zero regressions, `0` diff in `src/vision_core.py` and `src/hardware/*`.
- All 21 Overhead Smart Referee tests (`tests/test_referee.py`, `R1-R20`).
- New Overhead Autonomous Driving tests (`tests/test_overhead_drive.py`, `D1-D10`):
  - Closed-loop tight-hairpin simulation `>= 4.0 LPM` with `0` off-track exits under `150 ms` latency + lighting perturbations.
  - Instant `t = 0` heading lock (`CW` & `CCW`) + noise-safe backwards-placement `E_STOP` guard.
  - Independent watchdog `<= 50 ms` response: `SAFETY_PAUSE` auto-hold / auto-resume (`>= 4` frames) vs. strictly latched `E_STOP`.
  - Exclusive `ControlAuthorityLock` arbitration (no concurrent FPV + Overhead actuation).
  - Non-fatal `PassiveFpvRecorder` handling when RTSP is unavailable + synchronized export bundle.

## 2. Closed-Loop Tight-Hairpin Simulator in Browser

1. Start the dashboard:
   ```powershell
   python -m src.app
   ```
2. Open `http://localhost:8000` and click the **`Overhead Drive`** tab.
3. Select **`Closed-Loop Tight-Hairpin Sim`** and click **`Connect`**.
4. Verify the pre-launch **`CW`** directional arrows along the tight-hairpin centerline (optionally flip to **`CCW`**).
5. Click **`Start Drive`** — observe instant heading lock, lookahead target + steering arc, live **Wheels & Speed HUD**, and sustained `>= 4.0 LPM` with `0` off-track exits.
6. Press **`SPACE`** to verify immediate latched `E_STOP` (`throttle = 0`), then press **`SPACE`** or **`Clear E-STOP`** to release.

## 3. Live Physical RC Car + Parallel Overhead Smart Referee

1. In **`Overhead Referee`** tab, connect your USB webcam and calibrate (`1. BG`, `Auto 4C`/`2. 4C`, `Auto Mask`/`3. Wand`, `4a. Finish`).
2. Switch to **`Overhead Drive`**, select **`Live Overhead Camera (Shared)`**, confirm the calibration-readiness pill is green, verify the **`CW`** arrows match the car's nose, and tune **`Speed Cap`** (start at `14–16%`).
3. Optionally enable **`Record FPV Video`** to passively save `fpv_raw.mp4`.
4. Click **`Start Drive`** (optionally with a Referee race running in parallel) and keep a finger over **`SPACE`** for instant latched `E_STOP`.
