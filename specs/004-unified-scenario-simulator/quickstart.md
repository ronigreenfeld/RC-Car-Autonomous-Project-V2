# Quickstart Validation Guide: Unified Scenario Simulator (Issue #6)

## Prerequisites
- Active Git branch: `v2-platform`
- Protected baseline files untouched (`git diff v1/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css` is empty against the V1 upstream baseline).

## 1. Run Scenario Simulator Unit & Integration Suite
```powershell
python -m unittest tests.test_sim_scenarios -v
```
Expected: All scenario tests (`S1–S11`) pass — verifying `clean` no-op parity, Frenet `CW`/`CCW` placement, FPV projection `1/z` scaling and `<= 2 px` bbox accuracy, Z-buffer occlusion, crossing & lead-car state machines, debounced typed collisions, parking-bay metrics, dual-view synchronization, and API/UI contracts.

## 2. One-Shot YOLO Sprite Sanity Check (Offline, Disposable Probe Venv)
```powershell
& "$env:TEMP\yolo_probe_venv\Scripts\python.exe" "$env:TEMP\yolo_playmobil_probe\verify_sim_sprites.py"
```
Expected: Pretrained `yolo11n-seg` detects `person` on the FPV-projected Playmobil sprite in `pedestrian_crossing` and reports `0` false-positive `person` detections on the projected orange cone in `static_obstacles`.

## 3. Run Full Regression Gate
```powershell
python -m unittest discover -s tests -v
```
Expected: `100%` green across all `162` existing tests + all new `S1–S11` scenario simulator tests.

## 4. Live Browser Pit-Wall Verification
```powershell
python -m src.app
```
1. Open `http://localhost:8000` in **`🎥 FPV Drive`** -> `Simulator`:
   - Confirm header badge displays `SIM · FPV ONLY`.
   - Select `Pedestrian Crossing`, `Static Obstacles`, `Lead Vehicle`, `Parking Bay`, and `Mixed Traffic` from the Scenario dropdown; press `START` and verify realistic FPV rendering + compact GT pill updates.
   - Switch to `Live Car` and `Video` and confirm Scenario controls disappear completely.
2. Switch to **`🧭 Overhead Drive`** -> `Simulator`:
   - Confirm header badge displays `SIM · OH+FPV`.
   - Select each scenario preset and confirm synchronized entities appear in both the overhead overlay and the nose-mounted FPV PiP, with zero vertical scrolling (`100vh`) and zero header overlap.
   - Switch to `Live Overhead` and confirm Scenario controls disappear completely.
