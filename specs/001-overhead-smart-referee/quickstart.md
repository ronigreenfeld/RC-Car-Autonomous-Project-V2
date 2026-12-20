# Quickstart Validation Guide: Overhead Smart Referee Completion

**Feature**: `specs/001-overhead-smart-referee/spec.md` (GitHub Issue `#2`)  
**Prerequisites**: Branch `v2-platform`, Python 3.12 with `requirements.txt` installed (no extra dependencies).

---

## 1. Automated Regression Gate (Run First)

Verify all baseline FPV tests (from `main`) and all Overhead Smart Referee tests pass with zero regressions:

```powershell
python -m unittest discover -s tests -v
```

**Expected**: 100% pass rate across all baseline `tests/test_system.py` tests and all extended `tests/test_referee.py` tests (including Solo LPM, ArUco auto-corners, auto-mask + centerline + auto-sectors, typed off-track fouls, and isolated artifact export).

---

## 2. Generate Printable 4-Corner ArUco Mat Sheet (Optional)

```powershell
python tools/generate_aruco_corners.py --out runs/aruco_corners_a4.png
```

**Expected**: Printable A4 PNG containing `DICT_4X4_50` markers `0 (TL)`, `1 (TR)`, `2 (BR)`, `3 (BL)`.

---

## 3. Live Dashboard Validation (`python -m src.app`)

Launch the server and open `http://localhost:8000` → **`Overhead Referee`** tab:

1. **Camera Discovery**: Open the Source dropdown and confirm external USB camera is listed by human-readable name (e.g., `USB Camera (1)`) without stalling the server or FPV cockpit.
2. **Solo Mode + Stable LPM (Synthetic or USB)**:
   - Select `Solo` participant mode → verify `Car B` card is hidden and no roof sticker is required.
   - Start a `3 Laps` race → verify live `LPM` stays `0.00` during lap 1, updates cleanly on lap 1/2/3 without inter-lap jitter, and completes with an on-screen final summary.
3. **Auto-Calibration + Manual Fallback**:
   - Click `Auto Corners (ArUco)` (or fall back to manual `4 Corners`).
   - Click `Auto Track Mask` (or refine with `Magic Wand` / `Erase` / `Add` brush).
   - Switch to `Shared Finish Line`, draw the virtual Start/Finish line across the track, and confirm `S1`, `S2`, `S3` appear evenly along the derived centerline loop (and can still be adjusted manually).
   - Test `Clear Step` on one step without losing other steps; save & reload a profile (`< 5 s`).
4. **Head-to-Head Mode + Artifact Export**:
   - Select `Head-to-Head`, sample `Car A` and `Car B` stickers, ensure `Record Race` is toggled ON, and complete a race.
   - Verify a new folder exists under `runs/referee/<race_id>/` containing readable `summary.json`, `summary.csv`, `raw_overhead.mp4` (unwarped, replayable), and `overlay_overhead.mp4` (annotated top-down).
5. **Zero Impact on FPV Driving**:
   - Run the FPV simulator (`Live Control` tab) concurrently with the active Overhead Referee recording a race and confirm FPV loop timing stays unaffected.

