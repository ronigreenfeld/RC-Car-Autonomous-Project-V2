# Quickstart Validation Guide: Lead-Vehicle Detection & ACC

**Feature**: `specs/006-lead-vehicle-following/spec.md` (Issue `#9`, under master Issue `#6`)  
**Branch**: `v2-platform`

> **Post-Implementation Scope Update (2026-12-28):** `Lead ACC` (`chkFpvAcc`, `fpvAccPill`, and `lead_vehicle`) is finalized exclusively for **`FPV Drive`** (`SIM · FPV ONLY` and Live FPV); Overhead Drive ACC (`A8`) was removed (`492fd89`). Zero-diff verification compares against the V1 upstream baseline (`v1/main`).

---

## 1. Automated Verification Commands

Run the dedicated ACC test suite (`9` tests: `A1–A7, A9–A10`):
```powershell
python -m unittest tests.test_lead_vehicle_acc -v
```

Run the full regression suite + JS syntax + protected-file `0` diff gate (against V1 upstream `v1/main`):
```powershell
node --check src/static/v2_tabs.js; node --check src/static/app.js
git diff v1/main -- src/vision_core.py src/hardware src/realistic_sim.py src/static/styles.css
python -m unittest discover -s tests -v
```

**Expected Automated Outcomes (`A1–A7, A9–A10`):**
- `LeadVehicleDetector` detects the lead car across all 4 surfaces (`pink`, `white`, `dark`, `Overhead`) in `< 2.5 ms/frame`, with `0` false triggers on `static_obstacles`, `pedestrian_crossing`, and `clean`.
- `FPV Drive` (`pink`, `white`, `dark`) passes `lead_vehicle` (`periodic_slowdown` and `stop_and_go`) with **`0` collisions**, **`0` off-track exits**, and **`0` false Pedestrian AEB stops**.
- `STOP_AND_GO` zeroes both `cmd_speed` and `algo_spd` and paints the opaque `Speed: 0% (ACC)` HUD card; `PedestrianAebGate` strictly preempts `AccPlanner`; `Overhead Drive` exposes no Lead ACC controls.
- Full test suite passes `100%` (`210 / 210` tests) with `0` diff in protected V1 core files.

---

## 2. Live Browser Verification (`python -m src.app`)

1. **`FPV Drive` (`SIM · FPV ONLY`):** Select `Simulator` → Scenario `Lead Vehicle` → `Start`. Verify `LEAD` box, `ACC: FOLLOW` / `ACC: STOP` pill & badge, `Speed: 0% (ACC)` on stops, `0` collisions, and zero vertical scroll.
