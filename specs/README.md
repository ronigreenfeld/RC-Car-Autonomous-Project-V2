# V2 Design Specifications Index (`specs/001–006`)

This directory contains the sequential **Spec Kit** design artifacts (`spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/`, `tasks.md`, `quickstart.md`) authored during V2 development.

> **Authoritative Final Build Reference:** For the final verified V2 system architecture, requirements, and test matrix (`210 / 210` passing tests), see **[README.md](../README.md)**, **[ARCHITECTURE.md](../ARCHITECTURE.md)**, and **[docs/](../docs/)**.

---

## Specifications Overview

| Spec | Capability | Final V2 Status |
| :--- | :--- | :--- |
| [`001-overhead-smart-referee`](001-overhead-smart-referee/spec.md) | Multiprocessing Overhead Smart Referee (`Solo` FG-Only & `H2H`, 4-step ArUco calibration, ZIP exports) | **Implemented & Verified** (`test_referee.py`, 24 tests) |
| [`002-overhead-autonomous-driving`](002-overhead-autonomous-driving/spec.md) | Autonomous Forward (`D`) Overhead Driving, `ControlAuthorityLock`, 20 ms watchdog, passive FPV PiP | **Implemented & Verified** (`test_overhead_drive.py`) |
| [`003-overhead-reverse-driving`](003-overhead-reverse-driving/spec.md) | Autonomous Reverse (`R`) Overhead Driving, mechanical `D`/`R` shifter, live steering-drag compensation | **Implemented & Verified** (`test_overhead_drive.py`, 42 tests total for `D`+`R`) |
| [`004-unified-scenario-simulator`](004-unified-scenario-simulator/spec.md) | Unified Dual-Pipeline Scenario Simulator (`SIM · FPV ONLY` & `SIM · OH+FPV`) + Playmobil Pedestrian AEB (`yolo11n-seg-480.onnx`) | **Implemented & Verified** (`test_sim_scenarios.py` 12 + `test_pedestrian_aeb.py` 12) |
| [`005-obstacle-detection-overtaking`](005-obstacle-detection-overtaking/spec.md) | 2-Layer Hybrid Obstacle Detector (`YOLO` + `CIE Lab`) & 1D Multi-Obstacle Gap `AdaptiveOvertakePlanner` | **Implemented & Verified** (`test_obstacle_overtake.py`, 12 tests) |
| [`006-lead-vehicle-following`](006-lead-vehicle-following/spec.md) | Hybrid Lead-Vehicle Detector (`YOLO` + red/blue markers) & Continuous PI `AccPlanner` (`FPV Drive` only) | **Implemented & Verified** (`test_lead_vehicle_acc.py`, 9 tests) |

---

## Post-Implementation Scope Notes

1. **`Lead ACC` (`006`) Scoped Exclusively to `FPV Drive`:** After initial prototyping, `Lead ACC` and the `lead_vehicle` scenario were intentionally removed from `Overhead Drive` (`492fd89`, including `odChkAcc`, `odAccPill`, `OverheadDriveConfig.acc_enabled`, and `A8`) so `Overhead Drive` stays focused on `Pedestrian AEB` + `Obstacle Overtake`.
2. **Autonomous Reverse Parking (`007`) Deferred (`not planned`):** Prototyped and removed from V2 due to physical steering-radius vs. compact indoor mat geometry constraints. The `parking_bay` simulator preset retained in `004` is strictly a **static marked roadside stall for geometry & heading-alignment visualization** (no autonomous parking controller).
3. **V1 Upstream Zero-Diff Verification:** Historical specs written on the original monorepo branch reference `git diff origin/main`. In this standalone V2 repository (`RC-Car-Autonomous-Project-V2`), compare against the V1 upstream baseline (`v1/main` from `Real-time-Autonomous-Control-of-RC-cars`) as documented in [docs/TESTING_STRATEGY.md](../docs/TESTING_STRATEGY.md).
4. **Canonical Safety Priority Hierarchy:** `E-STOP > SAFETY_PAUSE > Pedestrian AEB > Lead-Vehicle ACC (FPV Drive) > Obstacle Overtake > Lane/Centerline Following`.
