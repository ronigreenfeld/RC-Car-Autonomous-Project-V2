# Unified Dual-Pipeline Simulation Review — V2 Expansion

> **Baseline Reference:** The V1 multi-surface FPV simulator (`src/realistic_sim.py`, supporting `pink_realistic`, `white_realistic`, and `dark_realistic` surfaces) is inherited unchanged (`0` diff) from the [V1 / Assignment 4 Repository](https://github.com/ronigreenfeld/Real-time-Autonomous-Control-of-RC-cars). This document reviews the **V2 Unified Scenario Simulator** (`src/sim_scenarios/`) and **Closed-Loop Overhead Simulator** (`src/overhead_drive/closed_loop_sim.py`).

![Unified Dual-Pipeline Scenario Simulator](media/v2_unified_simulator.jpg)

---

## 1. Dual-Pipeline Architecture

V2 unifies scenario simulation across both camera modalities without duplicating scenario logic or modifying V1's `src/realistic_sim.py`:

| Pipeline | Tab | Adapter | Rendering & Physics |
| :--- | :--- | :--- | :--- |
| **`SIM · FPV ONLY`** | `FPV Drive` | `RealisticSimAdapter` | Wraps V1's `RealisticTrackEnvironment` externally (`0` diff). Composites scenario entities onto the FPV BGR frame immediately after `env.render_fpv()` and before `vision_core` / perception. |
| **`SIM · OVERHEAD + FPV`** | `Overhead Drive` | `OverheadSimAdapter` | Synchronizes `ClosedLoopOverheadSim` (640×360 ArUco overhead track + Ackermann D/R physics + configurable vision latency) with a nose-mounted FPV PiP camera rendering the exact same scenario entities. |

---

## 2. Frenet `(s, d)` Coordinate System & Scale-Consistent Projection

- **Unified Track Coordinates:** All scenario entities are authored in normalized arc-length `s ∈ [0, 1)` and signed lateral offset `d` (`+d` = right of travel, `-d` = left of travel), automatically adapting to both `CW` and `CCW` directions on both tracks.
- **Homography Ground-Width Projection (`ScenarioRenderer`):**
  - Rather than fragile horizon-height heuristics, each sprite's screen width is projected through the exact ground-to-FPV homography at its contact point `(x_m, y_m)` using two lateral ground offsets `±(width / 2)`, preserving aspect ratio and ground-contact accuracy (`<= 2 px` bbox truth) across both simulators.
  - Real halo-free RGBA sprites extracted from physical Playmobil figures, orange cones, obstacle blocks, and a rear-view RC car (`src/sim_scenarios/assets/`, `< 250 KB` total) allow pretrained **`yolo11n-seg-480.onnx`** to detect simulated Playmobil pedestrians as real `person` instances (`conf ~0.55–0.90`) with **zero ground-truth cheating**.
- **Performance:** Average `step() + render_fpv()` cost on `mixed_traffic` is **`0.33 ms/frame`** on CPU (`S7`), leaving ample headroom for real-time ONNX inference.

---

## 3. Supported Deterministic Presets

| Preset ID | Entities & Behavior | Available In |
| :--- | :--- | :--- |
| `clean` | Strict no-op (returns base frame untouched; `0` overhead). | `FPV Drive`, `Overhead Drive` (`D` & `R`) |
| `pedestrian_crossing` | Proximity-triggered adult & child Playmobil pedestrians crossing the lane. | `FPV Drive`, `Overhead Drive` (`D`) |
| `static_obstacles` | Alternating right & left orange cones / blocks for dual-side overtake verification. | `FPV Drive`, `Overhead Drive` (`D`) |
| `lead_vehicle` | Dynamic lead RC car with periodic slowdown and stop-and-go phases. | `FPV Drive` |
| `parking_bay` | Static marked roadside stall for simulator geometry & heading-alignment visualization (no autonomous parking controller). | `Overhead Drive` (`D` & `R`) |
| `mixed_traffic` | Combined pedestrians + static obstacles stress test. | `FPV Drive`, `Overhead Drive` (`D`) |

---

## 4. Sim-to-Real Findings & Calibrations

Validating in simulation first caught and prevented multiple bugs before physical mat trials, while live runs revealed three key sim-to-real gaps that were systematically bridged:
1. **Live Background Rejection:** Real indoor rooms contain people, chairs, and wall vents above the mat horizon; adding calibrated horizon-feet gating (`horizon_y`) and wide-box background rejection eliminated live phantom AEB/OBS triggers without hurting sim recall.
2. **Physical Lead-Car Signature:** The physical lead RC car lacked bright red taillights but carried royal-blue underglow LEDs; adding a swappable blue-underglow pair detector in `LeadVehicleDetector` (and disabling red taillight matching in live FPV so orange cones never trigger ACC) achieved `9/9` live detection recall and `0` cone false positives.
3. **Physical Motor Crawl Floor & Steering Drag:** Live reverse turning on carpet/mat exhibits asymmetric steering scrub (`R_right` vs `R_left`); adding speed-gated steering-drag compensation (`live+R` only) and `11.5%` overtake crawl floor protection eliminated physical stalls while preserving `0` sim regressions.
