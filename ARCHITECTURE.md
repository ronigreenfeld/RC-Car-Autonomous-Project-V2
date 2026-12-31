# System Architecture — Autonomous RC Car Platform (V2)

> This document describes the **V2 Expansion Architecture** built on top of the [V1 / Assignment 4 Repository](https://github.com/ronigreenfeld/Real-time-Autonomous-Control-of-RC-cars). All V1 core modules (`src/vision_core.py`, `src/hardware/*`, `src/realistic_sim.py`, `src/static/styles.css`) are preserved at strictly **`0` diff**; V2 capabilities integrate externally through clean service, adapter, and post-vision hook boundaries.

---

## 1. High-Level Topology

```mermaid
flowchart TB
    subgraph UI["GT7 / F1 Pit-Wall Web UI (100vh, Zero-Scroll)"]
        T1["Tab 1: FPV Drive<br/>Live / Sim / Video + AEB / OVT / ACC"]
        T2["Tab 2: Overhead Drive<br/>Live / Sim + D/R Shifter + FPV PiP"]
        T3["Tab 3: Smart Referee<br/>Solo & H2H Officiating + 4-Step Cal"]
    end

    subgraph API["FastAPI Server (src/app.py + Routers)"]
        AUTH["ControlAuthorityLock<br/>(FPV_AUTO | FPV_MANUAL | OVERHEAD_AUTO | NONE)"]
        FPV_LOOP["FPV Control Loop<br/>vision_core (V1) -> Perception -> Planning"]
        OD_SVC["OverheadDriveService<br/>Pure Pursuit (D/R) + 20ms Watchdog"]
        REF_MGR["RefereeProcessManager<br/>(Multiprocessing IPC)"]
    end

    subgraph PERC["Perception & Planning (CPU-Only, New in V2)"]
        YOLO["Async ONNX Worker<br/>yolo11n-seg-480.onnx"]
        AEB["PedestrianAebGate"]
        LEAD["LeadVehicleDetector + AccPlanner<br/>(FPV Drive Only)"]
        OBS["HybridObstacleDetector<br/>+ AdaptiveOvertakePlanner"]
    end

    subgraph SIM["Unified Scenario Simulator (New in V2)"]
        ENG["ScenarioEngine (Frenet s, d)"]
        AD1["RealisticSimAdapter<br/>(wraps V1 realistic_sim.py)"]
        AD2["OverheadSimAdapter<br/>(ClosedLoopOverheadSim)"]
    end

    subgraph HW["Physical Hardware (V1 Core, 0 Diff)"]
        CAR["CarController (UDP 40 Hz Heartbeat)"]
        RTSP["Car FPV Camera (RTSP)"]
        USB["Overhead USB Webcam"]
    end

    T1 & T2 & T3 <--> API
    FPV_LOOP --> PERC
    OD_SVC --> YOLO
    OD_SVC --> AEB
    OD_SVC --> OBS
    FPV_LOOP --> AUTH
    OD_SVC --> AUTH
    AUTH --> CAR
    REF_MGR <--> USB
    OD_SVC -. "Read-only OverheadWorldState" .-> REF_MGR
    FPV_LOOP <--> RTSP
    OD_SVC -. "PassiveFpvRecorder" .-> RTSP
    ENG --> AD1
    ENG --> AD2
```

---

## 2. Core Architectural Principles

### 2.1 Zero-Diff V1 Core Preservation
To guarantee zero regression on the Assignment 4 baseline, V2 enforces an automated zero-diff boundary on V1's core files:
- **`src/vision_core.py`** — Unchanged BEV lane-keeping controller (`0` diff).
- **`src/hardware/*`** — Unchanged UDP motor/steering driver, calibration, and RTSP reader (`0` diff).
- **`src/realistic_sim.py`** — Unchanged multi-surface FPV simulator (`0` diff); extended externally via `RealisticSimAdapter`.
- **`src/static/styles.css`** — Unchanged Pit-Wall base theme (`0` diff); V2 UI styles live exclusively in `src/static/v2_tabs.css`.

### 2.2 Single-Owner Control Authority (`ControlAuthorityLock`)
Only one subsystem may command the physical RC car at any instant (`src/overhead_drive/authority.py`):
- Owners: `NONE`, `FPV_MANUAL`, `FPV_AUTO`, `OVERHEAD_AUTO`.
- `OverheadDriveService` retains `OVERHEAD_AUTO` during transient `SAFETY_PAUSE` (preventing unauthorized takeover while paused) and releases it cleanly on `IDLE`, `E_STOP`, or `disconnect()`.
- Shared hardware access is arbitrated via `SharedCarRegistry`, eliminating duplicate UDP socket ownership.

### 2.3 Multiprocessing Overhead Vision Isolation
`Smart Referee` (`src/referee/worker.py`) runs in a dedicated child process managed by `RefereeProcessManager`:
- Owns the overhead USB webcam exclusively (zero duplicate camera opens).
- Publishes read-only `OverheadWorldState` snapshots (car poses, track mask, centerline, off-track status, frame IDs) and MJPEG frames to `OverheadDriveService` over non-blocking multiprocessing IPC.
- Solo FG-Only tracking (`src/referee/detector_tracker.py`) uses background subtraction + Euclidean distance-transform stroke-thickness filtering (`>= 3.5 px`) to reject thin curved border-shift artifacts while tracking stickerless cars reliably.

---

## 3. Safety & Planning Priority Hierarchy

In both `FPV Drive` (Live & Sim) and `Overhead Drive` (Drive `D` only; automatically `BYPASSED_R` in Reverse `R`), post-vision safety and planning modules execute in strict deterministic priority:

```
1. Manual E-STOP / Watchdog Timeout (<= 50 ms halt -> throttle 0%, steer 50%)
2. SAFETY_PAUSE (Overhead tracking lost or feed stale > 250-300 ms)
3. Pedestrian AEB (PedestrianAebGate: YIELD_STOP 0% > SLOWING)
4. Lead-Vehicle ACC (AccPlanner: STOP_AND_GO 0% > FOLLOW; FPV Drive only)
5. Obstacle Overtake (AdaptiveOvertakePlanner: BLOCKED 0% > SHIFT_OUT / PASS_HOLD / RETURN_CENTER)
6. Baseline Lane / Centerline Following (V1 vision_core or OverheadPurePursuitController)
```

### Cross-Detector Exclusion (Zero Misclassification Handoffs)
1. **Pedestrian -> Obstacle Exclusion:** Confirmed `person` masks (plus a `1.0 s` close-range grace window) are strictly excluded from `HybridObstacleDetector` so a stopped Playmobil figure is never reclassified as a passable obstacle.
2. **Lead Vehicle -> Obstacle Exclusion:** `LeadVehicleDetector` runs before `HybridObstacleDetector` and supplies a padded exclusion bbox (with a `~0.2 s` flicker grace window), suppressing `AdaptiveOvertakePlanner` whenever `Lead ACC` is locked on a lead car.

---

## 4. Perception & Planning Modules (`src/perception/`, `src/planning/`)

| Module | Responsibility | Runtime Budget (CPU) |
| :--- | :--- | :--- |
| `src/perception/yolo_seg_onnx.py` | Single shared `yolo11n-seg-480.onnx` forward pass extracting `person`, non-person COCO obstacles, and vehicle classes (`car`, `truck`, `bus`, `motorcycle`) with zero extra ONNX passes. | Async worker (~25–40 ms) |
| `src/perception/aeb_gate.py` | Camera-aware BEV feet-in-corridor projection, background/above-horizon human rejection, entry/exit hysteresis (`CLEAR` / `SLOWING` / `YIELD_STOP`). | `< 0.2 ms/frame` |
| `src/perception/lead_vehicle_detector.py` | Layer 1 (YOLO vehicle classes) + Layer 2 (red taillights in sim; royal-blue underglow LED pair in live). | `~1.1 ms/frame` |
| `src/perception/obstacle_detector.py` | Layer 1 (YOLO non-person/non-vehicle classes) + Layer 2 (color-agnostic `CIE Lab` road-anomaly blobs with neutral-dash & background-wall suppression + road-anchored clearance). | `< 2.5 ms/frame` |
| `src/planning/overtake_planner.py` | 1D multi-obstacle free-space gap analysis (`LEFT` / `RIGHT` / internal-gap threading `>= 0.40` / `BLOCKED`), early approach slowdown (`depth >= 0.14`), and `Border Guard`. | `< 0.2 ms/frame` |
| `src/planning/acc_planner.py` | Smooth continuous PI gap controller (`CRUISE` / `FOLLOW` / `STOP_AND_GO`) with asymmetric rate limiting (instant braking, smooth recovery) and fast integral bleed-off. | `< 0.1 ms/frame` |

---

## 5. Overhead Autonomous Driving (`src/overhead_drive/`)

- **`OverheadPurePursuitController` (`controller.py`):**
  - Canonicalizes closed track centerlines into `CW`/`CCW` orientation.
  - **Forward (`D`):** Curvature-adaptive lookahead and speed modulation, accepting external `lateral_offset_px` from `AdaptiveOvertakePlanner`.
  - **Reverse (`R`):** Ackermann reverse steering sign inversion, distance-anchored heading fusion (resilient to slow `6–15 px/s` reverse cornering), speed-gated steering-drag compensation (`+1.8%` EMA-smoothed boost under sharp scrub load), and straightness-gated speed-dynamic lookahead.
- **20 ms Watchdog (`service.py`):** Independent thread guaranteeing `throttle=0, steer=50` within `<= 50 ms` on E-STOP, lost car tracking, or stale overhead feed.
- **Passive FPV Recorder (`fpv_recorder.py`):** Non-blocking RTSP reader providing both the Pit-Wall FPV PiP preview and live FPV frames to `PedestrianAebGate` + `HybridObstacleDetector` in `Overhead Drive`.

---

## 6. Unified Scenario Simulator (`src/sim_scenarios/`)

A single Frenet `(s, d)` world engine (`ScenarioEngine`) decouples scenario logic from rendering:
- **`RealisticSimAdapter`** wraps V1's `RealisticTrackEnvironment` externally (`SIM · FPV ONLY`), injecting projected RGBA sprites (`playmobil_adult`, `playmobil_child`, `orange_cone`, `obstacle_block`, `rc_lead_car`) using homography ground-width scaling before `vision_core` and perception run.
- **`OverheadSimAdapter`** synchronizes `ClosedLoopOverheadSim` (`SIM · OVERHEAD + FPV`) so both the top-down overhead overlay and nose-mounted FPV PiP render the exact same entities at `~0.33 ms/frame`.
- **Zero Ground-Truth Cheating:** All perception and planning modules consume only rendered BGR pixels and vehicle state — never `ScenarioTickMetrics`.
