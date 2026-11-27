# Real-time Autonomous Control of RC Cars (Ex4: The Amazing Race)

An end-to-end, real-time autonomous driving framework for a mini FPV RC car, designed under the **KISS** (Keep It Simple, Stupid) principle so it can be run and understood by any student—not only CS majors.

---

## 1. Problem Statement

Given a continuous First-Person View (FPV) video feed from a mini RC car, design and implement a **real-time, closed-loop autonomous control system** ("no human in the loop") that enables the car to complete **as many laps as possible within 60 seconds** on a given racing track without leaving the lane.

---

## 2. Project Scope

The system consists of three tightly integrated core modules and a unified web interface:

1. **Real-Time Computer Vision & Control Module**
   * Consumes FPV frames (from a recorded video, simulator, or live RC car stream).
   * Detects lane boundaries, computes the geometric lane centerline, and draws it clearly on the frame (e.g., in yellow).
   * Computes real-time driving commands: **Wheel** (`0%–100%`, where `50%` is straight) and **Speed** (`0%–100%`, forward only).
2. **FPV Simulation Environment**
   * A lightweight, realistic FPV simulator calibrated to match the physical RC car's low-angle wide-FOV camera, track mat geometry, and steering/speed dynamics.
   * Supports closed-loop autonomous driving, parameter tuning, and benchmarking before running on the physical car.
3. **Data Logging & Telemetry Pipeline**
   * Records every run with full reproducibility:
     * **Original Video** (`raw.mp4`)
     * **Overlay Video** (`overlay.mp4`) displaying the detected yellow centerline and live `Wheel` / `Speed` values
     * **Telemetry CSV** (`telemetry.csv`) with `<time, frame, wheel, speed>` synchronized to the original video frame rate
4. **KISS Web Application (Smartphone & Desktop Friendly)**
   * Single-command launch (`python app.py`) serving a clean browser UI to select mode (Video / Simulation / Live Car), monitor the live overlay stream, start/stop runs, and download logs.

---

## 3. System Architecture

A single **Vision + Control** core operates identically across three interchangeable I/O adapters:

```text
┌─────────────────────────┐
│     Input Adapters      │
│ 1. Video File (.mp4)    │
│ 2. FPV Simulator        │───► Frame ───► [ Vision: Lane Centerline ]
│ 3. Live RC Car Stream   │                         │
└─────────────────────────┘                         ▼
                                           [ Control: Wheel & Speed ]
┌─────────────────────────┐                         │
│     Output & Sinks      │◄────────────────────────┘
│ • Overlay + Raw Video   │
│ • Telemetry CSV         │
│ • Simulator / RC Car    │
│ • Live Web UI           │
└─────────────────────────┘
```

---

## 4. Planned Repository Structure

```text
.
├── README.md                   # Project overview, scope, and quick start
├── docs/
│   ├── SRS.md                  # Software Requirements Specification
│   └── SIMULATION_REVIEW.md    # Technical review & optimal simulator selection
├── src/                        # Core Vision, Control, Simulator & Web UI (upcoming)
├── data/                       # Sample FPV videos & track assets (upcoming)
├── runs/                       # Recorded outputs: raw video, overlay video, CSV (upcoming)
└── tests/                      # Unit & integration tests (upcoming)
```

---

## 5. Assignment Roadmap

- [x] **1. Repository & Problem/Scope Definition** (`README.md`)
- [x] **2. Software Requirements Specification** (`docs/SRS.md`)
- [x] **3. Technical Review of Related Simulations** (`docs/SIMULATION_REVIEW.md`)
- [ ] **4. Optimal FPV Simulator Implementation**
- [ ] **5. Closed-Loop Control Framework on Simulation**
- [ ] **6. Real RC Car Video Overlay (Centerline + Wheel/Speed)**
- [ ] **7. Training / Tuning Mechanism & Benchmark**
- [ ] **8. Testing Strategy & Automated Tests**
- [ ] **9. Race Runs & Full Logging (Raw, Overlay, CSV)**
- [ ] **10. Live Demo & Final Results Summary**

