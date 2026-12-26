# Research & Architectural Decisions: Unified Scenario Simulator (Issue #6)

## 1. Track-Agnostic Frenet Coordinate Frame Across Both Simulators

**Decision**: Express all scenario entities in normalized Frenet coordinates `(s, d)` where `s ∈ [0, 1)` is normalized arc-length along the host simulator's active driving loop and `d` is signed lateral offset in **lane-width units** (`d = 0.0` centerline, `d = +0.5` right road border, `d = -0.5` left road border).

**Rationale**:
- `src/realistic_sim.py` (`RealisticTrackEnvironment`) uses a `1400×1400 px` map (`500 px/m`, `road_width_px = 86 px` / `0.172 m`), while `src/overhead_drive/sim_env.py` (`TrackEnvironment`) uses a `2000×2000 px` map (`500 px/m`, `road_width_px = 155 px` / `0.310 m`).
- Both expose a closed polyline `centerline_px` in image coordinates (`Y` increases downward). For any tangent unit vector `T = (tx, ty)` along the active travel direction (`CW` or `CCW`), the **right-hand normal in image coordinates (`Y`-down)** is `N_right = (-ty, tx)`.
  - Verification: moving UP (`T = (0, -1)`) gives `N_right = (+1, 0)` (screen right). Moving RIGHT (`T = (+1, 0)`) gives `N_right = (0, +1)` (screen down = car's right). Moving DOWN (`T = (0, +1)`) gives `N_right = (-1, 0)` (screen left = car's right).
- Reversing the centerline for `CCW` automatically flips `T` and `N_right`, so placing an obstacle at `d = +0.25` (right lane) always leaves left-side passing clearance (`d < 0`), and a roadside parking bay at `d = +0.85` always sits on the right roadside in both `CW` and `CCW`.

**Alternatives Considered**:
- Hardcoding world `(x, y)` coordinates per simulator: rejected because it duplicates every preset and breaks when switching themes/directions.

---

## 2. Single-View Horizon Metrology for FPV Entity Projection

**Decision**: Project each entity's ground contact point `(x_m, y_m)` into the `640×360` FPV frame using the host simulator's exact ground-to-FPV homography `H_ground_to_fpv`, obtaining `feet_xy = (u_feet, v_feet)`. Compute projected pixel height directly via single-view horizon metrology:

```text
h_px = (h_obj_m / H_cam_m) * (v_feet - y_hor)
```

where `H_cam_m = 0.065 m` (physical nose-camera lens height on our 1:64 RC car) and `y_hor` is the host simulator's horizon row (`202.0 px` for `RealisticTrackEnvironment`, `115.0 px` for `TrackEnvironment`).

**Rationale**:
- Because both simulators already warp the flat ground plane through a true projective homography `H`, any ground point `(x_m, y_m)` at forward depth `z > z_near` maps to `v_feet > y_hor` with `v_feet - y_hor ∝ H_cam / z`.
- Therefore `(h_obj / H_cam) * (v_feet - y_hor)` is mathematically exact for vertical objects standing on a flat ground plane: height scales strictly as `1 / z`, feet stay glued to the exact road pixel `(u_feet, v_feet)`, and horizon alignment matches the host simulator automatically without fragile focal-length guessing.
- For `RealisticTrackEnvironment` (`src/realistic_sim.py`), `RealisticSimAdapter` recomputes the identical ground-to-FPV homography using the public attributes (`_vcfg`, `fpv_width`, `fpv_height`, `px_per_meter`, `last_fault_flags["pitch_deg"]`) with **`0` diff** to `src/realistic_sim.py`.
- For `TrackEnvironment` (`src/overhead_drive/sim_env.py`), `OverheadSimAdapter` uses the exact same `d_near=0.14m, d_far=2.40m, w_near=0.55m, w_far=1.85m` trapezoid + `horizon_y` offset.
- **Near-plane & frustum clipping**: Reject entities with forward camera-frame depth `z_cam <= 0.08 m` (behind camera or inside lens blind spot) or `v_feet <= y_hor + 2.0`, and clamp rendered sprite resize dimensions (`<= 480 px`) to prevent extreme close-up memory spikes.
- **Back-to-front Z-buffer sorting**: Sort visible entities by descending `z_cam` (farthest first) before alpha-compositing so closer objects cleanly occlude farther ones.
- **Ground-contact shadow**: Draw a soft, semi-transparent dark ellipse centered at `(u_feet, v_feet)` with width `~0.85 * w_px` and height `~0.16 * w_px` before alpha-blending the sprite so objects sit naturally on the mat.

**Alternatives Considered**:
- Full 3D OpenGL/Pyrender pipeline: rejected by Constitution Principles III & V (heavy dependencies, slower on CPU, unnecessary for flat-ground RC tracks).

---

## 3. Clean Alpha-Edge Sprite Extraction & YOLO Sanity Verification

**Decision**: Extract 4 cropped, anti-aliased transparent PNG sprites once from `%USERPROFILE%\Desktop\playmobil_test\` (`playmobil_adult.png`, `playmobil_child.png`, `orange_cone.png`, `obstacle_block.png`) plus a crisp rear-view RC car sprite (`rc_lead_car.png`), sized to `~160 px` tall (`< 250 KB` total) under `src/sim_scenarios/assets/`.

**Rationale**:
- Our prior CPU feasibility probe proved pretrained `yolo11n-seg` achieves 100% recall (`0.77–0.92` conf) on the actual Playmobil photos and `0` false `person` detections on the orange cones and blocks.
- Using `yolo11n-seg` segmentation masks (for Playmobil figures) + HSV/GrabCut edge refinement with 1 px morphological feathering (`cv2.GaussianBlur` on alpha channel + slight inward erosion to strip white/table halo pixels) produces clean, halo-free RGBA sprites.
- A one-shot verification script executed in `%TEMP%\yolo_probe_venv\` during Wave 1 will render simulated FPV frames from `pedestrian_crossing` and `static_obstacles` and confirm `yolo11n-seg` detects `person` on the projected Playmobil and `0` `person` on the projected cone.
- Procedural vector fallbacks remain built into `renderer.py` so tests and headless environments never break if an asset is missing.

---

## 4. `SIM · OVERHEAD + FPV` Raw Frame vs. Diagnostic Overlay (`inject_overhead_raw=False`)

**Decision**: Default `inject_overhead_raw=False` in `ClosedLoopOverheadSim`. Scenario entities are always rendered into:
1. The **nose-mounted FPV PiP frame** (100% realistic input for FPV perception), and
2. The **overhead diagnostic overlay frame** (`render_sim_drive_overlay` / `last_overlay_frame`), synchronized at the exact same simulation timestamp and world coordinates.

**Rationale**:
- `ClosedLoopOverheadSim` feeds its raw overhead frame into `OverheadVisionLayer` configured with `fg_only_single_car=True`, which assumes a single moving foreground blob is the ego car.
- Keeping `inject_overhead_raw=False` by default prevents moving pedestrians or the lead vehicle from hijacking the solo ego-car tracker during Issue `#6` and Issue `#5`, while exposing the `inject_overhead_raw: bool = False` seam so Issues `#8`/`#9` can enable raw overhead injection once multi-object overhead tracking is implemented.

---

## 5. Minimal-Diff Integration & Zero Header Overlap

**Decision**:
- Keep all new scenario logic in `src/sim_scenarios/`, restricting `src/app.py` and `src/static/index.html` to minimal `# [V2 HOOK]` blocks.
- Display pipeline badges cleanly:
  - `FPV Drive` Simulator: header pill shows `SIM · FPV ONLY · PINK CW` (concise, fits comfortably in the flexible header with zero tab overlap).
  - `Overhead Drive` Simulator: header pill shows `SIM · OH+FPV · D · CW` (concise, zero overlap), and the Simulator controls box shows the Scenario dropdown + compact Ground-Truth pill (`0 Hits · Ped --`).
- Hide Scenario controls and GT pills completely whenever `Live` or `Video` mode is selected.
