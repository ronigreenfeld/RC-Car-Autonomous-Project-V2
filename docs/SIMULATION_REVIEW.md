# Technical Review: Related FPV & Autonomous RC Simulations

**Goal:** Select and design the optimal simulation environment for a mini FPV RC car racing on indoor flat track mats, prioritizing **sim-to-real fidelity** and the **KISS** principle.

---

## 1. Key Requirements for Our Simulator

Based on the physical mini FPV RC setup on printed indoor racing mats:
1. **Camera Geometry Match:** Low camera height (2–4 cm above ground), wide FOV (~90°–120°), downward pitch, and perspective foreshortening.
2. **Track Visual Match:** Supports both dark-asphalt mats (white dashed centerline + red-and-white curbs) and white lab mats (continuous black lane borders + dashed black centerline on a dark indoor floor).
3. **Vehicle Kinematics Match:** Non-holonomic Ackermann/bicycle steering, calibrated steering limit ($\pm 19^\circ$), motor lag, and realistic RC servo dynamics (low-pass EMA, slew-rate limit, deadband, and mechanical noise).
4. **KISS Deployment:** Pure Python without GPU drivers, ROS2/Linux-only stacks, or multi-gigabyte game engines.
5. **Direct Python Frame Access:** In-memory NumPy BGR frames at 30+ FPS with zero IPC overhead.

---

## 2. Review of Existing Simulation Platforms

| Simulator | Visual Fidelity | RC Scale & Track Fit | Setup & KISS Score | Python Loop Integration | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CARLA** | High (Unreal Engine) | Poor (full-scale urban roads) | Very Low (heavy GPU, >20 GB) | Moderate (client-server) | **Rejected** — Overkill, violates KISS |
| **Gazebo / Ignition (+ ROS2)** | Moderate | Moderate (custom URDF/world) | Low (Linux/ROS2 stack) | Complex (ROS2 bridge) | **Rejected** — Too complex for non-CS students |
| **AirSim** | High (Unreal/Unity) | Poor (drones / full-scale cars) | Low (heavy/deprecated build) | Moderate | **Rejected** — Heavy setup, wrong scale |
| **DonkeyCar (Unity Sim)** | Moderate | Good (1:10–1:16 RC cars) | Moderate (Unity binary + WS) | Moderate | **Runner-up** — Hard to match exact mats |
| **Duckietown (Gym-Duckietown)** | Moderate (OpenGL) | Good (small lane robots) | Moderate (OpenGL/Gym deps) | Good | **Runner-up** — Differential drive (not Ackermann) |
| **Custom Lightweight Python FPV Simulator** | **High (calibrated to our mats)** | **Exact (1:1 mat & camera match)** | **Very High (pure Python + NumPy/OpenCV)** | **Direct in-memory (0 ms IPC)** | **Selected (Optimal)** |

---

## 3. Implemented Solution (`src/simulator.py`)

1. **Perspective FPV Renderer & Three Procedural Tracks:**
   * Renders a `2000x2000` top-down track map through a calibrated perspective warp into `640x360` FPV frames, plus a live top-down mini-map.
   * All tracks use C2-smoothed Clothoid-like B-spline transitions across straight-to-arc joins:
     * `LabTrackEnvironment` (`lab`): Dark asphalt lab mat with folded S-curves and 180° hairpins.
     * `TrackEnvironment` (`original`): Dark asphalt outer loop with an inner S-bend.
     * `WhiteLabTrackEnvironment` (`white`): White mat on a dark floor with 2 continuous black borders, dashed black centerline, and 9 turns (39°–98.4°, all $\le 100^\circ$).
2. **Ackermann Kinematics & Realistic RC Servo Dynamics (`RCVehicle`):**
   * State: $(x, y, \theta, v, \delta)$ with wheelbase $L = 0.10\text{ m}$, $\delta_{\max} = 19^\circ$, $V_{\max} = 2.0\text{ m/s}$, and motor lag $\tau = 0.15\text{ s}$.
   * Steering actuator pipeline: Gaussian noise ($\sigma = 1.2\%$) $\rightarrow$ EMA filter ($\alpha = 0.60$) $\rightarrow$ deadband ($0.012\text{ rad}$) $\rightarrow$ slew-rate limit ($3.2\text{ rad/s}$).
   * Kinematic update per timestep $\Delta t$:
     $$\dot{x} = v \cos(\theta), \quad \dot{y} = v \sin(\theta), \quad \dot{\theta} = \frac{v}{L} \tan(\delta)$$
3. **Built-in Telemetry & Foul Counting:**
   * Automatically tracks lap count (`laps`), distinct off-track foul events (`off_track_events`), and total off-track frames (`off_track_frames`).
