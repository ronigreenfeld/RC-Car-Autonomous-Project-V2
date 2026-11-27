# Technical Review: Related FPV & Autonomous RC Simulations

**Goal:** Select or design the optimal simulation environment for a mini FPV RC car racing on an indoor flat track mat, adhering strictly to **sim-to-real visual/physical fidelity** and the **KISS** principle.

---

## 1. Key Requirements for Our Simulator

Based on the physical RC setup (mini 1:64 / 1:76 scale FPV RC car on a printed indoor racing mat):
1. **Camera Geometry Match:** Very low camera height (2–4 cm above ground), wide field of view (FOV ~90°–120°), slight downward pitch, and perspective foreshortening.
2. **Track Visual Match:** Flat racing mat with dark asphalt texture, white dashed centerlines, red-and-white corner curbs, and realistic indoor surrounding floor/obstacles.
3. **Vehicle Kinematics Match:** Non-holonomic Ackermann/bicycle steering (cannot turn in place), bounded steering angle, smooth acceleration/drag, and realistic actuator latency.
4. **KISS Deployment:** Must run via standard Python without heavy GPU drivers, ROS2/Linux-only setups, or multi-gigabyte game engine installs.
5. **Direct Python Frame Access:** Must expose raw RGB/BGR frames directly in memory (NumPy array) at 30+ FPS for zero-overhead closed-loop control.

---

## 2. Review of Existing Simulation Platforms

| Simulator | Visual Fidelity | RC Scale & Track Fit | Setup & KISS Score | Python Loop Integration | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CARLA** | High (Unreal Engine) | Poor (built for full-scale urban roads/cars) | Very Low (requires heavy GPU, >20 GB install) | Moderate (client-server overhead) | **Rejected** — Overkill, violates KISS |
| **Gazebo / Ignition (+ ROS2)** | Moderate | Moderate (custom URDF & world needed) | Low (Linux/ROS2 stack, steep learning curve) | Complex (ROS2 topics/bridge) | **Rejected** — Too complex for non-CS students |
| **AirSim** | High (Unreal/Unity) | Poor (drones / full-scale cars) | Low (deprecated/heavy build) | Moderate | **Rejected** — Heavy setup, wrong scale |
| **DonkeyCar (Unity Sim)** | Moderate | Good (built for 1:10–1:16 RC cars) | Moderate (external Unity binary + WebSocket) | Moderate (Gym/WebSocket) | **Runner-up** — Hard to customize exact course mat & camera |
| **Duckietown (Gym-Duckietown)** | Moderate (OpenGL) | Good (small lane-following robots) | Moderate (legacy OpenGL/Gym dependencies on Windows) | Good | **Runner-up** — Differential drive physics (not Ackermann RC) |
| **Custom Lightweight Python FPV Simulator** | **High (for our exact mat!)** | **Exact (1:1 calibrated to real FPV frames)** | **Very High (pure Python + NumPy/OpenCV)** | **Direct in-memory (0 ms IPC overhead)** | **Selected (Optimal)** |

---

## 3. Selected Solution: Custom Calibrated Python FPV Simulator

### Why This Is the Optimal Choice
1. **100% Sim-to-Real Visual Alignment:**
   * Instead of generic 3D streets, we can render a **high-resolution top-down map of the actual course mat** (or any custom track image) through a **pinhole perspective camera model** calibrated directly against frames from the real FPV RC car videos.
   * We can optionally add realistic camera effects (lens distortion, motion blur, lighting/brightness variation) so the Vision module is tested under realistic conditions.
2. **Accurate Mini-RC Physics (Kinematic Bicycle Model):**
   * State: $(x, y, \theta, v)$ — position, heading, and forward speed.
   * Inputs: `wheel` $\in [0, 100]$ mapped to steering angle $\delta \in [-\delta_{\max}, +\delta_{\max}]$, and `speed` $\in [0, 100]$ mapped to target velocity with first-order acceleration/drag lag.
   * Update equations per timestep $\Delta t$:
     $$\dot{x} = v \cos(\theta), \quad \dot{y} = v \sin(\theta), \quad \dot{\theta} = \frac{v}{L} \tan(\delta)$$
     where $L$ is the effective wheelbase.
3. **Zero-Friction KISS Setup:**
   * Pure Python (`numpy` + `opencv-python`), runs natively on Windows/macOS/Linux in `< 1` second startup, and streams directly into the same `Vision -> Control -> Logger -> Web UI` pipeline.
4. **Built-in Benchmark & Track Swapping:**
   * Automatically tracks lap count, lap times, cross-track error (distance from centerline), and off-track violations—enabling automated parameter tuning and benchmarking (To Do #7 & #8).

