# RC-Car-Platform-V2 Constitution

## Core Principles

### I. Strict Separation from Main FPV Baseline (NON-NEGOTIABLE)
All V2 extension capabilities (overhead webcam perception, autonomous refereeing, overhead-guided forward/reverse driving, pedestrian/obstacle detection, and simulator extensions) MUST reside in dedicated, self-contained packages (e.g., `src/referee/`, and future perception, planning, or overhead-control packages) and integrate via clean interfaces or FastAPI `APIRouter`s. Core `main` (Ex4) FPV driving modules (`src/vision_core.py`, `src/hardware/*`, `run_sim.py`, `run_video.py`) MUST remain intact and MUST NOT be degraded. Edits to shared entrypoints such as `src/app.py` MUST be minimal and modular so one-way merges from `main` into the extension branch remain conflict-free and preserve baseline FPV performance (4–6 laps/min on bristol tracks with zero off-track fouls).

### II. Single Control Authority & Fail-Safe Priority (NON-NEGOTIABLE)
Exactly one active control source (FPV autonomous, FPV manual, or a future overhead autonomous/reverse controller) MAY command `CarController` at any given time; concurrent conflicting UDP actuation streams are strictly prohibited. Emergency Stop (`E-Stop`) and safety overrides — including pedestrian yield/AEB, stale-frame timeouts, tracking loss, and configured `Speed Cap` limits — MUST hold highest priority over all driving commands and immediately cut throttle to zero. Passive observer modules (such as the Overhead Smart Referee) MUST NOT issue vehicle actuation commands unless explicitly routed through a sanctioned single-owner control arbitrator.

### III. CPU-Only Real-Time Isolation
The entire platform — including overhead webcam pipelines, future ML/YOLO inference, and the FastAPI web dashboard — MUST operate reliably on a standard CPU-only laptop without GPU/CUDA dependencies. Compute-heavy or blocking perception and video tasks MUST run in isolated processes (`multiprocessing` using `spawn` on Windows, with lowered OS priority where appropriate) or non-blocking latest-frame workers (`queue_size=1`, tear-free IPC) so neither the `< 5 ms` FPV driving loop nor the web server is ever stalled. All worker processes, camera handles (`cv2.VideoCapture`), and `SharedMemory` buffers MUST be cleanly released on stop and server shutdown (`lifespan` and `atexit`).

### IV. Simulation-First Verification & Regression Gates (NON-NEGOTIABLE)
Every new feature or behavioral change MUST be verified in simulation or against synthetic camera sources and automated tests before live physical-car deployment. Every change MUST pass both the new extension test suites (e.g., `tests/test_referee.py`) and the full baseline test suite inherited from `main` (`tests/test_system.py`) via `python -m unittest discover -s tests -v`. Automated tests MUST cover safety invariants, boundary edge cases (tracking loss, line jitter, reverse crossings, off-track debouncing), and clean resource teardown.

### V. Simplicity, Modularity & Documentation Hygiene
Follow the KISS principle: rely on minimal, standard Python dependencies (`opencv-python`, `numpy`, `fastapi`, `uvicorn`, `websockets`, `imageio-ffmpeg`) and introduce new dependencies only when explicitly justified by a feature specification. Maintain clean separation between sensing, refereeing/planning, actuation, and UI layers so future capabilities compose cleanly without monolithic coupling. All repository documentation (`README.md`, `docs/*.md`, and `.specify/**`) MUST be written in concise, clear English.

## Hardware, Performance & Boundary Constraints

- **Target Hardware**: Tech FPV WiFi RC Car (`172.16.11.1`, UDP port `23458` at 40 Hz, RTSP `ch00_1`, `max_steer_deg = 19.0°`, calibrated steering center `0x74`), standard CPU-only laptop, and standard USB overhead webcams.
- **Real-Time Budgets**: The FPV vision/control loop MUST remain well below the `33–40 ms` frame budget (`< 5 ms` target). Overhead webcam processing MUST remain bounded (e.g., `640×360` at `20–25 FPS`) with zero GIL contention against FPV driving.
- **Excluded Local & Sensitive Artifacts**: `calibrate_car.py`, local recorded videos (`data/`), generated run outputs (`runs/`), and local camera calibration profiles (`profiles/`) MUST NEVER be committed to Git or documented in repository files.

## Development Workflow & Quality Gates

- **Branch Protection & One-Way Sync**: All project work MUST happen on the dedicated extension branch (`v2-platform` worktree) or feature branches created from it. Pushing directly to `main`, switching this worktree to `main`, or merging `v2-platform` into `main` is strictly forbidden. Synchronization is strictly one-way (`main` -> `v2-platform`) via explicit merge when requested.
- **GitHub Issue Traceability**: Every development task MUST be documented as a GitHub Issue before implementation begins, and every commit and Pull Request MUST link to its corresponding Issue number (`#<id>`). Repository-wide governance and hygiene rules are enforced centrally by this constitution and do not need to be repeated inside individual Issues.
- **Pre-Commit & Explicit Push Gate**: `git push` MUST NEVER be executed without explicit user approval. Before any commit or push, `git branch --show-current` and `git status --short` MUST be verified and printed, and the full `unittest` suite MUST pass with zero regressions.

## Governance

This constitution supersedes ad-hoc practices across all specifications, implementation plans, tasks, and pull requests in `RC-Car-Platform-V2`. Amendments require explicit user approval, a semantic version bump (`MAJOR` for incompatible principle removals or redefinitions, `MINOR` for new principles or material expansions, `PATCH` for clarifications or wording refinements), and an updated `Last Amended` date. All `/speckit-plan` outputs and code reviews MUST verify compliance with Core Principles I–V, branch boundaries, and test gates before implementation or merge.

**Version**: 1.0.0 | **Ratified**: 2026-12-18 | **Last Amended**: 2026-12-18
