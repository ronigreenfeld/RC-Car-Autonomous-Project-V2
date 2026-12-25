"""Closed-loop autonomous FPV realistic simulator runner.

Drives RealisticVehicle around a selected RealisticTrackEnvironment using
LaneController (`VisionConfig.for_live_camera()`), renders a 1280x720
Picture-in-Picture (FPV + Mini-map) window, and saves raw.mp4, overlay.mp4,
and telemetry.csv.

Interactive GUI controls:
  SPACE         Pause / Resume simulation
  N             Step 1 frame forward while paused (frame-by-frame debug)
  1 / 2 / 3     Switch track live: 1=Pink-Real, 2=White-Real, 3=Dark-Real
  D / X         Toggle CW/CCW direction / Toggle 1x vs 2x playback speed
  R             Reset vehicle to start/finish line on current track
  Q / ESC       Clean exit
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from src.hardware.calibration import (
    CalibrationProfile,
    PROFILES_DIR,
    format_calibration_summary,
    load_calibration,
)
from src.realistic_sim import (
    LatencyQueue,
    RealisticTrackEnvironment,
    RealisticVehicle,
    RealisticVehicleConfig,
)
from src.vision_core import LaneController, VisionConfig

VALID_REALISTIC_TRACKS = ("pink_realistic", "white_realistic", "dark_realistic")

_TRACK_LABELS = {
    "pink_realistic": "1: Pink",
    "white_realistic": "2: White",
    "dark_realistic": "3: Dark",
}


def _create_sim_session(
    track: str = "pink_realistic",
    *,
    direction: str = "cw",
    latency_ms: float = 200.0,
    glare: bool = False,
    steering_bias: float = 0.0,
    steer_noise: float = 0.0,
    speed_cap: float = 16.0,
    use_calibration: Optional[str] = None,
    lighting: str = "normal",
    fault_profile: str = "none",
    seed: int = 42,
) -> dict:
    """Create a completely isolated realistic simulator session.

    Uses `VisionConfig.for_live_camera()` with a fresh LatencyQueue,
    RealisticTrackEnvironment, and RealisticVehicle so zero state ever leaks
    across track switches or direction toggles.
    """
    if track not in VALID_REALISTIC_TRACKS:
        raise ValueError(f"Unsupported track '{track}'. Expected one of {VALID_REALISTIC_TRACKS}.")

    dt = 0.04
    delay_frames = max(0, int(round(latency_ms / (dt * 1000.0))))
    cal: Optional[CalibrationProfile] = None
    if use_calibration is not None:
        if use_calibration == "__active__":
            cal = load_calibration(enabled=True)
        else:
            cal = load_calibration(PROFILES_DIR / f"{use_calibration}.json", enabled=True)

    vcfg = VisionConfig.for_live_camera(use_calibration=False, calibration=cal)
    corner_floor = cal.live_corner_floor if cal is not None else 14.5
    veh_cfg = RealisticVehicleConfig(
        wheelbase_m=vcfg.wheelbase_m,
        camera_blind_spot_m=vcfg.camera_blind_spot_m,
        min_turn_radius_right_m=vcfg.min_turn_radius_right_m,
        min_turn_radius_left_m=vcfg.min_turn_radius_left_m,
        steering_bias_pct=steering_bias,
        steer_noise_std_pct=steer_noise,
    )
    env_r = RealisticTrackEnvironment(
        theme=track,
        direction=direction,
        glare=glare,
        live_vision_cfg=vcfg,
        lighting=lighting,
        fault_profile=fault_profile,
        seed=seed,
    )
    sx, sy, stheta = env_r.spawn_pose()
    name_tag = _TRACK_LABELS.get(track, track)
    label = f"{name_tag} | REALISTIC | {direction.upper()} | {int(round(latency_ms))}ms"
    return {
        "is_realistic": True,
        "track": track,
        "direction": direction,
        "dt": dt,
        "env": env_r,
        "track_label": label,
        "car": RealisticVehicle(x=sx, y=sy, theta=stheta, v=0.0, config=veh_cfg, seed=seed),
        "controller": LaneController(vcfg),
        "cmd_queue": LatencyQueue(delay_frames),
        "corner_floor": corner_floor,
        "speed_cap": speed_cap,
        "vcfg": vcfg,
    }


def compose_pip_canvas(
    fpv_overlay: np.ndarray,
    mini_map: np.ndarray,
    laps: int,
    sim_time_s: float,
    on_track: bool,
    off_track_events: int = 0,
    track_label: str = "",
    paused: bool = False,
    score_60s: Optional[str] = None,
    show_controls: bool = True,
    playback_speed: float = 1.0,
) -> np.ndarray:
    """Compose a unified 1280x720 Picture-in-Picture frame (FPV + Mini-map + HUD)."""
    canvas = cv2.resize(fpv_overlay, (1280, 720), interpolation=cv2.INTER_LINEAR)

    mh, mw = mini_map.shape[:2]
    pad = 18
    x0 = 1280 - mw - pad
    y0 = pad

    # Crisp dark border around mini-map
    cv2.rectangle(canvas, (x0 - 3, y0 - 3), (x0 + mw + 3, y0 + mh + 3), (255, 255, 255), 2)
    canvas[y0:y0 + mh, x0:x0 + mw] = mini_map

    # Status pill below mini-map
    status_color = (0, 230, 120) if on_track else (0, 80, 255)
    cv2.rectangle(canvas, (x0 - 3, y0 + mh + 8), (x0 + mw + 3, y0 + mh + 44), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"LAPS: {laps} | OFF: {off_track_events} | {sim_time_s:4.1f}s",
        (x0 + 8, y0 + mh + 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        status_color,
        2,
        cv2.LINE_AA,
    )

    if track_label:
        cv2.rectangle(canvas, (x0 - 3, y0 + mh + 48), (x0 + mw + 3, y0 + mh + 76), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            f"TRACK {track_label}",
            (x0 + 8, y0 + mh + 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (210, 220, 235),
            1,
            cv2.LINE_AA,
        )

    # 60s milestone banner (persists while simulation continues past 60s in GUI mode)
    if score_60s is not None:
        cv2.rectangle(canvas, (18, 52), (560, 92), (18, 55, 28), -1)
        cv2.rectangle(canvas, (18, 52), (560, 92), (0, 230, 120), 2)
        cv2.putText(
            canvas,
            score_60s,
            (30, 79),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (120, 255, 170),
            2,
            cv2.LINE_AA,
        )

    # Pause banner
    if paused:
        cv2.rectangle(canvas, (350, 18), (930, 62), (25, 25, 35), -1)
        cv2.rectangle(canvas, (350, 18), (930, 62), (0, 200, 255), 2)
        cv2.putText(
            canvas,
            "PAUSED  |  [SPACE] Resume  |  [N] Step 1 Frame",
            (370, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

    # Subtle bottom hotkey legend
    if show_controls:
        cv2.rectangle(canvas, (0, 686), (1280, 720), (16, 18, 24), -1)
        spd_tag = f"{playback_speed:g}x"
        cv2.putText(
            canvas,
            f"[SPACE] Pause | [N] Step | [1] Pink-Real [2] White-Real [3] Dark-Real [D] Dir | [X] {spd_tag} | [R] Reset | [Q] Quit",
            (10, 709),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (185, 198, 215),
            1,
            cv2.LINE_AA,
        )
    return canvas


def run_realistic_simulation(
    duration_s: float = 60.0,
    gui: bool = True,
    output_dir: str = "runs/sim_realistic",
    track: str = "pink_realistic",
    direction: str = "cw",
    latency_ms: float = 200.0,
    glare: bool = False,
    steering_bias: float = 0.0,
    steer_noise: float = 0.0,
    speed_cap: float = 16.0,
    use_calibration: Optional[str] = None,
    target_laps: Optional[int] = None,
    playback_speed: float = 1.0,
    write_video: bool = True,
    lighting: str = "normal",
    fault_profile: str = "none",
    seed: int = 42,
) -> dict[str, float | int]:
    """Run realistic 25 FPS Sim-to-Real benchmark directly against VisionConfig.for_live_camera()."""
    dt = 0.04  # fixed 25 FPS matching live RTSP stream
    fps = 25.0
    delay_frames = max(0, int(round(latency_ms / (dt * 1000.0))))

    cal: Optional[CalibrationProfile] = None
    if use_calibration is not None:
        if use_calibration == "__active__":
            cal = load_calibration(enabled=True)
        else:
            cal = load_calibration(PROFILES_DIR / f"{use_calibration}.json", enabled=True)
        print(format_calibration_summary(cal))

    vcfg = VisionConfig.for_live_camera(use_calibration=False, calibration=cal)
    corner_floor = cal.live_corner_floor if cal is not None else 14.5

    veh_cfg = RealisticVehicleConfig(
        wheelbase_m=vcfg.wheelbase_m,
        camera_blind_spot_m=vcfg.camera_blind_spot_m,
        min_turn_radius_right_m=vcfg.min_turn_radius_right_m,
        min_turn_radius_left_m=vcfg.min_turn_radius_left_m,
        steering_bias_pct=steering_bias,
        steer_noise_std_pct=steer_noise,
    )

    env = RealisticTrackEnvironment(
        theme=track,
        direction=direction,
        glare=glare,
        live_vision_cfg=vcfg,
        lighting=lighting,
        fault_profile=fault_profile,
        seed=seed,
    )
    sx, sy, stheta = env.spawn_pose()
    car = RealisticVehicle(x=sx, y=sy, theta=stheta, v=0.0, config=veh_cfg, seed=seed)
    controller = LaneController(vcfg)
    cmd_queue: LatencyQueue[tuple[float, float]] = LatencyQueue(delay_frames)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    max_duration_s = max(duration_s, target_laps * 45.0) if target_laps is not None else duration_s
    total_steps = int(round(max_duration_s / dt))

    raw_writer: Optional[cv2.VideoWriter] = None
    overlay_writer: Optional[cv2.VideoWriter] = None
    if write_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        raw_writer = cv2.VideoWriter(str(out_path / "raw.mp4"), fourcc, fps, (env.fpv_width, env.fpv_height))
        overlay_writer = cv2.VideoWriter(str(out_path / "overlay.mp4"), fourcc, fps, (1280, 720))

    proc_times: list[float] = []
    track_lost_frames = 0
    track_lost_since: Optional[float] = None
    off_track_frames = 0
    lane_pos_straight: list[float] = []
    lane_pos_right: list[float] = []
    lane_pos_left: list[float] = []
    at_floor_all = 0
    straight_total = 0
    at_floor_straight = 0
    turn_total = 0
    turn_low_dashes = 0
    straight_dws: list[float] = []
    prev_cmd_wheel: Optional[float] = None

    wall_start = time.perf_counter()
    bw = float(vcfg.bev_width)
    track_label = f"{track} ({direction.upper()} | {int(round(latency_ms))}ms)"
    win_name = "Autonomous RC Realistic Simulator (PiP)"

    cur_playback = max(0.5, float(playback_speed))
    sim_time_s = 0.0
    current_track = track
    current_dir = direction
    paused = False
    step_once = False
    last_canvas: Optional[np.ndarray] = None

    def _reset_session(new_track: str, new_dir: str) -> None:
        nonlocal current_track, current_dir, env, car, controller, cmd_queue, track_label
        nonlocal track_lost_since, prev_cmd_wheel, sim_time_s
        current_track = new_track
        current_dir = new_dir
        s = _create_sim_session(
            current_track,
            direction=current_dir,
            latency_ms=latency_ms,
            glare=glare,
            steering_bias=steering_bias,
            steer_noise=steer_noise,
            speed_cap=speed_cap,
            use_calibration=use_calibration,
            lighting=lighting,
            fault_profile=fault_profile,
            seed=seed,
        )
        env = s["env"]
        car = s["car"]
        controller = s["controller"]
        cmd_queue = s["cmd_queue"]
        track_label = s["track_label"]
        track_lost_since = None
        prev_cmd_wheel = None
        sim_time_s = 0.0

    try:
        with open(out_path / "telemetry.csv", "w", newline="", encoding="utf-8") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["time", "frame", "wheel", "speed"])

            step = 0
            while True:
                if not gui and step >= total_steps:
                    break

                frame_t0 = time.perf_counter()
                did_step = False
                if not paused or step_once:
                    step_once = False
                    did_step = True
                    sim_time_s = step * dt
                    fpv_frame = env.render_fpv(car.x, car.y, car.theta)
                    res = controller.process_frame(fpv_frame, dt=dt, draw_overlay=(gui or write_video))
                    ctx = controller._last_overlay_ctx or {}

                    # Identical live throttle mapping & TRACK LOST stop logic as src/app.py
                    if res.track_lost:
                        track_lost_frames += 1
                        if track_lost_since is None:
                            track_lost_since = sim_time_s
                        if res.speed <= 0.0 or (sim_time_s - track_lost_since) >= 0.35:
                            cmd_speed = 0.0
                            cmd_wheel = 50.0
                        else:
                            cmd_speed = min(speed_cap, corner_floor)
                            cmd_wheel = res.wheel
                    else:
                        track_lost_since = None
                        min_turn_speed = min(speed_cap, corner_floor)
                        lo_s = vcfg.min_speed
                        hi_s = max(lo_s + 1.0, vcfg.max_speed)
                        speed_norm = float(np.clip((res.speed - lo_s) / (hi_s - lo_s), 0.0, 1.0))
                        cmd_speed = min_turn_speed + speed_norm * (speed_cap - min_turn_speed)
                        cmd_wheel = res.wheel

                    # FIFO end-to-end latency queue (default 200ms = 5 frames @ 25 FPS)
                    delayed = cmd_queue.push_pop((cmd_wheel, cmd_speed))
                    act_wheel, act_speed = delayed if delayed is not None else (50.0, 0.0)
                    car.update(act_wheel, act_speed, dt)

                    on_track, laps = env.check_state(car.x, car.y)
                    if not on_track:
                        off_track_frames += 1

                    # Telemetry metrics
                    is_at_floor = cmd_speed <= (min(speed_cap, corner_floor) + 0.15)
                    if is_at_floor:
                        at_floor_all += 1
                    is_straight = abs(cmd_wheel - 50.0) <= 12.0
                    if is_straight:
                        straight_total += 1
                        if is_at_floor:
                            at_floor_straight += 1
                        if prev_cmd_wheel is not None:
                            straight_dws.append(abs(cmd_wheel - prev_cmd_wheel))
                    else:
                        turn_total += 1
                        if int(ctx.get("dash_count", 0)) <= 2:
                            turn_low_dashes += 1
                    prev_cmd_wheel = cmd_wheel

                    l_pts = ctx.get("left_edge_bev", [])
                    r_pts = ctx.get("right_edge_bev", [])
                    dashes = ctx.get("raw_bev_pts", [])
                    lp: Optional[float] = None
                    if l_pts and r_pts and (r_pts[0][0] - l_pts[0][0]) > 40.0:
                        lp = (bw * 0.5 - l_pts[0][0]) / (r_pts[0][0] - l_pts[0][0])
                    elif dashes:
                        lp = 0.50 + (bw * 0.5 - dashes[0][0]) / (2.0 * controller._lane_half_width_ema)
                    if lp is not None and -0.5 <= lp <= 1.5 and not res.track_lost:
                        if is_straight:
                            lane_pos_straight.append(lp)
                        elif cmd_wheel > 62.0:
                            lane_pos_right.append(lp)
                        elif cmd_wheel < 38.0:
                            lane_pos_left.append(lp)

                    if gui or write_video:
                        mini_map = env.render_global_map(car.x, car.y, car.theta, size=260)
                        last_canvas = compose_pip_canvas(
                            fpv_overlay=res.overlay_frame,
                            mini_map=mini_map,
                            laps=laps,
                            sim_time_s=sim_time_s,
                            on_track=on_track,
                            off_track_events=env.off_track_events,
                            track_label=track_label,
                            paused=False,
                            show_controls=gui,
                            playback_speed=cur_playback,
                        )
                        if raw_writer is not None:
                            raw_writer.write(fpv_frame)
                        if overlay_writer is not None:
                            overlay_writer.write(last_canvas)
                    csv_writer.writerow([f"{sim_time_s:.4f}", step, f"{cmd_wheel:.2f}", f"{cmd_speed:.2f}"])
                    proc_times.append(res.processing_ms)
                    step += 1

                    if target_laps is not None and laps >= target_laps:
                        break

                if gui:
                    if last_canvas is not None:
                        if paused:
                            display = last_canvas.copy()
                            cv2.rectangle(display, (350, 18), (930, 62), (25, 25, 35), -1)
                            cv2.rectangle(display, (350, 18), (930, 62), (0, 200, 255), 2)
                            cv2.putText(
                                display,
                                "PAUSED  |  [SPACE] Resume  |  [N] Step 1 Frame",
                                (370, 47),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.62,
                                (0, 220, 255),
                                2,
                                cv2.LINE_AA,
                            )
                            cv2.imshow(win_name, display)
                        elif did_step:
                            cv2.imshow(win_name, last_canvas)
                    if paused:
                        wait_ms = 25
                    else:
                        target_ms = (dt / max(0.25, cur_playback)) * 1000.0
                        elapsed_ms = (time.perf_counter() - frame_t0) * 1000.0
                        wait_ms = max(1, int(round(target_ms - elapsed_ms)))
                    key = cv2.waitKey(wait_ms) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    elif key == ord(" "):
                        paused = not paused
                    elif key in (ord("n"), ord("N")) and paused:
                        step_once = True
                    elif key in (ord("x"), ord("X")):
                        cur_playback = 2.0 if cur_playback < 1.5 else 1.0
                    elif key in (ord("r"), ord("R")):
                        _reset_session(current_track, current_dir)
                        step = 0
                        paused = False
                    elif key == ord("1"):
                        _reset_session("pink_realistic", current_dir)
                        step = 0
                        paused = False
                    elif key == ord("2"):
                        _reset_session("white_realistic", current_dir)
                        step = 0
                        paused = False
                    elif key == ord("3"):
                        _reset_session("dark_realistic", current_dir)
                        step = 0
                        paused = False
                    elif key in (ord("d"), ord("D")):
                        next_dir = "ccw" if current_dir == "cw" else "cw"
                        _reset_session(current_track, next_dir)
                        step = 0
                        paused = False
                    if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
    finally:
        if raw_writer is not None:
            raw_writer.release()
        if overlay_writer is not None:
            overlay_writer.release()
        if gui:
            cv2.destroyAllWindows()

    n = max(1, len(proc_times))
    avg_ms = sum(proc_times) / n

    def _mm(arr: list[float]) -> tuple[float, float]:
        return (float(np.mean(arr)), float(np.max(arr))) if arr else (-1.0, -1.0)

    s_mean, s_max = _mm(lane_pos_straight)
    r_mean, r_max = _mm(lane_pos_right)
    l_mean, l_max = _mm(lane_pos_left)

    straight_mean_dw = float(np.mean(straight_dws)) if straight_dws else 0.0
    summary: dict[str, float | int] = {
        "laps": env.laps,
        "frames": len(proc_times),
        "off_track_events": env.off_track_events,
        "off_track_frames": off_track_frames,
        "track_lost_frames": track_lost_frames,
        "avg_vision_ms": avg_ms,
        "lane_pos_straight_mean": s_mean,
        "lane_pos_straight_max": s_max,
        "lane_pos_right_mean": r_mean,
        "lane_pos_right_max": r_max,
        "lane_pos_left_mean": l_mean,
        "lane_pos_left_max": l_max,
        "straight_mean_dw": straight_mean_dw,
        "at_floor_all_pct": 100.0 * at_floor_all / n,
        "at_floor_straight_pct": 100.0 * at_floor_straight / max(1, straight_total),
        "turn_low_dash_pct": 100.0 * turn_low_dashes / max(1, turn_total),
    }
    avg_lap_s = (sim_time_s / env.laps) if env.laps > 0 else 0.0
    run_tag = f"{target_laps}laps ({sim_time_s:.1f}s, {avg_lap_s:.1f}s/lap)" if target_laps is not None else f"{duration_s:g}s"
    print(
        f"[REALISTIC {track} {direction.upper()} {run_tag} | lat={latency_ms:g}ms] "
        f"Laps: {env.laps} | Off: {env.off_track_events} ({off_track_frames}f) | "
        f"Lost: {track_lost_frames}f | Avg: {avg_ms:.2f}ms | "
        f"Pos(S={s_mean:.2f}/{s_max:.2f}, R={r_mean:.2f}/{r_max:.2f}, L={l_mean:.2f}/{l_max:.2f}) | "
        f"S_|dw|={straight_mean_dw:.2f}% | "
        f"Floor: {summary['at_floor_all_pct']:.1f}% (S:{summary['at_floor_straight_pct']:.1f}%) | "
        f"Turn<=2dash: {summary['turn_low_dash_pct']:.1f}%"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop realistic FPV simulation.")
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Benchmark milestone in seconds (stops here in --headless; continues in GUI).",
    )
    parser.add_argument("--headless", action="store_true", help="Run without cv2.imshow.")
    parser.add_argument("--out", type=str, default="runs/sim_run", help="Output folder.")
    parser.add_argument(
        "--track",
        type=str,
        choices=list(VALID_REALISTIC_TRACKS),
        default="pink_realistic",
        help="Realistic track theme: 'pink_realistic', 'white_realistic', or 'dark_realistic' (default: pink_realistic).",
    )
    parser.add_argument(
        "--realistic",
        action="store_true",
        help="Kept for CLI backward compatibility (realistic mode is always active).",
    )
    parser.add_argument("--direction", choices=["cw", "ccw"], default="cw", help="Track loop direction (default: cw).")
    parser.add_argument("--latency-ms", type=float, default=200.0, help="End-to-end FIFO latency in ms (default: 200).")
    parser.add_argument("--glare", action="store_true", help="Enable overhead fluorescent glare band.")
    parser.add_argument("--steering-bias", type=float, default=0.0, help="Optional mechanical steering bias %% (default: 0.0).")
    parser.add_argument("--steer-noise", type=float, default=0.0, help="Optional steering noise std %% (default: 0.0).")
    parser.add_argument("--speed-cap", type=float, default=16.0, help="Live speed cap %% (default: 16.0).")
    parser.add_argument(
        "--use-calibration",
        nargs="?",
        const="__active__",
        default=None,
        help="Opt-in to load local car_calibration.json (or named profile in car_profiles/).",
    )
    parser.add_argument("--laps", type=int, default=None, help="Optional target lap count (e.g. --laps 20).")
    parser.add_argument("--speed-mult", type=float, default=1.0, help="GUI playback speed multiplier (default: 1.0; press X for 2x).")
    parser.add_argument("--no-video", action="store_true", help="Skip MP4 writing in headless benchmarks for faster multi-lap runs.")
    parser.add_argument(
        "--lighting",
        choices=["normal", "dim", "uneven"],
        default="normal",
        help="Optical lighting profile (default: normal).",
    )
    parser.add_argument(
        "--faults",
        action="store_true",
        help="Shorthand for --fault-profile standard (blur bursts, border flicker, edge noise, pitch jitter).",
    )
    parser.add_argument(
        "--fault-profile",
        choices=["none", "standard"],
        default="none",
        help="Deterministic vision fault injection profile (default: none).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for lighting/faults (default: 42).")
    args = parser.parse_args()

    eff_faults = "standard" if args.faults else args.fault_profile
    run_realistic_simulation(
        duration_s=args.duration,
        gui=not args.headless,
        output_dir=args.out,
        track=args.track,
        direction=args.direction,
        latency_ms=args.latency_ms,
        glare=args.glare,
        steering_bias=args.steering_bias,
        steer_noise=args.steer_noise,
        speed_cap=args.speed_cap,
        use_calibration=args.use_calibration,
        target_laps=args.laps,
        playback_speed=args.speed_mult,
        write_video=not args.no_video,
        lighting=args.lighting,
        fault_profile=eff_faults,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
