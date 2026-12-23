"""Unified interactive hardware & camera calibration tool for the WiFi FPV RC car.

Replaces the legacy `calibrate_car.py` and `test_steering_symmetry.py` scripts with
one safe, modular wizard that saves validated per-car profiles to `car_calibration.json`
(gitignored) and `car_profiles/<name>.json` so `src/app.py` applies them automatically.

Modules:
  1. Straight-Line Servo Trim    -> `steering_trim_raw`
  2. Asymmetric Turning Radii    -> `min_turn_radius_right_m`, `min_turn_radius_left_m`
  3. Cornering Stall Floor       -> `live_corner_floor` (tests BOTH right & left lock + battery margin)
  4. A4 Ground-Plane Camera IPM  -> `ipm_top_cx_ratio`, `ipm_bot_cx_ratio`, `bev_px_to_meters`, ...

Safety:
  - Explicitly calls `stop_throttle()` before every blocking `input()` prompt.
  - Press Ctrl+C at any moment for immediate `emergency_stop()`.
  - Use `--dry-run` to exercise all 4 modules without connecting to car WiFi.

Usage:
    python calibrate.py
    python calibrate.py --dry-run
    python calibrate.py --profile yellow_car_1 --module all
    python calibrate.py --list-profiles
    python calibrate.py --apply yellow_car_1
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import sys
import time
from typing import Optional

import cv2
import numpy as np

from src.hardware.calibration import (
    CalibrationProfile,
    DEFAULT_CALIBRATION_PATH,
    PROFILES_DIR,
    apply_profile,
    format_calibration_summary,
    list_profiles,
    load_calibration,
    save_calibration,
    validate_profile,
)
from src.hardware.car_config import CarConfig, DEFAULT_CONFIG
from src.hardware.car_control import CarController
from src.hardware.video_stream import VideoStream
from src.vision_core import LaneController, VisionConfig

# A4 sheet physical width (portrait: 210mm wide)
A4_WIDTH_M = 0.210
IPM_RATIO_MIN = 2.5
IPM_RATIO_MAX = 5.0


class _DummySocket:
    """No-op UDP socket for --dry-run mode."""

    def sendto(self, data: bytes, addr: tuple[str, int]) -> int:
        return len(data)

    def close(self) -> None:
        pass


def _make_controller(cfg: CarConfig, dry_run: bool) -> CarController:
    return CarController(config=cfg, sock=_DummySocket() if dry_run else None)  # type: ignore[arg-type]


def _safe_input(prompt: str, car: Optional[CarController] = None) -> str:
    """Guarantee throttle is zeroed before blocking on user input."""
    if car is not None:
        car.stop_throttle()
    return input(prompt)


def _ask_float(prompt: str, default: float, car: Optional[CarController] = None) -> float:
    raw = _safe_input(f"{prompt} [default {default}]: ", car).strip()
    if not raw:
        return default
    try:
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("non-finite")
        return val
    except ValueError:
        print(f"  Invalid number '{raw}', keeping {default}.")
        return default


# ---------------------------------------------------------------------------
# Module 1: Straight-Line Servo Trim (`steering_trim_raw`)
# ---------------------------------------------------------------------------
def run_module_1_trim(profile: CalibrationProfile, dry_run: bool) -> CalibrationProfile:
    print("\n=== MODULE 1: Straight-Line Servo Trim (steering_trim_raw) ===")
    print("Place the car on a flat floor with ~1.5 m clear straight ahead.")
    trim = profile.steering_trim_raw
    pulse_speed = 16.0
    pulse_s = 0.20 if dry_run else 1.00

    while True:
        cur_cfg = replace(DEFAULT_CONFIG, steering_trim_raw=trim)
        eff_center = cur_cfg.steering_raw_center + trim
        print(f"\n  Current trim = {trim:+d}  (effective neutral raw = 0x{eff_center:02X} / {eff_center})")
        cmd = _safe_input(
            "  Press ENTER to run straight pulse, type trim (-20..+20), or 'done': "
        ).strip().lower()
        if cmd in ("done", "ok", "q"):
            break
        try:
            val = int(cmd)
            trim = max(-20, min(20, val))
            continue
        except ValueError:
            pass

        with _make_controller(cur_cfg, dry_run) as car:
            car.drive(throttle_pct=pulse_speed, steering_pct=50.0)
            _sleep_with_watchdog(car, pulse_s)
            car.stop_throttle()
            drift = _safe_input(
                "  Did the car drift Left (l), Right (r), or Straight (ok)? ", car
            ).strip().lower()

        if drift == "r":
            trim = max(-20, trim - 1)
            print(f"  -> Nudged trim left to {trim:+d}")
        elif drift == "l":
            trim = min(20, trim + 1)
            print(f"  -> Nudged trim right to {trim:+d}")
        elif drift in ("ok", "s", "straight", "done"):
            break

    return validate_profile(replace(profile, steering_trim_raw=trim))


def _sleep_with_watchdog(car: CarController, duration_s: float) -> None:
    """Sleep for duration_s while refreshing CarController's command-age watchdog every 0.1s."""
    t_end = time.perf_counter() + max(0.0, duration_s)
    while True:
        rem = t_end - time.perf_counter()
        if rem <= 0.0:
            break
        car.touch_watchdog()
        time.sleep(min(0.10, rem))


# ---------------------------------------------------------------------------
# Module 2: Asymmetric Turning Radii (Right vs. Left)
# ---------------------------------------------------------------------------
def _drive_circle(
    car: CarController,
    label: str,
    steering_pct: float,
    speed_pct: float,
    duration_s: float,
    dry_run: bool,
) -> None:
    print(f"\n  [{label}] Steering={steering_pct:.0f}% | Speed={speed_pct:.1f}% | Duration={duration_s:.1f}s")
    st = car.drive(throttle_pct=0.0, steering_pct=steering_pct)
    print(f"    Pre-steering: raw_steer=0x{st.raw_steering:02X} ({st.raw_steering})")
    time.sleep(0.05 if dry_run else 0.35)

    st = car.drive(throttle_pct=speed_pct, steering_pct=steering_pct)
    print(f"    Driving:      raw_steer=0x{st.raw_steering:02X}, raw_thr=0x{st.raw_throttle:02X}")
    _sleep_with_watchdog(car, 0.20 if dry_run else duration_s)

    car.stop_throttle()
    car.drive(throttle_pct=0.0, steering_pct=50.0)
    print(f"  [{label}] Stopped & centered.")


def compute_slip_pct(d_slow_cm: float, d_fast_cm: float) -> float:
    """Compute percentage turning-diameter expansion due to lateral tire slip."""
    if d_slow_cm <= 1e-6:
        raise ValueError("Slow turning diameter must be positive.")
    return ((d_fast_cm - d_slow_cm) / d_slow_cm) * 100.0


def format_slip_verdict(side: str, slip_pct: float) -> str:
    """Return a clear surface-grip verdict for the measured lateral slip percentage."""
    if slip_pct < 10.0:
        verdict = "Good grip on this surface."
    elif slip_pct <= 15.0:
        verdict = "Mild understeer (watch tight corners)."
    else:
        verdict = (
            "Significant slip — recommend cleaning tires or lowering LIVE_SPEED_CAP / "
            "corner speed by 1%-2% (Pure Pursuit radii kept unchanged)."
        )
    return f"  [{side}] slip = {slip_pct:+.1f}% -> {verdict}"


def run_module_2_radii(profile: CalibrationProfile, dry_run: bool) -> CalibrationProfile:
    print("\n=== MODULE 2: Asymmetric Turning Radii & Optional Two-Speed Lateral Slip Check ===")
    print("Pass 1 (Required): Slow kinematic circles (12%-13%) measure true no-slip diameters.")
    cur_cfg = profile.to_car_config()

    with _make_controller(cur_cfg, dry_run) as car:
        slow_speed = _ask_float("  Slow kinematic pass throttle % (recommended 12.0-13.0)", 12.5, car)
        if slow_speed < 8.0 or slow_speed > 40.0:
            clamped = max(8.0, min(40.0, slow_speed))
            print(f"  [SAFETY] Clamped slow throttle from {slow_speed:.1f}% to {clamped:.1f}% (indoor limit 8%-40%).")
            slow_speed = clamped

        _safe_input("  Place car in open space and press ENTER for SLOW FULL RIGHT turn...", car)
        _drive_circle(car, f"SLOW FULL RIGHT ({slow_speed:.1f}%)", 100.0, slow_speed, 5.0, dry_run)
        d_slow_right_cm = _ask_float(
            "  Measure SLOW RIGHT circle diameter in cm",
            round(profile.min_turn_radius_right_m * 200.0, 1),
            car,
        )

        _safe_input("  Reposition car if needed and press ENTER for SLOW FULL LEFT turn...", car)
        _drive_circle(car, f"SLOW FULL LEFT ({slow_speed:.1f}%)", 0.0, slow_speed, 5.0, dry_run)
        d_slow_left_cm = _ask_float(
            "  Measure SLOW LEFT circle diameter in cm",
            round(profile.min_turn_radius_left_m * 200.0, 1),
            car,
        )

        # Always compute physical Pure Pursuit radii strictly from D_slow / 2
        r_right_m = d_slow_right_cm / 200.0
        r_left_m = d_slow_left_cm / 200.0
        print(
            f"  -> True kinematic radii (from slow pass): "
            f"R_right={r_right_m:.3f} m ({d_slow_right_cm:.1f} cm), "
            f"R_left={r_left_m:.3f} m ({d_slow_left_cm:.1f} cm)"
        )

        slip_right_pct = profile.slip_right_pct
        slip_left_pct = profile.slip_left_pct
        slip_throttle_pct = profile.slip_test_throttle_pct

        run_fast = _safe_input(
            "\n  Run optional Pass 2 (Fast Grip/Slip Check at target speed)? (y/n): ", car
        ).strip().lower()
        if run_fast.startswith("y"):
            fast_speed = _ask_float("  Fast slip test throttle % (recommended 16.0-18.0)", 17.0, car)
            if fast_speed < 8.0 or fast_speed > 40.0:
                clamped = max(8.0, min(40.0, fast_speed))
                print(f"  [SAFETY] Clamped fast throttle from {fast_speed:.1f}% to {clamped:.1f}% (indoor limit 8%-40%).")
                fast_speed = clamped

            _safe_input("  Place car in open space and press ENTER for FAST FULL RIGHT turn...", car)
            _drive_circle(car, f"FAST FULL RIGHT ({fast_speed:.1f}%)", 100.0, fast_speed, 3.8, dry_run)
            d_fast_right_cm = _ask_float(
                "  Measure FAST RIGHT circle diameter in cm",
                d_slow_right_cm,
                car,
            )

            _safe_input("  Reposition car if needed and press ENTER for FAST FULL LEFT turn...", car)
            _drive_circle(car, f"FAST FULL LEFT ({fast_speed:.1f}%)", 0.0, fast_speed, 3.8, dry_run)
            d_fast_left_cm = _ask_float(
                "  Measure FAST LEFT circle diameter in cm",
                d_slow_left_cm,
                car,
            )

            try:
                slip_right_pct = compute_slip_pct(d_slow_right_cm, d_fast_right_cm)
                slip_left_pct = compute_slip_pct(d_slow_left_cm, d_fast_left_cm)
                slip_throttle_pct = fast_speed
                print(f"\n  --- Lateral Slip Verdict (@ {fast_speed:.1f}% throttle) ---")
                print(format_slip_verdict("RIGHT", slip_right_pct))
                print(format_slip_verdict("LEFT ", slip_left_pct))
                print("  (Saved as informational metadata only; Pure Pursuit radii stay locked to slow pass.)")
            except ValueError as exc:
                print(f"  Skipping slip calculation ({exc}).")

    return validate_profile(
        replace(
            profile,
            min_turn_radius_right_m=r_right_m,
            min_turn_radius_left_m=r_left_m,
            slip_right_pct=slip_right_pct,
            slip_left_pct=slip_left_pct,
            slip_test_throttle_pct=slip_throttle_pct,
        )
    )


# ---------------------------------------------------------------------------
# Module 3: Cornering Stall Floor (Both Lock Directions + Battery Margin)
# ---------------------------------------------------------------------------
def _probe_stall_floor_direction(
    car: CarController,
    label: str,
    steering_pct: float,
    dry_run: bool,
) -> float:
    print(f"\n  --- Testing {label} (steering={steering_pct:.0f}%) ---")
    steps = [9.0, 10.0, 11.0, 12.0, 13.0, 14.0]
    found = 11.5
    for spd in steps:
        _safe_input(f"    Press ENTER to test {spd:.1f}% throttle at {label}...", car)
        car.drive(throttle_pct=0.0, steering_pct=steering_pct)
        time.sleep(0.05 if dry_run else 0.25)
        car.drive(throttle_pct=spd, steering_pct=steering_pct)
        _sleep_with_watchdog(car, 0.15 if dry_run else 0.70)
        car.stop_throttle()
        ans = _safe_input(f"    Did the car roll smoothly at {spd:.1f}% without stalling? (y/n): ", car).strip().lower()
        if ans.startswith("y"):
            found = spd
            break
    else:
        found = steps[-1]
    print(f"    -> {label} minimum smooth speed = {found:.1f}%")
    return found


def run_module_3_corner_floor(profile: CalibrationProfile, dry_run: bool) -> CalibrationProfile:
    print("\n=== MODULE 3: Cornering Stall Floor (live_corner_floor) ===")
    print("Tests BOTH full-right (100%) and full-left (0%) lock to account for asymmetric steering friction.")
    cur_cfg = profile.to_car_config()

    with _make_controller(cur_cfg, dry_run) as car:
        right_min = _probe_stall_floor_direction(car, "FULL RIGHT", 100.0, dry_run)
        left_min = _probe_stall_floor_direction(car, "FULL LEFT", 0.0, dry_run)
        base_min = max(right_min, left_min)
        suggested = min(15.0, round(base_min + 0.5, 1))
        print(
            f"\n  Worst-case lock threshold: max(right={right_min:.1f}%, left={left_min:.1f}%) = {base_min:.1f}%"
        )
        print(
            f"  Recommended with +0.5% to +1.0% battery-sag margin: {suggested:.1f}% (or {min(15.0, base_min + 1.0):.1f}%)"
        )
        chosen = _ask_float("  Enter final live_corner_floor (%)", suggested, car)

    return validate_profile(replace(profile, live_corner_floor=chosen))


# ---------------------------------------------------------------------------
# Module 4: A4 Ground-Plane Camera IPM Calibration + BEV Preview
# ---------------------------------------------------------------------------
def _make_synthetic_a4_frame(width: int = 640, height: int = 360) -> np.ndarray:
    """Create a realistic synthetic A4 sheet image for --dry-run verification."""
    img = np.full((height, width, 3), (65, 70, 75), dtype=np.uint8)
    # Perspective trapezoid matching ~3.8x width ratio between y=0.60 and y=0.90
    pts = np.array([[282, 216], [375, 216], [486, 324], [130, 324]], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, (240, 240, 240))
    cv2.polylines(img, [pts], True, (20, 20, 20), 2)
    return img


def _compute_a4_ipm_params(
    corners: list[tuple[float, float]],
    frame_w: int,
    frame_h: int,
    blind_spot_cm: float,
) -> tuple[dict, float]:
    """Compute IPM trapezoid parameters aligned to y=0.60 and y=0.90 from 4 A4 corners (TL, TR, BR, BL)."""
    tl, tr, br, bl = [np.array(p, dtype=np.float64) for p in corners]

    def _interp_x(p_top: np.ndarray, p_bot: np.ndarray, target_y: float) -> float:
        dy = p_bot[1] - p_top[1]
        if abs(dy) < 1e-3:
            return float(p_top[0])
        t = (target_y - p_top[1]) / dy
        return float(p_top[0] + t * (p_bot[0] - p_top[0]))

    y_top = 0.60 * frame_h
    y_bot = 0.90 * frame_h

    xl_top = _interp_x(tl, bl, y_top)
    xr_top = _interp_x(tr, br, y_top)
    xl_bot = _interp_x(tl, bl, y_bot)
    xr_bot = _interp_x(tr, br, y_bot)

    w_top = xr_top - xl_top
    w_bot = xr_bot - xl_bot
    if w_top <= 5.0 or w_bot <= 5.0:
        raise ValueError(f"Degenerate A4 width at y=0.60/0.90 (w_top={w_top:.1f}, w_bot={w_bot:.1f})")

    ratio = w_bot / w_top
    top_cx_ratio = ((xl_top + xr_top) * 0.5) / frame_w
    bot_cx_ratio = ((xl_bot + xr_bot) * 0.5) / frame_w

    # Keep the live BEV field-of-view width consistent (~0.22 half-width at top, scaled by measured ratio at bottom)
    top_hw_ratio = 0.22
    bot_hw_ratio = top_hw_ratio * ratio

    # Compute true BEV meters/pixel from A4 physical width (0.210 m) mapped onto BEV width
    bev_inner_w = 320.0 - 2.0 * 20.0  # bev_width - 2 * bev_side_margin_px
    a4_frac_of_top_span = (w_top / frame_w) / (2.0 * top_hw_ratio)
    a4_bev_px = max(20.0, a4_frac_of_top_span * bev_inner_w)
    bev_px_to_meters = A4_WIDTH_M / a4_bev_px

    params = {
        "ipm_top_cx_ratio": float(top_cx_ratio),
        "ipm_bot_cx_ratio": float(bot_cx_ratio),
        "ipm_top_half_w_ratio": float(top_hw_ratio),
        "ipm_bot_half_w_ratio": float(bot_hw_ratio),
        "bev_px_to_meters": float(bev_px_to_meters),
        "camera_blind_spot_m": float(blind_spot_cm / 100.0),
    }
    return params, float(ratio)


def _click_a4_corners(frame: np.ndarray) -> Optional[list[tuple[float, float]]]:
    """Open an OpenCV window to click TL, TR, BR, BL corners of the A4 sheet."""
    labels = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
    clicked: list[tuple[float, float]] = []
    win = "A4 Calibration: Click TL -> TR -> BR -> BL (r=reset, ESC=cancel)"

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append((float(x), float(y)))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, _on_mouse)
    try:
        while True:
            vis = frame.copy()
            for idx, (cx, cy) in enumerate(clicked):
                cv2.circle(vis, (int(cx), int(cy)), 5, (0, 255, 0), -1)
                cv2.putText(vis, labels[idx], (int(cx) + 6, int(cy) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            if len(clicked) >= 2:
                pts = np.array(clicked, dtype=np.int32)
                cv2.polylines(vis, [pts], len(clicked) == 4, (0, 255, 255), 2)
            msg = f"Click corner {len(clicked)+1}/4: {labels[len(clicked)]}" if len(clicked) < 4 else "All 4 clicked! Press ENTER/SPACE to confirm, 'r' to reset"
            cv2.putText(vis, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.imshow(win, vis)
            key = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == 27:  # ESC
                return None
            if key == ord("r"):
                clicked.clear()
            if len(clicked) == 4 and key in (13, 32):
                return clicked
    finally:
        try:
            cv2.destroyWindow(win)
        except cv2.error:
            pass


def run_module_4_ipm(
    profile: CalibrationProfile,
    dry_run: bool,
    image_path: Optional[str] = None,
) -> CalibrationProfile:
    print("\n=== MODULE 4: A4 Ground-Plane Camera IPM Calibration ===")
    print("Place an A4 sheet straight in front of the car (portrait, centered on the car's heading).")

    frame: Optional[np.ndarray] = None
    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"  [!] Could not read image: {image_path}")
            return profile
    elif dry_run:
        print("  [--dry-run] Using synthetic 640x360 A4 calibration frame.")
        frame = _make_synthetic_a4_frame(640, 360)
    else:
        src = _safe_input("  Enter image path, or press ENTER to capture a live frame from car RTSP: ").strip()
        if src:
            frame = cv2.imread(src)
        else:
            print("  Connecting to RTSP camera...")
            with VideoStream(width=640, height=360) as stream:
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 5.0:
                    pkt = stream.wait_for_next_packet(0, timeout_s=0.5)
                    if pkt is not None:
                        frame = pkt.frame.copy()
                        break
        if frame is None:
            print("  [!] Failed to capture/load frame. Skipping Module 4.")
            return profile

    fh, fw = frame.shape[:2]
    if (fw, fh) != (640, 360):
        frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        fh, fw = 360, 640

    blind_spot_cm = _ask_float(
        "  Distance from front wheels to near edge of A4 sheet (cm)",
        round(profile.camera_blind_spot_m * 100.0, 1),
    )

    if dry_run and not image_path:
        corners = [(282.0, 216.0), (375.0, 216.0), (486.0, 324.0), (130.0, 324.0)]
    else:
        corners = _click_a4_corners(frame)
        if not corners:
            print("  [!] Corner selection cancelled. Keeping existing IPM settings.")
            return profile

    try:
        params, ratio = _compute_a4_ipm_params(corners, fw, fh, blind_spot_cm)
    except ValueError as exc:
        print(f"  [!] Invalid A4 geometry: {exc}. Keeping existing IPM settings.")
        return profile

    print(f"\n  Measured perspective width ratio (y=0.90 / y=0.60): {ratio:.2f}x")
    print(f"  Measured top_cx={params['ipm_top_cx_ratio']:.4f}, bot_cx={params['ipm_bot_cx_ratio']:.4f}")
    print(f"  Computed bev_px_to_meters={params['bev_px_to_meters']:.6f} ({1.0/params['bev_px_to_meters']:.1f} px/m)")

    # Guardrail #2: Sanity check width ratio in [2.5x, 5.0x]
    if ratio < IPM_RATIO_MIN or ratio > IPM_RATIO_MAX:
        print(
            f"  [!] WARNING: Perspective ratio {ratio:.2f}x is outside the valid range "
            f"[{IPM_RATIO_MIN:.1f}x, {IPM_RATIO_MAX:.1f}x] — rejecting to prevent distorted BEV."
        )
        return profile

    candidate = validate_profile(replace(profile, use_custom_ipm=True, **params))
    vcfg = VisionConfig.for_live_camera(calibration=candidate)
    ctrl = LaneController(vcfg)
    bev = cv2.warpPerspective(frame, ctrl._M, (vcfg.bev_width, vcfg.bev_height))
    # Draw parallel vertical reference guides to verify A4 edges are straight & parallel
    for gx in (vcfg.bev_width // 4, vcfg.bev_width // 2, (3 * vcfg.bev_width) // 4):
        cv2.line(bev, (gx, 0), (gx, vcfg.bev_height - 1), (0, 255, 0), 1)

    if not dry_run:
        win = "BEV Preview (verify A4 edges are parallel to green lines — press any key)"
        cv2.imshow(win, bev)
        cv2.waitKey(0)
        try:
            cv2.destroyWindow(win)
        except cv2.error:
            pass
    else:
        print(f"  [--dry-run] Generated {vcfg.bev_width}x{vcfg.bev_height} warped BEV preview successfully.")

    confirm = _safe_input("  Do the A4 edges look straight and parallel in the BEV preview? Save IPM? (y/n): ").strip().lower()
    if not confirm.startswith("y"):
        print("  -> Discarded custom IPM; keeping previous IPM settings.")
        return profile

    return candidate


# ---------------------------------------------------------------------------
# Main CLI & Menu
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Unified RC Car Hardware & Camera Calibration Tool.")
    parser.add_argument("--dry-run", action="store_true", help="Run without sending UDP or opening RTSP.")
    parser.add_argument("--profile", type=str, default=None, help="Profile name to save (e.g. yellow_car_1).")
    parser.add_argument("--module", choices=["1", "2", "3", "4", "all"], default=None, help="Run specific module(s) directly.")
    parser.add_argument("--image", type=str, default=None, help="Optional A4 photo path for Module 4.")
    parser.add_argument("--list-profiles", action="store_true", help="List saved car profiles and exit.")
    parser.add_argument("--apply", type=str, default=None, help="Switch active car_calibration.json to a saved profile.")
    parser.add_argument("--show", action="store_true", help="Print currently active calibration profile and exit.")
    args = parser.parse_args()

    if args.list_profiles:
        active = load_calibration(enabled=True)
        print(format_calibration_summary(active))
        profs = list_profiles()
        print("Saved profiles in car_profiles/:", ", ".join(profs) if profs else "(none)")
        return

    if args.apply:
        try:
            prof = apply_profile(args.apply)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        print("Activated profile:")
        print(" ", format_calibration_summary(prof))
        return

    if args.show:
        print(format_calibration_summary(load_calibration(enabled=True)))
        return

    profile = load_calibration(enabled=True)
    if args.profile:
        profile = validate_profile(replace(profile, profile_name=args.profile))

    print("============================================================")
    print("  Autonomous RC Car — Unified Calibration Wizard")
    print("============================================================")
    print(" ", format_calibration_summary(profile))
    if args.dry_run:
        print("  [MODE: --dry-run (no UDP packets or RTSP hardware)]")

    try:
        if args.module:
            selected = ["1", "2", "3", "4"] if args.module == "all" else [args.module]
            for mod in selected:
                if mod == "1":
                    profile = run_module_1_trim(profile, args.dry_run)
                elif mod == "2":
                    profile = run_module_2_radii(profile, args.dry_run)
                elif mod == "3":
                    profile = run_module_3_corner_floor(profile, args.dry_run)
                elif mod == "4":
                    profile = run_module_4_ipm(profile, args.dry_run, image_path=args.image)
            out_path = save_calibration(profile, DEFAULT_CALIBRATION_PATH, save_named=True)
            print(f"\nSaved calibration to {out_path}:")
            print(" ", format_calibration_summary(load_calibration(out_path, enabled=True)))
            return

        # Interactive menu
        while True:
            print("\n------------------------------------------------------------")
            print(" ", format_calibration_summary(profile))
            print("  [1] Module 1: Straight-Line Servo Trim (steering_trim_raw)")
            print("  [2] Module 2: Asymmetric Turning Radii (Right & Left)")
            print("  [3] Module 3: Cornering Stall Floor (Both Locks + Margin)")
            print("  [4] Module 4: A4 Ground-Plane Camera IPM Calibration")
            print("  [a] Run ALL modules (1 -> 2 -> 3 -> 4)")
            print("  [n] Rename profile (currently '" + profile.profile_name + "')")
            print("  [s] Save calibration & exit")
            print("  [q] Quit without saving")
            choice = _safe_input("Select option: ").strip().lower()

            if choice == "1":
                profile = run_module_1_trim(profile, args.dry_run)
            elif choice == "2":
                profile = run_module_2_radii(profile, args.dry_run)
            elif choice == "3":
                profile = run_module_3_corner_floor(profile, args.dry_run)
            elif choice == "4":
                profile = run_module_4_ipm(profile, args.dry_run, image_path=args.image)
            elif choice == "a":
                profile = run_module_1_trim(profile, args.dry_run)
                profile = run_module_2_radii(profile, args.dry_run)
                profile = run_module_3_corner_floor(profile, args.dry_run)
                profile = run_module_4_ipm(profile, args.dry_run, image_path=args.image)
            elif choice == "n":
                new_name = _safe_input("  Enter profile name (e.g. yellow_car_1): ").strip()
                if new_name:
                    profile = validate_profile(replace(profile, profile_name=new_name))
            elif choice == "s":
                out_path = save_calibration(profile, DEFAULT_CALIBRATION_PATH, save_named=True)
                print(f"\nSaved calibration to {out_path} (and {PROFILES_DIR}/ if named):")
                print(" ", format_calibration_summary(load_calibration(out_path, enabled=True)))
                break
            elif choice == "q":
                print("Exited without saving.")
                break
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user — triggering emergency stop.")
        with _make_controller(profile.to_car_config(), args.dry_run) as car:
            car.emergency_stop()


if __name__ == "__main__":
    main()

