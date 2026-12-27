"""Automated unit and integration tests for Vision, Simulator, and Web UI."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
import tempfile
import time
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

import src.app as app_module
from src.app import app
from src.vision_core import LaneController, VisionConfig


def _make_synthetic_fpv(dash_x_offset_px: int = 0, slope_px_per_y: float = 0.0) -> np.ndarray:
    """Create a clean 640x360 synthetic FPV road frame with white dashes."""
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:182, :] = (165, 172, 180)
    img[182:, :] = (0, 120, 0)
    # Road trapezoid (widens automatically if slanted for sharp-turn tests)
    top_shift = int(slope_px_per_y * 160)
    pts = np.array([
        [max(10, 180 + top_shift), 182],
        [min(630, 460 + top_shift), 182],
        [610, 360],
        [30, 360],
    ], dtype=np.int32)
    cv2.fillPoly(img, [pts], (60, 60, 60))
    # Dashed centerline shifted by dash_x_offset_px + slant (within 0.60..0.90 IPM ROI)
    for y0, y1 in [(306, 320), (282, 296), (258, 272), (236, 248), (218, 228)]:
        x0 = 320 + dash_x_offset_px + int((315 - y0) * slope_px_per_y)
        x1 = 320 + dash_x_offset_px + int((315 - y1) * slope_px_per_y)
        cv2.line(img, (x0, y0), (x1, y1), (255, 255, 255), 6)
    return img


class TestLaneController(unittest.TestCase):
    """Unit tests for metric BEV vision, dash chaining, Pure Pursuit, and safety guards."""

    def test_centered_dashes_steer_straight(self) -> None:
        ctrl = LaneController(VisionConfig())
        frame = _make_synthetic_fpv(dash_x_offset_px=0)
        res = ctrl.process_frame(frame, dt=0.033, draw_overlay=True)
        self.assertFalse(res.track_lost)
        self.assertAlmostEqual(res.wheel, 50.0, delta=6.0)
        self.assertGreater(res.speed, 50.0)
        self.assertEqual(res.overlay_frame.shape, frame.shape)

    def test_left_and_right_offset_steering(self) -> None:
        ctrl_l = LaneController(VisionConfig())
        res_l = ctrl_l.process_frame(_make_synthetic_fpv(dash_x_offset_px=-55), dt=0.033)

        ctrl_r = LaneController(VisionConfig())
        res_r = ctrl_r.process_frame(_make_synthetic_fpv(dash_x_offset_px=55), dt=0.033)

        self.assertFalse(res_l.track_lost)
        self.assertFalse(res_r.track_lost)
        self.assertLess(res_l.wheel, 50.0)
        self.assertGreater(res_r.wheel, 50.0)

    def test_blank_frame_triggers_recovery(self) -> None:
        ctrl = LaneController(VisionConfig())
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        res = ctrl.process_frame(blank, dt=0.033, draw_overlay=True)
        self.assertTrue(res.track_lost)
        self.assertEqual(res.confidence, 0.0)
        self.assertAlmostEqual(res.speed, ctrl.cfg.recovery_speed, places=2)

    def test_sharp_diagonal_triggers_feedforward(self) -> None:
        ctrl = LaneController(VisionConfig())
        # Steep right-slanted dashed line simulating an S-curve / hairpin entry
        frame = _make_synthetic_fpv(dash_x_offset_px=25, slope_px_per_y=0.95)
        res = ctrl.process_frame(frame, dt=0.033, draw_overlay=True)
        self.assertFalse(res.track_lost)
        self.assertGreater(res.wheel, 68.0)

    def test_dynamic_polarity_auto_detection(self) -> None:
        from src.realistic_sim import RealisticTrackEnvironment

        vcfg = VisionConfig.for_live_camera(use_calibration=False)
        for theme, expected_pol in (
            ("dark_realistic", "white_on_dark"),
            ("white_realistic", "black_on_white"),
            ("pink_realistic", "black_on_pink"),
        ):
            env = RealisticTrackEnvironment(theme=theme, direction="cw", live_vision_cfg=vcfg)
            fpv = env.render_fpv(*env.spawn_pose())
            ctrl = LaneController(vcfg)
            for _ in range(3):
                res = ctrl.process_frame(fpv, dt=0.04, draw_overlay=False)
            self.assertEqual(ctrl._detected_polarity, expected_pol, f"Theme {theme} polarity mismatch")
            self.assertFalse(res.track_lost, f"Theme {theme} lost track at spawn")
            self.assertAlmostEqual(res.wheel, 50.0, delta=12.0)

    def test_corner_exit_boost_blocked_when_blind(self) -> None:
        ctrl = LaneController(VisionConfig())
        # Blind apex (far_dy < 30 px): must NOT get Corner-Exit Boost even when far_dx == 0
        blind_spd = ctrl._compute_speed(wheel=10.0, curvature_a=0.0, far_dx=0.0, far_dy=15.0, fallback=False)
        # Clear straight exit (far_dy >= 30 px, low slope & curvature): MUST get boost
        exit_spd = ctrl._compute_speed(wheel=10.0, curvature_a=0.0, far_dx=4.0, far_dy=60.0, fallback=False)
        # Fallback mode: always clamped to min_speed
        fb_spd = ctrl._compute_speed(wheel=10.0, curvature_a=0.0, far_dx=0.0, far_dy=60.0, fallback=True)
        self.assertGreater(exit_spd, blind_spd + 10.0)
        self.assertEqual(fb_spd, ctrl.cfg.min_speed)

    def test_corridor_jump_deadlock_recovery(self) -> None:
        ctrl = LaneController(VisionConfig())
        bh, bw = ctrl.cfg.bev_height, ctrl.cfg.bev_width
        # Seed previous corridor centered at x=75 (left=15, right=135), half_width=55 -> jump thresh=74.25px
        ctrl._prev_corridor_center_x = 75.0
        ctrl._lane_half_width_ema = 55.0
        ctrl._smooth_left_poly = (0.0, 0.0, 15.0)
        ctrl._smooth_right_poly = (0.0, 0.0, 135.0)
        ctrl._last_left_y_span = (228.0, 20.0)
        ctrl._last_right_y_span = (228.0, 20.0)
        # Shifted corridor centered at x=155 (left=95, right=215): delta=+80px > 74.25px, no border swap (95 < 135-32)
        corridor = np.zeros((bh, bw), dtype=np.uint8)
        corridor[:, 95:215] = 255
        # Patience coast (3 frames) + first 2 jump strikes must keep old corridor center
        for _ in range(ctrl.cfg.edge_reacquire_patience + 2):
            ctrl._extract_corridor_edges(corridor, walls_mask=None)
            self.assertLess(ctrl._prev_corridor_center_x, 90.0)
        # 3rd consecutive same-direction jump breaks deadlock and accepts new center (~155)
        ctrl._extract_corridor_edges(corridor, walls_mask=None)
        self.assertGreater(ctrl._prev_corridor_center_x, 145.0)
        self.assertEqual(ctrl._corridor_jump_strikes, 0)

    def test_single_edge_raycast_cx_uses_half_width(self) -> None:
        ctrl = LaneController(VisionConfig())
        bh, bw = ctrl.cfg.bev_height, ctrl.cfg.bev_width
        ctrl._lane_half_width_ema = 68.0
        rows = np.linspace(int(bh * 0.95), int(bh * 0.10), 20, dtype=np.int32)
        walls = np.zeros((bh, bw), dtype=np.uint8)
        # Left border curves smoothly from x=60 at bottom (y=228) to x=190 at top (y=24)
        # Right border exists only near bottom (y >= 160) at x=200, then exits frame
        for y in range(bh):
            xl = int(round(60.0 + (228.0 - y) * 0.65))
            if 10 <= xl < bw - 10:
                walls[y, max(0, xl - 2):min(bw, xl + 3)] = 255
            if y >= 160:
                walls[y, 198:203] = 255
        left_pts, right_pts = ctrl._scan_continuous_edges(
            np.zeros((bh, bw), dtype=np.uint8), rows, use_prior=False, walls_mask=walls
        )
        # Left border must continue tracking well above y=160 even after right border stops
        self.assertGreater(len(left_pts), 12)
        self.assertLess(min(p[1] for p in left_pts), 90.0)

    def test_drive_transient_vs_sustained_oserror(self) -> None:
        from src.hardware.car_control import CarController
        from src.hardware.car_config import CarConfig

        class _FlakySocket:
            def __init__(self) -> None:
                self.fail = True
                self.sent: list[bytes] = []

            def sendto(self, data: bytes, addr: tuple[str, int]) -> int:
                if self.fail:
                    raise OSError("transient WiFi blip")
                self.sent.append(data)
                return len(data)

            def close(self) -> None:
                pass

        sock = _FlakySocket()
        cfg = CarConfig(emergency_stop_repeats=1, emergency_stop_interval_s=0.0)
        car = CarController(config=cfg, sock=sock)
        # 4 transient errors (< 5 threshold) must be swallowed without raising
        for _ in range(4):
            car.drive(20.0, 60.0)
        self.assertEqual(car._consecutive_send_errors, 4)
        # A single successful send resets the counter to 0
        sock.fail = False
        car.drive(20.0, 60.0)
        self.assertEqual(car._consecutive_send_errors, 0)
        # 5 consecutive errors must trigger safe stop and raise OSError
        sock.fail = True
        for _ in range(4):
            car.drive(20.0, 60.0)
        with self.assertRaises(OSError):
            car.drive(20.0, 60.0)
        st = car.get_state()
        self.assertEqual(st.throttle_pct, 0.0)
        self.assertEqual(st.steering_pct, 50.0)

    def test_horizontal_dashes_and_arch_closing_guards(self) -> None:
        from src.hardware.car_config import CarConfig
        from src.hardware.car_control import steering_pct_to_raw

        # 1. Hardware steering_trim_raw shifts neutral cleanly while clamping 0% and 100%
        cfg_trim = CarConfig(steering_raw_center=0x74, steering_trim_raw=-2)
        self.assertEqual(steering_pct_to_raw(50.0, cfg_trim), 0x72)
        self.assertEqual(steering_pct_to_raw(0.0, cfg_trim), 0x00)
        self.assertEqual(steering_pct_to_raw(100.0, cfg_trim), 0xFF)

        # 2. Directional horizontal dash chaining (no >90 deg fold-back) + y_span < 25 U-arch guard:
        # 3 near-horizontal dashes must chain monotonically without folding back, and process_frame
        # in an active right turn must steer RIGHT (not flip LEFT to -539px).
        live_cfg = VisionConfig.for_live_camera()
        ctrl = LaneController(live_cfg)
        ctrl._active_polarity = "black_on_white"
        ctrl._smooth_wheel = 90.0
        ctrl._last_valid_wheel = 90.0
        bh, bw = live_cfg.bev_height, live_cfg.bev_width
        half_bw = bw // 2
        bev_mask = np.zeros((bh, bw), dtype=np.uint8)
        corridor = np.full((bh, bw), 255, dtype=np.uint8)
        for dx_c, dy_c in ((half_bw - 125, bh - 22), (half_bw - 20, bh - 18), (half_bw + 80, bh - 20)):
            cv2.circle(bev_mask, (dx_c, dy_c), 5, 255, -1)
        chained = ctrl._chain_bev_dashes(bev_mask, corridor)
        self.assertEqual(len(chained), 2)  # starts at (half_bw-20), steps one direction, rejects fold-back!

        # 3. Arch-closing guard (xr - xl < 35 px): must NOT synthesize fake corridor center_pts
        ctrl_arch = LaneController(live_cfg)
        rows = np.linspace(int(bh * 0.95), int(bh * 0.10), 20, dtype=np.int32)
        left_pts = [(80.0 + (228.0 - float(y)) * 0.70, float(y)) for y in rows[:10]]
        right_pts = [(240.0 - (228.0 - float(y)) * 0.70, float(y)) for y in rows[:10]]
        ctrl_arch._smooth_left_poly = ctrl_arch._fit_edge_poly(left_pts, None)
        ctrl_arch._smooth_right_poly = ctrl_arch._fit_edge_poly(right_pts, None)
        ctrl_arch._last_left_y_span = (left_pts[0][1], left_pts[-1][1])
        ctrl_arch._last_right_y_span = (right_pts[0][1], right_pts[-1][1])
        centers, _, _, _ = ctrl_arch._build_edge_curves_and_centers(left_pts, right_pts, rows, bh)
        self.assertEqual(centers, [])

        # 4. Asymmetric turning radii: identical lateral offset commands milder % on tight right (0.125m) than wide left (0.180m)
        w_right = ctrl._compute_pure_pursuit_wheel(bw * 0.5 + 35.0, bh * 0.65)
        w_left = ctrl._compute_pure_pursuit_wheel(bw * 0.5 - 35.0, bh * 0.65)
        self.assertLess(w_right - 50.0, 50.0 - w_left)

    def test_black_on_pink_polarity_and_off_mat_track_lost(self) -> None:
        cfg = VisionConfig.for_live_camera()
        ctrl = LaneController(cfg)

        # 1. Synthetic pink mat (BGR=(155, 85, 175) -> Lab L~115, A~163, B~115) with black borders + dashes
        pink_frame = np.full((360, 640, 3), (155, 85, 175), dtype=np.uint8)
        # Draw perspective-converging black lane borders and centerline dashes in lower ROI
        cv2.line(pink_frame, (150, 359), (265, 200), (20, 20, 20), 6)
        cv2.line(pink_frame, (490, 359), (375, 200), (20, 20, 20), 6)
        for y0, y1 in ((345, 325), (305, 288), (272, 258), (244, 232)):
            cv2.line(pink_frame, (320, y0), (320, y1), (20, 20, 20), 5)

        res = None
        for _ in range(5):
            res = ctrl.process_frame(pink_frame, draw_overlay=False)
        self.assertIsNotNone(res)
        self.assertEqual(ctrl._active_polarity, "black_on_pink")
        self.assertEqual(ctrl._detected_polarity, "black_on_pink")
        self.assertFalse(res.track_lost)
        self.assertGreater(res.confidence, 0.4)
        self.assertGreater(res.wheel, 35.0)
        self.assertLess(res.wheel, 65.0)

        # 2. Driving off the pink mat onto a warm wood table (BGR=(65, 100, 138)) must NOT
        #    flip polarity to white_on_dark and MUST trigger TRACK LOST safely.
        wood_frame = np.full((360, 640, 3), (65, 100, 138), dtype=np.uint8)
        # Add mild wood grain variation so std(L) >= 4.0
        for x in range(0, 640, 16):
            cv2.line(wood_frame, (x, 0), (x, 359), (52, 85, 120), 3)

        for _ in range(20):
            res_off = ctrl.process_frame(wood_frame, draw_overlay=False)
        self.assertEqual(ctrl._detected_polarity, "black_on_pink")
        self.assertEqual(ctrl._active_polarity, "black_on_pink")
        self.assertTrue(res_off.track_lost)
        self.assertEqual(res_off.speed, cfg.recovery_speed)

    def test_calibration_loader_clamping_profiles_and_isolation(self) -> None:
        from src.hardware.calibration import (
            CalibrationProfile,
            apply_profile,
            list_profiles,
            load_calibration,
            save_calibration,
        )

        with tempfile.TemporaryDirectory(prefix="rc_cal_test_") as tmp:
            tmp_dir = Path(tmp)
            cal_path = tmp_dir / "car_calibration.json"
            prof_dir = tmp_dir / "car_profiles"

            # 1. Missing file -> clean defaults
            dflt = load_calibration(cal_path, enabled=True)
            self.assertEqual(dflt.source, "defaults")
            self.assertEqual(dflt.steering_trim_raw, -2)
            self.assertAlmostEqual(dflt.min_turn_radius_right_m, 0.125, places=4)
            self.assertAlmostEqual(dflt.min_turn_radius_left_m, 0.180, places=4)
            self.assertAlmostEqual(dflt.live_corner_floor, 14.8, places=2)

            # 2. Malformed JSON -> clean fallback to defaults
            cal_path.write_text("{not valid json", encoding="utf-8")
            bad = load_calibration(cal_path, enabled=True)
            self.assertEqual(bad.source, "defaults")

            # 3. Out-of-range values -> clamped to safe physical bounds
            cal_path.write_text(
                '{"profile_name": "extreme_car", "steering_trim_raw": 99, '
                '"min_turn_radius_right_m": 0.01, "min_turn_radius_left_m": 9.9, '
                '"live_corner_floor": 2.0, "use_custom_ipm": true, "ipm_top_cx_ratio": 0.99}',
                encoding="utf-8",
            )
            clamped = load_calibration(cal_path, enabled=True)
            self.assertEqual(clamped.profile_name, "extreme_car")
            self.assertEqual(clamped.steering_trim_raw, 20)
            self.assertAlmostEqual(clamped.min_turn_radius_right_m, 0.08, places=4)
            self.assertAlmostEqual(clamped.min_turn_radius_left_m, 0.50, places=4)
            self.assertAlmostEqual(clamped.live_corner_floor, 9.0, places=2)
            self.assertAlmostEqual(clamped.ipm_top_cx_ratio, 0.65, places=4)

            # 4. Save named profiles + list + apply switching
            p_a = CalibrationProfile(profile_name="car_a", steering_trim_raw=-4, live_corner_floor=12.0)
            p_b = CalibrationProfile(profile_name="car_b", steering_trim_raw=3, live_corner_floor=11.0)
            save_calibration(p_a, path=cal_path, save_named=True, profiles_dir=prof_dir)
            save_calibration(p_b, path=cal_path, save_named=True, profiles_dir=prof_dir)
            self.assertEqual(list_profiles(prof_dir), ["car_a", "car_b"])
            switched = apply_profile("car_a", active_path=cal_path, profiles_dir=prof_dir)
            self.assertEqual(switched.profile_name, "car_a")
            self.assertEqual(switched.steering_trim_raw, -4)
            self.assertEqual(switched.to_car_config().steering_trim_raw, -4)

            # 5. Test isolation: VisionConfig.for_live_camera() stays deterministic by default
            #    and only applies calibration when explicitly passed.
            v_default = VisionConfig.for_live_camera()
            self.assertAlmostEqual(v_default.min_turn_radius_right_m, 0.125, places=4)
            v_cal = VisionConfig.for_live_camera(calibration=clamped)
            self.assertAlmostEqual(v_cal.min_turn_radius_right_m, 0.08, places=4)
            self.assertAlmostEqual(v_cal.ipm_top_cx_ratio, 0.65, places=4)

    def test_two_speed_lateral_slip_preserves_kinematic_radii(self) -> None:
        from unittest.mock import patch
        import calibrate
        from src.hardware.calibration import CalibrationProfile, load_calibration, save_calibration

        # 1. Verify slip math & verdict bands (<10%, 10-15%, >15%)
        self.assertAlmostEqual(calibrate.compute_slip_pct(25.0, 27.0), 8.0, places=3)
        self.assertAlmostEqual(calibrate.compute_slip_pct(36.0, 40.5), 12.5, places=3)
        self.assertAlmostEqual(calibrate.compute_slip_pct(25.0, 30.0), 20.0, places=3)
        self.assertIn("Good grip", calibrate.format_slip_verdict("RIGHT", 8.0))
        self.assertIn("Mild understeer", calibrate.format_slip_verdict("LEFT", 12.5))
        self.assertIn("Significant slip", calibrate.format_slip_verdict("RIGHT", 20.0))

        # 2. Run Module 2 with fast slipped diameters (30cm / 40.5cm) -> must NOT overwrite slow radii (25cm / 36cm)
        answers = iter(["12.5", "", "25.0", "", "36.0", "y", "17.0", "", "30.0", "", "40.5"])
        with patch("builtins.input", side_effect=lambda _prompt="": next(answers)):
            updated = calibrate.run_module_2_radii(CalibrationProfile(profile_name="slip_car"), dry_run=True)

        self.assertAlmostEqual(updated.min_turn_radius_right_m, 0.125, places=4)
        self.assertAlmostEqual(updated.min_turn_radius_left_m, 0.180, places=4)
        self.assertAlmostEqual(updated.slip_right_pct, 20.0, places=2)
        self.assertAlmostEqual(updated.slip_left_pct, 12.5, places=2)
        self.assertAlmostEqual(updated.slip_test_throttle_pct, 17.0, places=2)

        # 3. JSON round-trip keeps metadata informational and Pure Pursuit radii strictly kinematic
        with tempfile.TemporaryDirectory(prefix="rc_slip_test_") as tmp:
            p = Path(tmp) / "car_calibration.json"
            save_calibration(updated, path=p, save_named=False)
            loaded = load_calibration(p, enabled=True)
            self.assertAlmostEqual(loaded.min_turn_radius_right_m, 0.125, places=4)
            self.assertAlmostEqual(loaded.min_turn_radius_left_m, 0.180, places=4)
            self.assertAlmostEqual(loaded.slip_right_pct, 20.0, places=2)
            self.assertAlmostEqual(loaded.slip_left_pct, 12.5, places=2)
            vcfg = VisionConfig.for_live_camera(calibration=loaded)
            self.assertAlmostEqual(vcfg.min_turn_radius_right_m, 0.125, places=4)
            self.assertAlmostEqual(vcfg.min_turn_radius_left_m, 0.180, places=4)

    def test_lowest_row_bumper_and_wall_fallback_hold_cap(self) -> None:
        cfg = VisionConfig.for_live_camera()
        ctrl = LaneController(cfg)
        bw, bh = cfg.bev_width, cfg.bev_height

        # 1. Virtual Bumper evaluates at lowest observed row in [0.85*bh, 0.96*bh] (no extrapolation)
        # Right border exits bottom at y=0.875*bh at x=bw/2+30 (30px from center -> inside 47px margin)
        ctrl._smooth_right_poly = (0.0, 0.0, bw * 0.5 + 30.0)
        ctrl._last_right_y_span = (0.875 * bh, 100.0)
        bmp_active = ctrl._compute_virtual_bumper_offset(bw, bh, edge_conf=0.8)
        self.assertLess(bmp_active, -1.0)  # pushes left away from right border

        # Border only seen high up (obs_bot = 150 < 0.85*bh = 204) -> must NOT extrapolate downward
        ctrl._last_right_y_span = (150.0, 80.0)
        bmp_high = ctrl._compute_virtual_bumper_offset(bw, bh, edge_conf=0.8)
        self.assertEqual(bmp_high, 0.0)

        # 2. Wall-fallback turn hold: sharp turn (88%) holds for at most 9 frames, then releases;
        #    off-mat wood table still triggers TRACK LOST immediately.
        ctrl2 = LaneController(cfg)
        ctrl2._detected_polarity = "black_on_pink"
        ctrl2._active_polarity = "black_on_pink"
        ctrl2._last_valid_wheel = 88.0
        ctrl2._smooth_wheel = 88.0

        # Narrow pink horizontal strip at bottom with NO dashes and NO borders -> conf=0.25 fallback
        strip_frame = np.full((360, 640, 3), (65, 100, 138), dtype=np.uint8)
        strip_frame[275:355, 80:560] = (155, 85, 175)

        wheels_hold = []
        max_h = cfg.wall_hold_max_frames
        for idx in range(max_h + 3):
            r = ctrl2.process_frame(strip_frame, draw_overlay=False)
            if idx < max_h:
                self.assertFalse(r.track_lost)
            else:
                # After max_hold (20f = 0.80s) expires without track re-acquisition -> explicit TRACK LOST (speed=0.0)
                self.assertTrue(r.track_lost)
                self.assertEqual(r.speed, 0.0)
            wheels_hold.append(r.wheel)
        # During the 9-frame hold window, wheel stays right (>= 75%)
        self.assertGreater(wheels_hold[5], 75.0)

        # Driving off the pink mat onto wood table -> immediate TRACK LOST
        wood_frame = np.full((360, 640, 3), (65, 100, 138), dtype=np.uint8)
        for x in range(0, 640, 16):
            cv2.line(wood_frame, (x, 0), (x, 359), (52, 85, 120), 3)
        r_off = ctrl2.process_frame(wood_frame, draw_overlay=False)
        self.assertTrue(r_off.track_lost)

        # 3. Wall-fallback hold also triggers when 1 stray dash remains (d<=1, conf=0.25),
        #    and single-border lock (conf=0.45) updates _last_valid_wheel while conf=0.25 does not.
        ctrl3 = LaneController(cfg)
        ctrl3._detected_polarity = "black_on_pink"
        ctrl3._active_polarity = "black_on_pink"
        ctrl3._last_valid_wheel = 88.0
        ctrl3._smooth_wheel = 88.0

        # Add 1 stray black dash on the pink strip (d=1, no borders -> still conf=0.25 fallback)
        strip_with_1dash = strip_frame.copy()
        cv2.line(strip_with_1dash, (460, 322), (492, 316), (20, 20, 20), 5)
        r_d1 = ctrl3.process_frame(strip_with_1dash, draw_overlay=False)
        self.assertFalse(r_d1.track_lost)
        self.assertAlmostEqual(r_d1.confidence, 0.25, places=2)
        self.assertEqual(ctrl3._wall_fallback_hold_frames, 1)
        self.assertGreater(r_d1.wheel, 75.0)
        # Fallback frame (conf=0.25) must NOT overwrite _last_valid_wheel
        self.assertAlmostEqual(ctrl3._last_valid_wheel, 88.0, places=2)

        # 4. Near-horizontal <=3-dash guard (14 < y_span < 24 px): verify 2 nearly-horizontal
        #    dashes in a right turn hold decisive right target instead of fitting an unstable slope.
        ctrl4 = LaneController(cfg)
        ctrl4._detected_polarity = "black_on_pink"
        ctrl4._active_polarity = "black_on_pink"
        ctrl4._smooth_wheel = 82.0
        ctrl4._last_valid_wheel = 82.0
        # Two right-side dashes with ~18 px BEV y_span (between 14 and 24 px)
        horiz_frame = np.full((360, 640, 3), (155, 85, 175), dtype=np.uint8)
        cv2.line(horiz_frame, (410, 316), (435, 312), (20, 20, 20), 5)
        cv2.line(horiz_frame, (495, 304), (520, 300), (20, 20, 20), 5)
        r_h = ctrl4.process_frame(horiz_frame, draw_overlay=False)
        self.assertFalse(r_h.track_lost)
        self.assertGreater(r_h.wheel, 60.0)
        # Valid lock (conf >= 0.45) updates _last_valid_wheel
        self.assertGreaterEqual(r_h.confidence, 0.45)
        self.assertNotAlmostEqual(ctrl4._last_valid_wheel, 82.0, places=2)

    def test_pure_pursuit_includes_wheelbase_and_blind_spot_in_ld(self) -> None:
        from dataclasses import replace

        cfg_live = VisionConfig.for_live_camera()
        self.assertAlmostEqual(cfg_live.wheelbase_m, 0.040, places=4)
        self.assertAlmostEqual(cfg_live.ipm_bot_y_ratio, 0.96, places=4)
        self.assertAlmostEqual(cfg_live.camera_blind_spot_m, 0.0755, places=4)
        self.assertEqual(cfg_live.bev_width, 400)
        self.assertEqual(cfg_live.bev_height, 251)
        # Reference y_bot=0.90 still maps to exact tape-measured 0.088 m blind spot
        cfg_ref = VisionConfig.for_live_camera(ipm_bot_y_ratio=0.90, bev_fov_scale=1.0)
        self.assertAlmostEqual(cfg_ref.camera_blind_spot_m, 0.088, places=4)

        ctrl_true = LaneController(cfg_live)
        # Old underestimated 0.06m offset (wheelbase=0, blind_spot=0.06) inflates 1/L_d^2
        ctrl_short = LaneController(replace(cfg_live, wheelbase_m=0.0, camera_blind_spot_m=0.060))
        bw, bh = cfg_live.bev_width, cfg_live.bev_height
        tx = bw * 0.5 + 45.0
        ty = bh * 0.65
        w_true = ctrl_true._compute_pure_pursuit_wheel(tx, ty)
        w_short = ctrl_short._compute_pure_pursuit_wheel(tx, ty)
        # True 0.128m rear-axle offset yields a milder, physically accurate steering angle than 0.060m
        self.assertGreater(w_true, 50.0)
        self.assertLess(w_true, w_short - 5.0)

    def test_c1_progressive_steering_curve_and_hold_hysteresis(self) -> None:
        from dataclasses import replace

        cfg_lin = replace(VisionConfig.for_live_camera(), progressive_steer_alpha=0.0)
        cfg_prog = replace(VisionConfig.for_live_camera(), progressive_steer_alpha=3.0)
        ctrl_lin = LaneController(cfg_lin)
        ctrl_prog = LaneController(cfg_prog)
        bw, bh = cfg_prog.bev_width, cfg_prog.bev_height

        # 1. Below |steer_norm| <= 0.50 (25%..75%): 100% identical to linear Pure Pursuit
        for dx_px in (-30.0, -15.0, 0.0, 15.0, 30.0):
            w_l = ctrl_lin._compute_pure_pursuit_wheel(bw * 0.5 + dx_px, bh * 0.65)
            w_p = ctrl_prog._compute_pure_pursuit_wheel(bw * 0.5 + dx_px, bh * 0.65)
            self.assertAlmostEqual(w_l, w_p, places=5)

        # 2. C1 continuity at the |steer_norm| = 0.50 knee (no kink / slope jump) & reaches full lock
        #    Check finite-difference slopes just below and just above the knee
        y_chk = bh * 0.78
        # Find dx where linear steer is right near 75% (steer_norm ~ 0.50)
        dx_grid = np.linspace(0.0, 180.0, 361)
        w_lin_vals = [ctrl_lin._compute_pure_pursuit_wheel(bw * 0.5 + d, y_chk) for d in dx_grid]
        w_prog_vals = [ctrl_prog._compute_pure_pursuit_wheel(bw * 0.5 + d, y_chk) for d in dx_grid]
        knee_idx = min(range(len(w_lin_vals)), key=lambda idx: abs(w_lin_vals[idx] - 75.0))
        slope_below = w_prog_vals[knee_idx] - w_prog_vals[knee_idx - 1]
        slope_above = w_prog_vals[knee_idx + 1] - w_prog_vals[knee_idx]
        self.assertLess(abs(slope_above - slope_below), 0.15)
        # Sharp curve reaches 100% full right lock (and strictly exceeds linear above knee)
        self.assertGreater(w_prog_vals[-1], w_lin_vals[-1])
        self.assertAlmostEqual(w_prog_vals[-1], 100.0, places=2)
        # Symmetric left side reaches 0% full left lock
        self.assertAlmostEqual(
            ctrl_prog._compute_pure_pursuit_wheel(bw * 0.5 - 180.0, y_chk), 0.0, places=2
        )

        # 3. Hold hysteresis: once in wall-fallback hold (conf=0.25), weak single-border/1-dash
        #    frames must NOT break hold, reset the 9-frame cap, overwrite _last_valid_wheel,
        #    or fire Virtual Bumper against the turn; off-mat wood still triggers TRACK LOST.
        ctrl_h = LaneController(cfg_prog)
        ctrl_h._detected_polarity = "black_on_pink"
        ctrl_h._active_polarity = "black_on_pink"
        ctrl_h._last_valid_wheel = 92.0
        ctrl_h._smooth_wheel = 92.0

        # Frame 1: pure pink strip (conf=0.25) enters wall-fallback hold (h=1)
        strip = np.full((360, 640, 3), (65, 100, 138), dtype=np.uint8)
        strip[275:355, 80:560] = (155, 85, 175)
        r1 = ctrl_h.process_frame(strip, draw_overlay=False)
        self.assertFalse(r1.track_lost)
        self.assertEqual(ctrl_h._wall_fallback_hold_frames, 1)
        self.assertEqual(ctrl_h._last_bumper_offset, 0.0)

        # Frames 2..60: weak single right border (L=0, R=16) holds cleanly without breaking cap
        weak_right = strip.copy()
        cv2.line(weak_right, (450, 355), (410, 275), (20, 20, 20), 6)
        max_h = cfg_prog.wall_hold_border_max_frames
        for step in range(2, max_h + 1):
            rk = ctrl_h.process_frame(weak_right, draw_overlay=False)
            self.assertFalse(rk.track_lost)
            self.assertEqual(ctrl_h._wall_fallback_hold_frames, step)
            self.assertEqual(ctrl_h._last_bumper_offset, 0.0)
            self.assertAlmostEqual(ctrl_h._last_valid_wheel, 92.0, places=2)
            self.assertGreater(rk.wheel, 80.0)

        # Frame 61: clear-border cap exhausted without real track lock -> explicit TRACK LOST (speed=0.0)
        r_exp = ctrl_h.process_frame(weak_right, draw_overlay=False)
        self.assertTrue(r_exp.track_lost)
        self.assertEqual(r_exp.speed, 0.0)

        # Re-enter hold and verify off-mat wood triggers TRACK LOST immediately (overrides hold)
        ctrl_h._wall_fallback_hold_frames = 3
        wood = np.full((360, 640, 3), (65, 100, 138), dtype=np.uint8)
        for x in range(0, 640, 16):
            cv2.line(wood, (x, 0), (x, 359), (52, 85, 120), 3)
        r_lost = ctrl_h.process_frame(wood, draw_overlay=False)
        self.assertTrue(r_lost.track_lost)
        self.assertEqual(ctrl_h._wall_fallback_hold_frames, 4)

    def test_horizontal_tangent_projection_and_multi_dash_jump_bypass(self) -> None:
        cfg = VisionConfig.for_live_camera()
        ctrl = LaneController(cfg)
        ctrl._detected_polarity = "black_on_pink"
        ctrl._active_polarity = "black_on_pink"
        ctrl._smooth_wheel = 75.0
        ctrl._last_valid_wheel = 75.0

        # 1. Real horizontal progression (|dx| >= 12 px, y_span < 24 px) projects along tangent -> strong right steer
        horiz_real = np.full((360, 640, 3), (155, 85, 175), dtype=np.uint8)
        cv2.line(horiz_real, (380, 318), (408, 314), (20, 20, 20), 5)
        cv2.line(horiz_real, (470, 310), (500, 306), (20, 20, 20), 5)
        r_real = ctrl.process_frame(horiz_real, draw_overlay=False)
        self.assertGreater(r_real.wheel, 72.0)

        # 2. Noise guard: y_span < 24 px AND |dx| < 12 px (two nearly-vertical jitter dots near center)
        #    must NOT spike steering via tangent projection.
        ctrl_ng = LaneController(cfg)
        ctrl_ng._detected_polarity = "black_on_pink"
        ctrl_ng._active_polarity = "black_on_pink"
        horiz_jitter = np.full((360, 640, 3), (155, 85, 175), dtype=np.uint8)
        cv2.line(horiz_jitter, (318, 316), (322, 310), (20, 20, 20), 5)
        cv2.line(horiz_jitter, (321, 302), (325, 296), (20, 20, 20), 5)
        r_ng = ctrl_ng.process_frame(horiz_jitter, draw_overlay=False)
        self.assertGreater(r_ng.wheel, 40.0)
        self.assertLess(r_ng.wheel, 60.0)

        # 3. _target_jump_strikes immediate release when dash_count >= 3 & conf >= 0.75:
        #    prime _smooth_target_x on far left (25 px), then feed 3+ dashes curving right -> must flip immediately.
        ctrl_flip = LaneController(cfg)
        ctrl_flip._detected_polarity = "black_on_pink"
        ctrl_flip._active_polarity = "black_on_pink"
        ctrl_flip._smooth_target_x = 25.0
        ctrl_flip._smooth_wheel = 15.0
        right_3dash = np.full((360, 640, 3), (155, 85, 175), dtype=np.uint8)
        cv2.line(right_3dash, (340, 322), (365, 305), (20, 20, 20), 5)
        cv2.line(right_3dash, (410, 286), (440, 272), (20, 20, 20), 5)
        cv2.line(right_3dash, (490, 256), (520, 246), (20, 20, 20), 5)
        r_flip = ctrl_flip.process_frame(right_3dash, draw_overlay=False)
        self.assertGreater(ctrl_flip._smooth_target_x, cfg.bev_width * 0.5)
        # Slews maximally toward right (+22% step limit from 15.0 -> 37.0) on the very first frame
        self.assertGreater(r_flip.wheel, 30.0)
        self.assertGreater(ctrl_flip._last_valid_wheel, 54.0)

    def test_live_white_polarity_lock_and_hold_expiry_recovery(self) -> None:
        cfg = VisionConfig.for_live_camera()
        self.assertTrue(cfg.lock_white_polarity)
        ctrl = LaneController(cfg)

        # 1. Lock onto white paper (black_on_white) with black borders & dashes
        white_frame = np.full((360, 640, 3), (235, 235, 235), dtype=np.uint8)
        cv2.line(white_frame, (150, 359), (265, 200), (20, 20, 20), 6)
        cv2.line(white_frame, (490, 359), (375, 200), (20, 20, 20), 6)
        for y0, y1 in ((345, 325), (305, 288), (272, 258), (244, 232)):
            cv2.line(white_frame, (320, y0), (320, y1), (20, 20, 20), 5)

        for _ in range(5):
            r_w = ctrl.process_frame(white_frame, draw_overlay=False)
        self.assertEqual(ctrl._detected_polarity, "black_on_white")
        self.assertEqual(ctrl._active_polarity, "black_on_white")
        self.assertFalse(r_w.track_lost)

        # 2. Drive off white paper onto darker gray lab floor -> must NEVER flip to white_on_dark
        gray_floor = np.full((360, 640, 3), (85, 88, 90), dtype=np.uint8)
        for x in range(0, 640, 20):
            cv2.line(gray_floor, (x, 0), (x, 359), (70, 72, 74), 2)
        for _ in range(20):
            ctrl.process_frame(gray_floor, draw_overlay=False)
        self.assertEqual(ctrl._detected_polarity, "black_on_white")
        self.assertEqual(ctrl._active_polarity, "black_on_white")

        # 3. Hold expiry into TRACK LOST (speed=0.0) recovers cleanly when real track returns
        ctrl._last_valid_wheel = 90.0
        ctrl._smooth_wheel = 90.0
        ctrl._wall_fallback_hold_frames = cfg.wall_hold_max_frames
        r_exp = ctrl.process_frame(gray_floor, draw_overlay=False)
        self.assertTrue(r_exp.track_lost)
        self.assertEqual(r_exp.speed, 0.0)
        r_rec = ctrl.process_frame(white_frame, draw_overlay=False)
        self.assertFalse(r_rec.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 0)
        self.assertGreater(r_rec.speed, 0.0)

    def test_asymmetric_lookahead_smoothing_and_live_track_lost_zero_speed(self) -> None:
        cfg = VisionConfig.for_live_camera()
        self.assertEqual(cfg.recovery_speed, 0.0)
        ctrl = LaneController(cfg)

        # 1. Fast attack when shrinking lookahead into a sharp turn (from straight 0.60 -> 0.25)
        ctrl._smooth_la_ratio = cfg.straight_lookahead_ratio  # 0.60
        la_after_1 = ctrl._compute_lookahead_ratio(curvature_a=0.01, using_fallback=True, far_dx=60.0)
        # With alpha_down=0.80: 0.80*0.25 + 0.20*0.60 = 0.32 -> drops > 75% of the gap in 1 frame
        self.assertLess(la_after_1, 0.35)

        # 2. Slow release when expanding lookahead back onto a straight (from 0.25 -> 0.60)
        ctrl._smooth_la_ratio = cfg.sharp_turn_lookahead_ratio  # 0.25
        la_expand_1 = ctrl._compute_lookahead_ratio(curvature_a=0.0, using_fallback=False, far_dx=0.0)
        # With alpha_up=0.22: 0.22*0.60 + 0.78*0.25 = 0.327 -> expands slowly (< 30% of gap in 1 frame)
        self.assertLess(la_expand_1, 0.36)
        self.assertGreater(la_expand_1, 0.28)

        # 3. Every TRACK LOST path in live mode outputs speed == 0.0 (blank frame, off-mat, Hold expiry)
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        r_blank = ctrl.process_frame(blank, draw_overlay=False)
        self.assertTrue(r_blank.track_lost)
        self.assertEqual(r_blank.speed, 0.0)


class TestRealisticSimulator(unittest.TestCase):
    """Unit tests for Realistic Sim-to-Real mode (latency, asymmetric kinematics, Virtual A4, tracks)."""

    def test_latency_fifo_exact_5_frames_at_25fps(self) -> None:
        from src.realistic_sim import LatencyQueue

        q: LatencyQueue[int] = LatencyQueue(delay_frames=5)  # 200ms @ 25 FPS
        # First 5 pushes must buffer and return None
        for i in range(5):
            self.assertIsNone(q.push_pop(i))
        # 6th push returns item 0, 7th returns item 1, etc.
        self.assertEqual(q.push_pop(5), 0)
        self.assertEqual(q.push_pop(6), 1)
        self.assertEqual(q.push_pop(7), 2)

        # 0-frame queue is immediate pass-through
        q0: LatencyQueue[int] = LatencyQueue(delay_frames=0)
        self.assertEqual(q0.push_pop(99), 99)

    def test_asymmetric_kinematics_and_servo_slew_rate(self) -> None:
        import math
        from src.realistic_sim import RealisticVehicle, RealisticVehicleConfig

        cfg = RealisticVehicleConfig(
            wheelbase_m=0.040,
            min_turn_radius_right_m=0.125,
            min_turn_radius_left_m=0.180,
            lock_to_lock_s=0.20,
        )
        # 1. Servo slew rate: a single 40ms step from center cannot jump straight to full right lock
        car_slew = RealisticVehicle(config=cfg)
        car_slew.update(wheel_pct=100.0, throttle_pct=16.0, dt=0.04)
        self.assertGreater(car_slew.delta_rad, 0.0)
        self.assertLess(car_slew.delta_rad, car_slew._max_delta_right)

        # 2. Steady-state asymmetric turning radii: full right (~0.125m) turns tighter than full left (~0.180m)
        car_r = RealisticVehicle(config=cfg)
        car_l = RealisticVehicle(config=cfg)
        for _ in range(15):  # settle servo & speed
            car_r.update(100.0, 16.0, 0.04)
            car_l.update(0.0, 16.0, 0.04)
        r_meas_right = car_r.cfg.wheelbase_m / abs(math.tan(car_r.delta_rad))
        r_meas_left = car_l.cfg.wheelbase_m / abs(math.tan(car_l.delta_rad))
        self.assertAlmostEqual(r_meas_right, 0.125, places=3)
        self.assertAlmostEqual(r_meas_left, 0.180, places=3)

    def test_virtual_a4_ipm_bev_scale_within_5_percent(self) -> None:
        from src.realistic_sim import RealisticTrackEnvironment

        vcfg = VisionConfig.for_live_camera(use_calibration=False)
        env = RealisticTrackEnvironment(theme="pink_realistic", live_vision_cfg=vcfg)
        a4_fpv = env.render_virtual_a4_frame()
        ctrl = LaneController(vcfg)
        bev = cv2.warpPerspective(a4_fpv, ctrl._M, (vcfg.bev_width, vcfg.bev_height))
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)

        # Measure A4 width across multiple BEV rows -> must be parallel & match 0.210m / bev_px_to_meters (<5% err)
        expected_w_px = 0.210 / vcfg.bev_px_to_meters
        widths = []
        for y in (40, 100, 160, 210):
            xs = np.where(gray[y, :] > 180)[0]
            self.assertGreater(len(xs), 50)
            widths.append(float(xs[-1] - xs[0]))
        for w_meas in widths:
            rel_err = abs(w_meas - expected_w_px) / expected_w_px
            self.assertLess(rel_err, 0.05)
        # Parallelism: top vs bottom width difference < 3%
        self.assertLess(abs(widths[0] - widths[-1]) / expected_w_px, 0.03)

    def test_expanded_live_bev_virtual_a4_scale_invariance(self) -> None:
        """Scaling top_hw, bot_hw, bev_width, and margin together preserves exact A4 scale."""
        from src.realistic_sim import RealisticTrackEnvironment

        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw", glare=False)
        a4_fpv = env.render_virtual_a4_frame()
        base_m = None
        for k in (1.00, 1.25, 1.35, 1.45):
            vcfg = VisionConfig.for_live_camera(use_calibration=False, bev_fov_scale=k)
            ctrl = LaneController(vcfg)
            bev = cv2.warpPerspective(a4_fpv, ctrl._M, (vcfg.bev_width, vcfg.bev_height))
            gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
            expected_w_px = 0.210 / vcfg.bev_px_to_meters
            widths = []
            for y in (40, 100, 160, 210):
                xs = np.where(gray[y, :] > 180)[0]
                self.assertGreater(len(xs), 50)
                widths.append(float(xs[-1] - xs[0]))
            med_m = float(np.median(widths)) * vcfg.bev_px_to_meters
            self.assertLess(abs(med_m - 0.210) / 0.210, 0.05)
            self.assertLess(abs(widths[0] - widths[-1]) / expected_w_px, 0.03)
            if base_m is None:
                base_m = med_m
            else:
                self.assertAlmostEqual(med_m, base_m, delta=0.002)

    def test_expanded_live_bev_ignores_out_of_fov_black_triangles(self) -> None:
        """Out-of-FOV black triangles at k=1.45 must produce zero fake dashes or borders."""
        vcfg = VisionConfig.for_live_camera(use_calibration=False, bev_fov_scale=1.45)
        ctrl = LaneController(vcfg)
        invalid_mask = ctrl._bev_valid_mask == 0
        # Confirm significant out-of-FOV triangles actually exist at k=1.45 (>15% of BEV)
        self.assertGreater(float(np.mean(invalid_mask)), 0.15)

        # 1. Uniform bright pink surface (BGR ~ (185, 155, 225) -> Lab A >= 150, A-B >= 20)
        # 2. Uniform bright white surface (BGR ~ (225, 225, 225))
        for polarity, bgr in (
            ("black_on_pink", (185, 155, 225)),
            ("black_on_white", (225, 225, 225)),
        ):
            ctrl.reset()
            ctrl.cfg.track_polarity = polarity
            frame = np.full((360, 640, 3), bgr, dtype=np.uint8)
            # Gentle smooth illumination gradient so std(L) >= 4.0 runs full blackhat + walls
            grad = np.linspace(-18, 18, 640, dtype=np.int16).reshape(1, 640, 1)
            frame = np.clip(frame.astype(np.int16) + grad, 0, 255).astype(np.uint8)

            bev = cv2.warpPerspective(
                frame, ctrl._M, (vcfg.bev_width, vcfg.bev_height), flags=cv2.INTER_LINEAR
            )
            bev_lab = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)
            dash_mask, corridor, corridor_raw, walls = ctrl._lab_masks(bev_lab)

            # Zero leakage outside valid FOV in any mask
            self.assertEqual(int(np.count_nonzero(dash_mask[invalid_mask])), 0)
            self.assertEqual(int(np.count_nonzero(corridor[invalid_mask])), 0)
            self.assertEqual(int(np.count_nonzero(corridor_raw[invalid_mask])), 0)
            self.assertIsNotNone(walls)
            self.assertEqual(int(np.count_nonzero(walls[invalid_mask])), 0)
            # Zero phantom blackhat strokes along the diagonal FOV boundary
            self.assertEqual(int(np.count_nonzero(dash_mask)), 0)
            self.assertEqual(int(np.count_nonzero(walls)), 0)

    def test_ybot96_and_k125_virtual_a4_invariance(self) -> None:
        """Default live profile (y_bot=0.96, k=1.25, 400x251) preserves A4 scale & parallelism."""
        from src.realistic_sim import RealisticTrackEnvironment

        vcfg = VisionConfig.for_live_camera(use_calibration=False)
        self.assertAlmostEqual(vcfg.ipm_bot_y_ratio, 0.96, places=4)
        self.assertEqual((vcfg.bev_width, vcfg.bev_height), (400, 251))
        self.assertAlmostEqual(vcfg.camera_blind_spot_m, 0.0755, places=4)

        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw", glare=False, live_vision_cfg=vcfg)
        a4_fpv = env.render_virtual_a4_frame()
        ctrl = LaneController(vcfg)
        bev = cv2.warpPerspective(a4_fpv, ctrl._M, (vcfg.bev_width, vcfg.bev_height))
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        expected_w_px = 0.210 / vcfg.bev_px_to_meters
        widths = []
        for y in (40, 100, 160, 210):
            xs = np.where(gray[y, :] > 180)[0]
            self.assertGreater(len(xs), 50)
            widths.append(float(xs[-1] - xs[0]))
        for w_meas in widths:
            self.assertLess(abs(w_meas - expected_w_px) / expected_w_px, 0.05)
        self.assertLess(abs(widths[0] - widths[-1]) / expected_w_px, 0.03)

    def test_sharp_turn_single_wall_hold_and_9_frame_expiry(self) -> None:
        """Coming from a sharp turn (|lastW-50|>=25%), d<=1 + single border enters Hold & expires at 9."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._detected_polarity = "black_on_pink"
        ctrl._active_polarity = "black_on_pink"
        ctrl._last_valid_wheel = 88.0
        ctrl._smooth_wheel = 88.0
        ctrl._wall_fallback_hold_frames = 0

        # Pink frame with ONLY a single left border line (no right border, d=0 dashes)
        single_wall_frame = np.full((360, 640, 3), (155, 85, 175), dtype=np.uint8)
        cv2.line(single_wall_frame, (120, 345), (210, 225), (15, 15, 15), 8)

        # Frames 1..40: clear single border on mat enters Hold (hold=1..40), preserves right turn >75%,
        # suppresses Virtual Bumper, and does NOT overwrite _last_valid_wheel.
        max_h = cfg.wall_hold_border_max_frames
        self.assertEqual(cfg.wall_hold_max_frames, 20)
        self.assertEqual(max_h, 40)
        self.assertEqual(cfg.wall_hold_min_walls_px, 800)
        for step in range(1, max_h + 1):
            r = ctrl.process_frame(single_wall_frame, draw_overlay=False)
            self.assertFalse(r.track_lost, f"Unexpected track_lost at hold step {step}")
            self.assertEqual(ctrl._wall_fallback_hold_frames, step)
            self.assertGreater(r.wheel, 75.0)
            self.assertAlmostEqual(ctrl._last_valid_wheel, 88.0, places=2)
            self.assertAlmostEqual(ctrl._last_bumper_offset, 0.0, places=4)

        # Frame 41 (after 40-frame clear-border cap): expires into explicit TRACK LOST with speed = 0.0
        r_exp = ctrl.process_frame(single_wall_frame, draw_overlay=False)
        self.assertTrue(r_exp.track_lost)
        self.assertEqual(r_exp.speed, 0.0)

    def test_horizontal_wall_hold_40f_vs_off_surface_frame1_stop(self) -> None:
        """Horizontal U-wall (edge_center_pts<2, walls_px>=800) holds 40f on-surface, stops frame-1 off-surface."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._detected_polarity = "black_on_pink"
        ctrl._active_polarity = "black_on_pink"
        ctrl._last_valid_wheel = 94.0
        ctrl._smooth_wheel = 94.0

        # Pink U-turn lane (with wood floor beyond mat edge) + thick horizontal black blocking wall
        # (edge_center_pts < 2 because horizontal arch, walls_px >= 800 on pink surface)
        horiz_wall = np.full((360, 640, 3), (65, 100, 138), dtype=np.uint8)
        horiz_wall[220:360, 140:560] = (155, 85, 175)
        cv2.line(horiz_wall, (140, 275), (560, 275), (15, 15, 15), 6)

        for step in range(1, 41):
            r = ctrl.process_frame(horiz_wall, draw_overlay=False)
            self.assertFalse(r.track_lost, f"False TRACK LOST at horizontal-wall hold step {step}")
            self.assertEqual(ctrl._wall_fallback_hold_frames, step)
            self.assertGreater(r.wheel, 80.0)
        # Frame 41: 40-frame cap expires cleanly into TRACK LOST (speed = 0.0)
        r_41 = ctrl.process_frame(horiz_wall, draw_overlay=False)
        self.assertTrue(r_41.track_lost)
        self.assertEqual(r_41.speed, 0.0)

        # Off-surface wood table with thick black lines -> immediate frame-1 TRACK LOST (never waits for Hold)
        ctrl._wall_fallback_hold_frames = 5
        wood_with_wall = np.full((360, 640, 3), (65, 100, 138), dtype=np.uint8)
        cv2.line(wood_with_wall, (0, 275), (639, 275), (15, 15, 15), 14)
        r_off = ctrl.process_frame(wood_with_wall, draw_overlay=False)
        self.assertTrue(r_off.track_lost)
        self.assertEqual(r_off.speed, 0.0)

    def test_glare_crack_closing_keeps_border_and_preserves_real_dashes(self) -> None:
        """A 5px glare gap in a border stays in walls (0 fake dashes) while 25px-apart dashes stay in dash_mask."""
        vcfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(vcfg)
        ctrl._detected_polarity = "black_on_pink"
        ctrl._active_polarity = "black_on_pink"

        bh, bw = vcfg.bev_height, vcfg.bev_width
        bev = np.full((bh, bw, 3), (155, 85, 175), dtype=np.uint8)
        # Continuous left border at x=100 split by a 5px white glare gap (y=128..132)
        # into two <=40px segments (each individually < bw_max_dash_dim=46)
        cv2.line(bev, (100, 92), (100, 127), (15, 15, 15), 4)
        cv2.line(bev, (100, 133), (100, 168), (15, 15, 15), 4)
        # Two real centerline dashes 25px apart at x=200
        cv2.line(bev, (200, 110), (200, 126), (15, 15, 15), 4)
        cv2.line(bev, (200, 152), (200, 168), (15, 15, 15), 4)

        bev_lab = cv2.cvtColor(bev, cv2.COLOR_BGR2LAB)
        dash_mask, _, _, walls = ctrl._lab_masks(bev_lab)
        self.assertIsNotNone(walls)
        # Both halves of the glare-split border must be classified as walls with ZERO fake dashes near x=100
        self.assertGreater(int(np.count_nonzero(walls[90:170, 92:108])), 150)
        self.assertEqual(int(np.count_nonzero(dash_mask[90:170, 92:108])), 0)
        # Both real centerline dashes at x=200 must remain intact in dash_mask
        self.assertGreater(int(np.count_nonzero(dash_mask[105:130, 192:208])), 20)
        self.assertGreater(int(np.count_nonzero(dash_mask[148:172, 192:208])), 20)

    def test_horizontal_dash_pair_never_chains_backward(self) -> None:
        """Exact run27 f=585 horizontal pair (138,238) & (156,232) chains forward-right, never backward-left."""
        vcfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(vcfg)
        ctrl._active_polarity = "black_on_pink"
        bh, bw = vcfg.bev_height, vcfg.bev_width
        dash_m = np.zeros((bh, bw), dtype=np.uint8)
        corr_m = np.full((bh, bw), 255, dtype=np.uint8)
        cv2.circle(dash_m, (138, 238), 5, 255, -1)
        cv2.circle(dash_m, (156, 232), 5, 255, -1)
        chained = ctrl._chain_bev_dashes(dash_m, corr_m)
        self.assertEqual(len(chained), 2)
        # Starts at closer dash (138, 238) and steps forward-right to (156, 232)
        self.assertLess(chained[0][0], chained[1][0])
        self.assertGreater(chained[0][1], chained[1][1])

    def test_minor_audit_safety_guards(self) -> None:
        """Verify non-behavioral guards added in overnight audit: None frame, NaN/Inf calibration, VideoStream dims."""
        from src.hardware.calibration import CalibrationProfile, validate_profile
        from src.hardware.video_stream import VideoStream

        # 1. Empty / None frame returns safe track_lost=True without crashing
        ctrl = LaneController(VisionConfig.for_live_camera(use_calibration=False))
        r_empty = ctrl.process_frame(np.zeros((0, 0, 3), dtype=np.uint8), draw_overlay=False)
        self.assertTrue(r_empty.track_lost)
        self.assertEqual(r_empty.speed, 0.0)

        # 2. _project_bev_to_orig ignores non-finite horizon projections safely
        pts = ctrl._project_bev_to_orig([(float("nan"), 10.0), (200.0, 120.0)], 640, 360)
        self.assertEqual(len(pts), 1)

        # 3. Calibration loader rejects NaN/Inf cleanly instead of bypassing clamp or raising OverflowError
        bad = CalibrationProfile(
            steering_trim_raw=float("inf"),  # type: ignore[arg-type]
            live_corner_floor=float("nan"),
            slip_right_pct=float("nan"),
        )
        clean = validate_profile(bad)
        self.assertEqual(clean.steering_trim_raw, CalibrationProfile().steering_trim_raw)
        self.assertEqual(clean.live_corner_floor, CalibrationProfile().live_corner_floor)
        self.assertIsNone(clean.slip_right_pct)

        # 4. VideoStream rejects invalid <2x2 dimensions
        with self.assertRaises(ValueError):
            VideoStream(width=1, height=360, backend="opencv")

    def test_pink_and_white_realistic_tracks_polarity_and_off_mat(self) -> None:
        import math
        from src.realistic_sim import RealisticTrackEnvironment

        vcfg = VisionConfig.for_live_camera(use_calibration=False)

        # 1. pink_realistic: locks black_on_pink on track, triggers TRACK LOST off-mat on wood table
        env_p = RealisticTrackEnvironment(theme="pink_realistic", direction="cw", live_vision_cfg=vcfg)
        sx, sy, st = env_p.spawn_pose()
        ctrl_p = LaneController(vcfg)
        res_p = None
        for _ in range(5):
            res_p = ctrl_p.process_frame(env_p.render_fpv(sx, sy, st), dt=0.04, draw_overlay=False)
        self.assertIsNotNone(res_p)
        self.assertEqual(ctrl_p._active_polarity, "black_on_pink")
        self.assertFalse(res_p.track_lost)
        self.assertGreater(res_p.confidence, 0.5)

        # Move car completely off the pink mat onto the surrounding wood table -> TRACK LOST
        for _ in range(15):
            res_off = ctrl_p.process_frame(env_p.render_fpv(0.15, 0.15, math.pi), dt=0.04, draw_overlay=False)
        self.assertEqual(ctrl_p._active_polarity, "black_on_pink")
        self.assertTrue(res_off.track_lost)

        # 2. white_realistic: locks black_on_white cleanly without mislocking
        env_w = RealisticTrackEnvironment(theme="white_realistic", direction="cw", live_vision_cfg=vcfg)
        wx, wy, wt = env_w.spawn_pose()
        ctrl_w = LaneController(vcfg)
        res_w = None
        for _ in range(5):
            res_w = ctrl_w.process_frame(env_w.render_fpv(wx, wy, wt), dt=0.04, draw_overlay=False)
        self.assertIsNotNone(res_w)
        self.assertEqual(ctrl_w._active_polarity, "black_on_white")
        self.assertFalse(res_w.track_lost)
        self.assertGreater(res_w.confidence, 0.5)

    def test_unified_realistic_geometry_and_lap_gate_progress(self) -> None:
        from src.realistic_sim import RealisticTrackEnvironment

        # 1. pink_realistic, white_realistic, and dark_realistic share exact centerline & lane width
        env_p = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        env_w = RealisticTrackEnvironment(theme="white_realistic", direction="cw")
        env_d = RealisticTrackEnvironment(theme="dark_realistic", direction="cw")
        self.assertEqual(env_p.road_width_px, env_w.road_width_px)
        self.assertEqual(env_p.road_width_px, env_d.road_width_px)
        self.assertTrue(np.allclose(env_p.centerline_px, env_w.centerline_px))
        self.assertTrue(np.allclose(env_p.centerline_px, env_d.centerline_px))

        # Off-track foul event & frame counter check
        sx, sy, _ = env_d.spawn_pose()
        self.assertTrue(env_d.check_state(sx, sy)[0])
        self.assertFalse(env_d.check_state(0.0, 0.0)[0])
        self.assertFalse(env_d.check_state(0.0, 0.0)[0])
        self.assertEqual(env_d.off_track_events, 1)
        self.assertEqual(env_d.off_track_frames, 2)
        env_d.check_state(sx, sy)
        env_d.check_state(0.0, 0.0)
        self.assertEqual(env_d.off_track_events, 2)
        self.assertEqual(env_d.off_track_frames, 3)

        # 2. Oscillating around spawn does NOT count a lap; completing a full loop DOES (in both CW & CCW)
        for direction in ("cw", "ccw"):
            env = RealisticTrackEnvironment(theme="pink_realistic", direction=direction)
            ppm = env.px_per_meter
            n = len(env.centerline_px)
            # Jitter back and forth across index 0 -> laps must remain 0
            for idx in (n - 5, 5, n - 5, 5):
                px, py = env.centerline_px[idx]
                _, laps = env.check_state(float(px) / ppm, float(py) / ppm)
                self.assertEqual(laps, 0)

            # Traverse >=75% sequential checkpoints and cross start forward -> laps == 1
            for frac in (0.25, 0.52, 0.78, 0.99, 0.01):
                px, py = env.centerline_px[int(frac * n) % n]
                _, laps = env.check_state(float(px) / ppm, float(py) / ppm)
            self.assertEqual(laps, 1)

    def test_interactive_sim_mode_switching_and_state_isolation(self) -> None:
        import run_sim

        # Realistic [1] Pink CW -> [1] Pink CCW (D toggle) -> [2] White -> [3] Dark
        s_p_cw = run_sim._create_sim_session("pink_realistic", direction="cw")
        self.assertTrue(s_p_cw["is_realistic"])
        self.assertIsNotNone(s_p_cw["cmd_queue"])
        self.assertEqual(s_p_cw["cmd_queue"].delay_frames, 5)
        self.assertAlmostEqual(s_p_cw["controller"].cfg.steer_gain, 1.25, places=3)
        self.assertIn("REALISTIC | CW | 200ms", s_p_cw["track_label"])
        # Push a dummy item into FIFO queue, then switch direction (D key) -> must get a fresh empty queue
        s_p_cw["cmd_queue"].push_pop((80.0, 15.0))
        s_p_ccw = run_sim._create_sim_session("pink_realistic", direction="ccw")
        self.assertEqual(len(s_p_ccw["cmd_queue"]._buf), 0)
        self.assertEqual(s_p_ccw["env"].laps, 0)
        self.assertEqual(s_p_ccw["env"].off_track_events, 0)
        self.assertIn("REALISTIC | CCW | 200ms", s_p_ccw["track_label"])
        # CW and CCW spawn headings must be opposite (~pi radians apart)
        _, _, th_cw = s_p_cw["env"].spawn_pose()
        _, _, th_ccw = s_p_ccw["env"].spawn_pose()
        self.assertGreater(abs(th_cw - th_ccw), 2.5)

        # Switching to [2] white_realistic and [3] dark_realistic preserves isolated 200ms realistic sessions
        s_w = run_sim._create_sim_session("white_realistic", direction="cw")
        s_d = run_sim._create_sim_session("dark_realistic", direction="ccw")
        self.assertEqual(s_w["env"].theme, "white_realistic")
        self.assertEqual(s_d["env"].theme, "dark_realistic")
        self.assertIn("3: Dark | REALISTIC | CCW | 200ms", s_d["track_label"])
        with self.assertRaises(ValueError):
            run_sim._create_sim_session("lab")


class TestWebAPI(unittest.TestCase):
    """Integration tests for FastAPI KISS Web UI endpoints."""

    def setUp(self) -> None:
        self._orig_run_dir = app_module.RUN_DIR
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="rc_web_test_")
        app_module.RUN_DIR = Path(self._tmp_dir.name)

    def tearDown(self) -> None:
        TestClient(app).post("/api/stop")
        app_module.RUN_DIR = self._orig_run_dir
        self._tmp_dir.cleanup()

    def test_dashboard_and_sim_lifecycle(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)

        r_mode = client.post("/api/mode", json={"mode": "simulator"})
        self.assertEqual(r_mode.status_code, 200)

        self.assertEqual(client.post("/api/start").status_code, 200)
        time.sleep(0.8)
        status = client.get("/api/status").json()
        self.assertTrue(status["running"])
        self.assertGreater(status["frame"], 5)

        self.assertEqual(client.post("/api/stop").status_code, 200)
        for name in ("telemetry.csv", "overlay.mp4", "raw.mp4"):
            dl = client.get(f"/download/{name}")
            self.assertEqual(dl.status_code, 200)
            self.assertGreater(len(dl.content), 20)

    def test_recorded_video_mode_lifecycle(self) -> None:
        client = TestClient(app)
        # Generate and upload a tiny synthetic MP4 into the session-only video directory
        uploaded_name = None
        with tempfile.TemporaryDirectory(prefix="rc_vid_lifecycle_") as tmp:
            sample_mp4 = Path(tmp) / "synthetic_test.mp4"
            writer = cv2.VideoWriter(
                str(sample_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 180)
            )
            frame = np.full((180, 320, 3), (140, 100, 195), dtype=np.uint8)
            for _ in range(15):
                writer.write(frame)
            writer.release()
            with open(sample_mp4, "rb") as fh:
                r_up = client.post(
                    "/api/upload_video",
                    files={"file": ("synthetic_test.mp4", fh.read(), "video/mp4")},
                )
            self.assertEqual(r_up.status_code, 200)
            uploaded_name = r_up.json()["filename"]

        try:
            client.post("/api/options", json={"record_live": True, "sim_speed_mult": 2.0})
            r_mode = client.post("/api/mode", json={"mode": f"video:{uploaded_name}"})
            self.assertEqual(r_mode.status_code, 200)

            self.assertEqual(client.post("/api/start").status_code, 200)
            deadline = time.monotonic() + 3.0
            status = client.get("/api/status").json()
            while status["frame"] <= 5 and time.monotonic() < deadline:
                time.sleep(0.05)
                status = client.get("/api/status").json()
            self.assertGreater(status["frame"], 5)

            self.assertEqual(client.post("/api/stop").status_code, 200)
            self.assertEqual(client.get("/download/telemetry.csv").status_code, 200)
            self.assertEqual(client.get("/download/overlay.mp4").status_code, 200)
        finally:
            client.post("/api/stop")
            client.post("/api/options", json={"sim_speed_mult": 1.0})
            if uploaded_name:
                try:
                    (app_module.DATA_DIR / uploaded_name).unlink(missing_ok=True)
                except OSError:
                    pass
                app_module._cached_videos = app_module._list_videos()

    def test_pause_snapshot_options_and_live_modes(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.post("/api/mode", json={"mode": "simulator:white_realistic"}).status_code, 200)
        self.assertEqual(client.post("/api/start").status_code, 200)
        time.sleep(0.3)

        # Pause and verify frame freezes (allow 1 in-flight frame to finish)
        r_pause = client.post("/api/pause")
        self.assertEqual(r_pause.status_code, 200)
        self.assertTrue(r_pause.json()["paused"])
        time.sleep(0.08)
        f1 = client.get("/api/status").json()["frame"]
        time.sleep(0.2)
        f2 = client.get("/api/status").json()["frame"]
        self.assertEqual(f1, f2)

        # Snapshot saves & downloads cleanly
        r_snap = client.post("/api/snapshot")
        self.assertEqual(r_snap.status_code, 200)
        self.assertEqual(client.get("/download/snapshot.jpg").status_code, 200)

        self.assertEqual(client.post("/api/stop").status_code, 200)

        # Live options: autonomous speed_cap (5%-40%) & manual_speed (10%-100%, default 40%)
        r_opt = client.post(
            "/api/options",
            json={"show_overlay": False, "record_live": False, "speed_cap": 15.0, "manual_speed": 60.0},
        )
        self.assertEqual(r_opt.status_code, 200)
        self.assertFalse(r_opt.json()["show_overlay"])
        self.assertFalse(r_opt.json()["record_live"])
        self.assertEqual(r_opt.json()["speed_cap"], 15.0)
        self.assertEqual(r_opt.json()["manual_speed"], 60.0)

        r_man = client.post("/api/manual", json={"throttle": 95.0, "steering": 80.0})
        self.assertEqual(r_man.status_code, 200)
        self.assertEqual(r_man.json()["throttle"], 60.0)
        self.assertEqual(r_man.json()["steering"], 80.0)

        with client.websocket_connect("/ws/manual") as ws:
            ws.send_json({"throttle": 10.0, "steering": 40.0})

        client.post(
            "/api/options",
            json={
                "show_overlay": True,
                "record_live": True,
                "speed_cap": app_module.LIVE_SPEED_CAP,
                "manual_speed": app_module.MANUAL_SPEED_DEFAULT,
                "sim_direction": "cw",
                "sim_speed_mult": 1.0,
            },
        )

    def test_web_realistic_sim_options_and_video_upload(self) -> None:
        client = TestClient(app)
        # 1. Switch to realistic pink simulator, set CCW & 2x speed, start & verify frames advance
        r_opt = client.post("/api/options", json={"sim_direction": "ccw", "sim_speed_mult": 2.0})
        self.assertEqual(r_opt.status_code, 200)
        self.assertEqual(r_opt.json()["sim_direction"], "ccw")
        self.assertEqual(r_opt.json()["sim_speed_mult"], 2.0)

        self.assertEqual(client.post("/api/mode", json={"mode": "simulator:pink_realistic"}).status_code, 200)
        self.assertEqual(client.post("/api/start").status_code, 200)
        deadline = time.monotonic() + 2.5
        st = client.get("/api/status").json()
        while st["frame"] <= 2 and time.monotonic() < deadline:
            time.sleep(0.1)
            st = client.get("/api/status").json()
        self.assertTrue(st["running"])
        self.assertEqual(st["mode"], "simulator:pink_realistic")
        self.assertGreater(st["frame"], 2)
        self.assertEqual(client.post("/api/stop").status_code, 200)

        # 2. Upload MP4 into isolated temp DATA_DIR & reject non-MP4
        orig_data = app_module.DATA_DIR
        with tempfile.TemporaryDirectory(prefix="rc_upload_test_") as tmp:
            app_module.DATA_DIR = Path(tmp)
            try:
                bad = client.post("/api/upload_video", files={"file": ("notes.txt", b"hello world 12345678", "text/plain")})
                self.assertEqual(bad.status_code, 400)
                ok = client.post("/api/upload_video", files={"file": ("my_test.mp4", b"\x00\x00\x00\x20ftypmp42" + b"0" * 64, "video/mp4")})
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(ok.json()["filename"], "my_test.mp4")
                self.assertIn("my_test.mp4", ok.json()["available_videos"])
            finally:
                app_module.DATA_DIR = orig_data
                app_module._cached_videos = app_module._list_videos()

        # Restore defaults
        client.post("/api/options", json={"sim_direction": "cw", "sim_speed_mult": 1.0})

        # Live modes accepted by /api/mode
        self.assertEqual(client.post("/api/mode", json={"mode": "live:manual"}).status_code, 200)
        self.assertEqual(client.post("/api/mode", json={"mode": "live:auto"}).status_code, 200)
        self.assertEqual(client.post("/api/mode", json={"mode": "simulator"}).status_code, 200)

    def test_h1_nan_clamping_and_manual_command_safety(self) -> None:
        """H1: NaN/Inf inputs in clamp, CarController._make_state, and _apply_manual_command fail safe to (0.0, 50.0)."""
        from src.hardware.car_config import CarConfig
        from src.hardware.car_control import CarController, clamp

        self.assertEqual(clamp(float("nan"), -100.0, 100.0), 0.0)
        self.assertEqual(clamp(float("inf"), 0.0, 100.0, default=50.0), 50.0)

        car = CarController(CarConfig())
        st = car._make_state(float("nan"), float("nan"))
        self.assertEqual(st.throttle_pct, 0.0)
        self.assertEqual(st.steering_pct, 50.0)

        thr, steer = app_module._apply_manual_command(float("nan"), float("inf"))
        self.assertEqual(thr, 0.0)
        self.assertEqual(steer, 50.0)

    def test_h2_heartbeat_consecutive_oserror_resets_to_neutral(self) -> None:
        """H2: 10 consecutive OSErrors in _heartbeat_loop reset commanded state to safe neutral (0.0, 50.0)."""
        from src.hardware.car_config import CarConfig
        from src.hardware.car_control import CarController

        class _FlakySocket:
            def __init__(self) -> None:
                self.fail = False
                self.fail_count = 0

            def sendto(self, data: bytes, addr: tuple[str, int]) -> int:
                if self.fail:
                    self.fail_count += 1
                    raise OSError("simulated WiFi drop")
                return len(data)

            def close(self) -> None:
                pass

        sock = _FlakySocket()
        cfg = CarConfig(heartbeat_hz=200.0)
        car = CarController(cfg, sock=sock)  # type: ignore[arg-type]
        car.start()
        try:
            car.drive(throttle_pct=40.0, steering_pct=90.0)
            self.assertEqual(car._state.throttle_pct, 40.0)
            self.assertEqual(car._state.steering_pct, 90.0)

            sock.fail = True
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and car._state.throttle_pct != 0.0:
                time.sleep(0.01)

            self.assertGreaterEqual(sock.fail_count, 10)
            self.assertEqual(car._state.throttle_pct, 0.0)
            self.assertEqual(car._state.steering_pct, 50.0)
        finally:
            car.stop()

    def test_h4_api_stop_returns_503_when_worker_still_alive(self) -> None:
        """H4: POST /api/stop returns 503 and preserves _worker_thread if thread.join times out."""
        class _StubbornThread:
            def is_alive(self) -> bool:
                return True

            def join(self, timeout: float | None = None) -> None:
                return None

        client = TestClient(app)
        stubborn = _StubbornThread()
        with app_module._state_lock:
            orig_thread = app_module._worker_thread
            orig_running = app_module._state["running"]
            app_module._worker_thread = stubborn  # type: ignore[assignment]
            app_module._state["running"] = True
        try:
            resp = client.post("/api/stop")
            self.assertEqual(resp.status_code, 503)
            self.assertIs(app_module._worker_thread, stubborn)
            self.assertTrue(app_module._state["running"])
        finally:
            with app_module._state_lock:
                app_module._worker_thread = orig_thread
                app_module._state["running"] = orig_running
            app_module._stop_event.clear()

    def test_h6_wall_hold_loopholes_and_d2_reversal_guard(self) -> None:
        """H6: (a) None frame does not reset Hold, (b) hold_expired_stop skips _smooth_poly, (c) d=2 cannot flip active 100% Hold."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"

        # (a) Off-mat wood frame (asphalt_center_x is None) during active Hold increments hold, never resets to 0
        ctrl._wall_fallback_hold_frames = 7
        ctrl._last_valid_wheel = 100.0
        wood_frame = np.full((360, 640, 3), (95, 130, 165), dtype=np.uint8)
        r_wood = ctrl.process_frame(wood_frame, draw_overlay=False)
        self.assertTrue(r_wood.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 8)

        # (b) On hold_expired_stop (edge_center_pts >= 2 path), _smooth_poly must NOT be overwritten
        ctrl.reset()
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        sentinel_poly = (0.001, -0.2, 210.0)
        ctrl._smooth_poly = sentinel_poly
        ctrl._last_valid_wheel = 100.0
        ctrl._wall_fallback_hold_frames = cfg.wall_hold_border_max_frames  # already at max_hold

        # Build a pink frame with a single left border visible (edge_center_pts >= 2, d = 0)
        pink_frame = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        cv2.line(pink_frame, (120, 220), (40, 355), (15, 15, 15), 14)
        r_exp = ctrl.process_frame(pink_frame, draw_overlay=False)
        self.assertTrue(r_exp.track_lost)
        self.assertEqual(r_exp.speed, 0.0)
        self.assertEqual(ctrl._smooth_poly, sentinel_poly)

        # (c) Active 100% right Hold rejects opposite-side d=2 without dual borders, but releases on d>=3
        ctrl.reset()
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        ctrl._last_valid_wheel = 100.0
        ctrl._smooth_wheel = 100.0
        ctrl._wall_fallback_hold_frames = 5

        orig_chain = ctrl._chain_bev_dashes
        # Inject 2 left-side dashes (d=2, no borders) -> must stay in right Hold (hold=6, lastW=100)
        ctrl._chain_bev_dashes = lambda *a, **kw: [(138.0, 241.0), (129.0, 231.0)]
        pure_pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        r_d2 = ctrl.process_frame(pure_pink, draw_overlay=False)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 6)
        self.assertEqual(ctrl._last_valid_wheel, 100.0)
        self.assertGreater(r_d2.wheel, 90.0)

        # Now inject 3 left-side dashes (d=3) -> must release Hold immediately and steer left
        ctrl._chain_bev_dashes = lambda *a, **kw: [(135.0, 220.0), (120.0, 180.0), (100.0, 140.0)]
        r_d3 = ctrl.process_frame(pure_pink, draw_overlay=False)
        ctrl._chain_bev_dashes = orig_chain
        self.assertEqual(ctrl._wall_fallback_hold_frames, 0)
        self.assertLess(ctrl._last_valid_wheel, 50.0)

    def test_sign_clutter_pink_halo_and_wall_crossing_guards(self) -> None:
        """CV guards: (a) 2D sign cluster rejected while 45px dashes pass, (b) non-pink halo rejected, (c) wall-crossing blocked."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        bh, bw = cfg.bev_height, cfg.bev_width
        corridor = np.full((bh, bw), 255, dtype=np.uint8)

        # (a) 4 dense blobs within 35px (decorative sign) rejected; 3 real dashes 45px apart pass
        sign_mask = np.zeros((bh, bw), dtype=np.uint8)
        for cx, cy in ((140, 200), (154, 192), (132, 184), (146, 178)):
            cv2.circle(sign_mask, (cx, cy), 4, 255, -1)
        self.assertEqual(ctrl._chain_bev_dashes(sign_mask, corridor), [])

        real_mask = np.zeros((bh, bw), dtype=np.uint8)
        for cx, cy in ((200, 210), (200, 165), (200, 120)):
            cv2.rectangle(real_mask, (cx - 3, cy - 8), (cx + 3, cy + 8), 255, -1)
        chained_real = ctrl._chain_bev_dashes(real_mask, corridor)
        self.assertEqual(len(chained_real), 3)

        # (b) Pink-halo check in _lab_masks: dark blob inside white sign patch rejected, pink-surrounded dash passes
        bev_bgr = np.full((bh, bw, 3), (140, 100, 195), dtype=np.uint8)
        # White sign patch on left with dark dot inside
        cv2.circle(bev_bgr, (140, 180), 22, (230, 230, 230), -1)
        cv2.circle(bev_bgr, (140, 180), 5, (15, 15, 15), -1)
        # Genuine black dash on saturated pink at center
        cv2.rectangle(bev_bgr, (197, 172), (203, 188), (15, 15, 15), -1)
        bev_lab = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2LAB)
        dash_m, _, _, _ = ctrl._lab_masks(bev_lab)
        self.assertEqual(int(np.count_nonzero(dash_m[170:190, 130:150])), 0)
        self.assertGreater(int(np.count_nonzero(dash_m[170:190, 194:206])), 0)

        # (c) Dash chain blocked from crossing a solid border wall in walls_mask
        split_mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.rectangle(split_mask, (197, 200), (203, 216), 255, -1)
        cv2.rectangle(split_mask, (197, 140), (203, 156), 255, -1)
        walls_m = np.zeros((bh, bw), dtype=np.uint8)
        cv2.line(walls_m, (150, 178), (250, 178), 255, 5)
        chained_blocked = ctrl._chain_bev_dashes(split_mask, corridor, walls_mask=walls_m)
        self.assertEqual(len(chained_blocked), 1)

    def test_single_border_bounds_exclude_opposite_border_stub_symmetrically(self) -> None:
        """Single-border _get_road_x_bounds excludes clipped opposite-border stubs (~2.0*half_w) while keeping real dashes (~1.0*half_w)."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        ctrl._lane_half_width_ema = 60.0
        bh, bw = cfg.bev_height, cfg.bev_width
        corridor = np.full((bh, bw), 255, dtype=np.uint8)

        # Case 1: Left outer border only at xl = 115 -> centerline ~175, right inner border stub ~255
        left_poly = (0.0, 0.0, 115.0)
        mask_l = np.zeros((bh, bw), dtype=np.uint8)
        cv2.rectangle(mask_l, (172, 210), (178, 226), 255, -1)  # real dash near xl + 1.0*half_w
        cv2.rectangle(mask_l, (182, 165), (188, 181), 255, -1)  # real dash near xl + 1.15*half_w
        cv2.rectangle(mask_l, (250, 238), (262, 248), 255, -1)  # inner-right border stub near xl + 2.35*half_w
        chained_l = ctrl._chain_bev_dashes(mask_l, corridor, left_poly=left_poly, right_poly=None)
        self.assertEqual(len(chained_l), 2)
        for cx, _ in chained_l:
            self.assertLess(cx, 220.0)

        # Case 2: Symmetric right outer border only at xr = 285 -> centerline ~225, left inner border stub ~145
        right_poly = (0.0, 0.0, 285.0)
        mask_r = np.zeros((bh, bw), dtype=np.uint8)
        cv2.rectangle(mask_r, (222, 210), (228, 226), 255, -1)  # real dash near xr - 1.0*half_w
        cv2.rectangle(mask_r, (212, 165), (218, 181), 255, -1)  # real dash near xr - 1.15*half_w
        cv2.rectangle(mask_r, (138, 238), (150, 248), 255, -1)  # inner-left border stub near xr - 2.35*half_w
        chained_r = ctrl._chain_bev_dashes(mask_r, corridor, left_poly=None, right_poly=right_poly)
        self.assertEqual(len(chained_r), 2)
        for cx, _ in chained_r:
            self.assertGreater(cx, 180.0)

    def test_q1_truncated_horizon_blocks_speed_surge_and_full_straight_accelerates(self) -> None:
        """Q1: Truncated d<=3/short-far_dy horizon stays at corner speed & la<=0.38; full straight accelerates smoothly and brakes immediately."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)

        # 1. Truncated horizon (has_straight_horizon=False, far_dy=12, curv=0) -> min_speed & no straight la jump
        ctrl._smooth_la_ratio = cfg.sharp_turn_lookahead_ratio
        la_trunc = ctrl._compute_lookahead_ratio(0.0, False, far_dx=1.5, has_straight_horizon=False)
        self.assertLessEqual(la_trunc, cfg.lookahead_from_bottom_ratio + 1e-6)
        spd_trunc = ctrl._compute_speed(wheel=50.0, curvature_a=0.0, far_dx=1.5, far_dy=12.0, fallback=False, has_straight_horizon=False)
        self.assertEqual(spd_trunc, cfg.min_speed)

        # 2. Full-horizon straight (has_straight_horizon=True, far_dy=60, curv=0) -> expands la & accelerates
        for _ in range(15):
            la_str = ctrl._compute_lookahead_ratio(0.0, False, far_dx=2.0, has_straight_horizon=True)
        self.assertGreater(la_str, 0.50)
        spd_str = ctrl._compute_speed(wheel=50.0, curvature_a=0.0, far_dx=2.0, far_dy=60.0, fallback=False, has_straight_horizon=True)
        self.assertEqual(spd_str, cfg.max_speed)

        # 3. End-to-end asymmetric speed slew on process_frame: full-horizon pink straight ramps smoothly, sharp turn brakes immediately
        ctrl.reset()
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        orig_chain = ctrl._chain_bev_dashes
        # Feed 15 frames of full-horizon straight (5 dashes, y_span=160 px)
        ctrl._chain_bev_dashes = lambda *a, **kw: [(200.0, 240.0), (200.0, 200.0), (200.0, 160.0), (200.0, 120.0), (200.0, 80.0)]
        r1 = ctrl.process_frame(pink, draw_overlay=False)
        self.assertLess(r1.speed, 65.0)  # slow-release: 1 frame cannot spike to 95
        for _ in range(14):
            r_fast = ctrl.process_frame(pink, draw_overlay=False)
        self.assertGreater(r_fast.speed, 88.0)  # full straight reaches top speed cleanly

        # Single frame with sharp curve -> immediate fast-attack brake
        ctrl._chain_bev_dashes = lambda *a, **kw: [(200.0, 240.0), (235.0, 210.0), (285.0, 190.0)]
        r_brake = ctrl.process_frame(pink, draw_overlay=False)
        ctrl._chain_bev_dashes = orig_chain
        self.assertAlmostEqual(r_brake.speed, cfg.min_speed, places=1)

    def test_hold_release_seeds_smooth_state_cleanly_from_new_geometry(self) -> None:
        """Releasing a >=4-frame Wall-Hold onto a curved dual-border midpoint seeds _smooth_poly/_smooth_target_x cleanly (no center-fallback poisoning)."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)

        # Simulate 5 frames of sharp-right Wall-Hold with asphalt_center_x near center (193 px)
        ctrl._last_valid_wheel = 98.0
        ctrl._smooth_wheel = 98.0
        ctrl._wall_fallback_hold_frames = 5
        ctrl._smooth_poly = (0.0, 0.0, 193.0)
        ctrl._smooth_target_x = 193.0

        # Release onto dual borders curving right (at la_y~188, center x ~ 225 px > 200)
        ys = np.linspace(220.0, 120.0, 10)
        l_pts = [(160.0 + 0.004 * (220.0 - y) ** 2, float(y)) for y in ys]
        r_pts = [(260.0 + 0.004 * (220.0 - y) ** 2, float(y)) for y in ys]
        ec_pts = [(0.5 * (lp[0] + rp[0]), lp[1]) for lp, rp in zip(l_pts, r_pts)]
        ctrl._extract_corridor_edges = lambda *a, **kw: (ec_pts, l_pts, r_pts, 0.85, 120.0)
        ctrl._chain_bev_dashes = lambda *a, **kw: [(225.0, 180.0)]

        res = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 0)
        self.assertGreater(ctrl._smooth_target_x, 210.0)
        pp = ctrl._compute_pure_pursuit_wheel(ctrl._smooth_target_x, cfg.bev_height * (1.0 - ctrl._smooth_la_ratio))
        self.assertGreater(pp, 55.0)
        self.assertGreater(res.wheel, 55.0)

    def test_dual_border_slope_guard_holds_sharp_turn_with_h19_cap_and_releases_straight(self) -> None:
        """L/R=1/1, d=0 with >=38deg centerline in Hold direction keeps Hold active (capped at h<=19), while ~0deg releases Hold."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ctrl._chain_bev_dashes = lambda *a, **kw: []

        # 1. Start in active sharp-right Wall-Hold at h=19, release candidate L/R=1/1 angled +55 deg right
        ctrl._last_valid_wheel = 99.6
        ctrl._smooth_wheel = 99.6
        ctrl._wall_fallback_hold_frames = 19
        ys = np.linspace(210.0, 120.0, 8)  # dy = 90, dx = +130 -> ~55.3 deg > 38 deg
        l_ang = [(120.0 + 130.0 * ((210.0 - y) / 90.0), float(y)) for y in ys]
        r_ang = [(200.0 + 130.0 * ((210.0 - y) / 90.0), float(y)) for y in ys]
        ec_ang = [(0.5 * (lp[0] + rp[0]), lp[1]) for lp, rp in zip(l_ang, r_ang)]
        ctrl._extract_corridor_edges = lambda *a, **kw: (ec_ang, l_ang, r_ang, 0.85, 120.0)
        ctrl._asphalt_mass_center = lambda *a, **kw: 200.0

        res_hold = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res_hold.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 20)
        self.assertAlmostEqual(res_hold.wheel, 99.6, places=1)

        # 2. Subsequent low-wall frame (ec_n=0, walls_px<800) with h=19 must NOT false-trip hold_expired_stop on frame 1
        ctrl._wall_fallback_hold_frames = 19
        ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.0, None)
        ctrl._asphalt_mass_center = lambda *a, **kw: 200.0
        res_low_wall = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res_low_wall.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 20)

        # 3. Under V3, straightened dual borders (~0 deg) with d == 0 do NOT break Hold
        #    (prevents empty pink islands from breaking Wall-Hold); d >= 1 releases cleanly.
        ctrl._wall_fallback_hold_frames = 15
        l_str = [(140.0, float(y)) for y in ys]
        r_str = [(260.0, float(y)) for y in ys]
        ec_str = [(200.0, float(y)) for y in ys]
        ctrl._extract_corridor_edges = lambda *a, **kw: (ec_str, l_str, r_str, 0.85, 120.0)
        res_d0 = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res_d0.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 16)

        ctrl._chain_bev_dashes = lambda *a, **kw: [(200.0, 180.0)]
        res_rel = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res_rel.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 0)
        self.assertLess(res_rel.wheel, 90.0)

    def test_illumination_adaptive_dim_pink_detected_and_warm_wood_rejected(self) -> None:
        """Adaptive CIELAB thresholds detect dim-lit pink mat (L~70, A~139, A-B~13) while rejecting dim warm wood/floor (A~136, B~142)."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        bh, bw = cfg.bev_height, cfg.bev_width

        # 1. Dim-lit pink mat with a dark vertical stripe (to ensure non-blank std(L) >= 4)
        dim_pink_lab = np.zeros((bh, bw, 3), dtype=np.uint8)
        dim_pink_lab[:, :, 0] = 70   # L ~ 70
        dim_pink_lab[:, :, 1] = 139  # A ~ 139 (below bright-room 142)
        dim_pink_lab[:, :, 2] = 126  # B ~ 126 -> A - B = 13 (below bright-room 16)
        dim_pink_lab[:, 196:204, 0] = 35  # dark center dash/border stroke
        _, corridor_pink, _, _ = ctrl._lab_masks(dim_pink_lab)
        self.assertGreater(int(np.count_nonzero(corridor_pink)), 5000)

        # 2. Dim warm wood / off-mat floor (L ~ 70, A ~ 136, B ~ 142 -> A - B = -6) -> rejected
        dim_wood_lab = np.zeros((bh, bw, 3), dtype=np.uint8)
        dim_wood_lab[:, :, 0] = 70
        dim_wood_lab[:, :, 1] = 136
        dim_wood_lab[:, :, 2] = 142
        dim_wood_lab[:, 196:204, 0] = 35
        _, corridor_wood, _, _ = ctrl._lab_masks(dim_wood_lab)
        self.assertEqual(int(np.count_nonzero(corridor_wood)), 0)

        # 3. Far-BEV desaturated pink under grazing light (L ~ 118, A ~ 138, B ~ 124 -> A - B = 14) -> detected
        far_pink_lab = np.zeros((bh, bw, 3), dtype=np.uint8)
        far_pink_lab[:, :, 0] = 118
        far_pink_lab[:, :, 1] = 138
        far_pink_lab[:, :, 2] = 124
        far_pink_lab[:, 196:204, 0] = 45
        _, corridor_far_pink, _, _ = ctrl._lab_masks(far_pink_lab)
        self.assertGreater(int(np.count_nonzero(corridor_far_pink)), 5000)

        # 4. Bright off-mat floor (L ~ 118, A ~ 130, B ~ 128 -> A - B = 2) -> rejected
        floor_lab = np.zeros((bh, bw, 3), dtype=np.uint8)
        floor_lab[:, :, 0] = 118
        floor_lab[:, :, 1] = 130
        floor_lab[:, :, 2] = 128
        floor_lab[:, 196:204, 0] = 45
        _, corridor_floor, _, _ = ctrl._lab_masks(floor_lab)
        self.assertEqual(int(np.count_nonzero(corridor_floor)), 0)

    def test_narrow_island_borders_rejected_by_calibrated_min_half_width(self) -> None:
        """Under live config (default_lane_half_width_px=76), parallel borders 76px apart (half_w=38px) are rejected and do not shrink _lane_half_width_ema, while real lane (half_w=60px) passes."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        bh = cfg.bev_height
        rows = np.arange(bh - 10, int(bh * 0.35), -8, dtype=int)

        # 1. Narrow empty island: xr - xl = 76 px -> half_w = 38.0 px < 47.12 px
        init_hw = ctrl._lane_half_width_ema
        left_island = [(162.0, float(y)) for y in rows]
        right_island = [(238.0, float(y)) for y in rows]
        center_island, _, _, _ = ctrl._build_edge_curves_and_centers(left_island, right_island, rows, bh)
        self.assertEqual(len(center_island), 0)
        self.assertAlmostEqual(ctrl._lane_half_width_ema, init_hw, places=6)

        # 2. Real lane: xr - xl = 120 px -> half_w = 60.0 px >= 47.12 px
        left_real = [(140.0, float(y)) for y in rows]
        right_real = [(260.0, float(y)) for y in rows]
        center_real, _, _, _ = ctrl._build_edge_curves_and_centers(left_real, right_real, rows, bh)
        self.assertEqual(len(center_real), len(rows))
        self.assertLess(ctrl._lane_half_width_ema, init_hw)
        self.assertGreater(ctrl._lane_half_width_ema, 55.0)

    def test_h6_25pct_hold_blocks_d2_reversal_without_dual_borders(self) -> None:
        """Active Wall-Hold at 76.6% (|W - 50| = 26.6% >= 25%) blocks d == 2 top-left noise reversal without dual borders."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        ctrl._last_valid_wheel = 76.6
        ctrl._smooth_wheel = 76.6
        ctrl._wall_fallback_hold_frames = 10

        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.0, None)
        ctrl._chain_bev_dashes = lambda *a, **kw: [(0.2, 70.5), (9.2, 39.9)]

        res = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 11)
        self.assertAlmostEqual(res.wheel, 76.6, places=1)
        self.assertAlmostEqual(ctrl._last_valid_wheel, 76.6, places=1)

    def test_d1_dual_border_slope_guard_holds_sharp_turn_and_releases_straight(self) -> None:
        """Active Wall-Hold with d == 1 and L/R=1/1 angled >=38deg holds with h<=19 cap, and releases once straightened <38deg."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ctrl._chain_bev_dashes = lambda *a, **kw: [(103.1, 74.2)]

        # 1. Angled +55 deg right with d=1 stray left dash -> stays in Hold, capped at h=19
        ctrl._last_valid_wheel = 81.8
        ctrl._smooth_wheel = 81.8
        ctrl._wall_fallback_hold_frames = 19
        ys = np.linspace(210.0, 120.0, 8)  # dy = 90, dx = +130 -> ~55.3 deg >= 38 deg
        l_ang = [(120.0 + 130.0 * ((210.0 - y) / 90.0), float(y)) for y in ys]
        r_ang = [(200.0 + 130.0 * ((210.0 - y) / 90.0), float(y)) for y in ys]
        ec_ang = [(0.5 * (lp[0] + rp[0]), lp[1]) for lp, rp in zip(l_ang, r_ang)]
        ctrl._extract_corridor_edges = lambda *a, **kw: (ec_ang, l_ang, r_ang, 0.85, 120.0)
        ctrl._asphalt_mass_center = lambda *a, **kw: 200.0

        res_hold = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res_hold.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 19)
        self.assertAlmostEqual(res_hold.wheel, 81.8, places=1)

        # 2. Straightened dual borders (~0 deg) with d=1 -> releases Hold cleanly
        l_str = [(140.0, float(y)) for y in ys]
        r_str = [(260.0, float(y)) for y in ys]
        ec_str = [(200.0, float(y)) for y in ys]
        ctrl._extract_corridor_edges = lambda *a, **kw: (ec_str, l_str, r_str, 0.85, 120.0)
        res_rel = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res_rel.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 0)
        self.assertLess(res_rel.wheel, 75.0)

    def test_low_walls_3frame_debounce_keeps_40f_cap_then_drops_to_20f(self) -> None:
        """At h>=21, 1-2 frames with walls_px<800 keep the 40f border Hold cap active; the 3rd consecutive low-wall frame drops cap to 20f and triggers hold_expired_stop."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        ctrl._last_valid_wheel = 95.0
        ctrl._smooth_wheel = 95.0
        ctrl._wall_fallback_hold_frames = 21
        ctrl._low_walls_streak = 0

        # Pure pink frame (healthy surface, walls_px = 0 < 800, ec_n = 0, d = 0)
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.0, None)
        ctrl._chain_bev_dashes = lambda *a, **kw: []
        ctrl._asphalt_mass_center = lambda *a, **kw: 200.0

        # Frame 1 (low_walls_streak=1 < 3): stays in Hold under 40f cap (h=21 -> 22)
        r1 = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(r1.track_lost)
        self.assertEqual(ctrl._low_walls_streak, 1)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 22)

        # Frame 2 (low_walls_streak=2 < 3): stays in Hold under 40f cap (h=22 -> 23)
        r2 = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(r2.track_lost)
        self.assertEqual(ctrl._low_walls_streak, 2)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 23)

        # Frame 3 (low_walls_streak=3 >= 3): cap drops to 20f -> h=23 >= 20 -> hold_expired_stop (TRACK LOST, speed=0)
        r3 = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertTrue(r3.track_lost)
        self.assertEqual(r3.speed, 0.0)
        self.assertEqual(ctrl._low_walls_streak, 3)

    def test_realistic_sim_lighting_profiles_deterministic_and_calibrated(self) -> None:
        """Realistic simulator dim/uneven lighting profiles are deterministic and compress BEV L/A/B toward real room shifts."""
        from src.realistic_sim import RealisticTrackEnvironment

        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)

        env_norm = RealisticTrackEnvironment(theme="pink_realistic", lighting="normal", seed=42, live_vision_cfg=cfg)
        env_dim_a = RealisticTrackEnvironment(theme="pink_realistic", lighting="dim", seed=42, live_vision_cfg=cfg)
        env_dim_b = RealisticTrackEnvironment(theme="pink_realistic", lighting="dim", seed=42, live_vision_cfg=cfg)
        env_uneven = RealisticTrackEnvironment(theme="pink_realistic", lighting="uneven", seed=42, live_vision_cfg=cfg)

        sx, sy, st = env_norm.spawn_pose()
        f_norm = env_norm.render_fpv(sx, sy, st)
        f_dim_a = env_dim_a.render_fpv(sx, sy, st)
        f_dim_b = env_dim_b.render_fpv(sx, sy, st)
        f_uneven = env_uneven.render_fpv(sx, sy, st)

        # Deterministic with identical seed
        self.assertTrue(np.array_equal(f_dim_a, f_dim_b))

        # Calibrated BEV LAB shifts
        v = ctrl._bev_valid_bool
        lab_norm = cv2.cvtColor(cv2.warpPerspective(f_norm, ctrl._M, (cfg.bev_width, cfg.bev_height)), cv2.COLOR_BGR2LAB)
        lab_dim = cv2.cvtColor(cv2.warpPerspective(f_dim_a, ctrl._M, (cfg.bev_width, cfg.bev_height)), cv2.COLOR_BGR2LAB)
        lab_un = cv2.cvtColor(cv2.warpPerspective(f_uneven, ctrl._M, (cfg.bev_width, cfg.bev_height)), cv2.COLOR_BGR2LAB)

        self.assertGreater(float(np.median(lab_norm[:, :, 0][v])), float(np.median(lab_dim[:, :, 0][v])) + 30.0)
        self.assertLessEqual(float(np.median(lab_dim[:, :, 0][v])), 95.0)
        self.assertGreaterEqual(float(np.median(lab_dim[:, :, 0][v])), 75.0)
        self.assertLess(float(np.median(lab_un[:, :, 1][v])), float(np.median(lab_norm[:, :, 1][v])) - 20.0)

    def test_realistic_sim_fault_injection_deterministic_and_bounded(self) -> None:
        """Realistic simulator standard fault injection is deterministic per seed, triggers blur/flicker/noise, and keeps pitch within +-1 deg."""
        from src.realistic_sim import RealisticTrackEnvironment

        env1 = RealisticTrackEnvironment(theme="pink_realistic", fault_profile="standard", seed=42)
        env2 = RealisticTrackEnvironment(theme="pink_realistic", fault_profile="standard", seed=42)
        sx, sy, st = env1.spawn_pose()

        seen = {"blur": False, "flicker": False, "edge_noise": False}
        max_abs_pitch = 0.0
        for i in range(140):
            f1 = env1.render_fpv(sx, sy, st)
            f2 = env2.render_fpv(sx, sy, st)
            if i < 5:
                self.assertTrue(np.array_equal(f1, f2))
            flags = env1.last_fault_flags
            seen["blur"] = seen["blur"] or bool(flags["blur"])
            seen["flicker"] = seen["flicker"] or bool(flags["flicker"])
            seen["edge_noise"] = seen["edge_noise"] or bool(flags["edge_noise"])
            max_abs_pitch = max(max_abs_pitch, abs(float(flags["pitch_deg"])))

        self.assertTrue(seen["blur"])
        self.assertTrue(seen["flicker"])
        self.assertTrue(seen["edge_noise"])
        self.assertGreater(max_abs_pitch, 0.05)
        self.assertLessEqual(max_abs_pitch, 1.0 + 1e-6)

    def test_resolve_polarity_cold_start_dim_pink_locks_black_on_pink(self) -> None:
        """Cold-start in auto polarity on a dim/grazing pink mat (L=85, A=139, A-B=14) locks black_on_pink."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        bh, bw = cfg.bev_height, cfg.bev_width
        dim_pink_lab = np.zeros((bh, bw, 3), dtype=np.uint8)
        dim_pink_lab[:, :, 0] = 85
        dim_pink_lab[:, :, 1] = 139
        dim_pink_lab[:, :, 2] = 125  # A - B = 14
        dim_pink_lab[:, 196:204, 0] = 35  # non-blank dark stroke so std(L) >= 4

        pol = ""
        for _ in range(4):
            pol = ctrl._resolve_polarity(dim_pink_lab)
        self.assertEqual(pol, "black_on_pink")
        self.assertEqual(ctrl._detected_polarity, "black_on_pink")

    def test_resolve_polarity_cold_start_dim_white_and_warm_wood_never_lock_pink(self) -> None:
        """Cold-start in auto polarity on dim white (L=95, A=128, B=128) and warm wood (L=90, A=135, B=140) never locks black_on_pink."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        bh, bw = cfg.bev_height, cfg.bev_width

        # 1. Dim neutral white mat (A=128, B=128 -> A-B=0)
        ctrl_w = LaneController(cfg)
        dim_white = np.zeros((bh, bw, 3), dtype=np.uint8)
        dim_white[:, :, 0] = 95
        dim_white[:, :, 1] = 128
        dim_white[:, :, 2] = 128
        dim_white[:, 196:204, 0] = 30
        pol_w = ""
        for _ in range(4):
            pol_w = ctrl_w._resolve_polarity(dim_white)
        self.assertNotEqual(pol_w, "black_on_pink")

        # 2. Warm wood floor (L=90, A=135, B=140 -> A-B=-5)
        ctrl_wd = LaneController(cfg)
        warm_wood = np.zeros((bh, bw, 3), dtype=np.uint8)
        warm_wood[:, :, 0] = 90
        warm_wood[:, :, 1] = 135
        warm_wood[:, :, 2] = 140
        warm_wood[:, 196:204, 0] = 30
        pol_wd = ""
        for _ in range(4):
            pol_wd = ctrl_wd._resolve_polarity(warm_wood)
        self.assertNotEqual(pol_wd, "black_on_pink")

    def test_adaptive_blur_gate_keeps_sharp_frames_and_damps_dterm_on_blur(self) -> None:
        """Sharp frames keep d_scale == 1.0 while a Gaussian-blurred frame drops d_scale and damps D-term."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"

        # Build a sharp pink frame with crisp dark dashes/borders so LapVar is high
        sharp = np.full((360, 640, 3), (145, 92, 185), dtype=np.uint8)
        for y in range(225, 345, 18):
            cv2.rectangle(sharp, (310, y), (330, y + 8), (20, 18, 22), -1)
        cv2.line(sharp, (180, 355), (250, 220), (20, 18, 22), 5)
        cv2.line(sharp, (460, 355), (390, 220), (20, 18, 22), 5)

        # Warm up sharpness baseline on sharp frames -> d_scale stays 1.0
        for _ in range(5):
            ctrl.process_frame(sharp, dt=0.04, draw_overlay=False)
        self.assertAlmostEqual(ctrl._last_blur_d_scale, 1.0, places=4)
        baseline_ema = float(ctrl._sharpness_ema)

        # Strong Gaussian blur -> d_scale drops near 0 and baseline does NOT collapse
        blurred = cv2.GaussianBlur(sharp, (11, 11), 3.0)
        ctrl.process_frame(blurred, dt=0.04, draw_overlay=False)
        self.assertLess(ctrl._last_blur_d_scale, 0.25)
        self.assertAlmostEqual(float(ctrl._sharpness_ema), baseline_ema, places=4)

    def test_blurry_frame_d0_blocks_premature_wall_hold_release(self) -> None:
        """A blurred frame with d == 0 and L/R = 1/1 does NOT prematurely release an active Wall-Hold."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"

        sharp = np.full((360, 640, 3), (145, 92, 185), dtype=np.uint8)
        for y in range(225, 345, 18):
            cv2.rectangle(sharp, (310, y), (330, y + 8), (20, 18, 22), -1)
        cv2.line(sharp, (180, 355), (250, 220), (20, 18, 22), 5)
        cv2.line(sharp, (460, 355), (390, 220), (20, 18, 22), 5)
        for _ in range(3):
            ctrl.process_frame(sharp, dt=0.04, draw_overlay=False)
        self.assertIsNotNone(ctrl._sharpness_ema)

        # Enter active right Wall-Hold and feed a blurred frame with d=0 and straightened L/R=1/1
        ctrl._last_valid_wheel = 96.0
        ctrl._smooth_wheel = 96.0
        ctrl._wall_fallback_hold_frames = 8
        ys = np.linspace(210.0, 120.0, 8)
        l_str = [(140.0, float(y)) for y in ys]
        r_str = [(260.0, float(y)) for y in ys]
        ec_str = [(200.0, float(y)) for y in ys]
        ctrl._extract_corridor_edges = lambda *a, **kw: (ec_str, l_str, r_str, 0.85, 120.0)
        ctrl._chain_bev_dashes = lambda *a, **kw: []

        blurred = cv2.GaussianBlur(sharp, (11, 11), 3.0)
        res_blur = ctrl.process_frame(blurred, dt=0.04, draw_overlay=False)
        self.assertFalse(res_blur.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 9)
        self.assertAlmostEqual(res_blur.wheel, 96.0, places=1)

        # Once sharp returns with d == 1 (V3 requires dash anchor to break Hold), straightened L/R=1/1 releases Hold cleanly
        ctrl._chain_bev_dashes = lambda *a, **kw: [(200.0, 180.0)]
        res_sharp = ctrl.process_frame(sharp, dt=0.04, draw_overlay=False)
        self.assertFalse(res_sharp.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 0)

    def test_per_frame_border_swap_guard_rejects_right_landing_on_prev_left(self) -> None:
        """Per-frame L<->R swap guard rejects a Right border candidate landing on previous frame's Left border (without 3 lost frames)."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        bh, bw = cfg.bev_height, cfg.bev_width
        # Establish valid previous left border at x=140, right border at x=260
        ctrl._smooth_left_poly = (0.0, 0.0, 140.0)
        ctrl._smooth_right_poly = (0.0, 0.0, 260.0)
        ctrl._last_left_y_span = (220.0, 100.0)
        ctrl._last_right_y_span = (220.0, 100.0)
        ctrl._left_missed = 0
        ctrl._right_missed = 0

        # Simulate a frame where raycast returns right_pts landed at x=142 (on prev_left!)
        ys = np.linspace(220.0, 100.0, 8)
        swapped_r = [(142.0, float(y)) for y in ys]
        ctrl._scan_continuous_edges = lambda *a, **kw: ([], swapped_r)

        dummy_corr = np.full((bh, bw), 255, dtype=np.uint8)
        ec, lc, rc, ecf, _ = ctrl._extract_corridor_edges(dummy_corr)
        # Swapped right border must be dropped (not accepted as valid right poly)
        self.assertIsNone(ctrl._smooth_right_poly)
        self.assertEqual(len(rc), 0)

    def test_cached_border_econf66_enters_wall_hold_instead_of_fallback_mid_turn(self) -> None:
        """One live + one cached border (edge_conf=0.66 < 0.72) during a sharp turn (|lastW-50|>=25%) enters Wall-Hold instead of ASPHALT FALLBACK."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        ctrl._last_valid_wheel = 0.0
        ctrl._smooth_wheel = 0.0
        ctrl._wall_fallback_hold_frames = 0

        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ys = np.linspace(210.0, 120.0, 8)
        l_pts = [(140.0, float(y)) for y in ys]
        r_pts = [(260.0, float(y)) for y in ys]
        ec_pts = [(200.0, float(y)) for y in ys]
        # Simulate e_conf = 0.66 (one live + one coasting cached border -> L/R=1/1 but not has_dual_border_lock)
        ctrl._extract_corridor_edges = lambda *a, **kw: (ec_pts, l_pts, r_pts, 0.66, 120.0)
        ctrl._chain_bev_dashes = lambda *a, **kw: []

        res = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 1)
        self.assertLess(res.wheel, 10.0)

    def test_pp_center_softening_smoothly_damps_small_angles_and_preserves_endpoints(self) -> None:
        """Localized C1 smoothstep center-softening damps |u|<0.35 and is exact 1.0x for |u|>=0.35."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        cfg.pp_center_soft_gain = 0.70
        ctrl = LaneController(cfg)

        # Endpoints, center, and turn-in zone (|u| >= 0.35 -> W <= 32.5 or W >= 67.5) map identically
        for exact_w in (0.0, 20.0, 30.0, 32.5, 50.0, 67.5, 70.0, 80.0, 100.0):
            self.assertAlmostEqual(ctrl._apply_pp_center_softening(exact_w), exact_w, places=6)

        # Small deviations inside |u| < 0.35 are damped symmetrically and preserve sign
        w_right = ctrl._apply_pp_center_softening(60.0)
        w_left = ctrl._apply_pp_center_softening(40.0)
        self.assertGreater(w_right, 50.0)
        self.assertLess(w_right, 60.0)
        self.assertAlmostEqual(w_right - 50.0, 50.0 - w_left, places=6)

        # Monotonicity across [0, 100]
        vals = [ctrl._apply_pp_center_softening(float(x)) for x in range(0, 101, 5)]
        self.assertTrue(all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)))

    def test_pp_center_softening_gain_one_is_exact_noop(self) -> None:
        """Setting pp_center_soft_gain=1.0 is an exact no-op."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        cfg.pp_center_soft_gain = 1.0
        ctrl = LaneController(cfg)
        for w in (0.0, 12.5, 37.3, 50.0, 62.7, 87.5, 100.0):
            self.assertEqual(ctrl._apply_pp_center_softening(w), w)

    def test_estop_latch_blocks_drive_until_clear_estop(self) -> None:
        """emergency_stop() latches _estop_latched so in-flight drive() calls cannot re-enable throttle until clear_estop()."""
        from src.hardware.car_config import CarConfig
        from src.hardware.car_control import CarController

        sent_packets: list[bytes] = []

        class DummySock:
            def sendto(self, data: bytes, addr: tuple) -> int:
                sent_packets.append(data)
                return len(data)
            def close(self) -> None:
                pass

        cfg = CarConfig(emergency_stop_repeats=2, emergency_stop_interval_s=0.001, heartbeat_hz=40.0)
        car = CarController(config=cfg, sock=DummySock())
        car.drive(16.0, 80.0)
        self.assertAlmostEqual(car.get_state().throttle_pct, 16.0, places=2)

        car.emergency_stop()
        self.assertTrue(car.estop_latched)
        self.assertEqual(car.get_state().throttle_pct, 0.0)
        self.assertEqual(car.get_state().steering_pct, 50.0)

        # Subsequent drive/set_throttle/set_steering calls must be ignored while latched
        car.drive(18.0, 100.0)
        car.set_throttle(15.0)
        car.set_steering(10.0)
        self.assertEqual(car.get_state().throttle_pct, 0.0)
        self.assertEqual(car.get_state().steering_pct, 50.0)

        # Explicit clear_estop() re-enables driving
        car.clear_estop()
        self.assertFalse(car.estop_latched)
        car.drive(15.0, 65.0)
        self.assertAlmostEqual(car.get_state().throttle_pct, 15.0, places=2)
        self.assertAlmostEqual(car.get_state().steering_pct, 65.0, places=2)

    def test_command_age_watchdog_zeros_throttle_after_stall(self) -> None:
        """Heartbeat command-age watchdog overrides non-zero throttle to safe neutral (0%, 50%) after >0.5s stall."""
        import time as _time
        from src.hardware.car_config import CarConfig
        from src.hardware.car_control import CarController

        class DummySock:
            def sendto(self, data: bytes, addr: tuple) -> int:
                return len(data)
            def close(self) -> None:
                pass

        cfg = CarConfig(emergency_stop_repeats=1, emergency_stop_interval_s=0.001, heartbeat_hz=50.0)
        car = CarController(config=cfg, sock=DummySock())
        car._cmd_watchdog_s = 0.08
        car.start()
        try:
            car.drive(16.0, 75.0)
            self.assertAlmostEqual(car.get_state().throttle_pct, 16.0, places=2)
            # Wait past watchdog timeout without sending another drive()
            _time.sleep(0.18)
            st = car.get_state()
            self.assertEqual(st.throttle_pct, 0.0)
            self.assertEqual(st.steering_pct, 50.0)
        finally:
            car.stop()

    def test_video_stream_get_stats_decays_fps_to_zero_on_stall(self) -> None:
        """VideoStream.get_stats() reports live FPS when frames arrive and decays to 0.0 FPS when stalled >0.5s."""
        import time as _time
        from src.hardware.video_stream import FramePacket, VideoStream

        vs = VideoStream(rtsp_url="rtsp://127.0.0.1/dummy", backend="opencv", auto_reconnect=False)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        now = _time.monotonic()

        # Simulate active 25 FPS stream
        with vs._lock:
            vs._connected = True
            vs._status = "LIVE"
            vs._frame_times.extend([now - 0.08, now - 0.04, now])
            vs._latest_packet = FramePacket(frame=frame, frame_id=3, timestamp=now)
        st_live = vs.get_stats()
        self.assertGreater(st_live.fps, 20.0)
        self.assertEqual(st_live.transport, "udp")

        # Simulate stalled stream (>0.5s old timestamp) -> FPS must decay to 0.0
        stale_ts = now - 0.80
        with vs._lock:
            vs._frame_times.clear()
            vs._frame_times.extend([stale_ts - 0.08, stale_ts - 0.04, stale_ts])
            vs._latest_packet = FramePacket(frame=frame, frame_id=3, timestamp=stale_ts)
        st_stale = vs.get_stats()
        self.assertEqual(st_stale.fps, 0.0)
        self.assertGreater(st_stale.frame_age_ms, 500.0)

    def test_touch_watchdog_keeps_throttle_alive_and_stops_after_touches_cease(self) -> None:
        """touch_watchdog() keeps throttle alive across >0.5s without re-calling drive(), stops 0.5s after touches cease, and never clears E-STOP."""
        import time as _time
        from src.hardware.car_config import CarConfig
        from src.hardware.car_control import CarController

        class DummySock:
            def sendto(self, data: bytes, addr: tuple) -> int:
                return len(data)
            def close(self) -> None:
                pass

        cfg = CarConfig(emergency_stop_repeats=1, emergency_stop_interval_s=0.001, heartbeat_hz=40.0)
        car = CarController(config=cfg, sock=DummySock())
        car.start()
        try:
            car.drive(16.0, 50.0)
            # Keep touching watchdog every 0.10s for 0.70s (> 0.50s default timeout)
            for _ in range(7):
                _time.sleep(0.10)
                car.touch_watchdog()
                self.assertAlmostEqual(car.get_state().throttle_pct, 16.0, places=2)

            # Cease touches -> watchdog must stop throttle after >0.50s
            _time.sleep(0.65)
            self.assertEqual(car.get_state().throttle_pct, 0.0)
            self.assertEqual(car.get_state().steering_pct, 50.0)

            # touch_watchdog() must never clear an active E-STOP latch
            car.emergency_stop()
            car.touch_watchdog()
            self.assertTrue(car.estop_latched)
        finally:
            car.stop()

    def test_v3_dual_edge_d0_rejects_cold_entry_and_wall_hold_break(self) -> None:
        """V3: Dual-edge (L+R) with dashes == 0 is rejected on cold entry and cannot break Wall-Hold."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ys = np.linspace(210.0, 120.0, 8)
        l_str = [(140.0, float(y)) for y in ys]
        r_str = [(260.0, float(y)) for y in ys]
        ec_str = [(200.0, float(y)) for y in ys]
        ctrl._extract_corridor_edges = lambda *a, **kw: (ec_str, l_str, r_str, 0.90, 120.0)
        ctrl._asphalt_mass_center = lambda *a, **kw: 200.0
        ctrl._chain_bev_dashes = lambda *a, **kw: []

        # 1. Cold entry (no prior dash anchor): L+R with d == 0 must NOT form a CONF 75% live lane
        res_cold = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertLess(res_cold.confidence, 0.50)
        self.assertTrue(ctrl._last_overlay_ctx["using_fallback"])
        self.assertFalse(ctrl._has_dash_anchor)

        # 2. Breaking Wall-Hold: L+R with d == 0 must NOT release active Wall-Hold
        ctrl._last_valid_wheel = 96.0
        ctrl._smooth_wheel = 96.0
        ctrl._wall_fallback_hold_frames = 6
        res_hold = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res_hold.track_lost)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 7)
        self.assertAlmostEqual(res_hold.wheel, 96.0, places=1)

    def test_v3_dual_edge_d0_tolerates_two_blinks_rejects_third_and_resets_on_dash(self) -> None:
        """V3: Active dash-anchored lane tolerates 1-2 consecutive d==0 blinks, rejects on the 3rd, and resets on d>=1."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ys = np.linspace(210.0, 120.0, 8)
        l_str = [(140.0, float(y)) for y in ys]
        r_str = [(260.0, float(y)) for y in ys]
        ec_str = [(200.0, float(y)) for y in ys]
        ctrl._extract_corridor_edges = lambda *a, **kw: (ec_str, l_str, r_str, 0.90, 120.0)
        ctrl._asphalt_mass_center = lambda *a, **kw: 200.0

        # Anchor on a confirmed lane with dashes >= 2
        ctrl._chain_bev_dashes = lambda *a, **kw: [(200.0, 210.0), (200.0, 170.0), (200.0, 130.0)]
        res_anchor = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(res_anchor.track_lost)
        self.assertTrue(ctrl._has_dash_anchor)
        self.assertEqual(ctrl._d0_dual_streak, 0)

        # Blink 1 & Blink 2 with d == 0: tolerated (still live dual-edge lane, not fallback)
        ctrl._chain_bev_dashes = lambda *a, **kw: []
        res_b1 = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(ctrl._last_overlay_ctx["using_fallback"])
        self.assertGreaterEqual(res_b1.confidence, 0.65)
        self.assertEqual(ctrl._d0_dual_streak, 1)

        res_b2 = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(ctrl._last_overlay_ctx["using_fallback"])
        self.assertGreaterEqual(res_b2.confidence, 0.65)
        self.assertEqual(ctrl._d0_dual_streak, 2)

        # Frame 3 consecutive d == 0: rejected -> drops to fallback and clears dash anchor
        res_b3 = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertTrue(ctrl._last_overlay_ctx["using_fallback"])
        self.assertLess(res_b3.confidence, 0.50)
        self.assertFalse(ctrl._has_dash_anchor)
        self.assertEqual(ctrl._d0_dual_streak, 0)

        # Re-acquiring d >= 1 resets streak and re-anchors cleanly
        ctrl._chain_bev_dashes = lambda *a, **kw: [(200.0, 180.0)]
        res_rec = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertFalse(ctrl._last_overlay_ctx["using_fallback"])
        self.assertTrue(ctrl._has_dash_anchor)
        self.assertEqual(ctrl._d0_dual_streak, 0)

        # reset() clears both fields cleanly
        ctrl.reset()
        self.assertFalse(ctrl._has_dash_anchor)
        self.assertEqual(ctrl._d0_dual_streak, 0)

    def test_return_aware_virtual_bumper_suppresses_when_returning_to_center(self) -> None:
        """Virtual Bumper keeps full repulsion when drifting toward wall, but suppresses to 0 when returning."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.85, 70.0)
        ctrl._compute_virtual_bumper_offset = lambda *a, **kw: -18.0  # right wall pushing left

        # Frame 1: car near right wall (tx=100), drifting further right (tx=110 -> 100, d_cte < 0)
        ctrl._last_cte = (115.0 - 200.0) / 200.0
        ctrl._has_prev_cte = True
        ctrl._smooth_d_cte = -0.60
        ctrl._chain_bev_dashes = lambda *a, **kw: [(100.0, 210.0), (100.0, 170.0), (100.0, 130.0)]
        ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertAlmostEqual(ctrl._last_bumper_offset, -18.0, places=2)

        # Frame 2: car now actively returning toward center (tx=100 -> 130, d_cte > +0.55)
        ctrl._smooth_target_x = 100.0
        ctrl._last_cte = (100.0 - 200.0) / 200.0
        ctrl._smooth_d_cte = 0.70
        ctrl._chain_bev_dashes = lambda *a, **kw: [(135.0, 210.0), (135.0, 170.0), (135.0, 130.0)]
        ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertAlmostEqual(ctrl._last_bumper_offset, 0.0, places=2)

    def test_smooth_straightaway_la_ramp_without_cliff_and_sharp_turn_preserved(self) -> None:
        """Straightaway la stays >= 0.45 for mild far_dx, ramps smoothly with no cliff, and drops on sharp turns."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        # Mild straightaway angle (far_dx=30, low curv, d=4) stays >= 0.45
        ctrl._smooth_la_ratio = 0.55
        for _ in range(10):
            la_mild = ctrl._compute_lookahead_ratio(0.0005, False, far_dx=30.0, has_straight_horizon=True, dash_count=4)
        self.assertGreaterEqual(la_mild, 0.45)

        # No cliff across far_dx=35..40: continuous drop < 0.03 per 5 px
        vals = []
        for fdx in (30.0, 35.0, 40.0, 45.0):
            ctrl._smooth_la_ratio = 0.50
            for _ in range(15):
                v = ctrl._compute_lookahead_ratio(0.0005, False, far_dx=fdx, has_straight_horizon=True, dash_count=4)
            vals.append(v)
        for a, b in zip(vals, vals[1:]):
            self.assertGreaterEqual(a, b)
            self.assertLess(a - b, 0.04)

        # Genuine sharp turn (high curvature) still drops cleanly below 0.30
        for _ in range(6):
            la_turn = ctrl._compute_lookahead_ratio(0.005, False, far_dx=60.0, has_straight_horizon=True, dash_count=4)
        self.assertLess(la_turn, 0.30)

    def test_speed_horizon_blocks_fdy12_surge_before_turn_while_keeping_real_straights(self) -> None:
        """Short-horizon y_far > 0.48*bh (run60 f=99..100 fdy=12) stays at corner floor, while full straight accelerates."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.85, 125.0)
        # Short forward visibility: 4 dashes stopping at y=125 (> 0.48*251=120.5) with high la=0.49
        ctrl._smooth_la_ratio = 0.49
        ctrl._chain_bev_dashes = lambda *a, **kw: [(210.0, 215.0), (210.0, 185.0), (210.0, 155.0), (210.0, 125.0)]
        for _ in range(6):
            res_short = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertAlmostEqual(res_short.speed, cfg.min_speed, places=1)

        # Full forward straightaway (y=215..45 <= 0.42*251): accelerates cleanly above corner floor
        ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.85, 40.0)
        ctrl._chain_bev_dashes = lambda *a, **kw: [(200.0, 215.0), (200.0, 170.0), (200.0, 125.0), (200.0, 80.0), (200.0, 45.0)]
        for _ in range(10):
            res_str = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertGreater(res_str.speed, cfg.min_speed + 15.0)

    def test_bend_guard_blocks_outward_right_kick_and_locks_corner_floor(self) -> None:
        """Heading-invariant Bend Guard (run60 f=156..165) cancels rightward kick, zeros opposing bumper, and locks min_speed."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        ctrl._smooth_speed = 65.0
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.85, 60.0)
        ctrl._compute_virtual_bumper_offset = lambda *a, **kw: 18.0
        # Near target right of center (tx~225), upper centerline bending strongly left (x_far~140)
        ctrl._chain_bev_dashes = lambda *a, **kw: [(230.0, 210.0), (222.0, 170.0), (190.0, 125.0), (140.0, 80.0)]
        res = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertEqual(ctrl._last_bumper_offset, 0.0)
        self.assertLess(res.wheel, 55.0)
        self.assertAlmostEqual(res.speed, cfg.min_speed, places=1)

    def test_hold_and_lost_exit_d2_resets_stale_poly_target_and_dcte(self) -> None:
        """Exiting Wall-Hold (even h=1..3) or TRACK LOST into d>=2 PP clears _smooth_poly, _smooth_target_x, and _smooth_d_cte."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.85, 60.0)
        ctrl._chain_bev_dashes = lambda *a, **kw: [(200.0, 210.0), (200.0, 170.0), (200.0, 130.0)]

        # Case A: short HOLD (h=2) exiting into d>=2 centered lane must NOT inherit stale d_cte or tx=80
        ctrl._wall_fallback_hold_frames = 2
        ctrl._smooth_poly = (0.008, -0.5, 80.0)
        ctrl._smooth_target_x = 80.0
        ctrl._smooth_d_cte = 4.5
        ctrl._last_cte = -0.60
        ctrl._has_prev_cte = True
        ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertEqual(ctrl._wall_fallback_hold_frames, 0)
        self.assertAlmostEqual(ctrl._smooth_d_cte, 0.0, places=3)
        self.assertAlmostEqual(ctrl._smooth_target_x, 200.0, delta=3.0)

        # Case B: TRACK LOST exiting into d>=2 clears stale d_cte & target_x
        ctrl._last_track_lost = True
        ctrl._smooth_target_x = 320.0
        ctrl._smooth_d_cte = -3.8
        ctrl._last_cte = 0.60
        ctrl._has_prev_cte = True
        ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertAlmostEqual(ctrl._smooth_d_cte, 0.0, places=3)
        self.assertAlmostEqual(ctrl._smooth_target_x, 200.0, delta=3.0)

    def test_crooked_car_speed_gate_blocks_acceleration_above_15pct_wheel(self) -> None:
        """Live _compute_speed locks min_speed when |W-50| > 15% (blocking crooked surges), while |W-50| <= 15% accelerates."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        spd_crooked_r = ctrl._compute_speed(wheel=66.0, curvature_a=0.0, far_dx=2.0, far_dy=60.0, fallback=False)
        spd_crooked_l = ctrl._compute_speed(wheel=34.0, curvature_a=0.0, far_dx=2.0, far_dy=60.0, fallback=False)
        spd_straight = ctrl._compute_speed(wheel=56.0, curvature_a=0.0, far_dx=2.0, far_dy=60.0, fallback=False)
        self.assertEqual(spd_crooked_r, cfg.min_speed)
        self.assertEqual(spd_crooked_l, cfg.min_speed)
        self.assertGreater(spd_straight, cfg.min_speed + 20.0)

    def test_lane_half_width_ema_rejects_wide_outliers_and_stays_clamped(self) -> None:
        """_build_edge_curves_and_centers rejects half_w > 1.25*default and clamps _lane_half_width_ema to [0.75, 1.15]*default."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        rows = np.array([140, 160, 180, 200], dtype=np.int32)
        # Feed 100 px half-width outlier (> 1.25 * 76 = 95 px) -> ignored completely
        left_out = [(100.0, float(y)) for y in rows]
        right_out = [(300.0, float(y)) for y in rows]
        ctrl._lane_half_width_ema = 60.0
        ctrl._build_edge_curves_and_centers(left_out, right_out, rows, cfg.bev_height)
        self.assertAlmostEqual(ctrl._lane_half_width_ema, 60.0, places=3)

        # Feed repeated 92 px measurements (within 1.25*default) -> clamped at 1.15*76 = 87.4 px
        left_w = [(108.0, float(y)) for y in rows]
        right_w = [(292.0, float(y)) for y in rows]
        for _ in range(20):
            ctrl._build_edge_curves_and_centers(left_w, right_w, rows, cfg.bev_height)
        self.assertLessEqual(ctrl._lane_half_width_ema, 1.15 * cfg.default_lane_half_width_px + 1e-6)
        self.assertGreaterEqual(ctrl._lane_half_width_ema, 0.75 * cfg.default_lane_half_width_px - 1e-6)

    def test_lock_pink_polarity_prevents_gray_floor_flip_and_triggers_track_lost(self) -> None:
        """Once black_on_pink is confirmed (>=3 frames), bright gray lab floor never flips to black_on_white and stops (Speed=0)."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        self.assertTrue(cfg.lock_pink_polarity)
        ctrl = LaneController(cfg)
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        cv2.line(pink, (200, 200), (200, 359), (20, 20, 20), 6)
        cv2.line(pink, (440, 200), (440, 359), (20, 20, 20), 6)
        for _ in range(4):
            ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertEqual(ctrl._detected_polarity, "black_on_pink")

        # Drive onto bright neutral gray floor (L~175, A~128, B~128) with dark tile seams for 15 frames
        gray_floor = np.full((360, 640, 3), (175, 175, 175), dtype=np.uint8)
        cv2.line(gray_floor, (220, 200), (220, 359), (40, 40, 40), 6)
        cv2.line(gray_floor, (420, 200), (420, 359), (40, 40, 40), 6)
        for _ in range(15):
            res = ctrl.process_frame(gray_floor, dt=0.04, draw_overlay=False)
        self.assertEqual(ctrl._detected_polarity, "black_on_pink")
        self.assertTrue(res.track_lost)
        self.assertEqual(res.speed, 0.0)

        # reset() clears the pink lock so white-track runs remain unaffected
        ctrl.reset()
        self.assertIsNone(ctrl._detected_polarity)

    def test_bend_guard_strong_opposite_bend_never_steers_against_turn(self) -> None:
        """Strong right bend (tx~130, x_far~195, bend_dx=+65 >= 45 px) clamps eff_tx >= cx and zeros opposing dT so W >= 50%."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(cfg)
        ctrl._active_polarity = "black_on_pink"
        ctrl._detected_polarity = "black_on_pink"
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.85, 60.0)
        ctrl._compute_virtual_bumper_offset = lambda *a, **kw: -12.0  # opposing left push
        # Seed negative d_cte (opposing left derivative kick) and smooth_wheel = 50
        ctrl._smooth_wheel = 50.0
        ctrl._smooth_target_x = 135.0
        ctrl._last_cte = (150.0 - 200.0) / 200.0
        ctrl._has_prev_cte = True
        ctrl._smooth_d_cte = -1.5
        # 4 dashes: near left of center (~130), upper bending strongly right (~195..205)
        ctrl._chain_bev_dashes = lambda *a, **kw: [(132.0, 210.0), (138.0, 175.0), (168.0, 130.0), (200.0, 80.0)]
        res = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
        self.assertGreaterEqual(res.wheel, 50.0)
        self.assertAlmostEqual(res.speed, cfg.min_speed, places=1)

    def test_video_stream_invalid_transport_and_artifact_download_guard(self) -> None:
        """VideoStream rejects invalid transport in __init__, and /download/{file} returns 409 while running."""
        from fastapi.testclient import TestClient
        from src import app as web_app
        from src.hardware.video_stream import VideoStream

        with self.assertRaises(ValueError):
            VideoStream(rtsp_url="rtsp://127.0.0.1/live", transport="http")

        client = TestClient(web_app.app)
        with web_app._state_lock:
            prev_running = web_app._state["running"]
            web_app._state["running"] = True
        try:
            r_mid = client.get("/download/telemetry.csv")
            self.assertEqual(r_mid.status_code, 409)
        finally:
            with web_app._state_lock:
                web_app._state["running"] = prev_running

    def test_render_overlay_handles_empty_projected_curve_safely(self) -> None:
        """_render_overlay does not crash when _project_bev_to_orig returns an empty curve list."""
        ctrl = LaneController(VisionConfig.for_live_camera(use_calibration=False))
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        ctrl._project_bev_to_orig = lambda *a, **kw: []
        out = ctrl._render_overlay(
            frame=frame, orig_w=640, orig_h=360, poly_coeffs=(0.0, 0.0, 200.0),
            raw_bev_pts=[], wheel=50.0, speed=45.0, confidence=1.0,
            track_lost=False, dash_count=3, using_fallback=False,
        )
        self.assertEqual(out.shape, frame.shape)

    def test_manual_drive_estop_hud_and_calibration_resolution(self) -> None:
        """manual_drive renders E-STOP banner when latched and loads calibration by default."""
        import manual_drive
        from src.hardware.car_config import CarConfig, DEFAULT_CONFIG
        from src.hardware.car_control import CarState

        state = CarState(throttle_pct=0.0, steering_pct=50.0, steering_deg=0.0, raw_throttle=0x80, raw_steering=0x80)
        canvas_normal = np.full((360, 640, 3), 28, dtype=np.uint8)
        canvas_estop = canvas_normal.copy()
        out_normal = manual_drive.draw_hud(canvas_normal, state, 40, True, (False, False, False, False), estop_latched=False)
        out_estop = manual_drive.draw_hud(canvas_estop, state, 40, True, (False, False, False, False), estop_latched=True)
        self.assertEqual(out_estop.shape, (360, 640, 3))
        self.assertGreater(float(np.abs(out_estop.astype(np.int16) - out_normal.astype(np.int16)).mean()), 1.0)

        # Explicit config override takes precedence
        custom = CarConfig(steering_trim_raw=5)
        self.assertEqual(manual_drive.resolve_manual_car_config(config=custom).steering_trim_raw, 5)
        # Disabled calibration falls back to DEFAULT_CONFIG
        cfg_nocal = manual_drive.resolve_manual_car_config(config=None, use_calibration=False)
        self.assertEqual(cfg_nocal.steering_trim_raw, DEFAULT_CONFIG.steering_trim_raw)

    def test_run_sim_default_corner_floor_matches_live(self) -> None:
        """run_sim defaults corner_floor to 14.5% (matching live) when no calibration is passed."""
        import run_sim

        st_pink = run_sim._create_sim_session(
            "pink_realistic", direction="cw",
            latency_ms=200.0, glare=False, speed_cap=16.0,
            use_calibration=None, steering_bias=0.0, steer_noise=0.0,
        )
        st_dark = run_sim._create_sim_session(
            "dark_realistic", direction="cw",
            latency_ms=200.0, glare=False, speed_cap=16.0,
            use_calibration=None, steering_bias=0.0, steer_noise=0.0,
        )
        self.assertAlmostEqual(st_pink["corner_floor"], 14.5, places=3)
        self.assertAlmostEqual(st_dark["corner_floor"], 14.5, places=3)

    def test_app_copy_raw_async_tracked_and_joined(self) -> None:
        """_copy_raw_async tracks the copy thread and _wait_raw_copy joins until file is ready."""
        import tempfile
        import src.app as web_app

        with tempfile.TemporaryDirectory() as tmpdir:
            src_file = Path(tmpdir) / "src_raw.mp4"
            dst_file = Path(tmpdir) / "dst_raw.mp4"
            payload = b"fake-mp4-header-" + (b"0123456789" * 4096)
            src_file.write_bytes(payload)

            t = web_app._copy_raw_async(src_file, dst_file)
            self.assertIsNotNone(t)
            web_app._wait_raw_copy(timeout_s=5.0)
            self.assertFalse(t.is_alive())
            self.assertTrue(dst_file.exists())
            self.assertEqual(dst_file.read_bytes(), payload)

    def test_straightaway_048bh_horizon_unlock_strictly_gated(self) -> None:
        """0.48*bh straightaway horizon unlocks acceleration only when straight, low-curv, and uncrooked."""
        ctrl = LaneController(VisionConfig.for_live_camera(use_calibration=False))
        # Genuinely straight with horizon at 0.46*bh (between 0.42 and 0.48)
        v_straight = ctrl._compute_speed(
            wheel=52.0, curvature_a=0.0004, far_dx=4.0, far_dy=45.0,
            fallback=False, has_straight_horizon=True,
        )
        self.assertGreater(v_straight, ctrl.cfg.min_speed + 20.0)
        # Crooked car (|W-50| > 15%) stays locked at corner floor even with horizon
        v_crooked = ctrl._compute_speed(
            wheel=68.0, curvature_a=0.0004, far_dx=4.0, far_dy=45.0,
            fallback=False, has_straight_horizon=True,
        )
        self.assertAlmostEqual(v_crooked, ctrl.cfg.min_speed, places=3)
        # Bend Guard / fallback stays locked at corner floor
        v_guard = ctrl._compute_speed(
            wheel=52.0, curvature_a=0.0004, far_dx=4.0, far_dy=45.0,
            fallback=True, has_straight_horizon=True,
        )
        self.assertAlmostEqual(v_guard, ctrl.cfg.min_speed, places=3)

    def test_pre_corner_coast_brake_pulse_triggers_only_from_high_speed(self) -> None:
        """PreCornerCoastBrake is disabled by default (0 frames); when enabled, fires only from >=16.5% -> floor."""
        from src.app import PreCornerCoastBrake

        # Default instance is disabled (0 frames) — drops directly to corner_floor without 0% stiction stall
        cb_default = PreCornerCoastBrake()
        self.assertEqual(cb_default.pulse_frames, 0)
        cb_default.apply(18.5, corner_floor=14.8, algo_speed=90.0, min_algo_speed=45.0, track_lost=False, in_wall_hold=False)
        s0, c0 = cb_default.apply(14.8, corner_floor=14.8, algo_speed=45.0, min_algo_speed=45.0, track_lost=False, in_wall_hold=False)
        self.assertFalse(c0)
        self.assertAlmostEqual(s0, 14.8)

        cb = PreCornerCoastBrake(high_speed_thresh_pct=16.5, lookback_frames=3, pulse_frames=3)
        # Slow driving (<16.5%) -> braking to floor must NOT coast
        s, c = cb.apply(16.0, corner_floor=14.5, algo_speed=75.0, min_algo_speed=45.0, track_lost=False, in_wall_hold=False)
        self.assertFalse(c)
        self.assertAlmostEqual(s, 16.0)
        s, c = cb.apply(14.5, corner_floor=14.5, algo_speed=45.0, min_algo_speed=45.0, track_lost=False, in_wall_hold=False)
        self.assertFalse(c)
        self.assertAlmostEqual(s, 14.5)

        # High-speed burst (>=16.5%) -> braking to floor triggers 3-frame 0% pulse, then resumes 14.5%
        s, c = cb.apply(18.5, corner_floor=14.5, algo_speed=90.0, min_algo_speed=45.0, track_lost=False, in_wall_hold=False)
        self.assertFalse(c)
        for _ in range(3):
            s, c = cb.apply(14.5, corner_floor=14.5, algo_speed=45.0, min_algo_speed=45.0, track_lost=False, in_wall_hold=False)
            self.assertTrue(c)
            self.assertEqual(s, 0.0)
        s, c = cb.apply(14.5, corner_floor=14.5, algo_speed=45.0, min_algo_speed=45.0, track_lost=False, in_wall_hold=False)
        self.assertFalse(c)
        self.assertAlmostEqual(s, 14.5)

        # Wall-Hold must NEVER coast even after >=16.5%
        cb.apply(18.5, corner_floor=14.5, algo_speed=90.0, min_algo_speed=45.0, track_lost=False, in_wall_hold=False)
        s, c = cb.apply(14.5, corner_floor=14.5, algo_speed=45.0, min_algo_speed=45.0, track_lost=False, in_wall_hold=True)
        self.assertFalse(c)
        self.assertAlmostEqual(s, 14.5)

    def test_live_corner_floor_options_api_and_clamping(self) -> None:
        """/api/options updates live corner_floor within [14.0, 16.0] and exposes it in /api/status."""
        import src.app as web_app

        client = TestClient(app)
        prev_flr = web_app._state["corner_floor"]
        try:
            r1 = client.post("/api/options", json={"corner_floor": 14.8})
            self.assertEqual(r1.status_code, 200)
            self.assertAlmostEqual(r1.json()["corner_floor"], 14.8, places=2)
            self.assertEqual(r1.json()["corner_floor_raw_hex"], "0x93")
            self.assertAlmostEqual(client.get("/api/status").json()["corner_floor"], 14.8, places=2)
            r2 = client.post("/api/options", json={"corner_floor": 15.4})
            self.assertEqual(r2.json()["corner_floor_raw_hex"], "0x94")

            # Clamping bounds [14.0, 16.0]
            r_hi = client.post("/api/options", json={"corner_floor": 19.5})
            self.assertAlmostEqual(r_hi.json()["corner_floor"], 16.0, places=2)
            r_lo = client.post("/api/options", json={"corner_floor": 10.0})
            self.assertAlmostEqual(r_lo.json()["corner_floor"], 14.0, places=2)
        finally:
            with web_app._state_lock:
                web_app._state["corner_floor"] = prev_flr

    def test_sharp_turn_memory_arms_wall_hold_after_3_frame_dip(self) -> None:
        """Sustained sharp turn (>=80%, 2+ frames) -> 3-frame same-side dip (66->62->59.4) -> d=1 arms Wall-Hold."""
        ctrl = LaneController(VisionConfig.for_live_camera(use_calibration=False))
        # Simulate 2 consecutive sharp-turn PP frames (>=80%)
        ctrl._sharp_turn_dir = 1
        ctrl._sharp_turn_streak = 2
        ctrl._recent_sharp_turn_wheel = 88.0
        ctrl._recent_sharp_turn_age = 0
        # 3-frame dip on the same side (66 -> 62 -> 59.4)
        for w_dip in (66.0, 62.0, 59.4):
            ctrl._last_valid_wheel = w_dip
            ctrl._recent_sharp_turn_age += 1
        self.assertEqual(ctrl._recent_sharp_turn_age, 3)
        eff = ctrl._effective_wall_hold_wheel()
        self.assertAlmostEqual(eff, 88.0, places=1)
        self.assertGreaterEqual(abs(eff - 50.0), 25.0)

    def test_sharp_turn_memory_does_not_arm_from_gentle_driving(self) -> None:
        """Gentle entry (55%-65%, never reached >=80%) does NOT arm sharp-turn memory or Wall-Hold."""
        ctrl = LaneController(VisionConfig.for_live_camera(use_calibration=False))
        ctrl._last_valid_wheel = 62.0
        self.assertIsNone(ctrl._recent_sharp_turn_wheel)
        eff = ctrl._effective_wall_hold_wheel()
        self.assertAlmostEqual(eff, 62.0, places=1)
        self.assertLess(abs(eff - 50.0), 25.0)

    def test_sharp_turn_memory_clears_on_straight_deadband_or_side_flip(self) -> None:
        """Entering 45%-55% deadband or flipping to opposite side clears memory and blocks Wall-Hold."""
        ctrl = LaneController(VisionConfig.for_live_camera(use_calibration=False))
        ctrl._recent_sharp_turn_wheel = 90.0
        ctrl._recent_sharp_turn_age = 1
        # Straight deadband (52%) does not arm
        ctrl._last_valid_wheel = 52.0
        self.assertAlmostEqual(ctrl._effective_wall_hold_wheel(), 52.0, places=1)
        # Opposite side (38%) does not arm
        ctrl._last_valid_wheel = 38.0
        self.assertAlmostEqual(ctrl._effective_wall_hold_wheel(), 38.0, places=1)
        # Explicit clear (as triggered on straight/flip/Hold-exit/reset) wipes state
        ctrl._clear_sharp_turn_memory()
        self.assertIsNone(ctrl._recent_sharp_turn_wheel)
        self.assertEqual(ctrl._recent_sharp_turn_age, 999)

    def test_sharp_turn_memory_expires_after_4_frames(self) -> None:
        """Sharp-turn memory expires once age > 4 frames and no longer arms Wall-Hold."""
        ctrl = LaneController(VisionConfig.for_live_camera(use_calibration=False))
        ctrl._recent_sharp_turn_wheel = 90.0
        ctrl._last_valid_wheel = 64.0
        ctrl._recent_sharp_turn_age = 4
        self.assertAlmostEqual(ctrl._effective_wall_hold_wheel(), 90.0, places=1)
        ctrl._recent_sharp_turn_age = 5
        self.assertAlmostEqual(ctrl._effective_wall_hold_wheel(), 64.0, places=1)

    def test_bend_guard_continuous_c0_ramp_has_no_45px_step_jump(self) -> None:
        """Across |bend_dx| = 43 -> 45 -> 47 px, Bend Guard shifts wheel smoothly without a binary jump."""
        cfg = VisionConfig.for_live_camera(use_calibration=False)
        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        wheels = []
        for far_x in (242.0, 240.0, 238.0):  # near ~285 -> bend_dx = -43, -45, -47 px
            ctrl = LaneController(cfg)
            ctrl._active_polarity = "black_on_pink"
            ctrl._detected_polarity = "black_on_pink"
            ctrl._smooth_wheel = 70.0
            ctrl._extract_corridor_edges = lambda *a, **kw: ([], [], [], 0.85, 60.0)
            ctrl._compute_virtual_bumper_offset = lambda *a, **kw: 0.0
            pts = [(288.0, 210.0), (285.0, 165.0), (265.0, 120.0), (far_x, 80.0)]
            ctrl._chain_bev_dashes = lambda *a, _p=pts, **kw: _p
            res = ctrl.process_frame(pink, dt=0.04, draw_overlay=False)
            wheels.append(res.wheel)
        self.assertLess(abs(wheels[1] - wheels[0]), 6.0)
        self.assertLess(abs(wheels[2] - wheels[1]), 6.0)

    def test_process_frame_guards_4ch_and_nan_dt(self) -> None:
        """process_frame safely rejects 4-channel BGRA frames and sanitizes NaN/negative dt."""
        ctrl = LaneController(VisionConfig.for_live_camera(use_calibration=False))
        bgra = np.zeros((360, 640, 4), dtype=np.uint8)
        res_4ch = ctrl.process_frame(bgra, dt=0.04, draw_overlay=False)
        self.assertTrue(res_4ch.track_lost)
        self.assertEqual(res_4ch.speed, 0.0)

        pink = np.full((360, 640, 3), (140, 100, 195), dtype=np.uint8)
        res_nan = ctrl.process_frame(pink, dt=float("nan"), draw_overlay=False)
        res_neg = ctrl.process_frame(pink, dt=-0.05, draw_overlay=False)
        self.assertTrue(math.isfinite(res_nan.wheel) and math.isfinite(res_nan.speed))
        self.assertTrue(math.isfinite(res_neg.wheel) and math.isfinite(res_neg.speed))
        self.assertTrue(math.isfinite(ctrl._smooth_wheel) and math.isfinite(ctrl._smooth_d_cte))

    def test_api_options_rejects_non_finite_values(self) -> None:
        """POST /api/options rejects NaN/Inf numeric options with HTTP 400 so /api/status stays valid."""
        import src.app as web_app

        client = TestClient(app)
        # Send raw JSON with Infinity/NaN or call endpoint helper directly via OptionsRequest
        with self.assertRaises(Exception) as ctx:
            asyncio.run(web_app.api_set_options(web_app.OptionsRequest(speed_cap=float("nan"))))
        self.assertEqual(getattr(ctx.exception, "status_code", None), 400)
        with self.assertRaises(Exception) as ctx2:
            asyncio.run(web_app.api_set_options(web_app.OptionsRequest(corner_floor=float("inf"))))
        self.assertEqual(getattr(ctx2.exception, "status_code", None), 400)
        self.assertEqual(client.get("/api/status").status_code, 200)

    def test_vehicle_update_guards_dt_and_stderr_drain_catches_runtime_error(self) -> None:
        """RealisticVehicle ignores dt<=0/NaN, and VideoStream._drain_stderr handles RuntimeError."""
        from src.hardware.video_stream import VideoStream
        from src.realistic_sim import RealisticVehicle

        rveh = RealisticVehicle(x=1.0, y=2.0, theta=0.3, v=0.2)
        rveh.update(100.0, 18.0, 0.0)
        rveh.update(100.0, 18.0, -0.04)
        rveh.update(100.0, 18.0, float("nan"))
        self.assertEqual((rveh.x, rveh.y, rveh.theta, rveh.v), (1.0, 2.0, 0.3, 0.2))

        class _ReentrantPipe:
            def readline(self):
                raise RuntimeError("reentrant call inside <_io.BufferedReader>")

        vs = VideoStream(rtsp_url="rtsp://127.0.0.1/test")
        vs._drain_stderr(_ReentrantPipe())  # Must not raise

    def test_run_sim_forwards_seed_to_realistic_vehicle(self) -> None:
        """_create_sim_session forwards seed to RealisticVehicle so steer_noise varies across seeds."""
        import run_sim

        s42 = run_sim._create_sim_session("pink_realistic", steer_noise=2.0, seed=42)
        s99 = run_sim._create_sim_session("pink_realistic", steer_noise=2.0, seed=99)
        s42["car"].update(50.0, 16.0, 0.04)
        s99["car"].update(50.0, 16.0, 0.04)
        self.assertNotAlmostEqual(s42["car"].delta_rad, s99["car"].delta_rad, places=6)

    def test_white_on_dark_walls_mask_captures_curbs_and_excludes_dashes(self) -> None:
        """white_on_dark produces a non-empty curb walls_mask on dark_realistic while excluding interior dashes."""
        from src.realistic_sim import RealisticTrackEnvironment

        vcfg = VisionConfig.for_live_camera(use_calibration=False)
        env = RealisticTrackEnvironment(theme="dark_realistic", direction="cw", live_vision_cfg=vcfg)
        fpv = env.render_fpv(*env.spawn_pose())
        ctrl = LaneController(vcfg)
        for _ in range(3):
            res = ctrl.process_frame(fpv, dt=0.04, draw_overlay=False)
        self.assertEqual(ctrl._detected_polarity, "white_on_dark")
        self.assertFalse(res.track_lost)

        bev_bgr = cv2.warpPerspective(
            fpv, ctrl._M, (vcfg.bev_width, vcfg.bev_height), flags=cv2.INTER_LINEAR
        )
        bev_lab = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2LAB)
        dash_mask, corridor, _corridor_raw, walls_mask = ctrl._lab_masks(bev_lab)
        self.assertIsNotNone(walls_mask)
        self.assertGreaterEqual(int(np.count_nonzero(walls_mask)), vcfg.wall_hold_min_walls_px)
        # Interior white dashes (inside eroded asphalt corridor) must never overlap walls_mask
        interior_dashes = cv2.bitwise_and(dash_mask, corridor)
        self.assertGreater(int(np.count_nonzero(interior_dashes)), 0)
        self.assertEqual(int(np.count_nonzero(cv2.bitwise_and(interior_dashes, walls_mask))), 0)

    def test_session_startup_clears_stale_artifacts_and_starts_without_videos(self) -> None:
        """Lifespan startup wipes stale artifacts from RUN_DIR and starts with empty session video list."""
        app_module.RUN_DIR.mkdir(parents=True, exist_ok=True)
        (app_module.RUN_DIR / "telemetry.csv").write_text("stale\n", encoding="utf-8")

        with TestClient(app) as client:
            st = client.get("/api/status").json()
            self.assertEqual(st["available_videos"], [])
            self.assertFalse(any(st["artifacts"].values()))
            self.assertEqual(client.get("/download/all.zip").status_code, 404)

    def test_unrecorded_run_clears_stale_artifacts_and_returns_404_zip(self) -> None:
        """Running with record_live=False clears prior artifacts at start and leaves /download/all.zip 404."""
        client = TestClient(app)
        app_module.RUN_DIR.mkdir(parents=True, exist_ok=True)
        (app_module.RUN_DIR / "telemetry.csv").write_text("stale\n", encoding="utf-8")
        try:
            self.assertEqual(client.post("/api/options", json={"record_live": False}).status_code, 200)
            self.assertEqual(client.post("/api/mode", json={"mode": "simulator:pink_realistic"}).status_code, 200)
            self.assertEqual(client.post("/api/start").status_code, 200)
            time.sleep(0.15)
            self.assertEqual(client.post("/api/stop").status_code, 200)

            st = client.get("/api/status").json()
            self.assertFalse(any(st["artifacts"].values()))
            self.assertEqual(client.get("/download/all.zip").status_code, 404)
        finally:
            client.post("/api/stop")
            client.post("/api/options", json={"record_live": True})

    def test_playback_speed_half_x_and_paused_frame_stepping(self) -> None:
        """sim_speed_mult supports 0.5x and paused POST /api/step scrubs -1 backward and +1 forward."""
        client = TestClient(app)
        try:
            r_opt = client.post("/api/options", json={"sim_speed_mult": 0.5, "record_live": False})
            self.assertEqual(r_opt.status_code, 200)
            self.assertAlmostEqual(r_opt.json()["sim_speed_mult"], 0.5, places=2)

            self.assertEqual(client.post("/api/mode", json={"mode": "simulator:pink_realistic"}).status_code, 200)
            self.assertEqual(client.post("/api/options", json={"sim_speed_mult": 2.0}).status_code, 200)
            self.assertEqual(client.post("/api/start").status_code, 200)
            deadline = time.monotonic() + 3.0
            while len(app_module._step_buffer) < 5 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertGreaterEqual(len(app_module._step_buffer), 3)

            r_pause = client.post("/api/pause")
            self.assertEqual(r_pause.status_code, 200)
            self.assertTrue(r_pause.json()["paused"])
            time.sleep(0.08)

            f_head = client.get("/api/status").json()["frame"]
            r_back = client.post("/api/step", json={"delta": -1})
            self.assertEqual(r_back.status_code, 200)
            self.assertTrue(r_back.json()["ok"])
            self.assertLess(client.get("/api/status").json()["frame"], f_head)

            r_fwd_buf = client.post("/api/step", json={"delta": 1})
            self.assertEqual(r_fwd_buf.status_code, 200)
            self.assertEqual(client.get("/api/status").json()["frame"], f_head)

            r_fwd_live = client.post("/api/step", json={"delta": 1})
            self.assertEqual(r_fwd_live.status_code, 200)
            t_wait = time.monotonic() + 1.5
            f_next = f_head
            while time.monotonic() < t_wait:
                f_next = client.get("/api/status").json()["frame"]
                if f_next > f_head:
                    break
                time.sleep(0.02)
            self.assertGreater(f_next, f_head)
        finally:
            client.post("/api/stop")
            client.post("/api/options", json={"sim_speed_mult": 1.0, "record_live": True})

    def test_hybrid_lap_counter_anchor_arming_peak_cooldown_and_reset(self) -> None:
        """HybridLapCounter: skips stationary launch, gates on turns+time, peaks once w/ cooldown, and resets."""
        from src.lap_counter import HybridLapCounter, LapCounterConfig

        rng = np.random.default_rng(7)
        start_img = rng.integers(30, 220, size=(360, 640, 3), dtype=np.uint8)
        other_img = rng.integers(30, 220, size=(360, 640, 3), dtype=np.uint8)

        cfg = LapCounterConfig(min_lap_s=10.5, cooldown_s=10.5, match_subsample=2)
        lc = HybridLapCounter(cfg)

        # 1. Stationary frames before launch must NOT lock anchor
        for k in range(10):
            st = lc.update(other_img, t_s=k * 0.1, wheel_pct=50.0, out_speed_pct=0.0, track_lost=False)
            self.assertFalse(st.anchor_ready)
            self.assertEqual(st.lap_count, 0)

        # Moving frames capture 3-frame anchor gallery spaced >=0.20s apart
        t = 1.0
        for _ in range(15):
            st = lc.update(start_img, t_s=t, wheel_pct=50.0, out_speed_pct=15.0, track_lost=False)
            t += 0.05
        self.assertTrue(st.anchor_ready)
        self.assertFalse(st.armed)

        # 2. Visual match while disarmed (before min_lap_s or without turns) is ignored
        for _ in range(10):
            st = lc.update(start_img, t_s=t, wheel_pct=50.0, out_speed_pct=15.0, track_lost=False)
            t += 0.05
        self.assertFalse(st.armed)
        self.assertEqual(st.lap_count, 0)

        # Complete 2 right turns + 1 left turn and exceed min_lap_s (10.5s)
        for wheel_val, dur_steps in ((85.0, 20), (50.0, 10), (85.0, 20), (50.0, 10), (15.0, 20), (50.0, 150)):
            for _ in range(dur_steps):
                st = lc.update(other_img, t_s=t, wheel_pct=wheel_val, out_speed_pct=15.0, track_lost=False)
                t += 0.05
        self.assertTrue(st.armed)
        self.assertEqual(st.lap_count, 0)

        # 3. Armed visual peak triggers exactly 1 lap and cooldown blocks double-counting
        for _ in range(6):
            st = lc.update(start_img, t_s=t, wheel_pct=50.0, out_speed_pct=15.0, track_lost=False)
            t += 0.05
        # Drop below threshold to confirm peak
        st = lc.update(other_img, t_s=t, wheel_pct=50.0, out_speed_pct=15.0, track_lost=False)
        t += 0.05
        st = lc.update(other_img, t_s=t, wheel_pct=50.0, out_speed_pct=15.0, track_lost=False)
        self.assertEqual(st.lap_count, 1)
        self.assertIsNotNone(st.last_lap_s)
        self.assertIsNotNone(st.best_lap_s)
        self.assertFalse(st.armed)

        # Immediate re-presentation of start_img during cooldown must NOT double-count
        for _ in range(10):
            t += 0.05
            st = lc.update(start_img, t_s=t, wheel_pct=50.0, out_speed_pct=15.0, track_lost=False)
        self.assertEqual(st.lap_count, 1)

        # 4. reset() clears all state cleanly
        lc.reset()
        st0 = lc.get_state()
        self.assertEqual(st0.lap_count, 0)
        self.assertEqual(st0.lap_times, [])
        self.assertIsNone(st0.last_lap_s)
        self.assertIsNone(st0.best_lap_s)
        self.assertFalse(st0.anchor_ready)
        self.assertFalse(st0.armed)

    def test_lap_counter_exception_never_breaks_control_loop(self) -> None:
        """An exception raised inside _lap_counter.update() is isolated and never stalls frame processing."""
        client = TestClient(app)
        uploaded_name = None
        orig_update = app_module._lap_counter.update

        def _boom(*args, **kwargs):
            raise RuntimeError("synthetic lap counter failure")

        with tempfile.TemporaryDirectory(prefix="rc_lap_iso_") as tmp:
            sample_mp4 = Path(tmp) / "lap_iso.mp4"
            writer = cv2.VideoWriter(str(sample_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 180))
            frame = np.full((180, 320, 3), (140, 100, 195), dtype=np.uint8)
            for _ in range(12):
                writer.write(frame)
            writer.release()
            with open(sample_mp4, "rb") as fh:
                r_up = client.post("/api/upload_video", files={"file": ("lap_iso.mp4", fh.read(), "video/mp4")})
            self.assertEqual(r_up.status_code, 200)
            uploaded_name = r_up.json()["filename"]

        try:
            app_module._lap_counter.update = _boom
            client.post("/api/options", json={"record_live": False, "sim_speed_mult": 2.0})
            self.assertEqual(client.post("/api/mode", json={"mode": f"video:{uploaded_name}"}).status_code, 200)
            self.assertEqual(client.post("/api/start").status_code, 200)
            deadline = time.monotonic() + 2.5
            st = client.get("/api/status").json()
            while st["frame"] <= 4 and time.monotonic() < deadline:
                time.sleep(0.05)
                st = client.get("/api/status").json()
            self.assertGreater(st["frame"], 4)
        finally:
            app_module._lap_counter.update = orig_update
            client.post("/api/stop")
            client.post("/api/options", json={"record_live": True, "sim_speed_mult": 1.0})
            if uploaded_name:
                try:
                    (app_module.DATA_DIR / uploaded_name).unlink(missing_ok=True)
                except OSError:
                    pass
                app_module._cached_videos = app_module._list_videos()


if __name__ == "__main__":
    unittest.main()

