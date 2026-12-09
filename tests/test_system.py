"""Automated unit and integration tests for Vision, Simulator, and Web UI."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

import src.app as app_module
from src.app import app
from src.simulator import RCVehicle, TrackEnvironment, VehicleConfig, WhiteLabTrackEnvironment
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


class TestRCVehicle(unittest.TestCase):
    """Unit tests for the Ackermann kinematic bicycle model."""

    def test_straight_motion(self) -> None:
        car = RCVehicle(x=0.0, y=0.0, theta=0.0, v=0.0, config=VehicleConfig(steer_noise_std_pct=0.0))
        for _ in range(10):
            car.update(wheel_pct=50.0, speed_pct=100.0, dt=0.033)
        self.assertGreater(car.x, 0.2)
        self.assertAlmostEqual(car.y, 0.0, places=5)
        self.assertAlmostEqual(car.theta, 0.0, places=5)

    def test_steering_direction_and_clamping(self) -> None:
        cfg = VehicleConfig(steer_noise_std_pct=0.0)
        car_left = RCVehicle(config=cfg)
        car_right = RCVehicle(config=cfg)
        for _ in range(10):
            car_left.update(wheel_pct=-20.0, speed_pct=80.0, dt=0.033)
            car_right.update(wheel_pct=150.0, speed_pct=80.0, dt=0.033)
        self.assertLess(car_left.theta, 0.0)
        self.assertGreater(car_right.theta, 0.0)


class TestLaneController(unittest.TestCase):
    """Unit tests for IPM + LAB + RANSAC lane detection and PID control."""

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
        dark_env = TrackEnvironment()
        dark_fpv = dark_env.render_fpv(*dark_env.spawn_pose())
        ctrl_dark = LaneController(VisionConfig())
        for _ in range(3):
            res_d = ctrl_dark.process_frame(dark_fpv, dt=0.033, draw_overlay=False)
        self.assertEqual(ctrl_dark._detected_polarity, "white_on_dark")
        self.assertFalse(res_d.track_lost)

        white_env = WhiteLabTrackEnvironment()
        white_fpv = white_env.render_fpv(*white_env.spawn_pose())
        ctrl_white = LaneController(VisionConfig())
        for _ in range(3):
            res_w = ctrl_white.process_frame(white_fpv, dt=0.033, draw_overlay=False)
        self.assertEqual(ctrl_white._detected_polarity, "black_on_white")
        self.assertFalse(res_w.track_lost)
        self.assertAlmostEqual(res_w.wheel, 50.0, delta=10.0)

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


class TestTrackEnvironment(unittest.TestCase):
    """Unit tests for procedural geometric track and FPV renderer."""

    def test_spawn_and_fpv_render(self) -> None:
        env = TrackEnvironment()
        sx, sy, stheta = env.spawn_pose()
        on_track, laps = env.check_state(sx, sy)
        self.assertTrue(on_track)
        self.assertEqual(laps, 0)

        fpv = env.render_fpv(sx, sy, stheta)
        self.assertEqual(fpv.shape, (360, 640, 3))
        self.assertEqual(fpv.dtype, np.uint8)

    def test_lap_counting_arming_and_crossing(self) -> None:
        env = TrackEnvironment()
        ppm = env.px_per_meter

        # 1. Local jitter around start/finish line must NOT increment laps
        for idx in [-2, 2, -1, 1]:
            px, py = env.centerline_px[idx % len(env.centerline_px)]
            _, laps = env.check_state(float(px) / ppm, float(py) / ppm)
            self.assertEqual(laps, 0)

        # 2. Advance > 150 px forward to arm lap detector
        arm_px, arm_py = env.centerline_px[120]
        _, laps = env.check_state(float(arm_px) / ppm, float(arm_py) / ppm)
        self.assertEqual(laps, 0)

        # 3. Approach from behind start line and cross forward -> laps == 1
        pre_px, pre_py = env.centerline_px[-5]
        env.check_state(float(pre_px) / ppm, float(pre_py) / ppm)
        post_px, post_py = env.centerline_px[5]
        _, laps = env.check_state(float(post_px) / ppm, float(post_py) / ppm)
        self.assertEqual(laps, 1)

    def test_white_track_and_off_track_foul_counter(self) -> None:
        env = WhiteLabTrackEnvironment()
        sx, sy, stheta = env.spawn_pose()
        on_track, laps = env.check_state(sx, sy)
        self.assertTrue(on_track)
        self.assertEqual(laps, 0)
        self.assertEqual(env.off_track_events, 0)

        fpv = env.render_fpv(sx, sy, stheta)
        self.assertEqual(fpv.shape, (360, 640, 3))

        # Two consecutive off-track frames count as 1 foul event and 2 off-track frames
        on1, _ = env.check_state(0.0, 0.0)
        on2, _ = env.check_state(0.0, 0.0)
        self.assertFalse(on1)
        self.assertFalse(on2)
        self.assertEqual(env.off_track_events, 1)
        self.assertEqual(env.off_track_frames, 2)

        # Returning on-track and exiting again increments off_track_events to 2
        env.check_state(sx, sy)
        env.check_state(0.0, 0.0)
        self.assertEqual(env.off_track_events, 2)
        self.assertEqual(env.off_track_frames, 3)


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
        videos = client.get("/api/status").json().get("available_videos", [])
        if not videos:
            self.skipTest("No sample .mp4 videos in data/")

        r_mode = client.post("/api/mode", json={"mode": f"video:{videos[0]}"})
        self.assertEqual(r_mode.status_code, 200)

        self.assertEqual(client.post("/api/start").status_code, 200)
        time.sleep(0.8)
        status = client.get("/api/status").json()
        self.assertGreater(status["frame"], 5)

        self.assertEqual(client.post("/api/stop").status_code, 200)
        self.assertEqual(client.get("/download/telemetry.csv").status_code, 200)
        self.assertEqual(client.get("/download/overlay.mp4").status_code, 200)

    def test_pause_snapshot_options_and_live_modes(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.post("/api/mode", json={"mode": "simulator:white"}).status_code, 200)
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
            },
        )

        # Live modes accepted by /api/mode
        self.assertEqual(client.post("/api/mode", json={"mode": "live:manual"}).status_code, 200)
        self.assertEqual(client.post("/api/mode", json={"mode": "live:auto"}).status_code, 200)
        self.assertEqual(client.post("/api/mode", json={"mode": "simulator"}).status_code, 200)


if __name__ == "__main__":
    unittest.main()

