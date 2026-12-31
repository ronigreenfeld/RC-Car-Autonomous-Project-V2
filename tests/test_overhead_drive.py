"""Automated unit and closed-loop simulation tests for Overhead Autonomous Driving (Issue #3)."""

from __future__ import annotations

import math
import time
from typing import Optional
import unittest

import cv2
import numpy as np

from src.overhead_drive.authority import ControlAuthorityLock, ControlOwner
from src.overhead_drive.closed_loop_sim import ClosedLoopOverheadSim
from src.overhead_drive.controller import (
    BACKWARDS_WARNING,
    OverheadPurePursuitController,
    canonicalize_centerline_cw,
    signed_polygon_area_img,
    wrap_pi,
)
from src.overhead_drive.types import OverheadDriveConfig
from src.referee.detector_tracker import extract_long_axis_rad
from src.referee.types import CarPose, OverheadWorldState, TrackGeometry
from src.overhead_drive.sim_env import RCVehicle


def _make_circle_waypoints(cx: float, cy: float, r: float, n: int = 80, cw: bool = True) -> list[tuple[float, float]]:
    ts = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    if not cw:
        ts = -ts
    # In Y-down image coords, increasing angle (cos(t), sin(t)) is CW on screen
    return [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in ts]


def _make_world_state(
    waypoints: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    x: float,
    y: float,
    frame_id: int = 1,
    ts: float = 1.0,
    vx: float = 0.0,
    vy: float = 0.0,
    status: str = "TRACKING",
    axis_angle_rad: Optional[float] = 0.0,
    off_track_event: bool = False,
) -> OverheadWorldState:
    track = TrackGeometry(
        centerline_waypoints=tuple((float(p[0]), float(p[1])) for p in waypoints),
        has_homography=True,
        has_mask=True,
    )
    pose = CarPose(
        car_id="Car A",
        x=float(x),
        y=float(y),
        heading_rad=math.atan2(vy, vx) if math.hypot(vx, vy) >= 15.0 else None,
        heading_valid=math.hypot(vx, vy) >= 15.0,
        vx=float(vx),
        vy=float(vy),
        confidence=0.0 if status == "LOST" else 1.0,
        status=status,
        is_moving=math.hypot(vx, vy) >= 15.0,
        off_track_pct=1.0 if off_track_event else 0.0,
        is_off_track=off_track_event,
        off_track_event=off_track_event,
        axis_angle_rad=axis_angle_rad,
    )
    return OverheadWorldState(
        timestamp_s=float(ts),
        frame_id=int(frame_id),
        source="mock",
        cars={"Car A": pose},
        track=track,
    )


class TestOverheadAutonomousDriving(unittest.TestCase):
    """Wave 1 verification suite (D1-D5)."""

    # ------------------------------------------------------------------
    # D1: Canonical CW/CCW Winding & Verified Image-Space Steering Sign
    # ------------------------------------------------------------------
    def test_d1_canonical_winding_and_steering_sign(self) -> None:
        ccw_pts = _make_circle_waypoints(320.0, 180.0, 100.0, n=64, cw=False)
        self.assertLess(signed_polygon_area_img(np.array(ccw_pts)), 0.0)

        cw_canon = canonicalize_centerline_cw(ccw_pts, direction="cw")
        self.assertGreater(signed_polygon_area_img(cw_canon), 0.0)

        ccw_canon = canonicalize_centerline_cw(cw_canon, direction="ccw")
        self.assertLess(signed_polygon_area_img(ccw_canon), 0.0)

        # Verify RCVehicle steering sign in Y-down image coords:
        # wheel > 50 turns CW (theta increases -> +y right turn), wheel < 50 turns CCW (left turn)
        car_r = RCVehicle(x=0.0, y=0.0, theta=0.0, v=1.0)
        car_r.update(wheel_pct=85.0, speed_pct=50.0, dt=0.1)
        self.assertGreater(car_r.theta, 0.0, "wheel_pct > 50 must turn right (CW, theta > 0)")

        car_l = RCVehicle(x=0.0, y=0.0, theta=0.0, v=1.0)
        car_l.update(wheel_pct=15.0, speed_pct=50.0, dt=0.1)
        self.assertLess(car_l.theta, 0.0, "wheel_pct < 50 must turn left (CCW, theta < 0)")

        # Verify controller produces wheel > 50 when target is to driver's right (CW loop at top)
        # At top of CW circle (320, 80), heading is right (+x, theta=0), path curves DOWN (+y = driver's right)
        ctrl_cw = OverheadPurePursuitController(
            OverheadDriveConfig(direction="cw", lookahead_px=45.0, latency_comp_s=0.0)
        )
        track = TrackGeometry(
            centerline_waypoints=tuple((float(p[0]), float(p[1])) for p in cw_canon),
            has_homography=True,
            has_mask=True,
        )
        pose_top = CarPose(
            car_id="Car A",
            x=320.0,
            y=80.0,
            heading_rad=0.0,
            heading_valid=True,
            vx=40.0,
            vy=0.0,
            confidence=1.0,
            status="TRACKING",
            is_moving=True,
            off_track_pct=0.0,
            is_off_track=False,
            off_track_event=False,
            axis_angle_rad=0.0,
        )
        ws_cw = OverheadWorldState(timestamp_s=1.0, frame_id=1, source="test", cars={"Car A": pose_top}, track=track)
        ok, _ = ctrl_cw.start(ws_cw)
        self.assertTrue(ok)
        out_cw = ctrl_cw.step(ws_cw, now_s=1.0)
        self.assertGreater(out_cw.wheel_pct, 55.0, "CW turn ahead (driver's right) must steer wheel_pct > 50")

        # On CCW loop at top (320, 80), heading is left (-x, theta=pi), path curves DOWN (+y = driver's left!)
        ctrl_ccw = OverheadPurePursuitController(
            OverheadDriveConfig(direction="ccw", lookahead_px=45.0, latency_comp_s=0.0)
        )
        pose_top_ccw = CarPose(
            car_id="Car A",
            x=320.0,
            y=80.0,
            heading_rad=math.pi,
            heading_valid=True,
            vx=-40.0,
            vy=0.0,
            confidence=1.0,
            status="TRACKING",
            is_moving=True,
            off_track_pct=0.0,
            is_off_track=False,
            off_track_event=False,
            axis_angle_rad=0.0,
        )
        ws_ccw = OverheadWorldState(timestamp_s=1.0, frame_id=1, source="test", cars={"Car A": pose_top_ccw}, track=track)
        ok2, _ = ctrl_ccw.start(ws_ccw)
        self.assertTrue(ok2)
        out_ccw = ctrl_ccw.step(ws_ccw, now_s=1.0)
        self.assertLess(out_ccw.wheel_pct, 45.0, "CCW turn ahead (driver's left) must steer wheel_pct < 50")

    # ------------------------------------------------------------------
    # D2: Version-Proof cv2.boxPoints Long-Axis Extraction & t=0 Heading Lock
    # ------------------------------------------------------------------
    def test_d2_boxpoints_long_axis_and_instant_heading_lock(self) -> None:
        # Sweep elongated rectangle across 0..175 deg — zero 90-degree flips allowed
        for deg in range(0, 180, 15):
            canvas = np.zeros((120, 120), dtype=np.uint8)
            rect = ((60.0, 60.0), (34.0, 14.0), float(deg))
            box = np.int32(np.round(cv2.boxPoints(rect)))
            cv2.fillPoly(canvas, [box], 255)
            est = extract_long_axis_rad(canvas)
            self.assertIsNotNone(est, f"Failed to extract long axis at {deg} deg")
            assert est is not None
            gt_rad = math.radians(deg) % math.pi
            # Angular difference modulo pi
            diff = abs(math.atan2(math.sin(2.0 * (est - gt_rad)), math.cos(2.0 * (est - gt_rad)))) * 0.5
            self.assertLess(math.degrees(diff), 6.0, f"Axis error too large at {deg} deg: got {math.degrees(est):.1f}")

        # Circular blob must return None
        circ = np.zeros((80, 80), dtype=np.uint8)
        cv2.circle(circ, (40, 40), 12, 255, -1)
        self.assertIsNone(extract_long_axis_rad(circ))

        # Instant t=0 stationary heading lock resolves 180-deg ambiguity for CW vs CCW
        cw_pts = _make_circle_waypoints(320.0, 180.0, 100.0, n=64, cw=True)
        track = TrackGeometry(centerline_waypoints=tuple(cw_pts), has_homography=True, has_mask=True)
        # Car stationary at bottom (320, 280), axis=0 rad (horizontal). CW tangent is (-1, 0) -> pi rad!
        pose_bot = CarPose(
            car_id="Car A",
            x=320.0,
            y=280.0,
            heading_rad=None,
            heading_valid=False,
            vx=0.0,
            vy=0.0,
            confidence=1.0,
            status="TRACKING",
            is_moving=False,
            off_track_pct=0.0,
            is_off_track=False,
            off_track_event=False,
            axis_angle_rad=0.0,
        )
        ws = OverheadWorldState(timestamp_s=0.0, frame_id=1, source="test", cars={"Car A": pose_bot}, track=track)

        ctrl_cw = OverheadPurePursuitController(OverheadDriveConfig(direction="cw"))
        ok, _ = ctrl_cw.start(ws)
        self.assertTrue(ok)
        out_cw = ctrl_cw.step(ws, now_s=0.0)
        self.assertAlmostEqual(abs(wrap_pi(float(out_cw.heading_rad) - math.pi)), 0.0, delta=0.12)

        ctrl_ccw = OverheadPurePursuitController(OverheadDriveConfig(direction="ccw"))
        ok2, _ = ctrl_ccw.start(ws)
        self.assertTrue(ok2)
        out_ccw = ctrl_ccw.step(ws, now_s=0.0)
        self.assertAlmostEqual(abs(wrap_pi(float(out_ccw.heading_rad) - 0.0)), 0.0, delta=0.12)

    # ------------------------------------------------------------------
    # D3: Noise-Safe Backwards Guard, Distinct frame_id Gating & Two-Tier Stop
    # ------------------------------------------------------------------
    def test_d3_backwards_guard_distinct_frame_gating_and_two_tier_stop(self) -> None:
        cw_pts = _make_circle_waypoints(320.0, 180.0, 100.0, n=64, cw=True)
        track = TrackGeometry(centerline_waypoints=tuple(cw_pts), has_homography=True, has_mask=True)

        def _mk_ws(fid: int, ts: float, x: float, y: float, status: str = "TRACKING") -> OverheadWorldState:
            p = CarPose(
                car_id="Car A",
                x=x,
                y=y,
                heading_rad=None,
                heading_valid=False,
                vx=0.0,
                vy=0.0,
                confidence=1.0 if status == "TRACKING" else 0.0,
                status=status,
                is_moving=False,
                off_track_pct=0.0,
                is_off_track=False,
                off_track_event=False,
                axis_angle_rad=0.0,
            )
            return OverheadWorldState(timestamp_s=ts, frame_id=fid, source="test", cars={"Car A": p}, track=track)

        # Part A: 1-2 px camera jitter backwards must NOT false-trigger E_STOP
        ctrl = OverheadPurePursuitController(
            OverheadDriveConfig(direction="cw", backwards_guard_dist_px=10.0, resume_debounce_frames=4)
        )
        ok, _ = ctrl.start(_mk_ws(1, 0.0, 320.0, 80.0))  # Top of CW circle, forward is +x
        self.assertTrue(ok)
        out_jitter = ctrl.step(_mk_ws(2, 0.05, 318.2, 80.5), now_s=0.05)  # 1.9 px jitter backwards
        self.assertEqual(out_jitter.fsm_state, "DRIVING")

        # True backwards displacement >= 10 px -> immediate latched E_STOP with warning
        out_back = ctrl.step(_mk_ws(3, 0.15, 308.0, 80.0), now_s=0.15)  # 12 px backwards (-x)
        self.assertEqual(out_back.fsm_state, "E_STOP")
        self.assertEqual(out_back.speed_pct, 0.0)
        self.assertEqual(out_back.wheel_pct, 50.0)
        self.assertEqual(out_back.stop_reason, BACKWARDS_WARNING)

        # Latched E_STOP must NEVER auto-resume even on 10 fresh TRACKING frames
        for k in range(4, 14):
            o = ctrl.step(_mk_ws(k, 0.05 * k, 325.0, 80.0), now_s=0.05 * k)
            self.assertEqual(o.fsm_state, "E_STOP")
            self.assertEqual(o.speed_pct, 0.0)

        # Part B: SAFETY_PAUSE auto-resume requires >= 4 DISTINCT frame_ids
        ctrl.clear_estop()
        self.assertEqual(ctrl.fsm_state, "IDLE")
        ctrl.start(_mk_ws(20, 1.0, 320.0, 80.0))
        out_lost = ctrl.step(_mk_ws(21, 1.05, 320.0, 80.0, status="LOST"), now_s=1.05)
        self.assertEqual(out_lost.fsm_state, "SAFETY_PAUSE")
        self.assertEqual(out_lost.speed_pct, 0.0)

        # Repeating the SAME frame_id=22 across 10 control ticks must NOT auto-resume!
        ws_same = _mk_ws(22, 1.10, 320.0, 80.0, status="TRACKING")
        for tick in range(10):
            o_same = ctrl.step(ws_same, now_s=1.10 + tick * 0.01)
            self.assertEqual(o_same.fsm_state, "SAFETY_PAUSE", "Duplicate frame_id must not satisfy debounce")

        # Now feed 3 more DISTINCT frame_ids (23, 24 -> still paused; 25 -> 4th distinct frame -> DRIVING!)
        self.assertEqual(ctrl.step(_mk_ws(23, 1.15, 320.0, 80.0), now_s=1.15).fsm_state, "SAFETY_PAUSE")
        self.assertEqual(ctrl.step(_mk_ws(24, 1.20, 320.0, 80.0), now_s=1.20).fsm_state, "SAFETY_PAUSE")
        out_resumed = ctrl.step(_mk_ws(25, 1.25, 320.0, 80.0), now_s=1.25)
        self.assertEqual(out_resumed.fsm_state, "DRIVING")
        self.assertGreater(out_resumed.speed_pct, 0.0)

    # ------------------------------------------------------------------
    # D4: Closed-Loop Tight-Hairpin Simulation (>= 4.0 LPM, 0 Off-Track)
    # ------------------------------------------------------------------
    def test_d4_closed_loop_tight_hairpin_sim_performance(self) -> None:
        sim = ClosedLoopOverheadSim(
            latency_ms=150,
            lighting_perturb=True,
            perspective_tilt=False,
            draw_aruco_corners=True,
            direction="cw",
            seed=42,
        )
        ws = sim.last_world_state
        self.assertIsNotNone(ws)
        assert ws is not None
        self.assertTrue(ws.track.has_centerline, "Real OverheadVisionLayer must extract tight-hairpin centerline")

        cfg = OverheadDriveConfig(
            speed_cap=56.0,
            corner_speed_floor=36.0,
            lookahead_px=34.0,
            min_lookahead_px=24.0,
            steering_gain=1.0,
            direction="cw",
            wheelbase_px=sim.wheelbase_td_px,
            max_steer_deg=19.0,
            latency_comp_s=0.12,
            sim_latency_ms=150,
        )
        ctrl = OverheadPurePursuitController(cfg)
        ok, msg = ctrl.start(ws)
        self.assertTrue(ok, f"Failed to start controller on closed-loop sim: {msg}")

        dt = 1.0 / 22.0
        n_steps = int(round(60.0 / dt))
        max_cmd_speed = 0.0

        for _ in range(n_steps):
            out = ctrl.step(ws, now_s=sim.sim_time_s)
            self.assertLessEqual(out.speed_pct, cfg.speed_cap + 1e-6)
            self.assertNotEqual(out.fsm_state, "E_STOP", f"Unexpected E_STOP: {out.stop_reason}")
            max_cmd_speed = max(max_cmd_speed, out.speed_pct)
            ws = sim.step(out.wheel_pct, out.speed_pct, dt=dt)

        self.assertGreaterEqual(sim.lpm, 4.0, f"Expected >= 4.0 LPM on tight-hairpin sim, got {sim.lpm:.2f} LPM")
        self.assertEqual(sim.off_track_events, 0, f"Expected 0 off-track exits, got {sim.off_track_events}")
        self.assertGreater(max_cmd_speed, 0.0)

    # ------------------------------------------------------------------
    # D5: ControlAuthorityLock Exclusivity & SAFETY_PAUSE Retention
    # ------------------------------------------------------------------
    def test_d5_control_authority_lock_exclusivity(self) -> None:
        lock = ControlAuthorityLock()
        self.assertEqual(lock.owner, ControlOwner.NONE)

        ok, _ = lock.acquire(ControlOwner.OVERHEAD_AUTO)
        self.assertTrue(ok)
        self.assertTrue(lock.is_owned_by(ControlOwner.OVERHEAD_AUTO))

        # Competing controllers must be rejected while OVERHEAD_AUTO holds lock
        ok_fpv, err_fpv = lock.acquire(ControlOwner.FPV_AUTO)
        self.assertFalse(ok_fpv)
        self.assertIn("OVERHEAD_AUTO", err_fpv)

        ok_man, _ = lock.acquire(ControlOwner.FPV_MANUAL)
        self.assertFalse(ok_man)

        # Wrong owner cannot release lock
        self.assertFalse(lock.release(ControlOwner.FPV_AUTO))
        self.assertTrue(lock.is_owned_by(ControlOwner.OVERHEAD_AUTO))

        # Correct owner releases cleanly -> FPV_AUTO can now acquire
        self.assertTrue(lock.release(ControlOwner.OVERHEAD_AUTO))
        self.assertEqual(lock.owner, ControlOwner.NONE)
        ok_fpv2, _ = lock.acquire(ControlOwner.FPV_AUTO)
        self.assertTrue(ok_fpv2)
        lock.force_release_all()
        self.assertEqual(lock.owner, ControlOwner.NONE)

    # ------------------------------------------------------------------
    # D6: Independent 20ms Watchdog (<= 50ms Stop), SAFETY_PAUSE vs E_STOP & Hardening
    # ------------------------------------------------------------------
    def test_d6_watchdog_safety_pause_auto_resume_and_latched_estop(self) -> None:
        import time
        from src.overhead_drive.service import OverheadDriveService

        cw_pts = _make_circle_waypoints(320.0, 180.0, 100.0, n=64, cw=True)
        track = TrackGeometry(centerline_waypoints=tuple(cw_pts), has_homography=True, has_mask=True)

        shared_state = {"fid": 1, "ts": time.perf_counter(), "status": "TRACKING", "freeze": False}
        cmds: list[tuple[float, float, float]] = []

        def _provider() -> OverheadWorldState:
            if not shared_state["freeze"]:
                shared_state["ts"] = time.perf_counter()
            p = CarPose(
                car_id="Car A",
                x=320.0,
                y=80.0,
                heading_rad=0.0,
                heading_valid=True,
                vx=30.0,
                vy=0.0,
                confidence=1.0 if shared_state["status"] == "TRACKING" else 0.0,
                status=shared_state["status"],
                is_moving=True,
                off_track_pct=0.0,
                is_off_track=False,
                off_track_event=False,
                axis_angle_rad=0.0,
            )
            return OverheadWorldState(
                timestamp_s=shared_state["ts"],
                frame_id=shared_state["fid"],
                source="mock_live",
                cars={"Car A": p},
                track=track,
            )

        def _actuator(wheel: float, speed: float) -> None:
            cmds.append((time.perf_counter(), wheel, speed))

        auth = ControlAuthorityLock()
        svc = OverheadDriveService(authority=auth, world_state_provider=_provider, actuator_callback=_actuator)
        try:
            svc.update_config({"watchdog_timeout_ms": 180, "resume_debounce_frames": 4, "speed_cap": 20.0})
            ok_c, _ = svc.connect(mode="live")
            self.assertTrue(ok_c)
            ok_s, msg_s = svc.start_driving()
            self.assertTrue(ok_s, msg_s)
            self.assertEqual(auth.owner, ControlOwner.OVERHEAD_AUTO)

            # Mid-drive CW -> CCW reversal must be blocked while DRIVING
            cfg_mid = svc.update_config({"direction": "ccw"})
            self.assertEqual(cfg_mid["direction"], "cw")

            time.sleep(0.08)
            self.assertTrue(any(spd > 0.0 for _, _, spd in cmds), "Service did not dispatch throttle > 0")

            # Freeze feed timestamp -> watchdog must enter SAFETY_PAUSE & send throttle=0 within <= 50ms of timeout
            cmds.clear()
            shared_state["freeze"] = True
            t_timeout_expected = shared_state["ts"] + 0.180
            deadline = time.perf_counter() + 0.6
            t_zero: float | None = None
            while time.perf_counter() < deadline:
                if svc.get_status()["fsm_state"] == "SAFETY_PAUSE":
                    zeros = [t for (t, _, spd) in cmds if spd == 0.0 and t >= t_timeout_expected - 0.01]
                    if zeros:
                        t_zero = zeros[0]
                        break
                time.sleep(0.01)

            self.assertIsNotNone(t_zero, "Watchdog did not trigger SAFETY_PAUSE with throttle=0")
            assert t_zero is not None
            self.assertLessEqual((t_zero - t_timeout_expected) * 1000.0, 50.0, "Watchdog reaction exceeded 50 ms")
            # ControlAuthorityLock MUST be retained during SAFETY_PAUSE
            self.assertEqual(auth.owner, ControlOwner.OVERHEAD_AUTO)

            # Unfreeze & advance 4 distinct fresh frame_ids -> must auto-resume DRIVING
            shared_state["freeze"] = False
            for _ in range(5):
                shared_state["fid"] += 1
                time.sleep(0.04)
            self.assertEqual(svc.get_status()["fsm_state"], "DRIVING")

            # Manual E_STOP -> strictly latched, releases lock, never auto-resumes
            svc.trigger_estop("Unit test E-STOP")
            self.assertEqual(svc.get_status()["fsm_state"], "E_STOP")
            self.assertEqual(auth.owner, ControlOwner.NONE)
            for _ in range(5):
                shared_state["fid"] += 1
                time.sleep(0.03)
            self.assertEqual(svc.get_status()["fsm_state"], "E_STOP")

            svc.clear_estop()
            self.assertEqual(svc.get_status()["fsm_state"], "IDLE")
            # Direction flip is allowed cleanly in IDLE
            cfg_idle = svc.update_config({"direction": "ccw"})
            self.assertEqual(cfg_idle["direction"], "ccw")
        finally:
            svc.disconnect()
            auth.force_release_all()

    # ------------------------------------------------------------------
    # D7: Exclusive ControlAuthorityLock Across FPV/Manual & Overhead APIs
    # ------------------------------------------------------------------
    def test_d7_exclusive_control_authority_across_fastapi_endpoints(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.authority import get_control_authority

        auth = get_control_authority()
        auth.force_release_all()
        with TestClient(app) as client:
            try:
                # Start Overhead Drive in sim mode (acquires OVERHEAD_AUTO lock)
                client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                r_start = client.post("/api/overhead_drive/start", json={})
                self.assertEqual(r_start.status_code, 200)
                self.assertTrue(r_start.json()["ok"])
                self.assertEqual(auth.owner, ControlOwner.OVERHEAD_AUTO)

                # Competing Manual API command must be rejected cleanly
                r_man = client.post("/api/manual", json={"throttle": 25.0, "steering": 50.0})
                self.assertEqual(r_man.status_code, 200)
                self.assertFalse(r_man.json()["ok"])
                self.assertIn("OVERHEAD_AUTO", r_man.json().get("error", ""))

                # Competing FPV live:auto start must be rejected cleanly
                client.post("/api/mode", json={"mode": "live:auto"})
                r_fpv = client.post("/api/start")
                self.assertEqual(r_fpv.status_code, 200)
                self.assertFalse(r_fpv.json()["ok"])
                self.assertIn("OVERHEAD_AUTO", r_fpv.json().get("error", ""))

                # Universal /api/emergency_stop is ALWAYS allowed and latches Overhead Drive E_STOP
                r_es = client.post("/api/emergency_stop")
                self.assertEqual(r_es.status_code, 200)
                st_od = client.get("/api/overhead_drive/status").json()
                self.assertEqual(st_od["fsm_state"], "E_STOP")
                self.assertEqual(auth.owner, ControlOwner.NONE)
            finally:
                client.post("/api/overhead_drive/disconnect", json={})
                client.post("/api/mode", json={"mode": "simulator"})
                auth.force_release_all()

    # ------------------------------------------------------------------
    # D8: FastAPI Overhead Drive Endpoints, Sim JPEG Feed & UI Tab
    # ------------------------------------------------------------------
    def test_d8_fastapi_overhead_drive_endpoints_and_ui(self) -> None:
        import time
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.service import get_overhead_drive_service

        with TestClient(app) as client:
            try:
                html = client.get("/").text
                self.assertIn("Overhead Drive", html)
                self.assertIn("tab-overhead-drive", html)
                self.assertIn("odBtnEstop", html)

                r_conn = client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                self.assertEqual(r_conn.status_code, 200)
                self.assertTrue(r_conn.json()["ok"])

                # Verify valid JPEG rendered for sim diagnostic overlay
                time.sleep(0.15)
                seq, jpg = get_overhead_drive_service().get_latest_jpeg()
                self.assertGreater(seq, 0)
                self.assertIsNotNone(jpg)
                assert jpg is not None
                self.assertTrue(jpg.startswith(b"\xff\xd8") and jpg.endswith(b"\xff\xd9"))

                r_cfg = client.post(
                    "/api/overhead_drive/config",
                    json={"config": {"speed_cap": 35.0, "lookahead_px": 32.0, "direction": "cw"}},
                )
                self.assertEqual(r_cfg.status_code, 200)
                self.assertEqual(r_cfg.json()["config"]["speed_cap"], 35.0)

                r_st = client.get("/api/overhead_drive/status").json()
                self.assertTrue(r_st["running"])
                self.assertTrue(r_st["has_calibration"])
                self.assertEqual(r_st["fsm_state"], "IDLE")

                r_disc = client.post("/api/overhead_drive/disconnect", json={})
                self.assertEqual(r_disc.status_code, 200)
                self.assertFalse(client.get("/api/overhead_drive/status").json()["running"])
            finally:
                client.post("/api/overhead_drive/disconnect", json={})

    # ------------------------------------------------------------------
    # D9: PassiveFpvRecorder — Zero vision_core, Fast Non-Fatal Unreachable RTSP & Valid MP4
    # ------------------------------------------------------------------
    def test_d9_passive_fpv_recorder_non_fatal_and_readable_mp4(self) -> None:
        from pathlib import Path
        import tempfile
        import time
        from src.overhead_drive.fpv_recorder import PassiveFpvRecorder

        # 1. Strictly ZERO imports of vision_core in fpv_recorder.py
        src_text = Path("src/overhead_drive/fpv_recorder.py").read_text(encoding="utf-8")
        self.assertNotIn("import vision_core", src_text)
        self.assertNotIn("from src.vision_core", src_text)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 2. Unreachable RTSP must fail fast (< 2.0s) and non-fatally
            rec_bad = PassiveFpvRecorder(tcp_probe_timeout_s=0.4)
            t0 = time.perf_counter()
            rec_bad.start(out_dir=tmp_dir / "bad_run", source_url="rtsp://127.0.0.1:19554/live/ch00_1")
            deadline = time.perf_counter() + 2.0
            while rec_bad.is_active and time.perf_counter() < deadline:
                time.sleep(0.03)
            elapsed = time.perf_counter() - t0
            self.assertFalse(rec_bad.is_active, "Unreachable RTSP recorder did not exit promptly")
            self.assertLess(elapsed, 2.0, "Unreachable RTSP probe hung beyond 2.0s")
            self.assertIn("unreachable", rec_bad.status_note.lower())
            self.assertIsNone(rec_bad.stop_and_flush())

            # 3. Valid video source -> writes readable non-zero fpv_raw.mp4
            src_vid = tmp_dir / "mock_fpv.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            w_src = cv2.VideoWriter(str(src_vid), fourcc, 20.0, (320, 180))
            for idx in range(15):
                fr = np.full((180, 320, 3), (40 + idx * 10, 90, 140), dtype=np.uint8)
                cv2.putText(fr, f"FPV {idx}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                w_src.write(fr)
            w_src.release()

            rec_ok = PassiveFpvRecorder()
            out_dir = tmp_dir / "ok_run"
            rec_ok.start(out_dir=out_dir, source_url=str(src_vid))
            deadline = time.perf_counter() + 3.0
            while rec_ok.frames_written < 10 and time.perf_counter() < deadline:
                time.sleep(0.03)
            saved_path = rec_ok.stop_and_flush(timeout_s=2.0)
            self.assertIsNotNone(saved_path)
            assert saved_path is not None
            self.assertTrue(saved_path.exists())

            cap = cv2.VideoCapture(str(saved_path))
            try:
                self.assertTrue(cap.isOpened())
                ok_f, fr_read = cap.read()
                self.assertTrue(ok_f and fr_read is not None)
                self.assertGreater(float(np.mean(fr_read)), 30.0)
            finally:
                cap.release()

    # ------------------------------------------------------------------
    # D10: Parallel Overhead Drive + Referee Export ZIP Containing Playable fpv_raw.mp4
    # ------------------------------------------------------------------
    def test_d10_parallel_referee_and_fpv_export_zip(self) -> None:
        import io
        from pathlib import Path
        import shutil
        import tempfile
        import time
        import zipfile
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.service import get_overhead_drive_service
        from src.referee.exporter import EXPORTS_ROOT

        created_dir: Path | None = None
        svc = get_overhead_drive_service()
        orig_cb = svc._actuator_callback
        orig_url = svc._fpv_source_url

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mock_fpv = tmp_dir / "mock_fpv_stream.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            w_src = cv2.VideoWriter(str(mock_fpv), fourcc, 20.0, (320, 180))
            for idx in range(24):
                fr = np.full((180, 320, 3), (60, 110, 80 + idx * 5), dtype=np.uint8)
                w_src.write(fr)
            w_src.release()

            with TestClient(app) as client:
                try:
                    # 1. Start Referee synthetic Solo 1-lap race with recording ON
                    client.post("/api/referee/start", json={"source": "synthetic"})
                    client.post(
                        "/api/referee/config",
                        json={
                            "config": {
                                "participant_mode": "solo",
                                "race_mode": "shared",
                                "win_condition": "laps",
                                "target_laps": 1,
                                "record_race": True,
                            }
                        },
                    )
                    time.sleep(0.35)
                    client.post("/api/referee/race/start", json={})

                    # Wait for active_export_dir to be exposed by Referee
                    active_dir = None
                    deadline = time.perf_counter() + 4.0
                    while time.perf_counter() < deadline:
                        st_r = client.get("/api/referee/status").json()
                        if st_r.get("active_export_dir"):
                            active_dir = st_r["active_export_dir"]
                            break
                        time.sleep(0.06)
                    self.assertIsNotNone(active_dir, "Referee must expose active_export_dir when race starts")

                    # 2. Attach OverheadDriveService in shared live mode with record_fpv_video=True
                    svc._actuator_callback = lambda w, s: None
                    svc.set_fpv_source_url(str(mock_fpv))
                    client.post("/api/overhead_drive/connect", json={"mode": "live"})
                    client.post("/api/overhead_drive/config", json={"config": {"record_fpv_video": True}})
                    r_go = client.post("/api/overhead_drive/start", json={})
                    self.assertTrue(r_go.json()["ok"], r_go.json())

                    # 3. Wait for Referee 1-lap race to finish and export
                    st_fin: dict = {}
                    deadline = time.perf_counter() + 14.0
                    while time.perf_counter() < deadline:
                        st_fin = client.get("/api/referee/status").json()
                        if st_fin.get("race_state") == "FINISHED" and st_fin.get("last_export_id"):
                            break
                        time.sleep(0.1)

                    export_id = st_fin.get("last_export_id")
                    self.assertIsNotNone(export_id)
                    assert isinstance(export_id, str)
                    created_dir = EXPORTS_ROOT / export_id

                    # 4. Download Referee ZIP (pre-ZIP guard flushes fpv_raw.mp4 cleanly)
                    dl = client.get(f"/api/referee/exports/{export_id}/download")
                    self.assertEqual(dl.status_code, 200)
                    with zipfile.ZipFile(io.BytesIO(dl.content), "r") as zf:
                        names = set(zf.namelist())
                        expected = {
                            "summary.json",
                            "summary.csv",
                            "raw_overhead.mp4",
                            "overlay_overhead.mp4",
                            "fpv_raw.mp4",
                        }
                        self.assertTrue(expected.issubset(names), f"Missing files in ZIP: {expected - names}")
                        for fname in expected:
                            self.assertGreater(zf.getinfo(fname).file_size, 0)

                        # Extract fpv_raw.mp4 from ZIP and verify readable non-zero frame
                        extracted = tmp_dir / "extracted_fpv_raw.mp4"
                        extracted.write_bytes(zf.read("fpv_raw.mp4"))
                        cap = cv2.VideoCapture(str(extracted))
                        try:
                            self.assertTrue(cap.isOpened())
                            ok_f, fr_z = cap.read()
                            self.assertTrue(ok_f and fr_z is not None)
                            self.assertGreater(float(np.mean(fr_z)), 30.0)
                        finally:
                            cap.release()
                finally:
                    client.post("/api/overhead_drive/disconnect", json={})
                    client.post("/api/referee/stop")
                    svc._actuator_callback = orig_cb
                    svc.set_fpv_source_url(orig_url)
                    if created_dir is not None and created_dir.exists():
                        shutil.rmtree(created_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # D11: Default-ON Recording (No Hang on Offline RTSP) & Simulated FPV Render
    # ------------------------------------------------------------------
    def test_d11_default_recording_on_and_sim_fpv_render(self) -> None:
        cfg = OverheadDriveConfig()
        self.assertTrue(cfg.record_fpv_video, "record_fpv_video must default to True")
        self.assertEqual(cfg.sim_speed_mult, 1)

        sim = ClosedLoopOverheadSim(latency_ms=150, direction="cw")
        fpv = sim.render_fpv()
        self.assertEqual(fpv.shape, (360, 640, 3))
        self.assertGreater(float(np.mean(fpv)), 40.0)

    # ------------------------------------------------------------------
    # D12: True 2x Simulator Speed (Fixed-dt Sub-stepping) & Elapsed Timer
    # ------------------------------------------------------------------
    def test_d12_sim_2x_speed_and_live_timer(self) -> None:
        import time
        from src.overhead_drive.service import OverheadDriveService

        auth = ControlAuthorityLock()
        svc = OverheadDriveService(authority=auth)
        try:
            svc.connect(mode="sim")
            svc.update_config({"speed_cap": 56.0, "sim_speed_mult": 2, "record_fpv_video": False})
            ok, msg = svc.start_driving()
            self.assertTrue(ok, msg)
            time.sleep(0.55)
            st = svc.get_status()
            self.assertEqual(st["sim_speed_mult"], 2)
            # At 2x speed, 0.55s wall-clock should advance >= 0.65s simulated elapsed_s (robust under heavy CPU load)
            self.assertGreaterEqual(st["elapsed_s"], 0.65)
            self.assertEqual(st["off_track_events"], 0)
        finally:
            svc.disconnect()
            auth.force_release_all()

    # ------------------------------------------------------------------
    # D13: Finish Run Flushes All 5 Artifacts & Unlocks ZIP Download
    # ------------------------------------------------------------------
    def test_d13_finish_run_flushes_all_videos_and_unlocks_zip(self) -> None:
        import io
        from pathlib import Path
        import shutil
        import tempfile
        import time
        import zipfile
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.service import OVERHEAD_EXPORTS_ROOT

        created_dir: Path | None = None
        with TestClient(app) as client:
            try:
                client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                client.post(
                    "/api/overhead_drive/config",
                    json={"config": {"speed_cap": 56.0, "record_fpv_video": True}},
                )
                r_go = client.post("/api/overhead_drive/start", json={})
                self.assertTrue(r_go.json()["ok"])

                # Drive briefly so frames are recorded
                time.sleep(0.45)

                # While DRIVING, export download must be rejected (HTTP 409)
                r_busy = client.get("/api/overhead_drive/exports/any_id/download")
                self.assertEqual(r_busy.status_code, 409)

                # Finish run -> stops car, flushes all writers, unlocks ZIP
                r_fin = client.post("/api/overhead_drive/finish", json={})
                self.assertEqual(r_fin.status_code, 200)
                body = r_fin.json()
                self.assertTrue(body["ok"])
                self.assertTrue(body["export_ready"])
                run_id = body["last_export_id"]
                self.assertIsNotNone(run_id)
                created_dir = OVERHEAD_EXPORTS_ROOT / run_id

                # Download ZIP & verify all 5 files are present and readable
                dl = client.get(f"/api/overhead_drive/exports/{run_id}/download")
                self.assertEqual(dl.status_code, 200)
                self.assertEqual(dl.headers.get("content-type"), "application/zip")
                with zipfile.ZipFile(io.BytesIO(dl.content), "r") as zf:
                    names = set(zf.namelist())
                    expected = {
                        "summary.json",
                        "summary.csv",
                        "raw_overhead.mp4",
                        "overlay_overhead.mp4",
                        "fpv_raw.mp4",
                    }
                    self.assertTrue(expected.issubset(names), f"Missing files in ZIP: {expected - names}")
                    with tempfile.TemporaryDirectory() as tmp:
                        for vname in ("raw_overhead.mp4", "overlay_overhead.mp4", "fpv_raw.mp4"):
                            vpath = Path(tmp) / vname
                            vpath.write_bytes(zf.read(vname))
                            cap = cv2.VideoCapture(str(vpath))
                            try:
                                self.assertTrue(cap.isOpened(), f"{vname} could not be opened")
                                ok_f, fr = cap.read()
                                self.assertTrue(ok_f and fr is not None, f"{vname} had no readable frames")
                            finally:
                                cap.release()

                # Safety: reject invalid run_id
                self.assertEqual(client.get("/api/overhead_drive/exports/uploads/download").status_code, 400)
            finally:
                client.post("/api/overhead_drive/disconnect", json={})
                if created_dir is not None and created_dir.exists():
                    shutil.rmtree(created_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # D14: Switching Sim -> Live Auto-Starts Shared Overhead Worker
    # ------------------------------------------------------------------
    def test_d14_sim_to_live_auto_starts_shared_worker(self) -> None:
        from src.overhead_drive.service import OverheadDriveService

        calls: list[str] = []

        def _fake_live_starter() -> str:
            calls.append("started_usb_0")
            return "Auto-opened USB Camera 0 (loaded profile 'lab_track')"

        auth = ControlAuthorityLock()
        svc = OverheadDriveService(authority=auth, live_source_starter=_fake_live_starter)
        try:
            ok1, _ = svc.connect(mode="sim")
            self.assertTrue(ok1)
            self.assertEqual(calls, [])

            ok2, msg2 = svc.connect(mode="live")
            self.assertTrue(ok2)
            self.assertEqual(calls, ["started_usb_0"])
            self.assertIn("USB Camera 0", msg2)
        finally:
            svc.disconnect()
            auth.force_release_all()

    # ------------------------------------------------------------------
    # D15: Illumination/WB Drift (+/-15) & Off-Road Distractor Rejection in Solo Mode
    # ------------------------------------------------------------------
    def test_d15_solo_detection_resists_lighting_wb_drift_and_offroad_distractors(self) -> None:
        from src.referee.detector_tracker import OverheadCarTracker
        from src.referee.types import RefereeConfig

        # Create clean white lab mat background + oval track mask
        bg = np.full((360, 640, 3), (225, 225, 228), dtype=np.uint8)
        track_mask = np.zeros((360, 640), dtype=np.uint8)
        cv2.ellipse(track_mask, (320, 180), (180, 95), 0, 0, 360, 255, 42)

        cfg = RefereeConfig(participant_mode="solo", fg_only_single_car=True)
        tracker = OverheadCarTracker(cfg)
        tracker.set_background(bg)
        tracker.set_track_mask(track_mask)

        # Render frame with:
        # 1) Global +/-15 Auto-Exposure & Auto-WB shift across the whole frame
        # 2) Giant bright distractor (shoe/hand) OUTSIDE the dilated track mask at (35, 35)
        # 3) Real mini RC car on the track at (320, 85)
        frame = bg.copy()
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[:, :, 0] = np.clip(lab[:, :, 0] - 15.0, 0, 255)
        lab[:, :, 1] = np.clip(lab[:, :, 1] + 15.0, 0, 255)
        lab[:, :, 2] = np.clip(lab[:, :, 2] - 12.0, 0, 255)
        frame = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

        # Giant off-road distractor outside dilated track_mask
        cv2.rectangle(frame, (10, 10), (70, 75), (20, 20, 220), -1)
        # Real car on road at (320, 85)
        cv2.rectangle(frame, (306, 77), (334, 93), (35, 40, 180), -1)

        dets = tracker.process_frame(frame, dt=1.0 / 22.0)
        self.assertIn("Car A", dets)
        det = dets["Car A"]
        self.assertTrue(det.detected and not det.lost)
        self.assertLess(math.hypot(det.x - 320.0, det.y - 85.0), 6.0, f"Car drifted to ({det.x:.1f}, {det.y:.1f})")

    # ------------------------------------------------------------------
    # D16: External USB Camera Preference & Persisted last_camera_index
    # ------------------------------------------------------------------
    def test_d16_external_usb_camera_preference_and_persistence(self) -> None:
        from pathlib import Path
        import tempfile
        from src.referee.camera_discovery import (
            load_last_camera_index,
            save_last_camera_index,
            select_preferred_usb_camera,
        )

        cams_laptop = [
            {"index": 0, "name": "Integrated Camera"},
            {"index": 1, "name": "USB 2.0 Overhead Cam"},
        ]
        # Must prefer external index 1 over Integrated Camera index 0
        self.assertEqual(select_preferred_usb_camera(cams_laptop, saved_index=None), 1)

        # Generic fallback names -> prefer highest >= 1 over 0
        cams_generic = [
            {"index": 0, "name": "USB Webcam 0"},
            {"index": 1, "name": "USB Webcam 1"},
        ]
        self.assertEqual(select_preferred_usb_camera(cams_generic, saved_index=None), 1)

        # Saved index takes priority when still present
        with tempfile.TemporaryDirectory() as tmp:
            prefs = Path(tmp) / "camera_prefs.json"
            self.assertIsNone(load_last_camera_index(prefs))
            save_last_camera_index(0, prefs)
            loaded = load_last_camera_index(prefs)
            self.assertEqual(loaded, 0)
            self.assertEqual(select_preferred_usb_camera(cams_laptop, saved_index=loaded), 0)

    # ------------------------------------------------------------------
    # D17: Live IDLE FPV PiP Serves Valid JPEG (Offline Placeholder & Live Stream)
    # ------------------------------------------------------------------
    def test_d17_live_idle_fpv_pip_placeholder_and_stream(self) -> None:
        from pathlib import Path
        import tempfile
        import time
        from src.overhead_drive.service import OverheadDriveService

        auth = ControlAuthorityLock()
        svc = OverheadDriveService(authority=auth, live_source_starter=lambda: "Mock USB")
        try:
            # 1. Offline unreachable RTSP -> valid placeholder JPEG in IDLE, no hang
            svc.set_fpv_source_url("rtsp://127.0.0.1:19555/live/ch00_1")
            t0 = time.perf_counter()
            svc.connect(mode="live")
            seq_off, jpg_off = svc.get_latest_fpv_pip_jpeg()
            self.assertLess(time.perf_counter() - t0, 1.5)
            self.assertTrue(jpg_off.startswith(b"\xff\xd8") and jpg_off.endswith(b"\xff\xd9"))

            # 2. Connected live stream -> live preview frames in IDLE before Start
            with tempfile.TemporaryDirectory() as tmp:
                vid = Path(tmp) / "live_fpv.mp4"
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                w = cv2.VideoWriter(str(vid), fourcc, 20.0, (320, 180))
                for i in range(25):
                    fr = np.full((180, 320, 3), (30, 180, 40 + i * 4), dtype=np.uint8)
                    w.write(fr)
                w.release()

                svc.set_fpv_source_url(str(vid))
                svc.connect(mode="live")
                deadline = time.perf_counter() + 2.5
                seq_live = 0
                jpg_live = b""
                while time.perf_counter() < deadline:
                    seq_live, jpg_live = svc.get_latest_fpv_pip_jpeg()
                    if seq_live > 0:
                        break
                    time.sleep(0.05)
                self.assertGreater(seq_live, 0, "PiP must receive live FPV preview frames while IDLE")
                self.assertTrue(jpg_live.startswith(b"\xff\xd8") and jpg_live.endswith(b"\xff\xd9"))
                svc.disconnect()
        finally:
            svc.disconnect()
            auth.force_release_all()

    # ------------------------------------------------------------------
    # D18: Sim -> Live Geometry/Tuning Separation & Live Corner Floor (14.5%)
    # ------------------------------------------------------------------
    def test_d18_sim_to_live_geometry_and_live_corner_floor(self) -> None:
        from src.overhead_drive.service import OverheadDriveService

        auth = ControlAuthorityLock()
        svc = OverheadDriveService(authority=auth, live_source_starter=lambda: "Mock USB")
        try:
            svc.connect(mode="sim")
            sim_cfg = svc.get_status()["config"]
            self.assertFalse(sim_cfg["live_mode"])
            self.assertLess(sim_cfg["wheelbase_px"], 6.0)
            self.assertAlmostEqual(sim_cfg["steering_gain"], 1.70, places=2)

            # Switch sim -> live: must restore physical wheelbase_px (~20 px) & updated live defaults
            svc.connect(mode="live")
            live_cfg = svc.get_status()["config"]
            self.assertTrue(live_cfg["live_mode"])
            self.assertGreaterEqual(live_cfg["wheelbase_px"], 18.0)
            self.assertLessEqual(live_cfg["wheelbase_px"], 25.0)
            self.assertAlmostEqual(live_cfg["steering_gain"], 0.65, places=2)
            self.assertAlmostEqual(live_cfg["lookahead_px"], 75.0, places=1)
            self.assertAlmostEqual(live_cfg["min_lookahead_px"], 50.0, places=1)
            self.assertAlmostEqual(live_cfg["latency_comp_s"], 0.14, places=2)
            self.assertEqual(live_cfg["watchdog_timeout_ms"], 300)
            from src.hardware.calibration import load_calibration

            expected_floor = float(load_calibration(enabled=True).live_corner_floor)
            self.assertAlmostEqual(live_cfg["live_corner_floor"], expected_floor, places=1)

            # Verify controller live corner floor at speed_cap=16% stays >= 14.5% (no stall)
            cl = _make_circle_waypoints(320.0, 180.0, 70.0, n=120, cw=True)
            cfg_16 = OverheadDriveConfig(
                live_mode=True,
                speed_cap=16.0,
                live_corner_floor=14.5,
                wheelbase_px=20.0,
                steering_gain=0.90,
                lookahead_px=60.0,
                min_lookahead_px=38.0,
            )
            ctrl = OverheadPurePursuitController(cfg_16)
            ws0 = _make_world_state(cl, 320.0, 110.0, frame_id=1, ts=1.0, axis_angle_rad=0.0)
            ok, _ = ctrl.start(ws0)
            self.assertTrue(ok)
            out16 = ctrl.step(_make_world_state(cl, 325.0, 110.0, frame_id=2, ts=1.05, axis_angle_rad=0.0), now_s=1.05)
            self.assertGreaterEqual(out16.speed_pct, 14.5)
            self.assertLessEqual(out16.speed_pct, 16.0)

            # Verify strict clamp <= speed_cap when speed_cap < 14.5% (e.g., 12%)
            cfg_12 = OverheadDriveConfig(
                live_mode=True,
                speed_cap=12.0,
                live_corner_floor=14.5,
                wheelbase_px=20.0,
            )
            ctrl.update_config(cfg_12)
            out12 = ctrl.step(_make_world_state(cl, 330.0, 110.0, frame_id=3, ts=1.10, axis_angle_rad=0.0), now_s=1.10)
            self.assertLessEqual(out12.speed_pct, 12.0)
            self.assertGreaterEqual(out12.speed_pct, 11.9)
        finally:
            svc.disconnect()
            auth.force_release_all()

    # ------------------------------------------------------------------
    # D19: Local Windowed Path Search Prevents Hairpin Cross-Lane Jumping
    # ------------------------------------------------------------------
    def test_d19_windowed_path_search_prevents_cross_lane_jump(self) -> None:
        # Build a hairpin-like closed loop with two parallel horizontal lanes only 44 px apart:
        # Top lane: y=100 going right (x=100..500), right U-turn, bottom lane: y=144 going left (x=500..100), left U-turn
        pts: list[tuple[float, float]] = []
        for i in range(60):
            pts.append((100.0 + i * (400.0 / 60.0), 100.0))
        for i in range(20):
            ang = -math.pi / 2 + i * (math.pi / 20.0)
            pts.append((500.0 + 22.0 * math.cos(ang), 122.0 + 22.0 * math.sin(ang)))
        for i in range(60):
            pts.append((500.0 - i * (400.0 / 60.0), 144.0))
        for i in range(20):
            ang = math.pi / 2 + i * (math.pi / 20.0)
            pts.append((100.0 + 22.0 * math.cos(ang), 122.0 + 22.0 * math.sin(ang)))
        cl = tuple(pts)

        ctrl = OverheadPurePursuitController(
            OverheadDriveConfig(direction="cw", lookahead_px=40.0, min_lookahead_px=24.0)
        )
        # Start on top lane near x=200, y=100 (index ~15)
        ws0 = _make_world_state(cl, 200.0, 100.0, frame_id=1, ts=1.0, axis_angle_rad=0.0)
        ok, _ = ctrl.start(ws0)
        self.assertTrue(ok)
        self.assertLess(ctrl._last_path_idx, 50)

        # Car drifts slightly inward to y=126 (closer to bottom lane y=144 than top lane y=100!)
        ws1 = _make_world_state(cl, 210.0, 126.0, frame_id=2, ts=1.05, axis_angle_rad=0.0)
        out = ctrl.step(ws1, now_s=1.05)
        self.assertEqual(out.fsm_state, "DRIVING")
        # Windowed search MUST keep _last_path_idx on the top lane (NOT jump to bottom lane index ~120!)
        self.assertLess(ctrl._last_path_idx, 55, f"Jumped to adjacent parallel lane idx={ctrl._last_path_idx}")
        self.assertIsNotNone(out.lookahead_point)
        self.assertLess(out.lookahead_point[1], 125.0, "Lookahead jumped to adjacent bottom lane")

    # ------------------------------------------------------------------
    # D20: Anti-Ghost Solo FG Gate (LOST -> SAFETY_PAUSE) & Reposition Heading Re-Lock
    # ------------------------------------------------------------------
    def test_d20_solo_anti_ghost_gate_and_reposition_heading_relock(self) -> None:
        from src.referee.detector_tracker import OverheadCarTracker
        from src.referee.types import RefereeConfig

        bg = np.full((360, 640, 3), (225, 225, 228), dtype=np.uint8)
        track_mask = np.zeros((360, 640), dtype=np.uint8)
        cv2.ellipse(track_mask, (320, 180), (200, 105), 0, 0, 360, 255, 44)

        cfg = RefereeConfig(participant_mode="solo", fg_only_single_car=True, max_coast_frames=2)
        tracker = OverheadCarTracker(cfg)
        tracker.set_background(bg)
        tracker.set_track_mask(track_mask)

        # Frame 1: real high-contrast car on top straight at (320, 75)
        fr1 = bg.copy()
        cv2.rectangle(fr1, (304, 66), (336, 84), (25, 30, 175), -1)
        d1 = tracker.process_frame(fr1, dt=1.0 / 22.0)["Car A"]
        self.assertTrue(d1.detected and not d1.lost)
        self.assertLess(math.hypot(d1.x - 320.0, d1.y - 75.0), 6.0)

        # Frames 2..5: real car disappears; a faint shadow blob appears far away on bottom curve (320, 285)
        fr_ghost = bg.copy()
        cv2.rectangle(fr_ghost, (305, 275), (335, 295), (206, 206, 209), -1)  # faint ~12 Delta-E shadow
        last_det = None
        for _ in range(4):
            last_det = tracker.process_frame(fr_ghost, dt=1.0 / 22.0)["Car A"]
        self.assertIsNotNone(last_det)
        # Must report LOST rather than snapping 210 px across the mat to the faint shadow!
        self.assertTrue(last_det.lost, f"Tracker snapped to distant ghost at ({last_det.x:.1f}, {last_det.y:.1f})")

        # Controller reposition / stationary SAFETY_PAUSE resume must re-lock heading to local CW tangent
        cl = _make_circle_waypoints(320.0, 180.0, 100.0, n=120, cw=True)
        ctrl = OverheadPurePursuitController(OverheadDriveConfig(direction="cw", resume_debounce_frames=2))
        # Start on top (320, 80) -> CW tangent is 0 rad (+x, right)
        ws0 = _make_world_state(cl, 320.0, 80.0, frame_id=1, ts=1.0, axis_angle_rad=0.0)
        self.assertTrue(ctrl.start(ws0)[0])
        self.assertAlmostEqual(ctrl._heading_rad, 0.0, delta=0.25)

        # Trigger LOST -> SAFETY_PAUSE
        out_lost = ctrl.step(_make_world_state(cl, 320.0, 80.0, frame_id=2, ts=1.05, status="LOST"), now_s=1.05)
        self.assertEqual(out_lost.fsm_state, "SAFETY_PAUSE")

        # User picks up car and places it stationary on bottom (320, 280) where CW tangent is pi (-x, left)
        ws_r1 = _make_world_state(cl, 320.0, 280.0, frame_id=3, ts=1.10, vx=0.0, vy=0.0, axis_angle_rad=0.0)
        ws_r2 = _make_world_state(cl, 320.0, 280.0, frame_id=4, ts=1.15, vx=0.0, vy=0.0, axis_angle_rad=0.0)
        ctrl.step(ws_r1, now_s=1.10)
        out_res = ctrl.step(ws_r2, now_s=1.15)
        self.assertEqual(out_res.fsm_state, "DRIVING")
        # Heading MUST re-lock to ~pi (-x, CW tangent at bottom), NOT stay at stale 0.0!
        self.assertLess(abs(wrap_pi(out_res.heading_rad - math.pi)), 0.30)

    # ------------------------------------------------------------------
    # D21: Live Distinct-Frame Recording, Raw vs Overlay, Standalone Metrics & telemetry.csv
    # ------------------------------------------------------------------
    def test_d21_live_distinct_recording_metrics_and_telemetry_csv(self) -> None:
        import csv
        import io
        import shutil
        import tempfile
        import zipfile
        from pathlib import Path
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.service import OVERHEAD_EXPORTS_ROOT, OverheadDriveService, TELEMETRY_CSV_HEADER

        cl = _make_circle_waypoints(320.0, 180.0, 100.0, n=60, cw=True)
        # Prepare distinct raw (clean gray) vs overlay (drawn bright HUD) JPEGs
        raw_img = np.full((360, 640, 3), (180, 180, 180), dtype=np.uint8)
        ov_img = raw_img.copy()
        cv2.rectangle(ov_img, (0, 0), (640, 24), (16, 20, 28), -1)
        cv2.putText(ov_img, "OVERHEAD DRIVE | CW | DRIVING", (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 240, 140), 1)
        _, raw_enc = cv2.imencode(".jpg", raw_img)
        _, ov_enc = cv2.imencode(".jpg", ov_img)
        raw_bytes = raw_enc.tobytes()
        ov_bytes = ov_enc.tobytes()

        state_box = {"seq": 1, "fid": 1, "idx": 0, "off": False}

        def _ws_provider() -> OverheadWorldState:
            idx = state_box["idx"] % len(cl)
            px, py = cl[idx]
            off_ev = state_box["off"]
            state_box["off"] = False
            return _make_world_state(
                cl,
                px,
                py,
                frame_id=state_box["fid"],
                ts=time.perf_counter(),
                axis_angle_rad=0.0,
                off_track_event=off_ev,
            )

        def _jpegs_provider() -> tuple[int, Optional[bytes], Optional[bytes]]:
            return state_box["seq"], ov_bytes, raw_bytes

        auth = ControlAuthorityLock()
        svc = OverheadDriveService(
            authority=auth,
            world_state_provider=_ws_provider,
            actuator_callback=lambda w, s: None,
            live_source_starter=lambda: "Mock Live",
            live_jpegs_provider=_jpegs_provider,
        )
        created_dir: Optional[Path] = None
        try:
            svc.set_fpv_source_url("rtsp://127.0.0.1:19555/live/ch00_1")
            ok_c, _ = svc.connect(mode="live")
            self.assertTrue(ok_c)
            svc.update_config({"record_fpv_video": True, "speed_cap": 18.0})
            ok_s, msg_s = svc.start_driving()
            self.assertTrue(ok_s, msg_s)

            # Advance exactly 8 distinct camera frames over ~0.4s (while 50 Hz loop runs ~20 ticks!)
            # Also walk full loop + inject 1 off_track_event to verify standalone live counters
            for step_i in range(8):
                state_box["seq"] += 1
                state_box["fid"] += 1
                state_box["idx"] = (step_i + 1) * 9  # 8 * 9 = 72 > 60 waypoints -> completes 1 lap!
                if step_i == 3:
                    state_box["off"] = True
                time.sleep(0.055)

            ok_f, run_id, _ = svc.finish_run()
            self.assertTrue(ok_f and run_id is not None)
            created_dir = OVERHEAD_EXPORTS_ROOT / run_id
            self.assertTrue(created_dir.is_dir())

            # 1. Verify standalone live counters recorded >= 1 lap and 1 off-track event
            st = svc.get_status()
            self.assertGreaterEqual(st["laps"], 1, f"Expected >=1 standalone live lap, got {st['laps']}")
            self.assertEqual(st["off_track_events"], 1)

            # 2. Verify distinct-frame gating: recorded frames <= 9 (NOT ~20+ from 50 Hz duplication!)
            cap_raw = cv2.VideoCapture(str(created_dir / "raw_overhead.mp4"))
            cap_ov = cv2.VideoCapture(str(created_dir / "overlay_overhead.mp4"))
            try:
                ok_r, fr_r = cap_raw.read()
                ok_o, fr_o = cap_ov.read()
                n_raw = int(cap_raw.get(cv2.CAP_PROP_FRAME_COUNT))
                self.assertTrue(ok_r and ok_o)
                self.assertLessEqual(n_raw, 10, f"50 Hz duplicate inflation detected: {n_raw} frames for 8 camera updates")
                self.assertGreaterEqual(n_raw, 3)
                # Raw and overlay frames MUST differ (HUD banner stamped on overlay, clean gray on raw)
                self.assertGreater(
                    float(np.abs(fr_r[:24].astype(np.int16) - fr_o[:24].astype(np.int16)).mean()),
                    20.0,
                    "raw_overhead.mp4 and overlay_overhead.mp4 must be distinct",
                )
            finally:
                cap_raw.release()
                cap_ov.release()

            # 3. Verify telemetry.csv exists, has exact header, and has populated distinct rows
            tel_path = created_dir / "telemetry.csv"
            self.assertTrue(tel_path.is_file(), "telemetry.csv missing from run directory")
            with open(tel_path, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], TELEMETRY_CSV_HEADER)
            self.assertGreaterEqual(len(rows), 4, f"Expected populated telemetry rows, got {len(rows) - 1}")
            # Frame IDs in telemetry.csv must be strictly unique
            fids = [r[1] for r in rows[1:]]
            self.assertEqual(len(fids), len(set(fids)), "telemetry.csv logged duplicate frame_ids")

            # 4. Verify ZIP download bundles telemetry.csv automatically
            with TestClient(app) as client:
                dl = client.get(f"/api/overhead_drive/exports/{run_id}/download")
                self.assertEqual(dl.status_code, 200)
                with zipfile.ZipFile(io.BytesIO(dl.content), "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn("telemetry.csv", names)
                    self.assertIn("raw_overhead.mp4", names)
                    self.assertIn("overlay_overhead.mp4", names)
                    self.assertIn("summary.json", names)
        finally:
            svc.disconnect()
            auth.force_release_all()
            if created_dir is not None and created_dir.exists():
                shutil.rmtree(created_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # D22: Live Heading Ignores +/-70 deg axis_angle_rad Noise While Moving
    # ------------------------------------------------------------------
    def test_d22_live_heading_ignores_noisy_axis_angle_while_moving(self) -> None:
        cl = _make_circle_waypoints(320.0, 180.0, 110.0, n=120, cw=True)
        cfg = OverheadDriveConfig(
            live_mode=True,
            direction="cw",
            wheelbase_px=20.0,
            steering_gain=0.65,
            lookahead_px=75.0,
            min_lookahead_px=50.0,
            latency_comp_s=0.22,
        )
        ctrl = OverheadPurePursuitController(cfg)

        # t = 0 stationary lock uses axis_angle_rad aligned to CW tangent (+x, 0 rad at top)
        ws0 = _make_world_state(cl, 320.0, 70.0, frame_id=1, ts=1.00, vx=0.0, vy=0.0, axis_angle_rad=0.05)
        self.assertTrue(ctrl.start(ws0)[0])
        self.assertAlmostEqual(ctrl._heading_rad, 0.05, delta=0.10)

        # Move steadily right (+x, 0 rad) at ~75 px/s while injecting violent +/-70 deg axis_angle_rad flicker
        noisy_axes = [math.radians(70.0), math.radians(-70.0), math.radians(68.0), math.radians(-72.0), math.radians(75.0), math.radians(-65.0)]
        last_out = None
        for i, ax in enumerate(noisy_axes, start=1):
            x_cur = 320.0 + i * 3.5  # 3.5 px/frame -> 77 px/s right (+x, 0 rad)
            ts_cur = 1.00 + i * 0.045
            ws = _make_world_state(cl, x_cur, 70.0, frame_id=1 + i, ts=ts_cur, vx=77.0, vy=0.0, axis_angle_rad=ax)
            last_out = ctrl.step(ws, now_s=ts_cur)

        self.assertIsNotNone(last_out)
        assert last_out is not None
        # Heading MUST stay tightly aligned with true motion (0.0 rad), completely unaffected by +/-70 deg axis noise
        self.assertLess(
            abs(math.degrees(wrap_pi(last_out.heading_rad - 0.0))),
            8.0,
            f"Live heading corrupted by noisy axis_angle_rad: {math.degrees(last_out.heading_rad):.1f} deg",
        )

    # ------------------------------------------------------------------
    # D23: Live Proportional Steering (< 90% at 30 deg Error) & Slew-Rate Limiter
    # ------------------------------------------------------------------
    def test_d23_live_proportional_steering_and_slew_rate_limiter(self) -> None:
        # Straight horizontal track going right (+x, 0 rad)
        pts = [(50.0 + i * 8.0, 180.0) for i in range(60)] + [(522.0 - i * 8.0, 300.0) for i in range(60)]
        cl = tuple(pts)
        cfg = OverheadDriveConfig(
            live_mode=True,
            direction="cw",
            wheelbase_px=20.0,
            steering_gain=0.65,
            lookahead_px=75.0,
            min_lookahead_px=50.0,
            latency_comp_s=0.0,
        )
        ctrl = OverheadPurePursuitController(cfg)
        ws0 = _make_world_state(cl, 120.0, 180.0, frame_id=1, ts=1.0, axis_angle_rad=0.0)
        self.assertTrue(ctrl.start(ws0)[0])

        # Force heading error of -30 deg (car pointing up-right, target is 30 deg to driver's right)
        ctrl._heading_rad = math.radians(-30.0)
        ctrl._last_wheel_pct = 50.0
        ctrl._slew_wheel_pct = 50.0
        ws1 = _make_world_state(cl, 120.0, 180.0, frame_id=2, ts=1.05, vx=0.0, vy=0.0, axis_angle_rad=None)
        out1 = ctrl.step(ws1, now_s=1.05)
        # First tick must respect slew limiter (<= 50 + 22 = 72%)
        self.assertLessEqual(out1.wheel_pct, 72.1)
        # Settle over 5 ticks -> proportional steering at 30 deg error must stay well below 90% (no bang-bang saturation!)
        for k in range(3, 8):
            ctrl._heading_rad = math.radians(-30.0)
            out_k = ctrl.step(
                _make_world_state(cl, 120.0, 180.0, frame_id=k, ts=1.0 + 0.05 * k, vx=0.0, vy=0.0, axis_angle_rad=None),
                now_s=1.0 + 0.05 * k,
            )
        self.assertGreater(out_k.wheel_pct, 60.0)
        self.assertLess(out_k.wheel_pct, 90.0, f"Expected proportional steering <90% at 30 deg, got {out_k.wheel_pct}%")

        # Sudden extreme error (-90 deg) must still be slew-rate limited to <= 22% jump per distinct frame
        prev_w = out_k.wheel_pct
        ctrl._heading_rad = math.radians(-90.0)
        out_slew = ctrl.step(
            _make_world_state(cl, 120.0, 180.0, frame_id=9, ts=1.45, vx=0.0, vy=0.0, axis_angle_rad=None),
            now_s=1.45,
        )
        self.assertLessEqual(out_slew.wheel_pct - prev_w, 22.1, "Live slew-rate limiter exceeded 22%/frame")

    # ------------------------------------------------------------------
    # D24: Worker Overhead Drive HUD Draw Order & 640x360 PassiveFpvRecorder
    # ------------------------------------------------------------------
    def test_d24_worker_drive_hud_not_overwritten_and_fpv_640x360(self) -> None:
        import inspect
        import tempfile
        from pathlib import Path
        from src.overhead_drive import fpv_recorder as fpv_mod
        from src.overhead_drive.fpv_recorder import PassiveFpvRecorder
        from src.referee.race_engine import RaceEngine
        from src.referee.types import RefereeConfig
        from src.referee.worker import _render_referee_overlay

        # 1. Verify worker HUD banner shows Overhead Drive (green text) instead of overwritten REFEREE | IDLE
        base = np.full((360, 640, 3), (180, 180, 180), dtype=np.uint8)
        cfg = RefereeConfig(participant_mode="solo")
        eng = RaceEngine(cfg)
        ov_ref_only = _render_referee_overlay(
            frame_bgr=base,
            view_mode="topdown",
            corners_src=[],
            track_mask=None,
            legal_mask=None,
            sector_gates=[],
            shared_finish=None,
            car_colors={},
            detections={},
            telemetry={},
            engine=eng,
            cfg=cfg,
            drive_overlay=None,
        )
        ov_with_drive = _render_referee_overlay(
            frame_bgr=base,
            view_mode="topdown",
            corners_src=[],
            track_mask=None,
            legal_mask=None,
            sector_gates=[],
            shared_finish=None,
            car_colors={},
            detections={},
            telemetry={},
            engine=eng,
            cfg=cfg,
            drive_overlay={
                "direction": "cw",
                "fsm_state": "DRIVING",
                "wheel_pct": 62.0,
                "speed_pct": 16.5,
                "speed_cap": 18.0,
                "laps": 2,
                "off_track": 0,
            },
        )
        # Top banner (y=0..28) MUST differ and contain green DRIVING HUD pixels (G > 180, R < 160)
        top_diff = float(np.abs(ov_with_drive[:28].astype(np.int16) - ov_ref_only[:28].astype(np.int16)).mean())
        self.assertGreater(top_diff, 1.0, "Overhead Drive HUD banner was overwritten by REFEREE | IDLE bar")
        green_hud_px = int(((ov_with_drive[:28, :, 1] > 180) & (ov_with_drive[:28, :, 2] < 160)).sum())
        self.assertGreater(green_hud_px, 40, "Expected green DRIVING HUD text on top banner")

        # 2. Verify PassiveFpvRecorder has zero vision_core imports & downscales 1280x720 -> 640x360
        import ast

        tree = ast.parse(inspect.getsource(fpv_mod))
        imported_mods = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_mods.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_mods.append(node.module)
        self.assertFalse(any("vision_core" in m for m in imported_mods))

        with tempfile.TemporaryDirectory() as tmp:
            hd_src = Path(tmp) / "hd_fpv.mp4"
            wtr = cv2.VideoWriter(str(hd_src), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (1280, 720))
            for i in range(12):
                fr = np.full((720, 1280, 3), (40, 120 + i * 5, 200), dtype=np.uint8)
                wtr.write(fr)
            wtr.release()

            rec = PassiveFpvRecorder(tcp_probe_timeout_s=0.3)
            out_dir = Path(tmp) / "out"
            rec.start(out_dir=out_dir, source_url=str(hd_src))
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline and rec.frames_written < 6:
                time.sleep(0.05)
            saved = rec.stop_and_flush(timeout_s=2.0)
            self.assertIsNotNone(saved)
            assert saved is not None
            cap = cv2.VideoCapture(str(saved))
            try:
                self.assertTrue(cap.isOpened())
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 640)
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 360)
                ok_f, fr_out = cap.read()
                self.assertTrue(ok_f and fr_out is not None and fr_out.shape == (360, 640, 3))
            finally:
                cap.release()

    # ------------------------------------------------------------------
    # D25: Empty-Mat Ghost Rejection (Small/Faint Artifact -> LOST -> SAFETY_PAUSE)
    # ------------------------------------------------------------------
    def test_d25_empty_mat_ghost_rejection_triggers_lost_and_safety_pause(self) -> None:
        from src.referee.detector_tracker import OverheadCarTracker
        from src.referee.types import RefereeConfig

        # Pink lab mat background + track mask
        bg = np.full((360, 640, 3), (185, 155, 225), dtype=np.uint8)
        track_mask = np.zeros((360, 640), dtype=np.uint8)
        cv2.ellipse(track_mask, (320, 180), (190, 95), 0, 0, 360, 255, 48)

        cfg = RefereeConfig(
            participant_mode="solo",
            fg_only_single_car=True,
            car_length_px=34.0,
            car_width_px=18.0,
            max_coast_frames=2,
        )
        tracker = OverheadCarTracker(cfg)
        tracker.set_background(bg)
        tracker.set_track_mask(track_mask)

        # Frame 1: real high-contrast physical car (34x18) on track near START/FINISH (130, 180)
        fr_car = bg.copy()
        cv2.rectangle(fr_car, (121, 163), (139, 197), (25, 30, 40), -1)
        d_car = tracker.process_frame(fr_car, dt=1.0 / 22.0)["Car A"]
        self.assertTrue(d_car.detected and not d_car.lost)

        # Frames 2..5: physical car drove off the mat! Only a small (~64 px^2) dark artifact
        # AND a faint shadow (~14 Delta-E) remain right next to START/FINISH (within 20 px!).
        fr_empty = bg.copy()
        cv2.rectangle(fr_empty, (126, 176), (134, 184), (30, 30, 30), -1)   # 8x8 = 64 px^2 small artifact
        cv2.rectangle(fr_empty, (145, 165), (175, 195), (172, 144, 212), -1)  # faint ~12 Delta-E shadow
        last_det = None
        for _ in range(4):
            last_det = tracker.process_frame(fr_empty, dt=1.0 / 22.0)["Car A"]
        self.assertIsNotNone(last_det)
        assert last_det is not None
        self.assertTrue(last_det.lost, f"Empty mat artifact held ghost lock at ({last_det.x:.1f}, {last_det.y:.1f})")

        # Verify controller enters SAFETY_PAUSE with speed_pct == 0.0 when Car A drops to LOST
        cl = _make_circle_waypoints(320.0, 180.0, 100.0, n=120, cw=True)
        ctrl = OverheadPurePursuitController(OverheadDriveConfig(live_mode=True))
        self.assertTrue(ctrl.start(_make_world_state(cl, 320.0, 80.0, frame_id=1, ts=1.0))[0])
        out_lost = ctrl.step(_make_world_state(cl, 320.0, 80.0, frame_id=2, ts=1.05, status="LOST"), now_s=1.05)
        self.assertEqual(out_lost.fsm_state, "SAFETY_PAUSE")
        self.assertEqual(out_lost.speed_pct, 0.0)

    # ------------------------------------------------------------------
    # D26: Lock-Free Immediate E-STOP (< 50 ms) via FastAPI Endpoint
    # ------------------------------------------------------------------
    def test_d26_fast_lock_free_estop_under_50ms(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.authority import get_shared_car_registry
        from src.overhead_drive.service import get_overhead_drive_service

        stops: list[tuple[float, float, float]] = []

        class _MockSharedCar:
            def drive(self, throttle_pct: float, steering_pct: float) -> None:
                stops.append((time.perf_counter(), throttle_pct, steering_pct))

            def stop(self) -> None:
                pass

        mock_car = _MockSharedCar()
        reg = get_shared_car_registry()
        svc = get_overhead_drive_service()
        reg.register_external(mock_car, owner_tag="live_control")
        try:
            with TestClient(app) as client:
                t0 = time.perf_counter()
                resp = client.post("/api/overhead_drive/estop", json={"reason": "SPACE hotkey"})
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json()["fsm_state"], "E_STOP")
                self.assertTrue(any(thr == 0.0 and st == 50.0 for _, thr, st in stops))
                first_stop_ms = (stops[0][0] - t0) * 1000.0
                self.assertLess(first_stop_ms, 50.0, f"E-STOP dispatch took {first_stop_ms:.1f} ms")
                self.assertLess(elapsed_ms, 250.0)
        finally:
            reg.unregister_external(mock_car)
            svc.clear_estop()

    # ------------------------------------------------------------------
    # D27: Single Shared CarController Registry Across Live Control & Overhead Drive
    # ------------------------------------------------------------------
    def test_d27_single_shared_car_controller_registry(self) -> None:
        from src.overhead_drive.authority import SharedCarHardwareRegistry

        reg = SharedCarHardwareRegistry()
        created: list[str] = []
        stopped: list[str] = []

        class _FakeCar:
            def __init__(self, tag: str) -> None:
                self.tag = tag
                self.cmds: list[tuple[float, float]] = []

            def drive(self, throttle_pct: float, steering_pct: float) -> None:
                self.cmds.append((throttle_pct, steering_pct))

            def stop(self) -> None:
                stopped.append(self.tag)

        # 1. Live Control registers its CarController -> Overhead Drive MUST reuse it (no 2nd instance!)
        live_car = _FakeCar("live_ctrl")
        reg.register_external(live_car, owner_tag="live_control")

        def _factory() -> _FakeCar:
            created.append("overhead_ctrl")
            return _FakeCar("overhead_ctrl")

        car_ref, was_created = reg.acquire_or_create(_factory, owner_tag="overhead_drive")
        self.assertIs(car_ref, live_car)
        self.assertFalse(was_created)
        self.assertEqual(created, [])

        # Releasing overhead_drive must NOT stop Live Control's external car
        reg.release_owned(owner_tag="overhead_drive")
        self.assertEqual(stopped, [])
        self.assertIs(reg.get_active(), live_car)

        # 2. After Live Control unregisters, Overhead Drive creates & owns the sole instance
        reg.unregister_external(live_car)
        self.assertIsNone(reg.get_active())
        car_od, was_created2 = reg.acquire_or_create(_factory, owner_tag="overhead_drive")
        self.assertTrue(was_created2)
        self.assertEqual(created, ["overhead_ctrl"])
        self.assertTrue(reg.immediate_stop())
        self.assertEqual(car_od.cmds[-1], (0.0, 50.0))

        # Releasing overhead_drive cleanly stops its owned instance
        reg.release_owned(owner_tag="overhead_drive")
        self.assertEqual(stopped, ["overhead_ctrl"])
        self.assertIsNone(reg.get_active())

    # ------------------------------------------------------------------
    # D28: connect(mode="live") Pre-Arms Shared CarController Before Start
    # ------------------------------------------------------------------
    def test_d28_live_connect_prearms_shared_car_controller(self) -> None:
        from src.overhead_drive.authority import get_shared_car_registry
        from src.overhead_drive.service import OverheadDriveService

        reg = get_shared_car_registry()
        auth = ControlAuthorityLock()
        svc = OverheadDriveService(authority=auth, live_source_starter=lambda: "Mock USB")
        svc.set_fpv_source_url("rtsp://127.0.0.1:19555/live/ch00_1")
        try:
            self.assertIsNone(reg.get_active())
            ok, _ = svc.connect(mode="live")
            self.assertTrue(ok)
            # Shared CarController MUST already be pre-armed on connect(mode="live"), while authority stays NONE
            armed = reg.get_active()
            self.assertIsNotNone(armed, "connect(mode='live') did not pre-arm shared CarController")
            self.assertEqual(auth.owner, ControlOwner.NONE)
            self.assertIs(svc._car_hw, armed)

            # Re-calling _ensure_hw_connected reuses exact same instance (zero duplicate controllers)
            ok2, _ = svc._ensure_hw_connected()
            self.assertTrue(ok2)
            self.assertIs(reg.get_active(), armed)
        finally:
            svc.disconnect()
            auth.force_release_all()
            self.assertIsNone(reg.get_active())

    # ------------------------------------------------------------------
    # D29: Non-Flooding Live UDP Dispatch (Distinct frame_id Only & <= 4 Hz Watchdog Refresh)
    # ------------------------------------------------------------------
    def test_d29_non_flooding_live_udp_dispatch_and_watchdog_rate(self) -> None:
        from src.overhead_drive.service import OverheadDriveService

        cl = _make_circle_waypoints(320.0, 180.0, 100.0, n=120, cw=True)
        cmds: list[tuple[float, float, float]] = []
        state = {"fid": 1, "x": 320.0, "y": 80.0, "status": "TRACKING"}

        def _provider() -> OverheadWorldState:
            return _make_world_state(
                cl,
                state["x"],
                state["y"],
                frame_id=state["fid"],
                ts=time.perf_counter(),
                vx=40.0,
                vy=0.0,
                status=state["status"],
                axis_angle_rad=0.0,
            )

        auth = ControlAuthorityLock()
        svc = OverheadDriveService(
            authority=auth,
            world_state_provider=_provider,
            actuator_callback=lambda w, s: cmds.append((time.perf_counter(), w, s)),
            live_source_starter=lambda: "Mock Live",
        )
        svc.set_fpv_source_url("rtsp://127.0.0.1:19555/live/ch00_1")
        try:
            svc.update_config({"record_fpv_video": False, "fpv_stream_enabled": False})
            self.assertTrue(svc.connect(mode="live")[0])
            self.assertTrue(svc.start_driving()[0])
            cmds.clear()

            # Hold the SAME frame_id for 0.25s (~12 ticks at 50 Hz) -> must dispatch AT MOST 1 command!
            time.sleep(0.25)
            same_fid_count = len(cmds)
            self.assertLessEqual(
                same_fid_count,
                2,
                f"UDP flood on duplicate frame_id: dispatched {same_fid_count} cmds in 0.25s",
            )

            # Advance 4 distinct frame_ids -> must dispatch ~4 commands (1 per distinct frame_id)
            cmds.clear()
            for i in range(4):
                state["fid"] += 1
                state["x"] += 2.0
                time.sleep(0.05)
            self.assertGreaterEqual(len(cmds), 3)
            self.assertLessEqual(len(cmds), 5, f"Expected ~1 cmd/frame_id, got {len(cmds)}")

            # Trigger SAFETY_PAUSE via LOST -> watchdog refresh over 0.40s must be <= 4 Hz (<= 3 cmds, NOT 20!)
            state["status"] = "LOST"
            state["fid"] += 1
            time.sleep(0.06)
            cmds.clear()
            time.sleep(0.40)
            self.assertLessEqual(
                len(cmds),
                3,
                f"Watchdog flooded UDP during SAFETY_PAUSE: {len(cmds)} cmds in 0.40s",
            )
        finally:
            svc.disconnect()
            auth.force_release_all()

    # ------------------------------------------------------------------
    # D30: Lock-Free E-STOP Invokes emergency_stop() Burst Outside Lock (< 50 ms)
    # ------------------------------------------------------------------
    def test_d30_estop_invokes_emergency_stop_outside_lock_under_50ms(self) -> None:
        from src.overhead_drive.authority import get_shared_car_registry
        from src.overhead_drive.service import OverheadDriveService

        events: list[tuple[str, float]] = []

        class _BurstCar:
            def drive(self, throttle_pct: float, steering_pct: float) -> None:
                if throttle_pct == 0.0 and steering_pct == 50.0:
                    events.append(("drive_stop", time.perf_counter()))

            def emergency_stop(self) -> None:
                events.append(("emergency_stop", time.perf_counter()))

            def stop(self) -> None:
                pass

        car = _BurstCar()
        reg = get_shared_car_registry()
        auth = ControlAuthorityLock()
        svc = OverheadDriveService(authority=auth, live_source_starter=lambda: "Mock Live")
        reg.register_external(car, owner_tag="live_control")
        try:
            svc._car_hw = car
            t0 = time.perf_counter()
            out = svc.trigger_estop("SPACE")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(out.fsm_state, "E_STOP")
            self.assertLess(elapsed_ms, 50.0, f"trigger_estop took {elapsed_ms:.1f} ms")
            # Wait briefly for async emergency_stop burst thread to fire
            deadline = time.perf_counter() + 0.5
            while time.perf_counter() < deadline and not any(k == "emergency_stop" for k, _ in events):
                time.sleep(0.01)
            self.assertTrue(any(k == "drive_stop" for k, _ in events))
            self.assertTrue(any(k == "emergency_stop" for k, _ in events))
            first_ms = (events[0][1] - t0) * 1000.0
            self.assertLess(first_ms, 50.0)
        finally:
            svc._car_hw = None
            reg.unregister_external(car)
            svc.disconnect()
            auth.force_release_all()

    # ------------------------------------------------------------------
    # D31: Inner Island Border Rendering, Inner Off-Track Foul & Anti-Chord-Cutting
    # ------------------------------------------------------------------
    def test_d31_inner_island_border_foul_and_anti_chord_cutting(self) -> None:
        from src.referee.calibration import build_legal_mask
        from src.referee.detector_tracker import compute_off_track_pct
        from src.referee.race_engine import RaceEngine
        from src.referee.types import RefereeConfig
        from src.referee.worker import _render_referee_overlay

        # 1. Build ring track_mask with a clear inner island hole at (320, 180)
        track_mask = np.zeros((360, 640), dtype=np.uint8)
        cv2.ellipse(track_mask, (320, 180), (200, 110), 0, 0, 360, 255, 42)
        legal_mask = build_legal_mask(track_mask, parallax_margin_px=8)

        # Car centered inside the inner island (320, 180) MUST be >= 80% off-track!
        off_pct = compute_off_track_pct(
            cx=320.0,
            cy=180.0,
            heading_rad=0.0,
            has_heading=True,
            legal_mask=legal_mask,
            car_length_px=34.0,
            car_width_px=18.0,
        )
        self.assertGreaterEqual(off_pct, 0.80, f"Car inside inner island must count as off-track, got {off_pct:.2f}")

        # _render_referee_overlay must draw the inner legal_mask border contour around the inner island
        base = np.full((360, 640, 3), (40, 40, 40), dtype=np.uint8)
        cfg = RefereeConfig(participant_mode="solo")
        ov = _render_referee_overlay(
            frame_bgr=base,
            view_mode="topdown",
            corners_src=[],
            track_mask=track_mask,
            legal_mask=legal_mask,
            sector_gates=[],
            shared_finish=None,
            car_colors={},
            detections={},
            telemetry={},
            engine=RaceEngine(cfg),
            cfg=cfg,
        )
        # Inner legal boundary around (320, 180) sits at y ~ 180 - (110 - 21 - 8) = 99..110;
        # verify bright cyan/yellow legal contour pixels exist inside the inner ring region!
        inner_slice = ov[90:120, 315:325]
        contour_px = int(((inner_slice[:, :, 1] > 180) & (inner_slice[:, :, 2] > 180)).sum())
        self.assertGreater(contour_px, 3, "Inner island legal_mask contour was not drawn on overlay")

        # 2. Verify live mode retains smooth lookahead floor (>= 50 px) on a tight CW circle
        r_circle = 55.0
        cl = _make_circle_waypoints(320.0, 180.0, r_circle, n=120, cw=True)
        ctrl = OverheadPurePursuitController(
            OverheadDriveConfig(
                live_mode=True,
                direction="cw",
                wheelbase_px=20.0,
                lookahead_px=75.0,
                min_lookahead_px=50.0,
                steering_gain=0.65,
                latency_comp_s=0.0,
            )
        )
        ws0 = _make_world_state(cl, 320.0, 180.0 - r_circle, frame_id=1, ts=1.0, axis_angle_rad=0.0)
        self.assertTrue(ctrl.start(ws0)[0])
        out = ctrl.step(_make_world_state(cl, 322.0, 180.0 - r_circle, frame_id=2, ts=1.05, vx=40.0, vy=0.0), now_s=1.05)
        self.assertIsNotNone(out.lookahead_point)
        self.assertGreaterEqual(out.l_eff, 50.0)

    # ------------------------------------------------------------------
    # D32: Reverse Steering Sign, Negative Throttle & Inverted Yaw Rate
    # ------------------------------------------------------------------
    def test_d32_reverse_steering_sign_negative_throttle_and_yaw_rate(self) -> None:
        # CW circle in Y-down image coords: at top (320, 80), CW travel tangent is +x (0 rad)
        # and the road curves RIGHT (+y, alpha_travel > 0).
        # In Reverse (R), turning rear path right/CW requires steering LEFT (wheel_pct < 50).
        cl_cw = _make_circle_waypoints(320.0, 180.0, 100.0, n=120, cw=True)
        cfg_cw = OverheadDriveConfig(
            gear="R",
            direction="cw",
            speed_cap=20.0,
            corner_speed_floor=10.0,
            lookahead_px=40.0,
            min_lookahead_px=24.0,
            steering_gain=1.1,
            wheelbase_px=14.0,
            latency_comp_s=0.0,
        )
        ctrl_cw = OverheadPurePursuitController(cfg_cw)
        ws0 = _make_world_state(cl_cw, 320.0, 80.0, frame_id=1, ts=0.0, axis_angle_rad=0.0)
        ok, msg = ctrl_cw.start(ws0)
        self.assertTrue(ok, msg)
        out_cw = ctrl_cw.step(_make_world_state(cl_cw, 322.0, 80.0, frame_id=2, ts=0.05, vx=30.0, vy=0.0, axis_angle_rad=0.0), now_s=0.05)
        self.assertEqual(out_cw.gear, "R")
        self.assertLess(out_cw.wheel_pct, 50.0, f"Reverse CW right turn must steer LEFT (<50), got {out_cw.wheel_pct}")
        self.assertLess(out_cw.speed_pct, 0.0, "Reverse throttle must be negative")
        self.assertGreaterEqual(out_cw.speed_pct, -cfg_cw.speed_cap - 1e-6)

        # CCW circle: at top (320, 80), CCW travel tangent is -x (pi rad) and road curves LEFT
        # relative to travel (alpha_travel < 0) -> Reverse must steer RIGHT (wheel_pct > 50).
        cfg_ccw = OverheadDriveConfig(
            gear="R",
            direction="ccw",
            speed_cap=20.0,
            corner_speed_floor=10.0,
            lookahead_px=40.0,
            min_lookahead_px=24.0,
            steering_gain=1.1,
            wheelbase_px=14.0,
            latency_comp_s=0.0,
        )
        ctrl_ccw = OverheadPurePursuitController(cfg_ccw)
        ws0_ccw = _make_world_state(cl_cw, 320.0, 80.0, frame_id=1, ts=0.0, axis_angle_rad=0.0)
        ok2, msg2 = ctrl_ccw.start(ws0_ccw)
        self.assertTrue(ok2, msg2)
        out_ccw = ctrl_ccw.step(_make_world_state(cl_cw, 318.0, 80.0, frame_id=2, ts=0.05, vx=-30.0, vy=0.0, axis_angle_rad=0.0), now_s=0.05)
        self.assertGreater(out_ccw.wheel_pct, 50.0, f"Reverse CCW left turn must steer RIGHT (>50), got {out_ccw.wheel_pct}")
        self.assertLess(out_ccw.speed_pct, 0.0)
        self.assertGreaterEqual(out_ccw.speed_pct, -cfg_ccw.speed_cap - 1e-6)

        # Verify inverted bicycle yaw rate in ClosedLoopOverheadSim with negative speed:
        # wheel_pct < 50 (delta < 0) + speed_pct < 0 (v < 0) => dtheta/dt = (v/L)*tan(delta) > 0 (CW!)
        sim = ClosedLoopOverheadSim(latency_ms=0, lighting_perturb=False, direction="cw", gear="R", seed=42)
        th0 = sim.car.theta
        for _ in range(10):
            sim.step(wheel_pct=20.0, speed_pct=-30.0, dt=1.0 / 22.0)
        self.assertLess(sim.car.v, -0.1, "Reverse sim velocity must be negative")
        dtheta = wrap_pi(sim.car.theta - th0)
        self.assertGreater(dtheta, 0.05, f"Reverse + left wheel must rotate CW (dtheta > 0), got {dtheta:.4f}")

    # ------------------------------------------------------------------
    # D33: Closed-Loop Reverse Tight-Hairpin Benchmark — CW (>= 2.5 LPM, 0 Off-Track)
    # ------------------------------------------------------------------
    def test_d33_closed_loop_reverse_sim_cw_benchmark(self) -> None:
        sim = ClosedLoopOverheadSim(
            latency_ms=150,
            lighting_perturb=True,
            perspective_tilt=False,
            draw_aruco_corners=True,
            direction="cw",
            gear="R",
            seed=42,
        )
        ws = sim.last_world_state
        self.assertIsNotNone(ws)
        assert ws is not None
        self.assertTrue(ws.track.has_centerline)

        cfg = OverheadDriveConfig(
            gear="R",
            direction="cw",
            live_mode=False,
            speed_cap=46.0,
            corner_speed_floor=28.0,
            lookahead_px=34.0,
            min_lookahead_px=22.0,
            steering_gain=1.05,
            wheelbase_px=sim.wheelbase_td_px,
            max_steer_deg=19.0,
            latency_comp_s=0.12,
            sim_latency_ms=150,
        )
        ctrl = OverheadPurePursuitController(cfg)
        ok, msg = ctrl.start(ws)
        self.assertTrue(ok, msg)

        dt = 1.0 / 22.0
        n_steps = int(round(60.0 / dt))
        for _ in range(n_steps):
            out = ctrl.step(ws, now_s=sim.sim_time_s)
            self.assertEqual(out.fsm_state, "DRIVING", f"Unexpected stop in R CW: {out.stop_reason}")
            self.assertEqual(out.gear, "R")
            self.assertLessEqual(out.speed_pct, 0.0)
            self.assertGreaterEqual(out.speed_pct, -cfg.speed_cap - 1e-6)
            ws = sim.step(out.wheel_pct, out.speed_pct, dt=dt)

        self.assertGreaterEqual(sim.lpm, 2.5, f"Expected >= 2.5 LPM in R CW, got {sim.lpm}")
        self.assertEqual(sim.off_track_events, 0, f"Expected 0 off-track in R CW, got {sim.off_track_events}")

    # ------------------------------------------------------------------
    # D34: Closed-Loop Reverse Tight-Hairpin Benchmark — CCW (>= 2.5 LPM, 0 Off-Track)
    # ------------------------------------------------------------------
    def test_d34_closed_loop_reverse_sim_ccw_benchmark(self) -> None:
        sim = ClosedLoopOverheadSim(
            latency_ms=150,
            lighting_perturb=True,
            perspective_tilt=False,
            draw_aruco_corners=True,
            direction="ccw",
            gear="R",
            seed=42,
        )
        ws = sim.last_world_state
        self.assertIsNotNone(ws)
        assert ws is not None
        self.assertTrue(ws.track.has_centerline)

        cfg = OverheadDriveConfig(
            gear="R",
            direction="ccw",
            live_mode=False,
            speed_cap=46.0,
            corner_speed_floor=28.0,
            lookahead_px=34.0,
            min_lookahead_px=22.0,
            steering_gain=1.05,
            wheelbase_px=sim.wheelbase_td_px,
            max_steer_deg=19.0,
            latency_comp_s=0.12,
            sim_latency_ms=150,
        )
        ctrl = OverheadPurePursuitController(cfg)
        ok, msg = ctrl.start(ws)
        self.assertTrue(ok, msg)

        dt = 1.0 / 22.0
        n_steps = int(round(60.0 / dt))
        for _ in range(n_steps):
            out = ctrl.step(ws, now_s=sim.sim_time_s)
            self.assertEqual(out.fsm_state, "DRIVING", f"Unexpected stop in R CCW: {out.stop_reason}")
            self.assertEqual(out.gear, "R")
            self.assertLessEqual(out.speed_pct, 0.0)
            self.assertGreaterEqual(out.speed_pct, -cfg.speed_cap - 1e-6)
            ws = sim.step(out.wheel_pct, out.speed_pct, dt=dt)

        self.assertGreaterEqual(sim.lpm, 2.5, f"Expected >= 2.5 LPM in R CCW, got {sim.lpm}")
        self.assertEqual(sim.off_track_events, 0, f"Expected 0 off-track in R CCW, got {sim.off_track_events}")

    # ------------------------------------------------------------------
    # D35: Reverse Backwards-Placement Guard & Controller Gear Interlock
    # ------------------------------------------------------------------
    def test_d35_reverse_backwards_guard_and_controller_gear_interlock(self) -> None:
        from src.overhead_drive.controller import BACKWARDS_WARNING_REV

        # Part A: In ClosedLoopOverheadSim with gear="R", backwards=True spawns car nose-first along CW arrows;
        # reversing moves opposite to CW arrows -> must latch E_STOP with BACKWARDS_WARNING_REV!
        sim = ClosedLoopOverheadSim(latency_ms=0, lighting_perturb=False, direction="cw", gear="R", seed=42)
        ws = sim.reset(direction="cw", gear="R", backwards=True)
        cfg = OverheadDriveConfig(
            gear="R",
            direction="cw",
            speed_cap=28.0,
            corner_speed_floor=18.0,
            wheelbase_px=sim.wheelbase_td_px,
            backwards_guard_dist_px=10.0,
            latency_comp_s=0.0,
        )
        ctrl = OverheadPurePursuitController(cfg)
        ok, msg = ctrl.start(ws)
        self.assertTrue(ok, msg)

        estop_hit = False
        dt = 1.0 / 22.0
        for _ in range(45):
            out = ctrl.step(ws, now_s=sim.sim_time_s)
            if out.fsm_state == "E_STOP":
                estop_hit = True
                self.assertEqual(out.stop_reason, BACKWARDS_WARNING_REV)
                self.assertEqual(out.speed_pct, 0.0)
                self.assertEqual(out.wheel_pct, 50.0)
                break
            ws = sim.step(out.wheel_pct, out.speed_pct, dt=dt)
        self.assertTrue(estop_hit, "Expected reverse backwards-placement guard to latch E_STOP")

        # Part B: Jitter (< backwards_guard_dist_px) must NOT false-trigger E_STOP, and gear interlock
        # must reject D <-> R shifts while DRIVING or SAFETY_PAUSE, while allowing shifts in IDLE / E_STOP.
        cl = _make_circle_waypoints(320.0, 180.0, 100.0, n=120, cw=True)
        ctrl2 = OverheadPurePursuitController(OverheadDriveConfig(gear="R", direction="cw", backwards_guard_dist_px=10.0))
        ctrl2.start(_make_world_state(cl, 320.0, 80.0, frame_id=1, ts=0.0, axis_angle_rad=0.0))
        out_jit = ctrl2.step(_make_world_state(cl, 318.0, 80.0, frame_id=2, ts=0.05, axis_angle_rad=0.0), now_s=0.05)
        self.assertEqual(out_jit.fsm_state, "DRIVING")

        # Attempt to shift R -> D while DRIVING -> MUST be blocked
        ctrl2.update_config(OverheadDriveConfig(gear="D", direction="cw"))
        self.assertEqual(ctrl2.cfg.gear, "R", "Gear shift must be blocked during DRIVING")

        # Attempt to shift R -> D while SAFETY_PAUSE -> MUST be blocked
        ctrl2.trigger_safety_pause("LOST")
        self.assertEqual(ctrl2.fsm_state, "SAFETY_PAUSE")
        ctrl2.update_config(OverheadDriveConfig(gear="D", direction="cw"))
        self.assertEqual(ctrl2.cfg.gear, "R", "Gear shift must be blocked during SAFETY_PAUSE")

        # Shift R -> D while E_STOP -> MUST be allowed
        ctrl2.trigger_estop("Manual")
        ctrl2.update_config(OverheadDriveConfig(gear="D", direction="cw"))
        self.assertEqual(ctrl2.cfg.gear, "D", "Gear shift must be allowed during E_STOP")

        # Shift D -> R while IDLE -> MUST be allowed
        ctrl2.clear_estop()
        self.assertEqual(ctrl2.fsm_state, "IDLE")
        ctrl2.update_config(OverheadDriveConfig(gear="R", direction="cw"))
        self.assertEqual(ctrl2.cfg.gear, "R", "Gear shift must be allowed during IDLE")

    # ------------------------------------------------------------------
    # D36: Service & API Gear Interlock, Default D, Reset Preservation & Per-(mode, gear) Profiles
    # ------------------------------------------------------------------
    def test_d36_service_api_gear_interlock_reset_preservation_and_profiles(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.service import get_overhead_drive_service

        with TestClient(app) as client:
            svc = get_overhead_drive_service()
            try:
                # 1. Connect in sim -> always defaults to D with sim+D defaults
                r_conn = client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                self.assertEqual(r_conn.status_code, 200)
                st = client.get("/api/overhead_drive/status").json()
                self.assertEqual(st["gear"], "D")
                self.assertEqual(st["config"]["gear"], "D")

                # 2. Shift D -> R while IDLE -> allowed, auto-switches direction to CCW and loads sim+R defaults
                r_rev = client.post("/api/overhead_drive/config", json={"config": {"gear": "R"}})
                self.assertEqual(r_rev.status_code, 200)
                j_rev = r_rev.json()
                self.assertTrue(j_rev["ok"])
                self.assertFalse(j_rev["rejected"])
                self.assertEqual(j_rev["config"]["gear"], "R")
                self.assertEqual(j_rev["config"]["direction"], "ccw")
                self.assertAlmostEqual(j_rev["config"]["speed_cap"], 46.0, places=1)
                self.assertAlmostEqual(j_rev["config"]["lookahead_px"], 34.0, places=1)
                self.assertAlmostEqual(j_rev["config"]["steering_gain"], 1.05, places=2)

                # 3. Start driving in R -> attempt to shift R -> D while DRIVING MUST be rejected
                r_st = client.post("/api/overhead_drive/start")
                self.assertTrue(r_st.json()["ok"])
                time.sleep(0.10)
                r_rej = client.post("/api/overhead_drive/config", json={"config": {"gear": "D"}})
                j_rej = r_rej.json()
                self.assertFalse(j_rej["ok"])
                self.assertTrue(j_rej["rejected"])
                self.assertEqual(j_rej["config"]["gear"], "R")

                # 4. Reset MUST preserve active gear R (while returning to IDLE)
                r_rst = client.post("/api/overhead_drive/reset")
                self.assertTrue(r_rst.json()["ok"])
                st_rst = client.get("/api/overhead_drive/status").json()
                self.assertEqual(st_rst["fsm_state"], "IDLE")
                self.assertEqual(st_rst["gear"], "R", "Reset must preserve active gear R")

                # 5. Reconnect in live -> always resets gear back to D and loads live+D, then shift to live+R
                r_live = client.post("/api/overhead_drive/connect", json={"mode": "live"})
                self.assertTrue(r_live.json()["ok"])
                st_live_d = client.get("/api/overhead_drive/status").json()
                self.assertEqual(st_live_d["gear"], "D")
                self.assertAlmostEqual(st_live_d["config"]["lookahead_px"], 75.0, places=1)
                self.assertAlmostEqual(st_live_d["config"]["steering_gain"], 0.65, places=2)

                r_live_r = client.post("/api/overhead_drive/config", json={"config": {"gear": "R"}})
                j_lr = r_live_r.json()
                self.assertTrue(j_lr["ok"])
                self.assertEqual(j_lr["config"]["gear"], "R")
                self.assertEqual(j_lr["config"]["direction"], "ccw")
                self.assertAlmostEqual(j_lr["config"]["speed_cap"], 17.0, places=1)
                self.assertAlmostEqual(j_lr["config"]["live_corner_floor"], 15.2, places=1)
                self.assertAlmostEqual(j_lr["config"]["lookahead_px"], 70.0, places=1)
                self.assertAlmostEqual(j_lr["config"]["steering_gain"], 0.60, places=2)
                self.assertGreaterEqual(j_lr["config"]["wheelbase_px"], 14.0)

                # Shift R -> D auto-switches direction back to CW; explicit direction override is preserved
                r_back_d = client.post("/api/overhead_drive/config", json={"config": {"gear": "D"}})
                self.assertEqual(r_back_d.json()["config"]["direction"], "cw")
                r_exp = client.post("/api/overhead_drive/config", json={"config": {"gear": "R", "direction": "cw"}})
                self.assertEqual(r_exp.json()["config"]["gear"], "R")
                self.assertEqual(r_exp.json()["config"]["direction"], "cw")
            finally:
                svc.disconnect()

    # ------------------------------------------------------------------
    # D37: Reverse Safety Parity (Watchdog SAFETY_PAUSE, >=4 Frames Auto-Resume, E-STOP <=50ms, Non-Flooding UDP)
    # ------------------------------------------------------------------
    def test_d37_reverse_safety_parity_and_non_flooding_udp(self) -> None:
        from src.overhead_drive.service import OverheadDriveService

        cl = _make_circle_waypoints(320.0, 180.0, 100.0, n=80, cw=True)
        cmds: list[tuple[float, float, float]] = []
        state = {"fid": 1, "ts": time.perf_counter(), "status": "TRACKING", "x": 320.0, "y": 80.0}

        def _ws_provider() -> OverheadWorldState:
            return _make_world_state(
                cl,
                state["x"],
                state["y"],
                frame_id=state["fid"],
                ts=state["ts"],
                status=state["status"],
                axis_angle_rad=0.0,
            )

        def _act(w: float, s: float) -> None:
            cmds.append((time.perf_counter(), w, s))

        auth = ControlAuthorityLock()
        svc = OverheadDriveService(
            authority=auth,
            world_state_provider=_ws_provider,
            actuator_callback=_act,
            live_source_starter=lambda: "Mock Live Rev",
        )
        try:
            svc.connect(mode="live")
            svc.update_config({"gear": "R", "direction": "cw", "record_fpv_video": False, "fpv_stream_enabled": False})
            ok, msg = svc.start_driving()
            self.assertTrue(ok, msg)

            # Feed 5 distinct fresh frames -> expect <= 6 driving commands (non-flooding!) and negative speed
            cmds.clear()
            for i in range(5):
                state["fid"] += 1
                state["ts"] = time.perf_counter()
                state["x"] = 320.0 + i * 2.0
                time.sleep(0.045)
            rev_cmds = [c for c in cmds if c[2] < 0.0]
            self.assertGreaterEqual(len(rev_cmds), 3)
            self.assertLessEqual(len(rev_cmds), 7, f"UDP flood detected in Reverse: {len(rev_cmds)} cmds for 5 frames")
            for _, _, sp in rev_cmds:
                self.assertGreaterEqual(sp, -17.0 - 1e-6)

            # Inject LOST -> SAFETY_PAUSE with zero throttle within <= 50 ms
            state["fid"] += 1
            state["ts"] = time.perf_counter()
            state["status"] = "LOST"
            time.sleep(0.06)
            self.assertEqual(svc.get_status()["fsm_state"], "SAFETY_PAUSE")
            self.assertEqual(cmds[-1][2], 0.0)

            # Recover with 4 distinct valid frames -> auto-resumes DRIVING in R
            state["status"] = "TRACKING"
            for _ in range(5):
                state["fid"] += 1
                state["ts"] = time.perf_counter()
                time.sleep(0.04)
            self.assertEqual(svc.get_status()["fsm_state"], "DRIVING")

            # Trigger E-STOP -> <= 50 ms immediate zero throttle & latched
            t0 = time.perf_counter()
            out = svc.trigger_estop("Reverse SPACE test")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLessEqual(dt_ms, 50.0)
            self.assertEqual(out.fsm_state, "E_STOP")
            self.assertEqual(out.speed_pct, 0.0)
            self.assertEqual(cmds[-1][2], 0.0)
        finally:
            svc.disconnect()
            auth.force_release_all()

    # ------------------------------------------------------------------
    # D38: Post-Finish Reverse ZIP Export (summary.json, summary.csv, telemetry.csv & MP4s)
    # ------------------------------------------------------------------
    def test_d38_reverse_post_finish_zip_export(self) -> None:
        import csv
        import io
        import json
        import shutil
        import zipfile
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.service import OVERHEAD_EXPORTS_ROOT, TELEMETRY_CSV_HEADER, get_overhead_drive_service

        created_dir = None
        with TestClient(app) as client:
            svc = get_overhead_drive_service()
            try:
                client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                client.post("/api/overhead_drive/config", json={"config": {"gear": "R", "record_fpv_video": True}})
                client.post("/api/overhead_drive/start")
                time.sleep(0.55)
                r_fin = client.post("/api/overhead_drive/finish")
                jf = r_fin.json()
                self.assertTrue(jf["ok"] and jf["export_ready"] and jf["last_export_id"])
                run_id = jf["last_export_id"]
                created_dir = OVERHEAD_EXPORTS_ROOT / run_id

                dl = client.get(f"/api/overhead_drive/exports/{run_id}/download")
                self.assertEqual(dl.status_code, 200)
                with zipfile.ZipFile(io.BytesIO(dl.content), "r") as zf:
                    names = set(zf.namelist())
                    for req_name in ("summary.json", "summary.csv", "telemetry.csv", "raw_overhead.mp4", "overlay_overhead.mp4"):
                        self.assertIn(req_name, names)
                    sj = json.loads(zf.read("summary.json").decode("utf-8"))
                    self.assertEqual(sj.get("gear"), "R")

                    scsv = list(csv.DictReader(io.StringIO(zf.read("summary.csv").decode("utf-8"))))
                    self.assertTrue(len(scsv) >= 1 and scsv[0].get("gear") == "R")

                    trows = list(csv.reader(io.StringIO(zf.read("telemetry.csv").decode("utf-8"))))
                    self.assertEqual(trows[0], TELEMETRY_CSV_HEADER)
                    self.assertEqual(trows[0][18], "gear")
                    self.assertGreaterEqual(len(trows), 3)
                    spd_idx = trows[0].index("speed_pct")
                    gear_idx = trows[0].index("gear")
                    self.assertTrue(all(r[gear_idx] == "R" for r in trows[1:]))
                    self.assertTrue(any(float(r[spd_idx]) < 0.0 for r in trows[1:]))

                for mp4_name in ("raw_overhead.mp4", "overlay_overhead.mp4"):
                    cap = cv2.VideoCapture(str(created_dir / mp4_name))
                    try:
                        ok_fr, fr = cap.read()
                        self.assertTrue(ok_fr and fr is not None and fr.size > 0, f"{mp4_name} unreadable")
                    finally:
                        cap.release()
            finally:
                svc.disconnect()
                if created_dir is not None and created_dir.exists():
                    shutil.rmtree(created_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # D39: Zero Forward D Regression After D->R->D Cycle & Mechanical Shifter UI Contract
    # ------------------------------------------------------------------
    def test_d39_zero_forward_regression_and_mechanical_shifter_ui_contract(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.service import get_overhead_drive_service

        with TestClient(app) as client:
            svc = get_overhead_drive_service()
            try:
                # Verify D -> R -> D restores exact untouched Forward D defaults
                client.post("/api/overhead_drive/connect", json={"mode": "live"})
                d_before = client.get("/api/overhead_drive/status").json()["config"]
                client.post("/api/overhead_drive/config", json={"config": {"gear": "R"}})
                client.post("/api/overhead_drive/config", json={"config": {"gear": "D"}})
                d_after = client.get("/api/overhead_drive/status").json()["config"]
                self.assertEqual(d_after["gear"], "D")
                self.assertAlmostEqual(d_after["lookahead_px"], d_before["lookahead_px"], places=1)
                self.assertAlmostEqual(d_after["min_lookahead_px"], d_before["min_lookahead_px"], places=1)
                self.assertAlmostEqual(d_after["steering_gain"], d_before["steering_gain"], places=2)
                self.assertAlmostEqual(d_after["live_corner_floor"], d_before["live_corner_floor"], places=2)

                # Verify mechanical shifter UI contract across index.html & v2_tabs.js
                html = client.get("/").text
                v2_js = client.get("/static/v2_tabs.js").text
                combined = html + "\n" + v2_js
                for token in (
                    'id="odGearShifter"',
                    'id="odGearKnob"',
                    'id="odBtnGearD"',
                    'id="odBtnGearR"',
                    'id="odRevBadge"',
                    "KeyG",
                    "Math.abs(spd)",
                    "Gear (D/R)",
                ):
                    self.assertIn(token, combined, f"Missing mechanical shifter UI token: {token}")
            finally:
                svc.disconnect()

    # ------------------------------------------------------------------
    # D40: Slow-Creep Reverse Turning (8-12 px/s) Continuously Updates Heading Without Freezing
    # ------------------------------------------------------------------
    def test_d40_slow_creep_reverse_heading_never_freezes(self) -> None:
        # Simulate a slow reverse car crawling at ~10 px/s (~0.45 px/frame @ 22 FPS)
        # around a 90-degree CCW arc (R=80 px) over ~2.5s in live_mode=True.
        # Previously, a 4-frame ring buffer (< 2 px in 4 frames) froze heading_rad completely!
        cx, cy, r = 320.0, 180.0, 80.0
        cl = _make_circle_waypoints(cx, cy, r, n=120, cw=True)
        cfg = OverheadDriveConfig(
            gear="R",
            direction="ccw",
            live_mode=True,
            wheelbase_px=20.4,
            speed_cap=16.0,
            live_corner_floor=14.2,
            lookahead_px=70.0,
            min_lookahead_px=48.0,
            steering_gain=0.60,
            latency_comp_s=0.14,
        )
        ctrl = OverheadPurePursuitController(cfg)

        # Start at rightmost point (cx + r, cy), CCW tangent is UP (-pi/2 rad in Y-down coords)
        x0, y0 = cx + r, cy
        ws0 = _make_world_state(cl, x0, y0, frame_id=1, ts=0.0, vx=0.0, vy=0.0, axis_angle_rad=math.pi / 2.0)
        ok, msg = ctrl.start(ws0)
        self.assertTrue(ok, msg)

        # Crawl slowly along CCW circle at ~10 px/s for 60 frames (~2.7s -> ~27 px arc -> ~20 deg turn,
        # continue to 160 frames ~7.3s -> ~73 px arc -> ~52 deg turn)
        dt = 1.0 / 22.0
        v_slow = 10.0  # px/s (~0.45 px/frame, well below old 4.5px/3-frame cutoff!)
        ang_rate = v_slow / r  # rad/s
        last_out = None
        for k in range(1, 160):
            t_s = k * dt
            # CCW in Y-down: angle decreases from 0 -> -pi/2
            phi = -ang_rate * t_s
            px = cx + r * math.cos(phi)
            py = cy + r * math.sin(phi)
            # Instantaneous velocity tangent
            vx = v_slow * math.sin(phi)
            vy = -v_slow * math.cos(phi)
            # Inject noisy axis_angle_rad to confirm it stays ignored while moving
            ws = _make_world_state(
                cl, px, py, frame_id=k + 1, ts=t_s, vx=vx, vy=vy, axis_angle_rad=0.25 if k % 2 else 1.35
            )
            last_out = ctrl.step(ws, now_s=t_s)
            self.assertEqual(last_out.fsm_state, "DRIVING")

        assert last_out is not None and last_out.heading_rad is not None
        # True final travel tangent at phi_end = -ang_rate * (159*dt) is phi_end - pi/2
        phi_end = -ang_rate * (159 * dt)
        true_tangent = wrap_pi(phi_end - math.pi / 2.0)
        init_tangent = -math.pi / 2.0
        hdg_err_deg = abs(math.degrees(wrap_pi(last_out.heading_rad - true_tangent)))
        moved_from_init_deg = abs(math.degrees(wrap_pi(last_out.heading_rad - init_tangent)))
        self.assertGreater(moved_from_init_deg, 30.0, "heading_rad froze instead of tracking slow turn")
        self.assertLess(hdg_err_deg, 18.0, f"Slow-creep heading_rad lagged/froze: err={hdg_err_deg:.1f} deg")

    # ------------------------------------------------------------------
    # D41: Speed-Gated Steering-Drag Compensation (live+R ONLY)
    # ------------------------------------------------------------------
    def test_d41_live_reverse_speed_gated_steering_drag_compensation(self) -> None:
        # Tight CCW circle (R=65 px) produces high steering load (>75%) in live+R.
        cl = _make_circle_waypoints(320.0, 180.0, 65.0, n=120, cw=True)
        cfg_live_r = OverheadDriveConfig(
            gear="R",
            direction="ccw",
            live_mode=True,
            wheelbase_px=20.4,
            speed_cap=17.0,
            live_corner_floor=15.2,
            lookahead_px=70.0,
            min_lookahead_px=48.0,
            steering_gain=0.60,
            latency_comp_s=0.0,
        )

        # Case 1: Bogged down (speed_px_s = 13 px/s) under high steering load -> boosts throttle smoothly <= speed_cap
        ctrl_bog = OverheadPurePursuitController(cfg_live_r)
        ctrl_bog.start(_make_world_state(cl, 320.0, 115.0, frame_id=1, ts=0.0, vx=0.0, vy=0.0, axis_angle_rad=0.0))
        out_bog = None
        for k in range(1, 10):
            # Move slightly left (-x, CCW at top of circle) at bogged speed 13 px/s
            ws = _make_world_state(cl, 320.0 - k * 0.6, 115.0, frame_id=k + 1, ts=k * 0.05, vx=-13.0, vy=0.0)
            out_bog = ctrl_bog.step(ws, now_s=k * 0.05)
        assert out_bog is not None
        self.assertGreater(abs(out_bog.wheel_pct - 50.0), 25.0, "Expected high steering load on tight circle")
        self.assertGreater(abs(out_bog.speed_pct), 15.6, f"Expected drag boost above floor 15.2%, got {out_bog.speed_pct}")
        self.assertLessEqual(abs(out_bog.speed_pct), cfg_live_r.speed_cap + 1e-6)

        # Case 2: Same tight turn while already cruising (speed_px_s = 55 px/s >= 45) -> 0.0 extra drag boost
        ctrl_fast = OverheadPurePursuitController(cfg_live_r)
        ctrl_fast.start(_make_world_state(cl, 320.0, 115.0, frame_id=1, ts=0.0, vx=0.0, vy=0.0, axis_angle_rad=0.0))
        out_fast = None
        for k in range(1, 10):
            ws = _make_world_state(cl, 320.0 - k * 0.6, 115.0, frame_id=k + 1, ts=k * 0.05, vx=-55.0, vy=0.0)
            out_fast = ctrl_fast.step(ws, now_s=k * 0.05)
        assert out_fast is not None
        self.assertAlmostEqual(ctrl_fast._drag_boost_ema, 0.0, places=5)
        self.assertLess(abs(out_fast.speed_pct), abs(out_bog.speed_pct) - 0.3)

        # Case 3: live+D and sim+R remain completely unaffected (_drag_boost_ema == 0.0)
        cfg_live_d = OverheadDriveConfig(
            gear="D", direction="cw", live_mode=True, wheelbase_px=20.4, speed_cap=16.0, live_corner_floor=14.8
        )
        ctrl_d = OverheadPurePursuitController(cfg_live_d)
        ctrl_d.start(_make_world_state(cl, 320.0, 115.0, frame_id=1, ts=0.0, vx=0.0, vy=0.0, axis_angle_rad=0.0))
        ctrl_d.step(_make_world_state(cl, 321.0, 115.0, frame_id=2, ts=0.05, vx=10.0, vy=0.0), now_s=0.05)
        self.assertEqual(ctrl_d._drag_boost_ema, 0.0)

        cfg_sim_r = OverheadDriveConfig(
            gear="R", direction="ccw", live_mode=False, wheelbase_px=4.0, speed_cap=46.0, corner_speed_floor=28.0
        )
        ctrl_sr = OverheadPurePursuitController(cfg_sim_r)
        ctrl_sr.start(_make_world_state(cl, 320.0, 115.0, frame_id=1, ts=0.0, vx=0.0, vy=0.0, axis_angle_rad=0.0))
        ctrl_sr.step(_make_world_state(cl, 319.0, 115.0, frame_id=2, ts=0.05, vx=-10.0, vy=0.0), now_s=0.05)
        self.assertEqual(ctrl_sr._drag_boost_ema, 0.0)

    # ------------------------------------------------------------------
    # D42: Straightness-Gated Speed-Dynamic Lookahead & Zero d_alpha in live+R
    # ------------------------------------------------------------------
    def test_d42_live_reverse_speed_dynamic_lookahead_and_no_d_alpha_jitter(self) -> None:
        # 1. Build an elongated stadium loop with a true flat straightaway (kappa ~ 0)
        #    and tight semicircular ends (R=55 px, kappa ~ 0.018 > 0.012).
        pts: list[tuple[float, float]] = []
        # Top straight (left -> right): x=180..460, y=100
        for x in np.linspace(180.0, 460.0, 50, endpoint=False):
            pts.append((float(x), 100.0))
        # Right semicircle: center=(460, 155), r=55, -pi/2 -> +pi/2
        for a in np.linspace(-math.pi / 2.0, math.pi / 2.0, 35, endpoint=False):
            pts.append((float(460.0 + 55.0 * math.cos(a)), float(155.0 + 55.0 * math.sin(a))))
        # Bottom straight (right -> left): x=460..180, y=210
        for x in np.linspace(460.0, 180.0, 50, endpoint=False):
            pts.append((float(x), 210.0))
        # Left semicircle: center=(180, 155), r=55, +pi/2 -> +3*pi/2
        for a in np.linspace(math.pi / 2.0, 1.5 * math.pi, 35, endpoint=False):
            pts.append((float(180.0 + 55.0 * math.cos(a)), float(155.0 + 55.0 * math.sin(a))))

        cfg_lr = OverheadDriveConfig(
            gear="R",
            direction="ccw",
            live_mode=True,
            wheelbase_px=20.4,
            speed_cap=17.0,
            live_corner_floor=15.2,
            lookahead_px=70.0,
            min_lookahead_px=48.0,
            steering_gain=0.60,
            latency_comp_s=0.0,
        )

        # Fast straightaway (bottom straight moving L->R at 90 px/s, kappa ~ 0) -> l_eff extends to ~85..95 px
        ctrl_str = OverheadPurePursuitController(cfg_lr)
        ctrl_str.start(_make_world_state(pts, 250.0, 210.0, frame_id=1, ts=0.0, vx=0.0, vy=0.0, axis_angle_rad=0.0))
        out_fast_str = ctrl_str.step(
            _make_world_state(pts, 255.0, 210.0, frame_id=2, ts=0.05, vx=90.0, vy=0.0), now_s=0.05
        )
        self.assertGreaterEqual(out_fast_str.l_eff, 82.0, f"Expected extended straightaway l_eff, got {out_fast_str.l_eff}")
        self.assertLessEqual(out_fast_str.l_eff, 96.0)

        # High curvature hairpin (R=55, kappa ~ 0.018 >= 0.012) at 90 px/s -> extra_la == 0, l_eff <= base lookahead_px
        ctrl_crv = OverheadPurePursuitController(cfg_lr)
        ctrl_crv.start(_make_world_state(pts, 515.0, 155.0, frame_id=1, ts=0.0, vx=0.0, vy=0.0, axis_angle_rad=math.pi / 2.0))
        out_fast_crv = ctrl_crv.step(
            _make_world_state(pts, 515.0, 150.0, frame_id=2, ts=0.05, vx=0.0, vy=-90.0), now_s=0.05
        )
        self.assertLess(out_fast_crv.l_eff, cfg_lr.lookahead_px, f"Expected curved l_eff < 70 px, got {out_fast_crv.l_eff}")

        # 2. Verify live+R applies ZERO d_alpha amplification on frame-to-frame alpha step
        c_zero = OverheadPurePursuitController(cfg_lr)
        c_zero.start(_make_world_state(pts, 250.0, 210.0, frame_id=1, ts=0.0, vx=0.0, vy=0.0, axis_angle_rad=0.0))
        c_zero._last_alpha = 0.0
        o_a = c_zero.step(_make_world_state(pts, 252.0, 222.0, frame_id=2, ts=0.05, vx=20.0, vy=0.0), now_s=0.05)

        c_prev = OverheadPurePursuitController(cfg_lr)
        c_prev.start(_make_world_state(pts, 250.0, 210.0, frame_id=1, ts=0.0, vx=0.0, vy=0.0, axis_angle_rad=0.0))
        c_prev._last_alpha = -0.50  # Large artificial prior alpha step -> would shift output if d_alpha were active!
        o_b = c_prev.step(_make_world_state(pts, 252.0, 222.0, frame_id=2, ts=0.05, vx=20.0, vy=0.0), now_s=0.05)
        self.assertAlmostEqual(
            o_a.wheel_pct,
            o_b.wheel_pct,
            places=2,
            msg=f"live+R must not amplify d_alpha jitter ({o_a.wheel_pct} vs {o_b.wheel_pct})",
        )


if __name__ == "__main__":
    unittest.main()
