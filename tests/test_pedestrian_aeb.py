"""End-to-end & unit tests for Playmobil Pedestrian Detection & AEB (P1-P12)."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

import numpy as np

from src.overhead_drive.closed_loop_sim import ClosedLoopOverheadSim
from src.overhead_drive.controller import OverheadPurePursuitController
from src.overhead_drive.types import OverheadDriveConfig
from src.perception import (
    AebConfig,
    DEFAULT_ONNX_MODEL_PATH,
    DetectedObject,
    PedestrianAebGate,
    PerceptionWorker,
    YoloSegOnnxDetector,
    evaluate_feet_in_corridor,
    render_pedestrian_overlay,
)
from src.realistic_sim import LatencyQueue, RealisticTrackEnvironment, RealisticVehicle, RealisticVehicleConfig
from src.sim_scenarios import RealisticSimAdapter, ScenarioEngine
from src.vision_core import LaneController, VisionConfig


_ONNX_SKIP_MSG = "Requires models/yolo11n-seg-480.onnx (run python -m src.perception.export_model)"


class TestPedestrianDetectionAndAeb(unittest.TestCase):
    """Wave 3 verification gate P1-P8 (zero ground-truth cheating, real yolo11n-seg-480.onnx)."""

    # ------------------------------------------------------------------
    # P1: Graceful fallback when model missing + real ONNX accuracy
    # ------------------------------------------------------------------
    def test_p1_onnx_detector_graceful_fallback_and_real_inference(self) -> None:
        # Missing weights must degrade cleanly without crashing
        missing = YoloSegOnnxDetector(model_path=Path("models/does_not_exist_999.onnx"))
        self.assertFalse(missing.available)
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        self.assertEqual(missing.detect(dummy), [])

        # Real ONNX model must be present and detect Playmobil with 0 FP on cone
        if not DEFAULT_ONNX_MODEL_PATH.is_file():
            self.skipTest(_ONNX_SKIP_MSG)
        det = YoloSegOnnxDetector(model_path=DEFAULT_ONNX_MODEL_PATH, conf_thresh=0.35)
        self.assertTrue(det.available, f"Expected ONNX model ready, got: {det.status_note}")

        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        ad = RealisticSimAdapter(env)
        ex, ey, et = ad.frenet_to_world(0.065, 0.0)
        base = env.render_fpv(ex, ey, et)

        eng_p = ScenarioEngine(ad, "pedestrian_crossing")
        for _ in range(30):
            eng_p.step(0.04, ex, ey, et)
        pf, _ = eng_p.render_fpv(base, ex, ey, et)
        dets_p = det.detect(pf)
        self.assertGreaterEqual(len(dets_p), 1, "Real yolo11n-seg-480.onnx must detect Playmobil at 0.25m")
        self.assertEqual(dets_p[0].kind, "pedestrian")
        self.assertGreaterEqual(dets_p[0].confidence, 0.40)

        eng_o = ScenarioEngine(ad, "static_obstacles")
        eng_o.step(0.04, ex, ey, et)
        of, _ = eng_o.render_fpv(base, ex, ey, et)
        dets_o = det.detect(of)
        self.assertEqual(len(dets_o), 0, f"Expected 0 false person detections on orange cone, got {dets_o}")

    # ------------------------------------------------------------------
    # P2: Camera-aware Feet-in-Corridor ROI rejects room background clutter
    # ------------------------------------------------------------------
    def test_p2_feet_in_corridor_roi_rejects_offroad_clutter(self) -> None:
        cfg_fpv = AebConfig(horizon_y=202.0)
        # In-lane pedestrian feet at center road
        in_c, depth = evaluate_feet_in_corridor((320.0, 245.0), 640, 360, cfg_fpv)
        self.assertTrue(in_c)
        self.assertGreater(depth, 0.20)

        # Off-road room person near right edge (x=610, y=215) -> MUST be rejected!
        in_edge, _ = evaluate_feet_in_corridor((610.0, 215.0), 640, 360, cfg_fpv)
        self.assertFalse(in_edge)

        # Above horizon (y=180 < 202) -> MUST be rejected!
        in_sky, _ = evaluate_feet_in_corridor((320.0, 180.0), 640, 360, cfg_fpv)
        self.assertFalse(in_sky)

        # Overhead FPV PiP camera (horizon_y=115.0)
        cfg_oh = AebConfig(horizon_y=115.0)
        in_oh, depth_oh = evaluate_feet_in_corridor((320.0, 200.0), 640, 360, cfg_oh)
        self.assertTrue(in_oh)
        self.assertGreater(depth_oh, 0.30)

    # ------------------------------------------------------------------
    # P3: PedestrianAebGate FSM (CLEAR -> SLOWING -> YIELD_STOP -> 1.0s resume) & Reverse bypass
    # ------------------------------------------------------------------
    def test_p3_aeb_gate_fsm_auto_resume_and_reverse_bypass(self) -> None:
        gate = PedestrianAebGate(AebConfig(horizon_y=202.0, resume_clear_s=1.0))

        # 1. Clear initially
        d0 = gate.update([], 640, 360, now_s=0.0, gear="D")
        self.assertEqual(d0.state, "CLEAR")
        self.assertEqual(d0.speed_scale, 1.0)

        # 2. Single-frame flicker must NOT latch SLOWING/YIELD_STOP (entry_confirm_ticks=2)
        far_ped = DetectedObject("pedestrian", "person", 0.72, (300, 150, 340, 212), (320.0, 212.0))
        d1_flicker = gate.update([far_ped], 640, 360, now_s=0.45, gear="D", result_ts_s=0.45)
        self.assertEqual(d1_flicker.state, "CLEAR")
        # 2nd confirming distinct tick -> SLOWING
        d1 = gate.update([far_ped], 640, 360, now_s=0.50, gear="D", result_ts_s=0.50)
        self.assertEqual(d1.state, "SLOWING")
        self.assertLess(d1.speed_scale, 1.0)

        # Flat wide road-dash false positive (73x50, aspect 0.68 < 1.05) must be ignored
        dash_fp = DetectedObject("pedestrian", "person", 0.45, (293, 309, 366, 359), (319.5, 358.0))
        d_dash = gate.update([dash_fp], 640, 360, now_s=0.55, gear="D", result_ts_s=0.55)
        self.assertEqual(d_dash.state, "CLEAR")

        # 3. Closer upright pedestrian in corridor (depth ~ 0.25, h=102) -> 2 ticks -> YIELD_STOP + neutral steer
        near_ped = DetectedObject("pedestrian", "person", 0.78, (295, 140, 345, 242), (320.0, 242.0))
        gate.update([near_ped], 640, 360, now_s=0.96, gear="D", result_ts_s=0.96)
        d2 = gate.update([near_ped], 640, 360, now_s=1.0, gear="D", result_ts_s=1.0)
        self.assertEqual(d2.state, "YIELD_STOP")
        self.assertEqual(d2.speed_scale, 0.0)
        self.assertTrue(d2.hold_neutral_steer)

        # 4. Pedestrian clears: stays held during 0.5s (< 1.0s), auto-resumes after >= 1.0s continuous clear
        d3 = gate.update([], 640, 360, now_s=1.5, gear="D")
        self.assertEqual(d3.state, "YIELD_STOP")
        self.assertGreater(d3.clear_countdown_s, 0.4)

        d4 = gate.update([], 640, 360, now_s=2.55, gear="D")
        self.assertEqual(d4.state, "CLEAR")
        self.assertEqual(d4.speed_scale, 1.0)

        # 5. Reverse gear bypass
        d_rev = gate.update([near_ped], 640, 360, now_s=3.0, gear="R")
        self.assertEqual(d_rev.state, "BYPASSED_R")
        self.assertEqual(d_rev.speed_scale, 1.0)

        # 6. Overlay renders cleanly without error
        vis = render_pedestrian_overlay(np.zeros((360, 640, 3), dtype=np.uint8), d2, gate.cfg)
        self.assertEqual(vis.shape, (360, 640, 3))

    # ------------------------------------------------------------------
    # P4: Non-blocking PerceptionWorker latest-frame-wins & clean shutdown
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_p4_perception_worker_non_blocking_and_clean_shutdown(self) -> None:
        worker = PerceptionWorker()
        self.assertTrue(worker.available)
        worker.start()
        try:
            frame = np.full((360, 640, 3), 120, dtype=np.uint8)
            t0 = time.perf_counter()
            for i in range(5):
                worker.submit_frame(frame, timestamp_s=float(i) * 0.04)
            submit_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(submit_ms, 50.0, "submit_frame must be non-blocking")
            time.sleep(0.15)
            dets, ts, infer_ms = worker.get_latest()
            self.assertIsInstance(dets, list)
            self.assertGreater(infer_ms, 0.0)
        finally:
            worker.stop(timeout_s=2.0)
        self.assertIsNone(worker._thread)

    # ------------------------------------------------------------------
    # P5: End-to-End SIM · FPV ONLY pedestrian_crossing Pass Gate (0 collisions + auto-resume)
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_p5_e2e_fpv_only_pedestrian_crossing_zero_collisions_and_resume(self) -> None:
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        adapter = RealisticSimAdapter(env)
        eng = ScenarioEngine(adapter, scenario_id="pedestrian_crossing")
        vcfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(vcfg)
        sx, sy, stheta = env.spawn_pose()
        car = RealisticVehicle(
            x=sx,
            y=sy,
            theta=stheta,
            v=0.0,
            config=RealisticVehicleConfig(
                wheelbase_m=vcfg.wheelbase_m,
                camera_blind_spot_m=vcfg.camera_blind_spot_m,
                min_turn_radius_right_m=vcfg.min_turn_radius_right_m,
                min_turn_radius_left_m=vcfg.min_turn_radius_left_m,
            ),
        )
        cmd_q: LatencyQueue[tuple[float, float]] = LatencyQueue(5)  # 200ms FIFO latency
        worker = PerceptionWorker()
        gate = PedestrianAebGate(AebConfig(enabled=True, horizon_y=float(env.horizon_y), resume_clear_s=1.0))

        dt = 0.04
        saw_yield_stop = False
        resumed_after_stop = False
        min_ped_dist_px = float("inf")
        dets: list[DetectedObject] = []
        dets_ts = 0.0

        # Run 9.0 seconds (225 steps) — enough to approach, yield-stop, wait for crossing + 1.0s, and resume!
        for step in range(225):
            t_s = step * dt
            m = eng.step(dt=dt, ego_x_m=car.x, ego_y_m=car.y, ego_theta=car.theta)
            if m.nearest_pedestrian_dist_px is not None:
                min_ped_dist_px = min(min_ped_dist_px, m.nearest_pedestrian_dist_px)

            fpv = env.render_fpv(car.x, car.y, car.theta)
            fpv, _ = eng.render_fpv(fpv, car.x, car.y, car.theta)

            # Run real ONNX detector every 2nd frame (~12.5 Hz, matching real CPU async worker rate)
            if step % 2 == 0:
                dets = worker.infer_sync(fpv, timestamp_s=t_s)
                dets_ts = t_s

            res = ctrl.process_frame(fpv, dt=dt, draw_overlay=False)
            cmd_speed = 16.0 if not res.track_lost else 0.0
            cmd_wheel = res.wheel if not res.track_lost else 50.0

            dec = gate.update(dets, fpv.shape[1], fpv.shape[0], now_s=t_s, gear="D", result_ts_s=dets_ts)
            if dec.state == "YIELD_STOP":
                saw_yield_stop = True
                cmd_speed, cmd_wheel = 0.0, 50.0
            elif dec.state == "SLOWING":
                cmd_speed *= dec.speed_scale
            elif saw_yield_stop and dec.state == "CLEAR" and cmd_speed > 0.0:
                resumed_after_stop = True

            delayed = cmd_q.push_pop((cmd_wheel, cmd_speed))
            aw, aspd = delayed if delayed is not None else (50.0, 0.0)
            car.update(aw, aspd, dt)

        print(f"[P5-FPV] collisions={eng.last_metrics.collision_count} min_ped_px={min_ped_dist_px:.1f} saw_stop={saw_yield_stop} resumed={resumed_after_stop}")
        self.assertEqual(eng.last_metrics.collisions_by_kind["pedestrian"], 0, "FPV Drive hit pedestrian!")
        self.assertTrue(saw_yield_stop, "FPV Drive AEB must trigger YIELD_STOP for crossing Playmobil")
        self.assertTrue(resumed_after_stop, "FPV Drive AEB must auto-resume after Playmobil clears for 1.0s")

    # ------------------------------------------------------------------
    # P6: End-to-End SIM · OVERHEAD + FPV pedestrian_crossing Pass Gate (0 collisions + R bypass)
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_p6_e2e_overhead_fpv_pedestrian_crossing_zero_collisions_and_r_bypass(self) -> None:
        sim = ClosedLoopOverheadSim(direction="cw", gear="D", scenario_id="pedestrian_crossing", latency_ms=150)
        cfg = OverheadDriveConfig(
            live_mode=False,
            wheelbase_px=sim.wheelbase_td_px,
            speed_cap=56.0,
            corner_speed_floor=11.0,
            lookahead_px=44.0,
            min_lookahead_px=24.0,
            steering_gain=1.70,
            direction="cw",
            gear="D",
            latency_comp_s=0.15,
        )
        ctrl = OverheadPurePursuitController(cfg)
        ws = sim.last_world_state
        ctrl.start(ws)
        worker = PerceptionWorker()
        gate = PedestrianAebGate(AebConfig.for_overhead_sim(enabled=True))

        dt = 1.0 / 22.0
        saw_yield_stop = False
        resumed_after_stop = False
        min_ped_dist_px = float("inf")
        dets: list[DetectedObject] = []
        dets_ts = 0.0

        for step in range(200):  # ~9.1 s
            t_s = sim.sim_time_s
            m = sim.scenario_engine.last_metrics
            if m.nearest_pedestrian_dist_px is not None:
                min_ped_dist_px = min(min_ped_dist_px, m.nearest_pedestrian_dist_px)

            fpv = sim.render_fpv()
            if step % 2 == 0:
                dets = worker.infer_sync(fpv, timestamp_s=t_s)
                dets_ts = t_s

            dec = gate.update(dets, fpv.shape[1], fpv.shape[0], now_s=t_s, gear="D", result_ts_s=dets_ts)
            out = ctrl.step(ws, now_s=t_s)
            act_w, act_s = out.wheel_pct, out.speed_pct
            if dec.state == "YIELD_STOP":
                saw_yield_stop = True
                act_w, act_s = 50.0, 0.0
            elif dec.state == "SLOWING":
                act_s *= dec.speed_scale
            elif saw_yield_stop and dec.state == "CLEAR" and act_s > 0.0:
                resumed_after_stop = True

            ws = sim.step(act_w, act_s, dt=dt)

        print(f"[P6-OH] collisions={sim.scenario_engine.last_metrics.collision_count} min_ped_px={min_ped_dist_px:.1f} saw_stop={saw_yield_stop} resumed={resumed_after_stop}")
        self.assertEqual(sim.scenario_engine.last_metrics.collisions_by_kind["pedestrian"], 0, "Overhead Drive hit pedestrian!")
        self.assertTrue(saw_yield_stop, "Overhead Drive AEB must trigger YIELD_STOP for crossing Playmobil")
        self.assertTrue(resumed_after_stop, "Overhead Drive AEB must auto-resume after Playmobil clears")

        # Verify reverse gear bypass cleanly returns BYPASSED_R
        fake_ped = [DetectedObject("pedestrian", "person", 0.85, (290, 120, 350, 240), (320.0, 240.0))]
        dec_r = gate.update(fake_ped, 640, 360, now_s=10.0, gear="R")
        self.assertEqual(dec_r.state, "BYPASSED_R")

    # ------------------------------------------------------------------
    # P7: Negative Test — 0 False AEB Stops on static_obstacles (Orange Cones & Blocks)
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_p7_zero_false_aeb_stops_on_static_obstacles_both_simulators(self) -> None:
        worker = PerceptionWorker()

        # 1. FPV Drive (RealisticTrackEnvironment) approaching orange cone & block
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        ad = RealisticSimAdapter(env)
        eng_fpv = ScenarioEngine(ad, "static_obstacles")
        gate_fpv = PedestrianAebGate(AebConfig(enabled=True, horizon_y=float(env.horizon_y)))
        for s_ego in (0.04, 0.055, 0.07, 0.085, 0.20, 0.22):
            ex, ey, et = ad.frenet_to_world(s_ego, 0.0)
            eng_fpv.step(0.04, ex, ey, et)
            fpv = env.render_fpv(ex, ey, et)
            fpv, _ = eng_fpv.render_fpv(fpv, ex, ey, et)
            dets = worker.infer_sync(fpv, timestamp_s=s_ego * 10.0)
            dec = gate_fpv.update(dets, 640, 360, now_s=s_ego * 10.0, gear="D")
            self.assertNotEqual(dec.state, "YIELD_STOP", f"False AEB stop on cone/block in FPV sim at s={s_ego}: {dets}")

        # 2. Overhead Drive (ClosedLoopOverheadSim) approaching orange cone & block
        sim = ClosedLoopOverheadSim(direction="cw", gear="D", scenario_id="static_obstacles")
        gate_oh = PedestrianAebGate(AebConfig(enabled=True, horizon_y=115.0))
        for s_ego in (0.04, 0.06, 0.075, 0.20, 0.22):
            ex, ey, et = sim._scenario_adapter.frenet_to_world(s_ego, 0.0)
            sim.car.x, sim.car.y, sim.car.theta = ex, ey, et
            fpv = sim.render_fpv()
            dets = worker.infer_sync(fpv, timestamp_s=s_ego * 10.0)
            dec = gate_oh.update(dets, 640, 360, now_s=s_ego * 10.0, gear="D")
            self.assertNotEqual(dec.state, "YIELD_STOP", f"False AEB stop on cone/block in Overhead sim at s={s_ego}: {dets}")

    # ------------------------------------------------------------------
    # P8: API & Pit-Wall UI Contract (AEB Toggle & Status Pills)
    # ------------------------------------------------------------------
    def test_p8_api_and_pit_wall_ui_aeb_contract(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        with TestClient(app) as client:
            try:
                html = client.get("/").text
                v2_js = client.get("/static/v2_tabs.js").text
                for dom_id in ("chkFpvAeb", "fpvAebPill", "odChkAeb", "odAebPill"):
                    self.assertIn(f'id="{dom_id}"', html)
                self.assertIn("function v2ToggleFpvAeb", v2_js)
                self.assertIn("BYPASSED (R)", v2_js)

                # FPV Drive AEB toggle API
                st0 = client.get("/api/status").json()
                self.assertTrue(st0.get("aeb_enabled"))
                client.post("/api/options", json={"aeb_enabled": False})
                self.assertFalse(client.get("/api/status").json().get("aeb_enabled"))
                client.post("/api/options", json={"aeb_enabled": True})

                # Overhead Drive AEB status & R bypass via API
                client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                st_od = client.get("/api/overhead_drive/status").json()
                self.assertTrue(st_od.get("aeb_enabled"))
                self.assertEqual(st_od.get("aeb_state"), "CLEAR")
                client.post("/api/overhead_drive/config", json={"config": {"gear": "R"}})
                st_od_r = client.get("/api/overhead_drive/status").json()
                self.assertEqual(st_od_r.get("aeb_state"), "BYPASSED_R")
            finally:
                client.post("/api/overhead_drive/config", json={"config": {"gear": "D"}})
                client.post("/api/overhead_drive/disconnect")

    # ------------------------------------------------------------------
    # P9: Live src/app.py Simulator AEB Loop (Speed=0 on YIELD, 0 Collisions) + Static IoU
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_p9_live_app_loop_speed_zero_on_yield_and_static_iou(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        # 1. Static Playmobil frame alignment check: IoU >= 0.55 and horizontal center error <= 8px
        det = YoloSegOnnxDetector(model_path=DEFAULT_ONNX_MODEL_PATH, conf_thresh=0.35)
        self.assertTrue(det.available)
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        ad = RealisticSimAdapter(env)
        ex, ey, et = ad.frenet_to_world(0.065, 0.0)
        base = env.render_fpv(ex, ey, et)
        eng = ScenarioEngine(ad, "pedestrian_crossing")
        for _ in range(30):
            eng.step(0.04, ex, ey, et)
        pf, gt = eng.render_fpv(base, ex, ey, et)
        dets = det.detect(pf)
        self.assertGreaterEqual(len(dets), 1)
        g = gt[0].fpv_bbox
        d = dets[0].bbox
        ix1, iy1 = max(g[0], d[0]), max(g[1], d[1])
        ix2, iy2 = min(g[2], d[2]), min(g[3], d[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (g[2] - g[0]) * (g[3] - g[1]) + (d[2] - d[0]) * (d[3] - d[1]) - inter
        iou = inter / max(1, union)
        center_dx = abs(0.5 * (g[0] + g[2]) - 0.5 * (d[0] + d[2]))
        print(f"[P9-STATIC] GT={g} DET={d} IoU={iou:.3f} center_dx={center_dx:.1f}px")
        self.assertGreaterEqual(iou, 0.55, f"Expected IoU >= 0.55, got {iou:.3f}")
        self.assertLessEqual(center_dx, 8.0, f"Expected horizontal center error <= 8px, got {center_dx:.1f}px")

        # 2. Actual src/app.py simulator loop on pedestrian_crossing (2x speed for fast test)
        with TestClient(app) as client:
            try:
                client.post("/api/stop")
                client.post("/api/mode", json={"mode": "simulator:pink_realistic"})
                client.post("/api/options", json={
                    "scenario": "pedestrian_crossing",
                    "aeb_enabled": True,
                    "sim_speed_mult": 2.0,
                    "record_live": False,
                })
                client.post("/api/start")

                saw_yield = False
                yield_speed_was_zero = False
                resumed_after = False
                max_collisions = 0
                deadline = time.perf_counter() + 12.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/status").json()
                    sc_m = st.get("scenario_metrics") or {}
                    max_collisions = max(max_collisions, int(sc_m.get("collision_count", 0)))
                    if st.get("aeb_state") == "YIELD_STOP":
                        saw_yield = True
                        self.assertEqual(float(st.get("speed", -1.0)), 0.0, "Dispatched speed must be 0.0 on YIELD_STOP")
                        self.assertEqual(float(st.get("algo_speed", -1.0)), 0.0, "Displayed algo_speed must be 0.0 on YIELD_STOP")
                        yield_speed_was_zero = True
                    elif saw_yield and st.get("aeb_state") == "CLEAR" and float(st.get("speed", 0.0)) > 0.0:
                        resumed_after = True
                        break
                    time.sleep(0.05)

                self.assertTrue(saw_yield, "Actual src/app.py sim loop did not trigger YIELD_STOP")
                self.assertTrue(yield_speed_was_zero)
                self.assertTrue(resumed_after, "Actual src/app.py sim loop did not auto-resume after clear")
                self.assertEqual(max_collisions, 0, f"Expected 0 collisions in live app.py loop, got {max_collisions}")
            finally:
                client.post("/api/stop")
                client.post("/api/options", json={"scenario": "clean", "sim_speed_mult": 1.0, "record_live": True})

    # ------------------------------------------------------------------
    # P10: Both Pedestrians Cross & Clear (Zero Deadlock) + Awareness Boxes + Post-AEB HUD Override
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_p10_both_pedestrians_cross_and_clear_awareness_and_hud_override(self) -> None:
        # 1. Both pedestrians in pedestrian_crossing must be triggered_crossing and finish off-road (|d_end| >= 1.15)
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        ad = RealisticSimAdapter(env)
        eng = ScenarioEngine(ad, "pedestrian_crossing")
        self.assertEqual(len(eng.entities), 2)
        for ent in eng.entities:
            self.assertEqual(ent.crossing_mode, "triggered_crossing")
            self.assertGreaterEqual(abs(ent.d_end), 1.15, f"{ent.id} must clear well outside corridor")

        # 2. Approach ped_child_2 directly with real YOLO + AEB: must yield-stop, then ped_child_2 crosses off-road & car resumes with 0 collisions
        vcfg = VisionConfig.for_live_camera(use_calibration=False)
        ctrl = LaneController(vcfg)
        sx, sy, stheta = ad.frenet_to_world(0.455, 0.0)
        car = RealisticVehicle(
            x=sx,
            y=sy,
            theta=stheta,
            v=0.0,
            config=RealisticVehicleConfig(
                wheelbase_m=vcfg.wheelbase_m,
                camera_blind_spot_m=vcfg.camera_blind_spot_m,
                min_turn_radius_right_m=vcfg.min_turn_radius_right_m,
                min_turn_radius_left_m=vcfg.min_turn_radius_left_m,
            ),
        )
        worker = PerceptionWorker()
        gate = PedestrianAebGate(AebConfig(enabled=True, horizon_y=float(env.horizon_y), resume_clear_s=1.0))
        dt = 0.04
        saw_stop = False
        resumed = False
        dets: list[DetectedObject] = []
        dets_ts = 0.0
        for step in range(250):  # 10.0s
            t_s = step * dt
            eng.step(dt=dt, ego_x_m=car.x, ego_y_m=car.y, ego_theta=car.theta)
            fpv = env.render_fpv(car.x, car.y, car.theta)
            fpv, _ = eng.render_fpv(fpv, car.x, car.y, car.theta)
            if step % 2 == 0:
                dets = worker.infer_sync(fpv, timestamp_s=t_s)
                dets_ts = t_s
            res = ctrl.process_frame(fpv, dt=dt, draw_overlay=False)
            cmd_spd = 16.0 if not res.track_lost else 0.0
            cmd_wh = res.wheel if not res.track_lost else 50.0
            dec = gate.update(dets, fpv.shape[1], fpv.shape[0], now_s=t_s, gear="D", result_ts_s=dets_ts)
            if dec.state == "YIELD_STOP":
                saw_stop = True
                cmd_spd, cmd_wh = 0.0, 50.0
            elif dec.state == "SLOWING":
                cmd_spd *= dec.speed_scale
            elif saw_stop and dec.state == "CLEAR" and cmd_spd > 0.0:
                resumed = True
                break
            car.update(cmd_wh, cmd_spd, dt)

        child = [e for e in eng.entities if e.id == "ped_child_2"][0]
        print(f"[P10-CHILD] saw_stop={saw_stop} resumed={resumed} child_phase={child.phase} child_d={child.d:.2f} col={eng.last_metrics.collision_count}")
        self.assertTrue(saw_stop, "ped_child_2 must trigger YIELD_STOP")
        self.assertTrue(resumed, "ped_child_2 must finish crossing and allow auto-resume (no deadlock)")
        self.assertEqual(eng.last_metrics.collisions_by_kind["pedestrian"], 0)

        # 3. Awareness-only detections (low conf 0.26 or outside corridor) must NOT trigger braking, and HUD override paints bottom-center box
        gate2 = PedestrianAebGate(AebConfig(horizon_y=202.0, conf_thresh=0.35))
        side_ped = DetectedObject("pedestrian", "person", 0.85, (560, 160, 610, 220), (585.0, 220.0))
        low_conf_ped = DetectedObject("pedestrian", "person", 0.26, (300, 150, 340, 250), (320.0, 250.0))
        d_aware = gate2.update([side_ped, low_conf_ped], 640, 360, now_s=1.0, gear="D")
        self.assertEqual(d_aware.state, "CLEAR")
        self.assertEqual(len(d_aware.detections), 2)
        self.assertFalse(d_aware.detections[0].in_corridor)

        # Verify overlay renders awareness boxes AND replaces stale bottom-center Speed box on YIELD_STOP
        canvas = np.zeros((360, 640, 3), dtype=np.uint8)
        vis_aware = render_pedestrian_overlay(canvas, d_aware, gate2.cfg)
        self.assertGreater(int(vis_aware[160:221, 560:611].sum()), 0, "Side awareness box must be drawn")

        near_ped = DetectedObject("pedestrian", "person", 0.82, (295, 140, 345, 255), (320.0, 255.0))
        gate2.update([near_ped], 640, 360, now_s=1.96, gear="D", result_ts_s=1.96)
        d_stop = gate2.update([near_ped], 640, 360, now_s=2.0, gear="D", result_ts_s=2.0)
        self.assertEqual(d_stop.state, "YIELD_STOP")
        vis_stop = render_pedestrian_overlay(canvas, d_stop, gate2.cfg, override_hud_cmd=(50.0, 0.0))
        # Bottom-center vision_core box region (x=243..396, y=288..338) must be painted over
        self.assertGreater(int(vis_stop[290:336, 245:394].sum()), 0, "Post-AEB HUD card must paint over bottom-center box")

    # ------------------------------------------------------------------
    # P11: Zero Phantom AEB Stops on scenario="clean" (All 3 FPV Themes + Overhead)
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_p11_zero_phantom_aeb_stops_on_clean_all_themes_and_overhead(self) -> None:
        worker = PerceptionWorker()
        self.assertTrue(worker.available)

        for theme in ("pink_realistic", "white_realistic", "dark_realistic"):
            env = RealisticTrackEnvironment(theme=theme, direction="cw")
            vcfg = VisionConfig.for_live_camera(use_calibration=False)
            ctrl = LaneController(vcfg)
            sx, sy, st = env.spawn_pose()
            car = RealisticVehicle(
                x=sx,
                y=sy,
                theta=st,
                v=0.0,
                config=RealisticVehicleConfig(
                    wheelbase_m=vcfg.wheelbase_m,
                    camera_blind_spot_m=vcfg.camera_blind_spot_m,
                    min_turn_radius_right_m=vcfg.min_turn_radius_right_m,
                    min_turn_radius_left_m=vcfg.min_turn_radius_left_m,
                ),
            )
            gate = PedestrianAebGate(AebConfig(enabled=True, horizon_y=float(env.horizon_y)))
            dt = 0.04
            dets: list[DetectedObject] = []
            dets_ts = 0.0
            for step in range(360):  # 14.4s full lap around all curves
                t_s = step * dt
                fpv = env.render_fpv(car.x, car.y, car.theta)
                res = ctrl.process_frame(fpv, dt=dt, draw_overlay=False)
                if step % 3 == 0 or bool(dets):
                    dets = worker.infer_sync(fpv, timestamp_s=t_s)
                    dets_ts = t_s
                dec = gate.update(dets, 640, 360, now_s=t_s, gear="D", result_ts_s=dets_ts)
                self.assertEqual(
                    dec.state,
                    "CLEAR",
                    f"Phantom AEB {dec.state} on clean {theme} at t={t_s:.2f}s: {dec.detections}",
                )
                w = res.wheel if not res.track_lost else 50.0
                sp = 16.0 if not res.track_lost else 0.0
                car.update(w, sp, dt)

        # Overhead Drive clean sweep
        sim = ClosedLoopOverheadSim(direction="cw", gear="D", scenario_id="clean", latency_ms=150)
        cfg = OverheadDriveConfig(
            live_mode=False,
            wheelbase_px=sim.wheelbase_td_px,
            speed_cap=56.0,
            corner_speed_floor=11.0,
            lookahead_px=44.0,
            min_lookahead_px=24.0,
            steering_gain=1.70,
            direction="cw",
            gear="D",
            latency_comp_s=0.15,
        )
        ctrl_oh = OverheadPurePursuitController(cfg)
        ws = sim.last_world_state
        ctrl_oh.start(ws)
        gate_oh = PedestrianAebGate(AebConfig.for_overhead_sim(enabled=True))
        dets_oh: list[DetectedObject] = []
        dets_oh_ts = 0.0
        for step in range(220):
            t_s = sim.sim_time_s
            fpv = sim.render_fpv()
            if step % 3 == 0 or bool(dets_oh):
                dets_oh = worker.infer_sync(fpv, timestamp_s=t_s)
                dets_oh_ts = t_s
            dec = gate_oh.update(dets_oh, 640, 360, now_s=t_s, gear="D", result_ts_s=dets_oh_ts)
            self.assertEqual(dec.state, "CLEAR", f"Phantom AEB {dec.state} on clean Overhead at t={t_s:.2f}s")
            out = ctrl_oh.step(ws, now_s=t_s)
            ws = sim.step(out.wheel_pct, out.speed_pct, dt=1.0 / 22.0)

    # ------------------------------------------------------------------
    # P12: Overhead Close-Mid Stop Distance (<=190px), Clearing & FPV Child Recall
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_p12_overhead_close_stop_clearing_and_fpv_child_recall(self) -> None:
        worker = PerceptionWorker()
        self.assertTrue(worker.available)

        # 1. Verify ped_child_2 (sharp front-facing Playmobil #1) is strongly detected at medium approach (~135px) at s=0.52
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        ad = RealisticSimAdapter(env)
        eng = ScenarioEngine(ad, "pedestrian_crossing")
        child = [e for e in eng.entities if e.id == "ped_child_2"][0]
        eng._entities = [child]
        child.d = 0.0
        child.phase = "crossing"
        child.x_m, child.y_m, child.theta_rad = ad.frenet_to_world(child.s, child.d)
        ex, ey, et = ad.frenet_to_world((child.s - 0.045) % 1.0, 0.0)  # ~135px approach
        base = env.render_fpv(ex, ey, et)
        pf, vis = eng.render_fpv(base, ex, ey, et)
        dets_child = worker.infer_sync(pf, timestamp_s=0.0)
        best_child_conf = max((d.confidence for d in dets_child if d.kind == "pedestrian"), default=0.0)
        print(f"[P12-CHILD] dist={vis[0].distance_px:.0f}px conf={best_child_conf:.2f}")
        self.assertGreaterEqual(best_child_conf, 0.50, f"Expected ped_child_2 conf >= 0.50 at ~135px, got {best_child_conf:.2f}")

        # 2. Overhead Drive pedestrian_crossing: stops at realistic close-mid distance (<=190px), clears & resumes
        sim = ClosedLoopOverheadSim(direction="cw", gear="D", scenario_id="pedestrian_crossing", latency_ms=150)
        cfg = OverheadDriveConfig(
            live_mode=False,
            wheelbase_px=sim.wheelbase_td_px,
            speed_cap=56.0,
            corner_speed_floor=11.0,
            lookahead_px=44.0,
            min_lookahead_px=24.0,
            steering_gain=1.70,
            direction="cw",
            gear="D",
            latency_comp_s=0.15,
        )
        ctrl = OverheadPurePursuitController(cfg)
        ws = sim.last_world_state
        ctrl.start(ws)
        gate = PedestrianAebGate(AebConfig.for_overhead_sim(enabled=True))
        dt = 1.0 / 22.0
        first_stop_dist_px: float | None = None
        resumed = False
        dets_oh: list[DetectedObject] = []
        dets_oh_ts = 0.0

        for step in range(240):
            t_s = sim.sim_time_s
            fpv = sim.render_fpv()
            if (gate.state != "YIELD_STOP" and (gate.state == "SLOWING" or bool(dets_oh))) or (step % 2 == 0):
                dets_oh = worker.infer_sync(fpv, timestamp_s=t_s)
                dets_oh_ts = t_s
            dec = gate.update(dets_oh, 640, 360, now_s=t_s, gear="D", result_ts_s=dets_oh_ts)
            out = ctrl.step(ws, now_s=t_s)
            aw, asp = out.wheel_pct, out.speed_pct
            if dec.state == "YIELD_STOP":
                if first_stop_dist_px is None and sim.scenario_engine.last_metrics.nearest_pedestrian_dist_px is not None:
                    first_stop_dist_px = float(sim.scenario_engine.last_metrics.nearest_pedestrian_dist_px)
                aw, asp = 50.0, 0.0
            elif dec.state == "SLOWING":
                asp *= dec.speed_scale
            elif first_stop_dist_px is not None and dec.state == "CLEAR" and asp > 0.0:
                resumed = True
                break
            ws = sim.step(aw, asp, dt=dt)

        print(f"[P12-OH] first_stop_px={first_stop_dist_px} resumed={resumed} col={sim.scenario_engine.last_metrics.collision_count}")
        self.assertIsNotNone(first_stop_dist_px, "Overhead Drive must trigger YIELD_STOP")
        self.assertLessEqual(first_stop_dist_px, 190.0, f"Overhead Drive stopped too early at {first_stop_dist_px:.0f}px (expected <=190px)")
        self.assertTrue(resumed, "Overhead Drive must auto-resume after pedestrian clears")
        self.assertEqual(sim.scenario_engine.last_metrics.collisions_by_kind["pedestrian"], 0)


if __name__ == "__main__":
    unittest.main()
