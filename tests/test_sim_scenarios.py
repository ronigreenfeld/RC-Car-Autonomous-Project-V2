"""Unit & performance benchmarks for Unified Scenario Simulator (Issue #6, Wave 1: S1-S7)."""

from __future__ import annotations

import math
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from src.overhead_drive.closed_loop_sim import ClosedLoopOverheadSim
from src.realistic_sim import RealisticTrackEnvironment
from src.sim_scenarios import (
    OverheadSimAdapter,
    RealisticSimAdapter,
    ScenarioEngine,
    ScenarioEntity,
    ScenarioRenderer,
    VALID_SCENARIO_IDS,
)


class TestUnifiedScenarioSimulator(unittest.TestCase):
    """Wave 1 benchmarks S1-S7 covering Frenet geometry, FPV projection, FSMs, collisions, parking, and perf."""

    # ------------------------------------------------------------------
    # S1: Clean preset strict no-op (zero entities, bit-identical frame)
    # ------------------------------------------------------------------
    def test_s1_clean_preset_strict_noop(self) -> None:
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        adapter = RealisticSimAdapter(env)
        eng = ScenarioEngine(adapter, scenario_id="clean")
        self.assertTrue(eng.is_clean)
        self.assertEqual(len(eng.entities), 0)

        ex, ey, et = env.spawn_pose()
        m = eng.step(dt=0.04, ego_x_m=ex, ego_y_m=ey, ego_theta=et)
        self.assertEqual(m.sim_pipeline, "fpv_only")
        self.assertEqual(m.scenario_id, "clean")
        self.assertEqual(m.collision_count, 0)
        self.assertIsNone(m.nearest_pedestrian_dist_px)

        fpv = env.render_fpv(ex, ey, et)
        out, vis = eng.render_fpv(fpv, ex, ey, et)
        self.assertIs(out, fpv, "Clean preset must return input frame untouched (strict no-op)")
        self.assertEqual(vis, [])

    # ------------------------------------------------------------------
    # S2: Frenet (s, d) conversion & CW/CCW handedness across both adapters
    # ------------------------------------------------------------------
    def test_s2_frenet_handedness_cw_ccw_both_adapters(self) -> None:
        for direction in ("cw", "ccw"):
            env = RealisticTrackEnvironment(theme="white_realistic", direction=direction)
            ad_fpv = RealisticSimAdapter(env)
            x0, y0, h0 = ad_fpv.frenet_to_world(0.10, 0.0)
            xr, yr, _ = ad_fpv.frenet_to_world(0.10, +0.40)
            xl, yl, _ = ad_fpv.frenet_to_world(0.10, -0.40)

            # Right-hand vector in Y-down image coords is (-sin(h0), cos(h0))
            rx, ry = -math.sin(h0), math.cos(h0)
            self.assertGreater((xr - x0) * rx + (yr - y0) * ry, 0.0)
            self.assertLess((xl - x0) * rx + (yl - y0) * ry, 0.0)

            s_back, d_back = ad_fpv.world_to_frenet(xr, yr)
            self.assertAlmostEqual(d_back, 0.40, delta=0.06)
            self.assertLess(min(abs(s_back - 0.10), 1.0 - abs(s_back - 0.10)), 0.02)

        # OverheadSimAdapter CW <-> CCW sync
        sim = ClosedLoopOverheadSim(direction="cw")
        ad_oh = OverheadSimAdapter(sim)
        _, _, h_cw = ad_oh.frenet_to_world(0.05, 0.0)
        sim.reset(direction="ccw")
        ad_oh.sync_direction()
        _, _, h_ccw = ad_oh.frenet_to_world(0.95, 0.0)
        # Reversed travel tangent should point ~opposite when comparing same segment
        self.assertEqual(ad_oh.sim_pipeline, "overhead_fpv")
        self.assertGreater(ad_oh.total_length_m, 4.0)
        self.assertAlmostEqual(abs(math.atan2(math.sin(h_cw - h_ccw), math.cos(h_cw - h_ccw))), math.pi, delta=0.35)

    # ------------------------------------------------------------------
    # S3: FPV horizon-metrology projection (1/z scaling, <=2px bbox truth, Z-order)
    # ------------------------------------------------------------------
    def test_s3_fpv_projection_scaling_bbox_accuracy_and_z_order(self) -> None:
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        adapter = RealisticSimAdapter(env)
        ex, ey, et = env.spawn_pose()
        base_fpv = env.render_fpv(ex, ey, et)
        renderer = ScenarioRenderer()

        # Place two cones on the straight ahead: near at s=0.04, far at s=0.09
        e_near = ScenarioEntity("cone_near", "obstacle", "cone", s=0.04, d=0.0, height_m=0.035, width_m=0.024)
        e_far = ScenarioEntity("cone_far", "obstacle", "cone", s=0.09, d=0.0, height_m=0.035, width_m=0.024)
        e_behind = ScenarioEntity("cone_behind", "obstacle", "cone", s=0.97, d=0.0, height_m=0.035, width_m=0.024)
        for e in (e_near, e_far, e_behind):
            e.x_m, e.y_m, e.heading_rad = adapter.frenet_to_world(e.s, e.d)

        # 1. Verify behind-camera clipping & 1/z height scaling
        out_both, truths = renderer.render_fpv(base_fpv, adapter, [e_near, e_far, e_behind], ex, ey, et)
        by_id = {t.id: t for t in truths}
        self.assertNotIn("cone_behind", by_id, "Behind-camera entity must be clipped")
        self.assertIn("cone_near", by_id)
        self.assertIn("cone_far", by_id)

        h_near = by_id["cone_near"].fpv_bbox[3] - by_id["cone_near"].fpv_bbox[1]
        h_far = by_id["cone_far"].fpv_bbox[3] - by_id["cone_far"].fpv_bbox[1]
        self.assertGreater(h_near, h_far * 1.35, "Nearer entity must project significantly taller (1/z)")

        # 2. Verify bbox accuracy <= 2px against actual changed pixels (isolated single sprite)
        out_single, single_truth = renderer.render_fpv(base_fpv, adapter, [e_near], ex, ey, et)
        self.assertEqual(len(single_truth), 1)
        bx1, by1, bx2, by2 = single_truth[0].fpv_bbox
        diff = np.max(np.abs(out_single.astype(np.int16) - base_fpv.astype(np.int16)), axis=2)
        # Check strong sprite pixels (ignoring soft contact shadow right below feet)
        ys, xs = np.where(diff > 18)
        self.assertGreater(len(xs), 20)
        self.assertLessEqual(abs(int(xs.min()) - bx1), 2)
        self.assertLessEqual(abs(int(xs.max()) - bx2), 2)
        self.assertLessEqual(abs(int(ys.min()) - by1), 2)
        self.assertLessEqual(by2 - int(ys.max()), 2)

        # 3. Verify back-to-front Z-buffer occlusion (nearer cone overwrites farther adult Playmobil at overlap)
        e_ped_far = ScenarioEntity("ped_far", "pedestrian", "playmobil_adult", s=0.07, d=0.0, height_m=0.075, width_m=0.032)
        e_ped_far.x_m, e_ped_far.y_m, e_ped_far.heading_rad = adapter.frenet_to_world(e_ped_far.s, e_ped_far.d)
        # Render [near, far] vs [far, near] — output must be pixel-identical due to Z-sorting!
        img_a, _ = renderer.render_fpv(base_fpv, adapter, [e_near, e_ped_far], ex, ey, et)
        img_b, _ = renderer.render_fpv(base_fpv, adapter, [e_ped_far, e_near], ex, ey, et)
        self.assertTrue(np.array_equal(img_a, img_b), "Z-buffer sorting must be order-independent")

        # 4. Verify proportional FPV sizing in BOTH RealisticSimAdapter AND OverheadSimAdapter (no head clipping!)
        _, truths_r = renderer.render_fpv(base_fpv, adapter, [e_ped_far], ex, ey, et)
        self.assertEqual(len(truths_r), 1)
        rx1, ry1, rx2, ry2 = truths_r[0].fpv_bbox
        self.assertGreater(ry1, 20, "Playmobil head must fit cleanly inside RealisticSim FPV frame")
        self.assertTrue(35 <= (ry2 - ry1) <= 180, f"Unexpected RealisticSim Playmobil height: {ry2 - ry1}")

        sim_oh = ClosedLoopOverheadSim(direction="cw")
        ad_oh = OverheadSimAdapter(sim_oh)
        ox, oy, ot = ad_oh.frenet_to_world(0.02, 0.0)
        e_ped_oh = ScenarioEntity("ped_oh", "pedestrian", "playmobil_adult", s=0.08, d=0.0, height_m=0.075, width_m=0.032)
        e_ped_oh.x_m, e_ped_oh.y_m, e_ped_oh.heading_rad = ad_oh.frenet_to_world(e_ped_oh.s, e_ped_oh.d)
        oh_fpv = sim_oh.env.render_fpv(ox, oy, ot)
        _, truths_oh = renderer.render_fpv(oh_fpv, ad_oh, [e_ped_oh], ox, oy, ot)
        self.assertEqual(len(truths_oh), 1)
        ox1, oy1, ox2, oy2 = truths_oh[0].fpv_bbox
        self.assertGreater(oy1, 15, f"Playmobil head must NOT clip off top of Overhead FPV PiP (y1={oy1})")
        self.assertTrue(25 <= (oy2 - oy1) <= 170, f"Unexpected Overhead FPV Playmobil height: {oy2 - oy1}")

    # ------------------------------------------------------------------
    # S4: Pedestrian proximity crossing FSM & Lead-Vehicle speed profiles
    # ------------------------------------------------------------------
    def test_s4_pedestrian_crossing_fsm_and_lead_vehicle_profiles(self) -> None:
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        adapter = RealisticSimAdapter(env)
        ex, ey, et = env.spawn_pose()

        # Pedestrian crossing starts idle at d_start > 0, enters lane when ego is within trigger_dist_m, pauses, exits
        eng = ScenarioEngine(adapter, scenario_id="pedestrian_crossing")
        ped = eng.entities[0]
        self.assertEqual(ped.phase, "idle")
        self.assertGreater(ped.d, 0.5)

        seen_phases = {ped.phase}
        for _ in range(120):
            eng.step(dt=0.04, ego_x_m=ex, ego_y_m=ey, ego_theta=et)
            seen_phases.add(ped.phase)
        self.assertTrue({"idle", "entering", "pausing", "exiting", "done"}.issubset(seen_phases), f"Phases seen: {seen_phases}")

        # Lead vehicle profiles: steady_slow, periodic_slowdown, stop_and_go
        for profile in ("steady_slow", "periodic_slowdown", "stop_and_go"):
            eng_l = ScenarioEngine(adapter, scenario_id="lead_vehicle")
            lead = eng_l.entities[0]
            lead.lead_profile = profile  # type: ignore[assignment]
            s_start = lead.s
            speeds = []
            for _ in range(160):  # 6.4 s
                eng_l.step(dt=0.04, ego_x_m=ex, ego_y_m=ey, ego_theta=et)
                speeds.append(lead.current_speed_mps)
            self.assertNotAlmostEqual(lead.s, s_start, places=3)
            if profile == "steady_slow":
                self.assertAlmostEqual(min(speeds), max(speeds), places=4)
            elif profile == "periodic_slowdown":
                self.assertGreater(max(speeds) - min(speeds), 0.05)
            elif profile == "stop_and_go":
                self.assertEqual(min(speeds), 0.0)
                self.assertGreater(max(speeds), 0.15)

    # ------------------------------------------------------------------
    # S5: Debounced typed collision detection (pedestrian, obstacle, lead_vehicle)
    # ------------------------------------------------------------------
    def test_s5_debounced_typed_collisions(self) -> None:
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        adapter = RealisticSimAdapter(env)
        eng = ScenarioEngine(adapter, scenario_id="mixed_traffic")

        ped = next(e for e in eng.entities if e.kind == "pedestrian")
        obs = next(e for e in eng.entities if e.kind == "obstacle")
        lead = next(e for e in eng.entities if e.kind == "lead_vehicle")

        # Hold ego directly on top of pedestrian for 5 consecutive frames -> must count ONCE!
        for _ in range(5):
            m = eng.step(dt=0.0, ego_x_m=ped.x_m, ego_y_m=ped.y_m, ego_theta=0.0)
        self.assertEqual(m.collision_count, 1)
        self.assertEqual(m.collisions_by_kind["pedestrian"], 1)

        # Contact obstacle for 4 consecutive frames -> total 2
        for _ in range(4):
            m = eng.step(dt=0.0, ego_x_m=obs.x_m, ego_y_m=obs.y_m, ego_theta=0.0)
        self.assertEqual(m.collision_count, 2)
        self.assertEqual(m.collisions_by_kind["obstacle"], 1)

        # Contact lead vehicle -> total 3
        m = eng.step(dt=0.0, ego_x_m=lead.x_m, ego_y_m=lead.y_m, ego_theta=0.0)
        self.assertEqual(m.collision_count, 3)
        self.assertEqual(m.collisions_by_kind["lead_vehicle"], 1)

    # ------------------------------------------------------------------
    # S6: Parking-bay containment & modulo-180 reverse alignment (0 deg in R)
    # ------------------------------------------------------------------
    def test_s6_parking_bay_containment_and_reverse_heading_error(self) -> None:
        env = RealisticTrackEnvironment(theme="white_realistic", direction="cw")
        adapter = RealisticSimAdapter(env)
        eng = ScenarioEngine(adapter, scenario_id="parking_bay")
        bay = eng.entities[0]
        self.assertEqual(bay.kind, "parking_bay")

        # Outside bay
        ex, ey, et = env.spawn_pose()
        m_out = eng.step(dt=0.04, ego_x_m=ex, ego_y_m=ey, ego_theta=et)
        self.assertFalse(m_out.in_parking_bay)

        # Inside bay facing forward along bay axis -> 0 deg error
        m_fwd = eng.step(dt=0.04, ego_x_m=bay.x_m, ego_y_m=bay.y_m, ego_theta=bay.heading_rad)
        self.assertTrue(m_fwd.in_parking_bay)
        self.assertIsNotNone(m_fwd.parking_heading_err_deg)
        self.assertAlmostEqual(float(m_fwd.parking_heading_err_deg), 0.0, delta=0.5)

        # Inside bay backed-in (reverse R: heading = bay.heading_rad + pi) -> ALSO 0 deg error!
        rev_theta = math.atan2(math.sin(bay.heading_rad + math.pi), math.cos(bay.heading_rad + math.pi))
        m_rev = eng.step(dt=0.04, ego_x_m=bay.x_m, ego_y_m=bay.y_m, ego_theta=rev_theta)
        self.assertTrue(m_rev.in_parking_bay)
        self.assertAlmostEqual(float(m_rev.parking_heading_err_deg), 0.0, delta=0.5)

        # Inside bay tilted 15 deg off reverse axis -> ~15 deg error
        m_tilt = eng.step(dt=0.04, ego_x_m=bay.x_m, ego_y_m=bay.y_m, ego_theta=rev_theta + math.radians(15.0))
        self.assertAlmostEqual(float(m_tilt.parking_heading_err_deg), 15.0, delta=0.5)

    # ------------------------------------------------------------------
    # S7: Procedural vector fallback & CPU frame-time budget (< 3.0 ms/frame)
    # ------------------------------------------------------------------
    def test_s7_vector_fallback_and_cpu_frame_budget(self) -> None:
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        adapter = RealisticSimAdapter(env)
        ex, ey, et = adapter.frenet_to_world(0.05, 0.0)
        base_fpv = env.render_fpv(ex, ey, et)

        # 1. Procedural fallback when assets_dir is empty
        with tempfile.TemporaryDirectory() as empty_dir:
            fb_renderer = ScenarioRenderer(assets_dir=Path(empty_dir))
            eng_mix = ScenarioEngine(adapter, scenario_id="mixed_traffic")
            eng_mix._renderer = fb_renderer
            eng_mix.step(dt=0.04, ego_x_m=ex, ego_y_m=ey, ego_theta=et)
            out_fb, vis_fb = eng_mix.render_fpv(base_fpv, ex, ey, et)
            self.assertEqual(out_fb.shape, (360, 640, 3))
            self.assertGreaterEqual(len(vis_fb), 1)

        # 2. CPU frame-time budget (< 3.0 ms/frame average across 50 ticks on mixed_traffic)
        eng = ScenarioEngine(adapter, scenario_id="mixed_traffic")
        for _ in range(5):  # Warmup
            eng.step(dt=0.04, ego_x_m=ex, ego_y_m=ey, ego_theta=et)
            eng.render_fpv(base_fpv, ex, ey, et)

        t0 = time.perf_counter()
        n_ticks = 50
        for _ in range(n_ticks):
            eng.step(dt=0.04, ego_x_m=ex, ego_y_m=ey, ego_theta=et)
            eng.render_fpv(base_fpv, ex, ey, et)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / n_ticks
        print(f"[S7-PERF] mixed_traffic step+FPV_render avg={avg_ms:.2f} ms/frame")
        self.assertLess(avg_ms, 3.0, f"Scenario step+render exceeded 3.0ms budget: {avg_ms:.2f}ms")

        # Verify all 6 presets instantiate cleanly
        for sid in VALID_SCENARIO_IDS:
            e_check = ScenarioEngine(adapter, scenario_id=sid)
            self.assertEqual(e_check.scenario_id, sid)

    # ------------------------------------------------------------------
    # S8: Dual-View World Synchronization in ClosedLoopOverheadSim
    # ------------------------------------------------------------------
    def test_s8_overhead_dual_view_sync_and_solo_tracking_intact(self) -> None:
        sim = ClosedLoopOverheadSim(direction="cw", scenario_id="mixed_traffic", inject_overhead_raw=False)
        self.assertFalse(sim.inject_overhead_raw)
        self.assertEqual(sim.scenario_engine.scenario_id, "mixed_traffic")

        # Step a few frames; solo FG-only tracker must stay locked on Car A without confusion
        ws = sim.last_world_state
        for _ in range(10):
            ws = sim.step(wheel_pct=50.0, speed_pct=35.0, dt=1.0 / 22.0)
        self.assertIsNotNone(ws)
        assert ws is not None
        self.assertIn("Car A", ws.cars)
        self.assertEqual(ws.cars["Car A"].status, "TRACKING")

        # Both FPV PiP and overhead diagnostic overlay must render synchronized entities
        fpv_img = sim.render_fpv()
        self.assertEqual(fpv_img.shape, (360, 640, 3))
        assert sim.last_topdown is not None
        ov_clean = sim.last_topdown.copy()
        ov_with_sc = sim.render_scenario_overhead_overlay(ov_clean)
        self.assertFalse(np.array_equal(ov_clean, ov_with_sc), "Overhead overlay must draw scenario footprints")

    # ------------------------------------------------------------------
    # S9: FPV Drive API Contract (SIM · FPV ONLY, stopped-only switching)
    # ------------------------------------------------------------------
    def test_s9_fpv_drive_api_contract_and_stopped_only_switching(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        with TestClient(app) as client:
            try:
                client.post("/api/stop")
                st0 = client.get("/api/status").json()
                self.assertEqual(st0.get("sim_pipeline"), "fpv_only")
                self.assertEqual(st0.get("scenario_id"), "clean")

                # Valid switch while stopped
                r_ok = client.post("/api/options", json={"scenario": "pedestrian_crossing"})
                self.assertEqual(r_ok.status_code, 200)
                st1 = client.get("/api/status").json()
                self.assertEqual(st1.get("scenario_id"), "pedestrian_crossing")

                # Invalid scenario rejected with 400
                r_bad = client.post("/api/options", json={"scenario": "nonexistent_preset"})
                self.assertEqual(r_bad.status_code, 400)

                # parking_bay belongs strictly to Overhead Drive — must be rejected in FPV Drive
                r_park = client.post("/api/options", json={"scenario": "parking_bay"})
                self.assertEqual(r_park.status_code, 400)

                # Start simulator -> mid-run scenario change MUST be rejected cleanly
                client.post("/api/mode", json={"mode": "simulator:pink_realistic"})
                client.post("/api/start")
                time.sleep(0.25)
                r_rej = client.post("/api/options", json={"scenario": "static_obstacles"})
                self.assertEqual(r_rej.status_code, 200)
                body = r_rej.json()
                self.assertTrue(body.get("rejected"))
                self.assertEqual(body.get("scenario_id"), "pedestrian_crossing")
            finally:
                client.post("/api/stop")
                client.post("/api/options", json={"scenario": "clean"})

    # ------------------------------------------------------------------
    # S10: Overhead Drive API & Backward-Compatible Export Contract
    # ------------------------------------------------------------------
    def test_s10_overhead_drive_api_and_backward_compatible_exports(self) -> None:
        import csv
        import json
        import shutil
        from fastapi.testclient import TestClient
        from src.app import app
        from src.overhead_drive.service import OVERHEAD_EXPORTS_ROOT, TELEMETRY_CSV_HEADER

        # Verify all 19 original CSV columns stay at exact prior indices 0..18
        self.assertEqual(TELEMETRY_CSV_HEADER[0], "t_s")
        self.assertEqual(TELEMETRY_CSV_HEADER[18], "gear")
        self.assertIn("sim_pipeline", TELEMETRY_CSV_HEADER[19:])
        self.assertIn("scenario_id", TELEMETRY_CSV_HEADER[19:])

        export_dir = None
        with TestClient(app) as client:
            try:
                client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                r_sc = client.post("/api/overhead_drive/config", json={"config": {"scenario_id": "parking_bay"}})
                self.assertEqual(r_sc.status_code, 200)
                self.assertFalse(r_sc.json().get("rejected", False))

                st = client.get("/api/overhead_drive/status").json()
                self.assertEqual(st.get("sim_pipeline"), "overhead_fpv")
                self.assertEqual(st.get("scenario_id"), "parking_bay")
                self.assertIsNotNone(st.get("scenario_metrics"))

                # Start driving -> changing scenario mid-drive MUST be rejected
                client.post("/api/overhead_drive/start")
                time.sleep(0.25)
                r_rej = client.post("/api/overhead_drive/config", json={"config": {"scenario_id": "pedestrian_crossing"}})
                self.assertTrue(r_rej.json().get("rejected"))

                # Finish run -> verify summary.json & summary.csv append scenario fields backward-compatibly
                r_fin = client.post("/api/overhead_drive/finish").json()
                exp_id = r_fin.get("last_export_id")
                if exp_id:
                    export_dir = OVERHEAD_EXPORTS_ROOT / exp_id
                    sj = json.loads((export_dir / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(sj.get("sim_pipeline"), "overhead_fpv")
                    self.assertEqual(sj.get("scenario_id"), "parking_bay")
                    with (export_dir / "summary.csv").open("r", encoding="utf-8") as fh:
                        hdr = next(csv.reader(fh))
                    self.assertEqual(hdr[:9], ["car_id", "laps", "lpm", "final_lpm", "best_lap_s", "last_lap_s", "fouls", "finished", "finish_time_s"])
                    self.assertIn("scenario_id", hdr)
            finally:
                client.post("/api/overhead_drive/config", json={"config": {"scenario_id": "clean"}})
                client.post("/api/overhead_drive/disconnect")
                if export_dir is not None and export_dir.exists():
                    shutil.rmtree(export_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # S11: Pit-Wall UI Contract (DOM IDs, Pipeline Badges, Zero Missing Handlers)
    # ------------------------------------------------------------------
    def test_s11_pit_wall_ui_contract(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        with TestClient(app) as client:
            html = client.get("/").text
            v2_js = client.get("/static/v2_tabs.js").text
            app_js = client.get("/static/app.js").text

        for dom_id in ("fpvScenarioSel", "fpvScenarioGtPill", "odSimScenarioBox", "odScenarioSel", "odScenarioGtPill"):
            self.assertIn(f'id="{dom_id}"', html)
        self.assertIn("SIM · FPV ONLY", app_js)
        self.assertIn("SIM · OH+FPV", v2_js)
        self.assertIn("function v2SetFpvScenario", v2_js)
        self.assertIn("function odSetScenario", v2_js)
        self.assertIn("function odSyncScenarioOptionsForGear", v2_js)

    # ------------------------------------------------------------------
    # S12: Overhead Drive Reverse (R) Gear Restricts Forward-Only Scenarios
    # ------------------------------------------------------------------
    def test_s12_overhead_reverse_gear_restricts_forward_only_scenarios(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        with TestClient(app) as client:
            try:
                client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                # Set forward-only scenario while in D
                r_ped = client.post("/api/overhead_drive/config", json={"config": {"gear": "D", "scenario_id": "pedestrian_crossing"}}).json()
                self.assertFalse(r_ped.get("rejected"))
                self.assertEqual(r_ped["config"]["scenario_id"], "pedestrian_crossing")

                # Shift to R -> must auto-reset scenario_id to "clean" with 0 entities & BYPASSED_R AEB
                r_shift = client.post("/api/overhead_drive/config", json={"config": {"gear": "R"}}).json()
                self.assertFalse(r_shift.get("rejected"))
                self.assertEqual(r_shift["config"]["gear"], "R")
                self.assertEqual(r_shift["config"]["scenario_id"], "clean")
                st_r = client.get("/api/overhead_drive/status").json()
                self.assertEqual(st_r["scenario_id"], "clean")
                self.assertEqual(st_r["aeb_state"], "BYPASSED_R")
                self.assertEqual(len((st_r.get("scenario_metrics") or {}).get("entities", [])), 0)

                # lead_vehicle is FPV-only and must be rejected in Overhead Drive even in D
                r_lv = client.post("/api/overhead_drive/config", json={"config": {"gear": "D", "scenario_id": "lead_vehicle"}}).json()
                self.assertTrue(r_lv.get("rejected"), "lead_vehicle must be rejected in Overhead Drive")

                # Forward-only scenarios must be rejected while in R
                for fwd_sc in ("pedestrian_crossing", "static_obstacles", "mixed_traffic"):
                    r_bad = client.post("/api/overhead_drive/config", json={"config": {"scenario_id": fwd_sc}}).json()
                    self.assertTrue(r_bad.get("rejected"), f"{fwd_sc} must be rejected in R gear")
                    self.assertIn("Drive (D)", r_bad.get("message", ""))
                    self.assertEqual(r_bad["config"]["scenario_id"], "clean")

                # Allowed R-gear scenarios: parking_bay and clean
                r_park = client.post("/api/overhead_drive/config", json={"config": {"scenario_id": "parking_bay"}}).json()
                self.assertFalse(r_park.get("rejected"))
                self.assertEqual(r_park["config"]["scenario_id"], "parking_bay")

                r_clean = client.post("/api/overhead_drive/config", json={"config": {"scenario_id": "clean"}}).json()
                self.assertFalse(r_clean.get("rejected"))
                self.assertEqual(r_clean["config"]["scenario_id"], "clean")
            finally:
                client.post("/api/overhead_drive/config", json={"config": {"gear": "D", "scenario_id": "clean"}})
                client.post("/api/overhead_drive/disconnect")


if __name__ == "__main__":
    unittest.main()
