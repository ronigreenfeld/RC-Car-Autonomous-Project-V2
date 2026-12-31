"""Unit & closed-loop benchmark tests for Issue #8 Obstacle Detection & Adaptive Overtaking (O1-O12)."""

from __future__ import annotations

import time
import unittest

import cv2
import numpy as np

from src.overhead_drive.closed_loop_sim import ClosedLoopOverheadSim
from src.overhead_drive.controller import OverheadPurePursuitController
from src.overhead_drive.types import OverheadDriveConfig
from src.perception import (
    DEFAULT_ONNX_MODEL_PATH,
    DetectedObject,
    HybridObstacleDetector,
    ObstacleDetectorConfig,
    YoloSegOnnxDetector,
)
from src.planning import (
    AdaptiveOvertakePlanner,
    OvertakeConfig,
    render_obstacle_overtake_overlay,
)
from src.realistic_sim import RealisticTrackEnvironment, RealisticVehicle, RealisticVehicleConfig
from src.sim_scenarios import RealisticSimAdapter, ScenarioEngine
from src.vision_core import LaneController, VisionConfig


_ONNX_SKIP_MSG = "Requires models/yolo11n-seg-480.onnx (run python -m src.perception.export_model)"


class TestObstacleDetectionAndOvertaking(unittest.TestCase):
    """Wave 1 verification gate (O1-O6): zero ground-truth cheating, <3ms/frame, dual-side & zero-phantom."""

    # ------------------------------------------------------------------
    # O1: HybridObstacleDetector across all 4 surfaces, <3ms/frame, dual-side clearance & large-blob robust Lab
    # ------------------------------------------------------------------
    def test_o1_hybrid_detector_four_surfaces_speed_clearance_and_robust_lab(self) -> None:
        det_fpv = HybridObstacleDetector(ObstacleDetectorConfig())
        times_ms: list[float] = []

        # 1. All 3 FPV Drive themes: right-side cone_1 (s=0.10, d=+0.26) & left-side block_1 (s=0.28, d=-0.24)
        for theme in ("pink_realistic", "white_realistic", "dark_realistic"):
            env = RealisticTrackEnvironment(theme=theme, direction="cw")
            ad = RealisticSimAdapter(env)
            eng = ScenarioEngine(ad, "static_obstacles")

            # Right-side orange cone (s=0.10)
            ex, ey, et = ad.frenet_to_world(0.062, 0.0)
            eng.step(0.04, ex, ey, et)
            pf_r, _ = eng.render_fpv(env.render_fpv(ex, ey, et), ex, ey, et)
            obs_r = det_fpv.detect(pf_r)
            times_ms.append(det_fpv.last_detect_ms)
            self.assertGreaterEqual(len(obs_r), 1, f"Missed right cone on {theme}")
            self.assertEqual(obs_r[0].lateral_zone, "right", f"Expected OBS R on {theme}, got {obs_r[0]}")
            self.assertGreater(obs_r[0].left_clearance_frac, obs_r[0].right_clearance_frac)

            # Left-side yellow/lime block (s=0.28)
            ex2, ey2, et2 = ad.frenet_to_world(0.242, 0.0)
            eng.step(0.04, ex2, ey2, et2)
            pf_l, _ = eng.render_fpv(env.render_fpv(ex2, ey2, et2), ex2, ey2, et2)
            obs_l = det_fpv.detect(pf_l)
            times_ms.append(det_fpv.last_detect_ms)
            self.assertGreaterEqual(len(obs_l), 1, f"Missed left block on {theme}")
            self.assertEqual(obs_l[0].lateral_zone, "left", f"Expected OBS L on {theme}, got {obs_l[0]}")
            self.assertGreater(obs_l[0].right_clearance_frac, obs_l[0].left_clearance_frac)

        # 2. Overhead Drive white-black mat (horizon_y=115)
        sim = ClosedLoopOverheadSim(direction="cw", gear="D", scenario_id="static_obstacles")
        det_oh = HybridObstacleDetector(ObstacleDetectorConfig.for_overhead_sim())
        ex, ey, et = sim._scenario_adapter.frenet_to_world(0.072, 0.0)
        sim.car.x, sim.car.y, sim.car.theta = ex, ey, et
        fpv_oh = sim.render_fpv()
        obs_oh = det_oh.detect(fpv_oh)
        times_ms.append(det_oh.last_detect_ms)
        self.assertGreaterEqual(len(obs_oh), 1, "Missed cone on Overhead Drive mat")
        self.assertGreater(obs_oh[0].left_clearance_frac, obs_oh[0].right_clearance_frac)

        # 3. Robust Lab road-median sampling ignores a large foreground blob covering ~22% of the corridor
        env_w = RealisticTrackEnvironment(theme="white_realistic", direction="cw")
        sx, sy, st = env_w.spawn_pose()
        frame_big = env_w.render_fpv(sx, sy, st).copy()
        # Paint a large blue foreign box (110x70) inside the right-center corridor (BGR = 210, 90, 20)
        cv2.rectangle(frame_big, (315, 255), (425, 325), (210, 90, 20), -1)
        obs_big = det_fpv.detect(frame_big)
        times_ms.append(det_fpv.last_detect_ms)
        self.assertGreaterEqual(len(obs_big), 1, "Color-agnostic Lab detector must detect large blue foreign box")

        # 4. CPU budget check (< 3.0 ms/frame average)
        # Warm run over 20 frames for stable average
        t0 = time.perf_counter()
        for _ in range(20):
            det_fpv.detect(pf_r)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0
        print(f"[O1-PERF] HybridObstacleDetector avg={avg_ms:.2f} ms/frame (budget < 3.0 ms)")
        self.assertLess(avg_ms, 3.0, f"HybridObstacleDetector too slow: {avg_ms:.2f} ms/frame")

    # ------------------------------------------------------------------
    # O2: Strict Pedestrian Exclusion (including orange #1 shirt ped_child_2)
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_o2_strict_pedestrian_exclusion_including_orange_child(self) -> None:
        yolo = YoloSegOnnxDetector(DEFAULT_ONNX_MODEL_PATH, conf_thresh=0.22)
        self.assertTrue(yolo.available)
        obs_det = HybridObstacleDetector(ObstacleDetectorConfig())

        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        ad = RealisticSimAdapter(env)
        eng = ScenarioEngine(ad, "pedestrian_crossing")
        child = [e for e in eng.entities if e.id == "ped_child_2"][0]
        eng._entities = [child]
        child.d = 0.0
        child.phase = "crossing"
        child.x_m, child.y_m, child.theta_rad = ad.frenet_to_world(child.s, child.d)
        ex, ey, et = ad.frenet_to_world((child.s - 0.035) % 1.0, 0.0)
        pf, _ = eng.render_fpv(env.render_fpv(ex, ey, et), ex, ey, et)

        yolo_dets = yolo.detect(pf, include_obstacles=True)
        peds = [d for d in yolo_dets if d.kind == "pedestrian"]
        self.assertGreaterEqual(len(peds), 1, "YOLO must detect orange-shirt ped_child_2 as person")

        obs = obs_det.detect(pf, yolo_detections=yolo_dets)
        self.assertEqual(len(obs), 0, f"Playmobil pedestrian leaked into obstacle detector: {obs}")

    # ------------------------------------------------------------------
    # O3: AdaptiveOvertakePlanner FSM (2-tick confirm, LEFT/RIGHT/tie/BLOCKED/BYPASSED_R & zero residual on reset/R)
    # ------------------------------------------------------------------
    def test_o3_planner_fsm_dual_side_blocked_reverse_and_zero_residual(self) -> None:
        planner = AdaptiveOvertakePlanner(OvertakeConfig(entry_confirm_ticks=2))

        obs_right = DetectedObject(
            kind="obstacle",
            label="obstacle",
            confidence=0.80,
            bbox=(340, 220, 390, 270),
            mask_bottom_xy=(365.0, 270.0),
            in_corridor=True,
            corridor_depth_norm=0.43,
            source="road_anomaly",
            lateral_zone="right",
            left_clearance_frac=0.58,
            right_clearance_frac=0.18,
        )
        # 1. Single-frame flicker stays LANE_KEEP
        d1 = planner.update([obs_right], now_s=0.04, gear="D", is_new_frame=True)
        self.assertEqual(d1.state, "LANE_KEEP")
        # 2. Second confirming tick enters SHIFT_OUT -> PASS LEFT (negative bias & negative overhead offset)
        d2 = planner.update([obs_right], now_s=0.08, gear="D", is_new_frame=True)
        self.assertEqual(d2.state, "SHIFT_OUT")
        self.assertEqual(d2.pass_side, "left")
        self.assertLess(d2.fpv_steer_bias, 0.0)
        self.assertLess(d2.overhead_lateral_offset_px, 0.0)
        self.assertLess(d2.speed_cap_scale, 1.0)

        # 3. Shift to Reverse (R) mid-overtake -> BYPASSED_R with strictly 0.0 residual bias & offset
        d_rev = planner.update([obs_right], now_s=0.12, gear="R", is_new_frame=True)
        self.assertEqual(d_rev.state, "BYPASSED_R")
        self.assertIsNone(d_rev.pass_side)
        self.assertEqual(d_rev.fpv_steer_bias, 0.0)
        self.assertEqual(d_rev.overhead_lateral_offset_px, 0.0)
        self.assertEqual(d_rev.speed_cap_scale, 1.0)

        # 4. Left-side obstacle -> PASS RIGHT (positive bias & positive overhead offset)
        planner.reset()
        obs_left = DetectedObject(
            kind="obstacle",
            label="obstacle",
            confidence=0.82,
            bbox=(230, 220, 285, 272),
            mask_bottom_xy=(257.0, 272.0),
            in_corridor=True,
            corridor_depth_norm=0.44,
            source="road_anomaly",
            lateral_zone="left",
            left_clearance_frac=0.16,
            right_clearance_frac=0.60,
        )
        planner.update([obs_left], now_s=1.00, gear="D")
        dr = planner.update([obs_left], now_s=1.04, gear="D")
        self.assertEqual(dr.state, "SHIFT_OUT")
        self.assertEqual(dr.pass_side, "right")
        self.assertGreater(dr.fpv_steer_bias, 0.0)
        self.assertGreater(dr.overhead_lateral_offset_px, 0.0)

        # 5. Reset (e.g. on E-STOP) must leave strictly zero residual lateral_offset_px & steer_bias
        planner.reset()
        d_post_reset = planner.update([], now_s=1.10, gear="D")
        self.assertEqual(d_post_reset.state, "LANE_KEEP")
        self.assertEqual(d_post_reset.fpv_steer_bias, 0.0)
        self.assertEqual(d_post_reset.overhead_lateral_offset_px, 0.0)

        # 6. Centered obstacle with equal clearance -> LEFT tie-breaker
        obs_center = DetectedObject(
            kind="obstacle",
            label="obstacle",
            confidence=0.78,
            bbox=(295, 220, 345, 268),
            mask_bottom_xy=(320.0, 268.0),
            in_corridor=True,
            corridor_depth_norm=0.42,
            source="road_anomaly",
            lateral_zone="center",
            left_clearance_frac=0.42,
            right_clearance_frac=0.42,
        )
        planner.update([obs_center], now_s=2.00, gear="D")
        dc = planner.update([obs_center], now_s=2.04, gear="D")
        self.assertEqual(dc.state, "SHIFT_OUT")
        self.assertEqual(dc.pass_side, "left")

        # 7. Both sides blocked -> BLOCKED with speed_cap_scale == 0.0
        planner.reset()
        obs_wall = DetectedObject(
            kind="obstacle",
            label="obstacle",
            confidence=0.90,
            bbox=(210, 220, 430, 275),
            mask_bottom_xy=(320.0, 275.0),
            in_corridor=True,
            corridor_depth_norm=0.46,
            source="road_anomaly",
            lateral_zone="center",
            left_clearance_frac=0.14,
            right_clearance_frac=0.14,
        )
        planner.update([obs_wall], now_s=3.00, gear="D")
        db = planner.update([obs_wall], now_s=3.04, gear="D")
        self.assertEqual(db.state, "BLOCKED")
        self.assertIsNone(db.pass_side)
        self.assertEqual(db.speed_cap_scale, 0.0)
        self.assertEqual(db.fpv_steer_bias, 0.0)

        # 8. Slalom 2-cone opposite-side unlock inside PASS_HOLD (>=2 ticks required; 1-tick jitter ignored)
        p_sl = AdaptiveOvertakePlanner(OvertakeConfig(entry_confirm_ticks=1, shift_min_s=0.10, pass_hold_s=0.90))
        p_sl.update([obs_right], now_s=0.00, gear="D")  # SHIFT_OUT(left)
        d_ph = p_sl.update([], now_s=0.15, gear="D")  # PASS_HOLD(left)
        self.assertEqual(d_ph.state, "PASS_HOLD")
        self.assertEqual(d_ph.pass_side, "left")
        d_j1 = p_sl.update([obs_left], now_s=0.20, gear="D", is_new_frame=True)
        self.assertEqual(d_j1.state, "PASS_HOLD")
        self.assertEqual(d_j1.pass_side, "left")
        d_flip = p_sl.update([obs_left], now_s=0.25, gear="D", is_new_frame=True)
        self.assertEqual(d_flip.state, "SHIFT_OUT")
        self.assertEqual(d_flip.pass_side, "right")
        self.assertEqual(d_flip.side_reason, "right_clearance")

        # 9. Person-mask grace window (~1.0s) in HybridObstacleDetector prevents close Playmobil leg -> OBS handoff
        obs_det = HybridObstacleDetector(ObstacleDetectorConfig(horizon_y=202.0, person_grace_s=1.0))
        pink_bg = np.full((360, 640, 3), (185, 130, 200), dtype=np.uint8)
        cv2.rectangle(pink_bg, (305, 225), (345, 275), (35, 210, 240), -1)
        ped_box = DetectedObject(
            kind="pedestrian",
            label="person",
            confidence=0.80,
            bbox=(295, 140, 355, 280),
            mask_bottom_xy=(325.0, 280.0),
            source="yolo_person",
        )
        self.assertEqual(len(obs_det.detect(pink_bg, yolo_detections=[ped_box], now_s=10.0)), 0)
        self.assertEqual(len(obs_det.detect(pink_bg, yolo_detections=[], now_s=10.4)), 0)
        self.assertGreaterEqual(len(obs_det.detect(pink_bg, yolo_detections=[], now_s=11.3)), 1)

        # 10. Multi-obstacle 1D lateral free-space gap finding:
        # (a) Side-by-side center [0.42..0.60] + right [0.66..0.88] -> combined blockage -> MUST choose LEFT
        p_gap = AdaptiveOvertakePlanner(OvertakeConfig(entry_confirm_ticks=1, active_slice_depth_band=0.18))
        o_ctr = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.80,
            bbox=(295, 225, 345, 268), mask_bottom_xy=(320.0, 268.0),
            in_corridor=True, corridor_depth_norm=0.44, source="road_anomaly",
            lateral_zone="center", left_clearance_frac=0.42, right_clearance_frac=0.40,
        )
        o_rgt = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.80,
            bbox=(365, 225, 420, 266), mask_bottom_xy=(392.0, 266.0),
            in_corridor=True, corridor_depth_norm=0.41, source="road_anomaly",
            lateral_zone="right", left_clearance_frac=0.66, right_clearance_frac=0.12,
        )
        d_cr = p_gap.update([o_ctr, o_rgt], now_s=0.0, gear="D")
        self.assertEqual(d_cr.state, "SHIFT_OUT")
        self.assertEqual(d_cr.pass_side, "left")
        self.assertEqual(d_cr.side_reason, "left_clearance")

        # (b) Side-by-side left [0.12..0.34] + center [0.38..0.56] -> combined blockage -> MUST choose RIGHT
        p_gap.reset()
        o_lft = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.80,
            bbox=(210, 225, 265, 268), mask_bottom_xy=(237.0, 268.0),
            in_corridor=True, corridor_depth_norm=0.44, source="road_anomaly",
            lateral_zone="left", left_clearance_frac=0.12, right_clearance_frac=0.66,
        )
        o_ctr2 = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.80,
            bbox=(280, 225, 330, 266), mask_bottom_xy=(305.0, 266.0),
            in_corridor=True, corridor_depth_norm=0.41, source="road_anomaly",
            lateral_zone="center", left_clearance_frac=0.38, right_clearance_frac=0.44,
        )
        d_lc = p_gap.update([o_lft, o_ctr2], now_s=0.0, gear="D")
        self.assertEqual(d_lc.state, "SHIFT_OUT")
        self.assertEqual(d_lc.pass_side, "right")
        self.assertEqual(d_lc.side_reason, "right_clearance")

        # (c) Two separated slalom cones at different depths (near right @ 0.48, far left @ 0.20):
        # Far cone is outside active_slice (0.48 - 0.18 = 0.30) -> immediate choice is LEFT (not polluted),
        # then once in PASS_HOLD and near cone clears, 2 ticks of 2nd cone cleanly flip to RIGHT!
        p_gap.reset()
        cone_near_r = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.82,
            bbox=(365, 235, 415, 278), mask_bottom_xy=(390.0, 278.0),
            in_corridor=True, corridor_depth_norm=0.48, source="road_anomaly",
            lateral_zone="right", left_clearance_frac=0.68, right_clearance_frac=0.14,
        )
        cone_far_l = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.80,
            bbox=(220, 214, 255, 234), mask_bottom_xy=(237.0, 234.0),
            in_corridor=True, corridor_depth_norm=0.20, source="road_anomaly",
            lateral_zone="left", left_clearance_frac=0.15, right_clearance_frac=0.68,
        )
        d_s1 = p_gap.update([cone_near_r, cone_far_l], now_s=0.00, gear="D")
        self.assertEqual(d_s1.state, "SHIFT_OUT")
        self.assertEqual(d_s1.pass_side, "left")
        # Near cone clears -> PASS_HOLD(left)
        d_s2 = p_gap.update([], now_s=0.50, gear="D")
        self.assertEqual(d_s2.state, "PASS_HOLD")
        # Now 2nd (left) cone approaches -> 2 ticks flip cleanly to SHIFT_OUT(right)
        p_gap.update([cone_far_l], now_s=0.55, gear="D", is_new_frame=True)
        d_s3 = p_gap.update([cone_far_l], now_s=0.60, gear="D", is_new_frame=True)
        self.assertEqual(d_s3.state, "SHIFT_OUT")
        self.assertEqual(d_s3.pass_side, "right")

    # ------------------------------------------------------------------
    # O4: Zero Phantom Overtake Swerves on scenario="clean" (All 3 FPV Themes + Overhead)
    # ------------------------------------------------------------------
    def test_o4_zero_phantom_overtake_swerves_on_clean_all_surfaces(self) -> None:
        obs_det_fpv = HybridObstacleDetector(ObstacleDetectorConfig())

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
            planner = AdaptiveOvertakePlanner(OvertakeConfig())
            dt = 0.04
            for step in range(360):  # 14.4s full lap around curves
                t_s = step * dt
                fpv = env.render_fpv(car.x, car.y, car.theta)
                obs = obs_det_fpv.detect(fpv)
                dec = planner.update(obs, now_s=t_s, gear="D", is_new_frame=True)
                self.assertEqual(
                    dec.state,
                    "LANE_KEEP",
                    f"Phantom overtake {dec.state} on clean {theme} at t={t_s:.2f}s: {obs}",
                )
                res = ctrl.process_frame(fpv, dt=dt, draw_overlay=False)
                car.update(res.wheel if not res.track_lost else 50.0, 16.0 if not res.track_lost else 0.0, dt)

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
        obs_det_oh = HybridObstacleDetector(ObstacleDetectorConfig.for_overhead_sim())
        planner_oh = AdaptiveOvertakePlanner(OvertakeConfig.for_overhead_sim())
        for _ in range(220):
            t_s = sim.sim_time_s
            fpv = sim.render_fpv()
            obs = obs_det_oh.detect(fpv)
            dec = planner_oh.update(obs, now_s=t_s, gear="D", is_new_frame=True)
            self.assertEqual(dec.state, "LANE_KEEP", f"Phantom overtake {dec.state} on clean Overhead at t={t_s:.2f}s: {obs}")
            out = ctrl_oh.step(ws, now_s=t_s)
            ws = sim.step(out.wheel_pct, out.speed_pct, dt=1.0 / 22.0)

    # ------------------------------------------------------------------
    # O5: Explicit CW & CCW Sign-Convention Check for OverheadPurePursuitController lateral_offset_px
    # ------------------------------------------------------------------
    def test_o5_overhead_lateral_offset_sign_convention_cw_and_ccw(self) -> None:
        for direction in ("cw", "ccw"):
            sim = ClosedLoopOverheadSim(direction=direction, gear="D", scenario_id="clean", latency_ms=0)
            cfg = OverheadDriveConfig(
                live_mode=False,
                wheelbase_px=sim.wheelbase_td_px,
                speed_cap=56.0,
                corner_speed_floor=11.0,
                lookahead_px=44.0,
                min_lookahead_px=24.0,
                steering_gain=1.70,
                direction=direction,
                gear="D",
                latency_comp_s=0.0,
            )
            ws = sim.last_world_state

            # Baseline (0.0 offset)
            c0 = OverheadPurePursuitController(cfg)
            c0.start(ws)
            out0 = c0.step(ws, now_s=0.04, lateral_offset_px=0.0)

            # Negative lateral_offset_px -> shifts target LEFT -> smaller wheel_pct (< out0.wheel_pct)
            c_left = OverheadPurePursuitController(cfg)
            c_left.start(ws)
            out_left = c_left.step(ws, now_s=0.04, lateral_offset_px=-12.0)

            # Positive lateral_offset_px -> shifts target RIGHT -> larger wheel_pct (> out0.wheel_pct)
            c_right = OverheadPurePursuitController(cfg)
            c_right.start(ws)
            out_right = c_right.step(ws, now_s=0.04, lateral_offset_px=+12.0)

            print(
                f"[O5-{direction.upper()}] left={out_left.wheel_pct:.1f}% < center={out0.wheel_pct:.1f}% < right={out_right.wheel_pct:.1f}%"
            )
            self.assertLess(out_left.wheel_pct, out0.wheel_pct - 2.0, f"{direction}: negative offset must steer LEFT")
            self.assertGreater(out_right.wheel_pct, out0.wheel_pct + 2.0, f"{direction}: positive offset must steer RIGHT")

            # Reverse gear must ignore lateral_offset_px completely (0 residual!)
            sim_r = ClosedLoopOverheadSim(direction=direction, gear="R", scenario_id="clean", latency_ms=0)
            cfg_r = OverheadDriveConfig(
                live_mode=False,
                wheelbase_px=sim_r.wheelbase_td_px,
                speed_cap=46.0,
                direction=direction,
                gear="R",
                latency_comp_s=0.0,
            )
            ws_r = sim_r.last_world_state
            cr0 = OverheadPurePursuitController(cfg_r)
            cr0.start(ws_r)
            or0 = cr0.step(ws_r, now_s=0.04, lateral_offset_px=0.0)
            cr1 = OverheadPurePursuitController(cfg_r)
            cr1.start(ws_r)
            or1 = cr1.step(ws_r, now_s=0.04, lateral_offset_px=-12.0)
            self.assertAlmostEqual(or0.wheel_pct, or1.wheel_pct, places=4, msg="Reverse gear must ignore lateral_offset_px")

    # ------------------------------------------------------------------
    # O6: Overlay Rendering Smoke Test (OBS R/L, PASS LEFT/RIGHT & BLOCKED HUD Override Card)
    # ------------------------------------------------------------------
    def test_o6_overlay_rendering_and_blocked_hud_override_card(self) -> None:
        planner = AdaptiveOvertakePlanner(OvertakeConfig(entry_confirm_ticks=1))
        obs_wall = DetectedObject(
            kind="obstacle",
            label="obstacle",
            confidence=0.88,
            bbox=(220, 225, 420, 275),
            mask_bottom_xy=(320.0, 275.0),
            in_corridor=True,
            corridor_depth_norm=0.46,
            source="road_anomaly",
            lateral_zone="center",
            left_clearance_frac=0.12,
            right_clearance_frac=0.12,
        )
        dec = planner.update([obs_wall], now_s=0.10, gear="D")
        self.assertEqual(dec.state, "BLOCKED")
        self.assertEqual(dec.speed_cap_scale, 0.0)

        canvas = np.zeros((360, 640, 3), dtype=np.uint8)
        vis = render_obstacle_overtake_overlay(canvas, dec, aeb_state="CLEAR", override_hud_cmd=(50.0, 0.0))
        self.assertEqual(vis.shape, (360, 640, 3))
        # Top banner (y=34..58) and bottom-center HUD override card (x=245..394, y=290..336) must both be painted
        self.assertGreater(int(vis[34:58, 200:440].sum()), 0, "BLOCKED banner must be drawn")
        self.assertGreater(int(vis[290:336, 245:394].sum()), 0, "BLOCKED HUD override card must paint over bottom-center box")

    # ------------------------------------------------------------------
    # O7: E2E SIM · FPV ONLY static_obstacles Pass Gate (pink, white, dark)
    #     0 obstacle collisions, 0 off-track exits, 0 false AEB stops, BOTH PASS LEFT & PASS RIGHT
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_o7_e2e_fpv_drive_static_obstacles_all_themes_zero_collisions(self) -> None:
        from src.perception import AebConfig, PedestrianAebGate, PerceptionWorker
        from src.realistic_sim import LatencyQueue

        worker = PerceptionWorker(include_obstacles=True)
        self.assertTrue(worker.available)

        for theme in ("pink_realistic", "white_realistic", "dark_realistic"):
            env = RealisticTrackEnvironment(theme=theme, direction="cw")
            ad = RealisticSimAdapter(env)
            eng = ScenarioEngine(ad, "static_obstacles")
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
            cmd_q: LatencyQueue[tuple[float, float]] = LatencyQueue(5)  # 200ms FIFO
            obs_det = HybridObstacleDetector(ObstacleDetectorConfig(horizon_y=float(env.horizon_y)))
            planner = AdaptiveOvertakePlanner(OvertakeConfig())
            aeb_gate = PedestrianAebGate(AebConfig(enabled=True, horizon_y=float(env.horizon_y)))

            dt = 0.04
            saw_left = False
            saw_right = False
            false_aeb_stops = 0
            yolo_dets: list[DetectedObject] = []
            yolo_ts = 0.0

            # 220 steps (8.8s) covers cone_1 (s=0.10, right -> PASS LEFT) AND block_1 (s=0.28, left -> PASS RIGHT)
            for step in range(220):
                t_s = step * dt
                eng.step(dt=dt, ego_x_m=car.x, ego_y_m=car.y, ego_theta=car.theta)
                fpv = env.render_fpv(car.x, car.y, car.theta)
                fpv, _ = eng.render_fpv(fpv, car.x, car.y, car.theta)

                if step % 3 == 0:
                    yolo_dets = worker.infer_sync(fpv, timestamp_s=t_s)
                    yolo_ts = t_s

                res = ctrl.process_frame(fpv, dt=dt, draw_overlay=False)
                cmd_spd = 16.0 if not res.track_lost else 0.0
                cmd_wh = res.wheel if not res.track_lost else 50.0

                obs = obs_det.detect(fpv, yolo_detections=yolo_dets)
                ovt = planner.update(obs, now_s=t_s, gear="D", is_new_frame=True)
                if ovt.state == "BLOCKED":
                    cmd_spd, cmd_wh = 0.0, 50.0
                elif ovt.state in ("SHIFT_OUT", "PASS_HOLD", "RETURN_CENTER"):
                    if ovt.pass_side == "left":
                        saw_left = True
                    elif ovt.pass_side == "right":
                        saw_right = True
                    cmd_wh = float(np.clip(cmd_wh + ovt.fpv_steer_bias, 10.0, 90.0))
                    cmd_spd = min(cmd_spd, 16.0 * ovt.speed_cap_scale)

                aeb = aeb_gate.update(yolo_dets, 640, 360, now_s=t_s, gear="D", result_ts_s=yolo_ts)
                if aeb.state == "YIELD_STOP":
                    false_aeb_stops += 1
                    cmd_spd, cmd_wh = 0.0, 50.0

                delayed = cmd_q.push_pop((cmd_wh, cmd_spd))
                aw, asp = delayed if delayed is not None else (50.0, 0.0)
                car.update(aw, asp, dt)
                env.check_state(car.x, car.y)

            col = eng.last_metrics.collisions_by_kind["obstacle"]
            print(
                f"[O7-{theme}] obs_col={col} off_track={env.off_track_events} "
                f"false_aeb={false_aeb_stops} saw_left={saw_left} saw_right={saw_right}"
            )
            self.assertEqual(col, 0, f"FPV Drive ({theme}) hit obstacle!")
            self.assertEqual(env.off_track_events, 0, f"FPV Drive ({theme}) went off-track during overtake!")
            self.assertEqual(false_aeb_stops, 0, f"FPV Drive ({theme}) had false Pedestrian AEB stop!")
            self.assertTrue(saw_left, f"FPV Drive ({theme}) did not execute PASS LEFT for right-side cone")
            self.assertTrue(saw_right, f"FPV Drive ({theme}) did not execute PASS RIGHT for left-side block")

    # ------------------------------------------------------------------
    # O8: E2E SIM · OVERHEAD + FPV static_obstacles Pass Gate (D) + R Bypass
    # ------------------------------------------------------------------
    @unittest.skipUnless(DEFAULT_ONNX_MODEL_PATH.is_file(), _ONNX_SKIP_MSG)
    def test_o8_e2e_overhead_drive_static_obstacles_and_reverse_bypass(self) -> None:
        from src.perception import AebConfig, PedestrianAebGate, PerceptionWorker

        sim = ClosedLoopOverheadSim(direction="cw", gear="D", scenario_id="static_obstacles", latency_ms=150)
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

        worker = PerceptionWorker(include_obstacles=True)
        obs_det = HybridObstacleDetector(ObstacleDetectorConfig.for_overhead_sim())
        planner = AdaptiveOvertakePlanner(OvertakeConfig.for_overhead_sim())
        aeb_gate = PedestrianAebGate(AebConfig.for_overhead_sim(enabled=True))

        dt = 1.0 / 22.0
        saw_left = False
        saw_right = False
        false_aeb_stops = 0
        yolo_dets: list[DetectedObject] = []
        yolo_ts = 0.0

        # 260 steps (~11.8s) covers cone_1 (right -> PASS LEFT) and block_1 (left -> PASS RIGHT)
        for step in range(260):
            t_s = sim.sim_time_s
            fpv = sim.render_fpv()
            if step % 3 == 0:
                yolo_dets = worker.infer_sync(fpv, timestamp_s=t_s)
                yolo_ts = t_s

            obs = obs_det.detect(fpv, yolo_detections=yolo_dets)
            ovt = planner.update(obs, now_s=t_s, gear="D", is_new_frame=True)
            aeb = aeb_gate.update(yolo_dets, 640, 360, now_s=t_s, gear="D", result_ts_s=yolo_ts)

            if ovt.state in ("SHIFT_OUT", "PASS_HOLD"):
                if ovt.pass_side == "left":
                    saw_left = True
                elif ovt.pass_side == "right":
                    saw_right = True

            lat_off = ovt.overhead_lateral_offset_px if aeb.state != "YIELD_STOP" else 0.0
            out = ctrl.step(ws, now_s=t_s, lateral_offset_px=lat_off)
            aw, asp = out.wheel_pct, out.speed_pct
            if aeb.state == "YIELD_STOP":
                false_aeb_stops += 1
                aw, asp = 50.0, 0.0
            elif ovt.state == "BLOCKED":
                aw, asp = 50.0, 0.0
            elif ovt.speed_cap_scale < 1.0:
                asp *= ovt.speed_cap_scale

            ws = sim.step(aw, asp, dt=dt)

        col = sim.scenario_engine.last_metrics.collisions_by_kind["obstacle"]
        print(
            f"[O8-OH] obs_col={col} off_track={sim.off_track_events} "
            f"false_aeb={false_aeb_stops} saw_left={saw_left} saw_right={saw_right}"
        )
        self.assertEqual(col, 0, "Overhead Drive hit obstacle!")
        self.assertEqual(sim.off_track_events, 0, "Overhead Drive went off-track during overtake!")
        self.assertEqual(false_aeb_stops, 0, "Overhead Drive had false Pedestrian AEB stop!")
        self.assertTrue(saw_left, "Overhead Drive did not execute PASS LEFT for right-side cone")
        self.assertTrue(saw_right, "Overhead Drive did not execute PASS RIGHT for left-side block")

        # Reverse bypass check
        ovt_r = planner.update(obs, now_s=15.0, gear="R", is_new_frame=True)
        self.assertEqual(ovt_r.state, "BYPASSED_R")
        self.assertEqual(ovt_r.overhead_lateral_offset_px, 0.0)

    # ------------------------------------------------------------------
    # O9: Strict Safety Priority — Pedestrian AEB Immediately Preempts Active Overtake
    # ------------------------------------------------------------------
    def test_o9_pedestrian_aeb_immediately_preempts_active_overtake(self) -> None:
        from src.perception import AebConfig, PedestrianAebGate

        planner = AdaptiveOvertakePlanner(OvertakeConfig(entry_confirm_ticks=1))
        aeb_gate = PedestrianAebGate(AebConfig(enabled=True, horizon_y=202.0, entry_confirm_ticks=1))

        obs_right = DetectedObject(
            kind="obstacle",
            label="obstacle",
            confidence=0.82,
            bbox=(345, 225, 395, 270),
            mask_bottom_xy=(370.0, 270.0),
            in_corridor=True,
            corridor_depth_norm=0.43,
            source="road_anomaly",
            lateral_zone="right",
            left_clearance_frac=0.58,
            right_clearance_frac=0.16,
        )
        ovt = planner.update([obs_right], now_s=1.0, gear="D")
        self.assertEqual(ovt.state, "SHIFT_OUT")
        self.assertEqual(ovt.pass_side, "left")

        # Pedestrian enters corridor mid-overtake -> AEB MUST unconditionally override to (50%, 0%)
        ped = DetectedObject(
            kind="pedestrian",
            label="person",
            confidence=0.88,
            bbox=(290, 145, 345, 255),
            mask_bottom_xy=(318.0, 255.0),
        )
        cmd_speed, cmd_wheel, algo_spd = 16.0, 50.0, 40.0
        # Apply overtake first
        cmd_wheel = float(np.clip(cmd_wheel + ovt.fpv_steer_bias, 10.0, 90.0))
        cmd_speed = min(cmd_speed, 16.0 * ovt.speed_cap_scale)
        self.assertNotEqual(cmd_wheel, 50.0)
        self.assertGreater(cmd_speed, 0.0)

        # Apply Pedestrian AEB downstream -> preempts everything!
        aeb = aeb_gate.update([ped], 640, 360, now_s=1.04, gear="D", result_ts_s=1.04)
        self.assertEqual(aeb.state, "YIELD_STOP")
        if aeb.state == "YIELD_STOP":
            cmd_speed, cmd_wheel, algo_spd = 0.0, 50.0, 0.0
        self.assertEqual(cmd_speed, 0.0)
        self.assertEqual(cmd_wheel, 50.0)
        self.assertEqual(algo_spd, 0.0)

    # ------------------------------------------------------------------
    # O10: API & Pit-Wall UI Contract (Toggles, Pills, Reverse Bypass)
    # ------------------------------------------------------------------
    def test_o10_api_and_pit_wall_ui_overtake_contract(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        with TestClient(app) as client:
            try:
                html = client.get("/").text
                v2_js = client.get("/static/v2_tabs.js").text
                for dom_id in ("chkFpvOvt", "fpvOvtPill", "odChkOvt", "odOvtPill"):
                    self.assertIn(f'id="{dom_id}"', html)
                self.assertIn("function v2ToggleFpvOvt", v2_js)
                self.assertIn("OVT: BYPASSED (R)", v2_js)

                # FPV Drive API toggle
                st0 = client.get("/api/status").json()
                self.assertTrue(st0.get("overtake_enabled"))
                self.assertEqual(st0.get("overtake_state"), "LANE_KEEP")
                client.post("/api/options", json={"overtake_enabled": False})
                self.assertFalse(client.get("/api/status").json().get("overtake_enabled"))
                client.post("/api/options", json={"overtake_enabled": True})

                # Overhead Drive API toggle & R bypass
                client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                st_od = client.get("/api/overhead_drive/status").json()
                self.assertTrue(st_od.get("overtake_enabled"))
                self.assertEqual(st_od.get("overtake_state"), "LANE_KEEP")
                client.post("/api/overhead_drive/config", json={"config": {"gear": "R"}})
                st_od_r = client.get("/api/overhead_drive/status").json()
                self.assertEqual(st_od_r.get("overtake_state"), "BYPASSED_R")
            finally:
                client.post("/api/overhead_drive/config", json={"config": {"gear": "D"}})
                client.post("/api/overhead_drive/disconnect")

    # ------------------------------------------------------------------
    # O11: Live-Hardware Hardening Guards (Wood-Wall YOLO Rejection, Warm Dark-Ink Dash Suppression,
    #      Clipped Background Human Exclusion, Ultra-Close YIELD_STOP Hysteresis & Optional Offline Replay)
    # ------------------------------------------------------------------
    def test_o11_live_hardware_guards_and_optional_replay(self) -> None:
        from pathlib import Path
        from src.perception import AebConfig, PedestrianAebGate

        obs_det = HybridObstacleDetector(ObstacleDetectorConfig(horizon_y=202.0))

        # 1. Wide wooden baseboard Layer-1 YOLO box (412px wide) & far off-mat chair (dp=0.08) MUST be rejected
        pink_frame = np.full((360, 640, 3), (175, 130, 215), dtype=np.uint8)
        wood_wall_yolo = DetectedObject(
            kind="obstacle",
            label="chair",
            confidence=0.42,
            bbox=(227, 96, 639, 232),
            mask_bottom_xy=(430.0, 232.0),
            source="yolo_obj",
        )
        far_chair_yolo = DetectedObject(
            kind="obstacle",
            label="chair",
            confidence=0.48,
            bbox=(198, 110, 283, 216),
            mask_bottom_xy=(240.0, 216.0),
            source="yolo_obj",
        )
        self.assertEqual(obs_det.detect(pink_frame, yolo_detections=[wood_wall_yolo, far_chair_yolo]), [])

        # 2. Warm-tinted dark-ink centerline dash on bright pink mat (L << road_L, mild brownish tint) MUST be rejected
        dash_frame = pink_frame.copy()
        cv2.rectangle(dash_frame, (305, 290), (335, 350), (32, 46, 68), -1)  # Dark warm-brownish black ink
        self.assertEqual(obs_det.detect(dash_frame), [], "Warm-lit dark ink road dash must not trigger obstacle")

        # 3. Background human standing off-mat (top clipped y1<=4, feet near horizon depth=0.11) MUST NOT trigger AEB
        gate = PedestrianAebGate(AebConfig(enabled=True, horizon_y=202.0, entry_confirm_ticks=1))
        bg_human = DetectedObject(
            kind="pedestrian",
            label="person",
            confidence=0.82,
            bbox=(252, 0, 327, 220),
            mask_bottom_xy=(290.0, 219.0),
        )
        d_bg = gate.update([bg_human], 640, 360, now_s=1.0, gear="D", result_ts_s=1.0)
        self.assertEqual(d_bg.state, "CLEAR", "Off-mat background human clipped at y1=0 must not slow/stop car")

        # 4. Ultra-close Playmobil exit hysteresis: once in YIELD_STOP, conf dipping to 0.26 at depth=0.95 holds YIELD_STOP
        close_strong = DetectedObject("pedestrian", "person", 0.88, (297, 1, 470, 356), (380.0, 355.0))
        d_enter = gate.update([close_strong], 640, 360, now_s=2.0, gear="D", result_ts_s=2.0)
        self.assertEqual(d_enter.state, "YIELD_STOP")
        close_dip = DetectedObject("pedestrian", "person", 0.26, (253, 2, 612, 354), (420.0, 353.0))
        d_hold = gate.update([close_dip], 640, 360, now_s=3.5, gear="D", result_ts_s=3.5)
        self.assertEqual(d_hold.state, "YIELD_STOP", "Ultra-close Playmobil conf dip (0.26) must hold YIELD_STOP")

        # 5. Road-anchored clearance: when exiting a turn shifts the road right (x=320..560),
        #    a cone at x=365..395 sits on the LEFT of the lane -> right_clearance > left_clearance (PASS RIGHT)
        #    and an off-track blob left of road_left (x=250..275) is excluded cleanly.
        curve_frame = pink_frame.copy()
        cv2.rectangle(curve_frame, (365, 225), (395, 255), (20, 105, 225), -1)  # Orange cone on left side of right-shifted road
        cv2.rectangle(curve_frame, (250, 225), (275, 255), (20, 105, 225), -1)  # Off-track orange blob outside left border
        shifted_road = {
            "left": [(320.0, 215.0), (260.0, 355.0)],
            "right": [(560.0, 215.0), (620.0, 355.0)],
        }
        rb_dets = obs_det.detect(curve_frame, road_bounds=shifted_road)
        self.assertEqual(len(rb_dets), 1, "Off-track blob left of road border must be rejected")
        self.assertEqual(rb_dets[0].lateral_zone, "left")
        self.assertGreater(
            rb_dets[0].right_clearance_frac,
            rb_dets[0].left_clearance_frac + 0.30,
            "Cone on left side of right-shifted road must report wider right clearance (PASS RIGHT)",
        )

        # 6. Optional reproducible offline replay check if recorded live raw.mp4 is cached locally
        replay_raw = Path.home() / "AppData" / "Local" / "Temp" / "live_run_21" / "raw.mp4"
        if replay_raw.is_file():
            cap = cv2.VideoCapture(str(replay_raw))
            try:
                # Spot-check key problem frames: f=27 (dash), f=257 (wood wall), f=350 (left border), f=574 (bg human)
                for fi in (27, 257, 350):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ok, fr = cap.read()
                    if ok:
                        self.assertEqual(obs_det.detect(fr), [], f"Recorded live frame f={fi} must have 0 false obstacles")
            finally:
                cap.release()

    # ------------------------------------------------------------------
    # O12: Live Overhead Drive FPV Perception (Overtake, AEB Stop, Reverse Bypass & Stale Degradation)
    # ------------------------------------------------------------------
    def test_o12_live_overhead_drive_fpv_aeb_overtake_reverse_and_stale_degradation(self) -> None:
        from src.overhead_drive.service import OverheadDriveService
        from src.referee.types import CarPose, OverheadWorldState, TrackGeometry

        class _StubCar:
            def __init__(self) -> None:
                self.cmds: list[tuple[float, float]] = []

            def drive(self, throttle_pct: float, steering_pct: float) -> None:
                self.cmds.append((float(throttle_pct), float(steering_pct)))

            def stop(self) -> None:
                self.cmds.append((0.0, 50.0))

            def clear_estop(self) -> None:
                pass

            def close(self) -> None:
                pass

        # Circular track centered at (320, 180) r=100; car at (320, 80) heading east (+x, CW)
        angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        wps = [(float(320.0 + 100.0 * np.cos(a)), float(180.0 + 100.0 * np.sin(a))) for a in angles]
        frame_counter = {"id": 1}

        def _make_ws() -> OverheadWorldState:
            frame_counter["id"] += 1
            return OverheadWorldState(
                frame_id=frame_counter["id"],
                timestamp_s=time.perf_counter(),
                source="usb:0",
                cars={
                    "Car A": CarPose(
                        car_id="Car A",
                        x=320.0,
                        y=80.0,
                        heading_rad=0.0,
                        heading_valid=True,
                        vx=25.0,
                        vy=0.0,
                        confidence=0.95,
                        status="TRACKING",
                        is_moving=True,
                        off_track_pct=0.0,
                        is_off_track=False,
                        off_track_event=False,
                    )
                },
                track=TrackGeometry(centerline_waypoints=wps),
            )

        stub_car = _StubCar()
        svc = OverheadDriveService()
        svc._world_state_provider = _make_ws
        svc._car_hw_factory = lambda: stub_car
        svc._auto_start_live_camera = lambda: "Mock Live Camera"  # type: ignore[method-assign]
        svc.update_config({"fpv_stream_enabled": False, "record_fpv_video": False})

        try:
            ok, _ = svc.connect(mode="live")
            self.assertTrue(ok)
            ok_start, _ = svc.start_driving()
            self.assertTrue(ok_start)

            # 1. Missing/stale FPV frame -> degrades gracefully, keeps driving cleanly
            time.sleep(0.15)
            st_no_fpv = svc.get_status()
            self.assertEqual(st_no_fpv["fsm_state"], "DRIVING")
            self.assertEqual(st_no_fpv["aeb_state"], "CLEAR")
            self.assertEqual(st_no_fpv["overtake_state"], "LANE_KEEP")
            self.assertGreater(st_no_fpv["commanded_speed"], 0.0)

            # 2. Inject fresh FPV frames with an orange cone on the RIGHT -> triggers SHIFT_OUT(left) + PiP overlay
            cone_fpv = np.full((360, 640, 3), (185, 130, 200), dtype=np.uint8)
            cv2.rectangle(cone_fpv, (370, 235), (410, 290), (20, 105, 225), -1)  # Bright orange cone on right
            for _ in range(4):
                svc._fpv_recorder.inject_frame(cone_fpv)
                time.sleep(0.06)
            st_ovt = svc.get_status()
            self.assertIn(st_ovt["overtake_state"], ("SHIFT_OUT", "PASS_HOLD"))
            self.assertEqual(st_ovt["overtake_side"], "left")
            self.assertLess(svc._last_ovt_decision.overhead_lateral_offset_px, 0.0)
            pip_seq, pip_jpg = svc.get_latest_fpv_pip_jpeg()
            self.assertGreater(pip_seq, 0)
            self.assertIsNotNone(pip_jpg)

            # 3. Inject fresh Pedestrian detection -> AEB YIELD_STOP immediately preempts overtake & stops car
            ped = DetectedObject(
                kind="pedestrian",
                label="person",
                confidence=0.90,
                bbox=(290, 150, 350, 275),
                mask_bottom_xy=(320.0, 275.0),
            )
            svc._aeb_gate.cfg.entry_confirm_ticks = 1
            for _ in range(3):
                with svc._perception_worker._lock:
                    svc._perception_worker._latest_dets = [ped]
                    svc._perception_worker._latest_ts = time.perf_counter()
                svc._fpv_recorder.inject_frame(cone_fpv)
                time.sleep(0.05)
            st_aeb = svc.get_status()
            self.assertEqual(st_aeb["aeb_state"], "YIELD_STOP")
            self.assertEqual(st_aeb["commanded_speed"], 0.0)
            self.assertEqual(st_aeb["commanded_wheel"], 50.0)
            self.assertEqual(st_aeb["overtake_state"], "LANE_KEEP")

            # 4. Stop and shift to Reverse (R) -> cleanly bypasses AEB & Overtake
            svc.reset()
            svc.update_config({"gear": "R"})
            time.sleep(0.08)
            st_rev = svc.get_status()
            self.assertEqual(st_rev["aeb_state"], "BYPASSED_R")
            self.assertEqual(st_rev["overtake_state"], "BYPASSED_R")
        finally:
            svc.disconnect()

        # 5. Two-cone gate center-pass vs too-narrow BLOCKED (4cm physical car + safety margins)
        gate_planner = AdaptiveOvertakePlanner(OvertakeConfig(enabled=True, entry_confirm_ticks=1))
        # Wide gate: left cone [0.06..0.20], right cone [0.80..0.94] -> center gap 0.60 >= 0.46 -> thread center!
        wide_left = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.8, bbox=(120, 230, 170, 290),
            mask_bottom_xy=(145.0, 290.0), in_corridor=True, corridor_depth_norm=0.45,
            left_clearance_frac=0.06, right_clearance_frac=0.80,
        )
        wide_right = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.8, bbox=(470, 230, 520, 290),
            mask_bottom_xy=(495.0, 290.0), in_corridor=True, corridor_depth_norm=0.45,
            left_clearance_frac=0.80, right_clearance_frac=0.06,
        )
        d_gate = gate_planner.update([wide_left, wide_right], now_s=1.0, gear="D", is_new_frame=True)
        self.assertEqual(d_gate.state, "LANE_KEEP")
        self.assertEqual(d_gate.side_reason, "center_gap_clear")
        self.assertEqual(d_gate.fpv_steer_bias, 0.0)
        self.assertEqual(d_gate.overhead_lateral_offset_px, 0.0)
        self.assertLess(d_gate.speed_cap_scale, 1.0)

        # Verify FPV command path applies center_gap_clear slowdown (with 11.5% live floor) & ignores normal LANE_KEEP
        from src.app import _apply_fpv_overtake_cmd
        w_cg, s_cg, _ = _apply_fpv_overtake_cmd(52.0, 17.0, 60.0, d_gate, speed_cap=17.0, min_moving_floor=11.5)
        self.assertEqual(w_cg, 52.0, "Centered gate must not inject lateral steering bias")
        self.assertAlmostEqual(s_cg, 17.0 * 0.72, places=2, msg="center_gap_clear must slow down cleanly")

        # Off-center passable internal gap [0.22..0.64] (width=0.42 >= 0.40, center=0.43) -> gentle proportional bias, NOT +-28% swerve
        off_l = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.8, bbox=(110, 230, 180, 290),
            mask_bottom_xy=(145.0, 290.0), in_corridor=True, corridor_depth_norm=0.45,
            left_clearance_frac=0.08, right_clearance_frac=0.78,
        )
        off_r = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.8, bbox=(400, 230, 480, 290),
            mask_bottom_xy=(440.0, 290.0), in_corridor=True, corridor_depth_norm=0.45,
            left_clearance_frac=0.64, right_clearance_frac=0.14,
        )
        d_off_gate = gate_planner.update([off_l, off_r], now_s=1.02, gear="D", is_new_frame=True)
        self.assertEqual(d_off_gate.state, "LANE_KEEP")
        self.assertEqual(d_off_gate.side_reason, "center_gap_clear")
        self.assertLess(d_off_gate.fpv_steer_bias, 0.0, "Off-center left internal gap must gently bias left")
        self.assertGreaterEqual(d_off_gate.fpv_steer_bias, -16.0, "Internal gap bias must stay gently bounded (not -28%)")
        w_og, s_og, _ = _apply_fpv_overtake_cmd(50.0, 17.0, 60.0, d_off_gate, speed_cap=17.0, min_moving_floor=11.5)
        self.assertLess(w_og, 50.0)
        self.assertGreaterEqual(w_og, 34.0)
        self.assertAlmostEqual(s_og, 17.0 * 0.72, places=2)

        # Side-by-side obstacles with narrow internal gap (< 0.40) + wide outer side -> selects outer side cleanly
        sb_c = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.8, bbox=(290, 230, 350, 290),
            mask_bottom_xy=(320.0, 290.0), in_corridor=True, corridor_depth_norm=0.45,
            left_clearance_frac=0.48, right_clearance_frac=0.38,
        )
        sb_r = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.8, bbox=(450, 230, 510, 290),
            mask_bottom_xy=(480.0, 290.0), in_corridor=True, corridor_depth_norm=0.45,
            left_clearance_frac=0.82, right_clearance_frac=0.06,
        )
        d_outer = gate_planner.update([sb_c, sb_r], now_s=1.04, gear="D", is_new_frame=True)
        self.assertEqual(d_outer.state, "SHIFT_OUT")
        self.assertEqual(d_outer.pass_side, "left")
        self.assertAlmostEqual(d_outer.fpv_steer_bias, -28.0, places=1)

        # Early approach slowdown: depth >= 0.14 before SHIFT_OUT trigger -> speed_cap_scale < 1.0, never 0%
        approach_planner = AdaptiveOvertakePlanner(OvertakeConfig(enabled=True, entry_confirm_ticks=2, trigger_depth_norm=0.30))
        far_obs = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.8, bbox=(350, 220, 385, 250),
            mask_bottom_xy=(368.0, 250.0), in_corridor=True, corridor_depth_norm=0.18,
            left_clearance_frac=0.60, right_clearance_frac=0.25,
        )
        d_app = approach_planner.update([far_obs], now_s=2.0, gear="D", is_new_frame=True)
        self.assertEqual(d_app.state, "LANE_KEEP")
        self.assertLess(d_app.speed_cap_scale, 1.0)
        self.assertGreater(d_app.speed_cap_scale, 0.0)
        w_ap, s_ap, _ = _apply_fpv_overtake_cmd(50.0, 16.0, 60.0, d_app, speed_cap=16.0, min_moving_floor=11.5)
        self.assertEqual(w_ap, 50.0)
        self.assertAlmostEqual(s_ap, 11.52, places=2)

        d_clear = approach_planner.update([], now_s=2.05, gear="D", is_new_frame=True)
        self.assertEqual(d_clear.state, "LANE_KEEP")
        self.assertEqual(d_clear.speed_cap_scale, 1.0)
        w_cl, s_cl, _ = _apply_fpv_overtake_cmd(52.0, 17.0, 60.0, d_clear, speed_cap=17.0, min_moving_floor=11.5)
        self.assertEqual(w_cl, 52.0)
        self.assertEqual(s_cl, 17.0, "Normal LANE_KEEP must keep full speed untouched")

        # Too-narrow gate for 4cm car: left cone [0.10..0.38], right cone [0.66..0.92] -> gap 0.28 < 0.46 -> BLOCKED!
        narrow_left = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.8, bbox=(150, 230, 250, 290),
            mask_bottom_xy=(200.0, 290.0), in_corridor=True, corridor_depth_norm=0.45,
            left_clearance_frac=0.10, right_clearance_frac=0.62,
        )
        narrow_right = DetectedObject(
            kind="obstacle", label="obstacle", confidence=0.8, bbox=(390, 230, 490, 290),
            mask_bottom_xy=(440.0, 290.0), in_corridor=True, corridor_depth_norm=0.45,
            left_clearance_frac=0.66, right_clearance_frac=0.08,
        )
        d_narrow = gate_planner.update([narrow_left, narrow_right], now_s=1.1, gear="D", is_new_frame=True)
        self.assertEqual(d_narrow.state, "BLOCKED")
        self.assertEqual(d_narrow.speed_cap_scale, 0.0)


if __name__ == "__main__":
    unittest.main()
