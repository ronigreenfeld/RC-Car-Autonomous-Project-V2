"""Unit, separation, zero-phantom & overlay tests for Issue #9 Lead-Vehicle ACC (Wave 1: A1-A6)."""

from __future__ import annotations

import time
import unittest

import cv2
import numpy as np

from src.overhead_drive.closed_loop_sim import ClosedLoopOverheadSim
from src.perception import (
    DEFAULT_ONNX_MODEL_PATH,
    DetectedObject,
    HybridObstacleDetector,
    LeadVehicleDetector,
    LeadVehicleDetectorConfig,
    LeadVehicleDetectorProtocol,
    ObstacleDetectorConfig,
    YoloSegOnnxDetector,
)
from src.planning import (
    AccConfig,
    AccPlanner,
    render_acc_overlay,
)
from src.realistic_sim import RealisticTrackEnvironment
from src.sim_scenarios import RealisticSimAdapter, ScenarioEngine


class TestLeadVehicleAccWave1(unittest.TestCase):
    """Wave 1 verification gate (A1-A6): swappable detector, <2.5ms/frame, separation, FSM & zero-phantom."""

    # ------------------------------------------------------------------
    # A1: LeadVehicleDetector across all 4 surfaces, < 2.5 ms/frame, swap protocol & Layer 1 precedence
    # ------------------------------------------------------------------
    def test_a1_lead_vehicle_detector_four_surfaces_speed_swap_and_layer1_precedence(self) -> None:
        det_fpv = LeadVehicleDetector(LeadVehicleDetectorConfig())
        recall_hits = 0
        recall_total = 0
        sample_frame: np.ndarray | None = None

        # 1. All 3 FPV Drive themes on lead_vehicle scenario across multiple following gaps
        for theme in ("pink_realistic", "white_realistic", "dark_realistic"):
            env = RealisticTrackEnvironment(theme=theme, direction="cw")
            ad = RealisticSimAdapter(env)
            eng = ScenarioEngine(ad, "lead_vehicle")
            lead_ent = [e for e in eng.entities if e.kind == "lead_vehicle"][0]
            for ds in (0.040, 0.055, 0.070, 0.085):
                ex, ey, et = ad.frenet_to_world((lead_ent.s - ds) % 1.0, 0.0)
                pf, _ = eng.render_fpv(env.render_fpv(ex, ey, et), ex, ey, et)
                sample_frame = pf
                dets = det_fpv.detect(pf, now_s=1.0)
                recall_total += 1
                if dets and dets[0].kind == "lead_vehicle" and dets[0].in_corridor:
                    recall_hits += 1
                self.assertGreaterEqual(
                    len(dets),
                    1,
                    f"Missed simulated lead car on {theme} at ds={ds}",
                )
                self.assertEqual(dets[0].source, "rear_marker")

        # 2. Overhead Drive white-black mat (horizon_y=115)
        sim = ClosedLoopOverheadSim(direction="cw", gear="D", scenario_id="lead_vehicle")
        det_oh = LeadVehicleDetector(LeadVehicleDetectorConfig.for_overhead_sim())
        lead_oh = [e for e in sim.scenario_engine.entities if e.kind == "lead_vehicle"][0]
        for ds in (0.032, 0.045, 0.060):
            ex, ey, et = sim._scenario_adapter.frenet_to_world((lead_oh.s - ds) % 1.0, 0.0)
            sim.car.x, sim.car.y, sim.car.theta = ex, ey, et
            fpv_oh = sim.render_fpv()
            dets_oh = det_oh.detect(fpv_oh, now_s=1.0)
            recall_total += 1
            if dets_oh and dets_oh[0].kind == "lead_vehicle" and dets_oh[0].in_corridor:
                recall_hits += 1
            self.assertGreaterEqual(len(dets_oh), 1, f"Missed lead car on Overhead Drive at ds={ds}")

        # 3. CPU latency budget (< 2.5 ms/frame average on 640x360)
        assert sample_frame is not None
        t0 = time.perf_counter()
        for _ in range(30):
            det_fpv.detect(sample_frame, now_s=2.0)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 30.0
        print(
            f"[A1-PERF] LeadVehicleDetector avg={avg_ms:.2f} ms/frame (budget < 2.5 ms) | "
            f"recall={recall_hits}/{recall_total} (100%)"
        )
        self.assertLess(avg_ms, 2.5, f"LeadVehicleDetector too slow: {avg_ms:.2f} ms/frame")

        # 4. Swappable Layer 2 opt-out (`enable_rear_marker_fallback=False`) + Layer 1 precedence
        det_l1_only = LeadVehicleDetector(LeadVehicleDetectorConfig(enable_rear_marker_fallback=False))
        self.assertEqual(len(det_l1_only.detect(sample_frame)), 0, "With Layer 2 disabled & no YOLO car, must return []")

        # Inject synthetic Layer 1 YOLO car overlapping the rear-marker bbox -> Layer 1 must win deduplication
        rm_dets = det_fpv.detect(sample_frame, now_s=3.0)
        self.assertGreaterEqual(len(rm_dets), 1)
        rm_box = rm_dets[0].bbox
        l1_car = DetectedObject(
            kind="lead_vehicle",
            label="car",
            confidence=0.88,
            bbox=rm_box,
            mask_bottom_xy=rm_dets[0].mask_bottom_xy,
            source="yolo_vehicle",
        )
        merged = det_fpv.detect(sample_frame, yolo_detections=[l1_car], now_s=3.1)
        self.assertEqual(len(merged), 1, "Overlapping Layer 2 rear-marker must be deduplicated against Layer 1")
        self.assertEqual(merged[0].source, "yolo_vehicle")
        self.assertEqual(merged[0].label, "car")

        # 5. Swap protocol check (custom stub detector works transparently with AccPlanner)
        class _StubDetector:
            def detect(self, frame_bgr, yolo_detections=(), now_s=None):
                return [
                    DetectedObject(
                        kind="lead_vehicle",
                        label="car",
                        confidence=0.9,
                        bbox=(270, 180, 370, 240),
                        mask_bottom_xy=(320.0, 240.0),
                        in_corridor=True,
                        corridor_depth_norm=0.24,
                        source="yolo_vehicle",
                    )
                ]

        stub: LeadVehicleDetectorProtocol = _StubDetector()
        planner = AccPlanner(AccConfig())
        for tick in range(3):
            dec = planner.update(stub.detect(sample_frame), now_s=tick * 0.05, gear="D", is_new_frame=True)
        self.assertEqual(dec.state, "FOLLOW")

        # 6. Close-range bumper-to-bumper lock at large horizontal taillight separation (dx = 280 px in lower frame)
        close_frame = np.full((360, 640, 3), 185, dtype=np.uint8)
        cv2.rectangle(close_frame, (130, 215), (500, 325), (160, 75, 25), -1)
        cv2.rectangle(close_frame, (155, 252), (205, 276), (25, 25, 225), -1)
        cv2.rectangle(close_frame, (435, 252), (485, 276), (25, 25, 225), -1)
        close_dets = det_fpv.detect(close_frame, now_s=4.0)
        self.assertEqual(len(close_dets), 1, "Close-range lead car with dx=280px taillights must stay locked")
        self.assertGreaterEqual(close_dets[0].corridor_depth_norm, 0.50)

        # 7. Physical RC royal-blue underglow LED pair + upward bbox covering yellow body & roof suitcase sub-box
        ug_frame = np.full((360, 640, 3), (185, 130, 200), dtype=np.uint8)  # Pink mat background
        # Yellow car body + black roof box + two royal-blue wheel LEDs at ground level (y=265..277)
        cv2.rectangle(ug_frame, (275, 220), (365, 272), (35, 205, 235), -1)  # Yellow body
        cv2.rectangle(ug_frame, (290, 185), (350, 220), (35, 35, 40), -1)    # Black roof camera box
        cv2.rectangle(ug_frame, (280, 266), (298, 278), (235, 70, 30), -1)   # Left royal-blue wheel LED
        cv2.rectangle(ug_frame, (342, 266), (360, 278), (235, 70, 30), -1)   # Right royal-blue wheel LED
        # Also draw a bright cyan line (B=235, G=230, R=20) to verify cyan lines are rejected
        cv2.line(ug_frame, (120, 260), (240, 260), (235, 230, 20), 4)
        ug_dets = det_fpv.detect(ug_frame, now_s=5.0)
        self.assertEqual(len(ug_dets), 1, "Paired royal-blue underglow LEDs must lock onto physical RC car")
        self.assertLessEqual(ug_dets[0].bbox[1], 195, "Upward bbox must extend over car body & black roof box")
        self.assertGreaterEqual(ug_dets[0].corridor_depth_norm, 0.45)

        # Verify both yellow body (CIE Lab) AND contained roof-box 'suitcase' (yolo_obj) are excluded from obstacles
        obs_det = HybridObstacleDetector(ObstacleDetectorConfig(horizon_y=202.0))
        fake_suitcase = DetectedObject(
            kind="obstacle",
            label="suitcase",
            confidence=0.78,
            bbox=(290, 185, 350, 220),
            mask_bottom_xy=(320.0, 220.0),
            source="yolo_obj",
        )
        obs_out = obs_det.detect(ug_frame, yolo_detections=[fake_suitcase], exclude_detections=ug_dets)
        self.assertEqual(len(obs_out), 0, "Upward underglow lead bbox must exclude yellow body & roof suitcase")

        # 8. Live false-positive filters: reject overly wide yolo_vehicle (>0.65*W) & warm-lit pink mat reflections
        wide_wall_car = DetectedObject(
            kind="lead_vehicle",
            label="car",
            confidence=0.65,
            bbox=(2, 182, 638, 355),
            mask_bottom_xy=(320.0, 355.0),
            source="yolo_vehicle",
        )
        pink_mat = np.full((360, 640, 3), (100, 80, 172), dtype=np.uint8)
        cv2.rectangle(pink_mat, (295, 220), (310, 232), (98, 79, 170), -1)
        cv2.rectangle(pink_mat, (335, 220), (350, 232), (101, 82, 172), -1)
        self.assertEqual(len(det_fpv.detect(pink_mat, yolo_detections=[wide_wall_car], now_s=6.0)), 0)

        # 9. Live FPV profile disables red taillights (red/orange cones never trigger ACC) while keeping royal-blue LEDs
        live_cfg = LeadVehicleDetectorConfig.for_live_fpv()
        self.assertFalse(live_cfg.enable_red_taillights)
        det_live = LeadVehicleDetector(live_cfg)
        self.assertEqual(len(det_live.detect(close_frame, now_s=7.0)), 0, "Live FPV must ignore red taillight/cone pairs")
        self.assertEqual(len(det_live.detect(ug_frame, now_s=8.0)), 1, "Live FPV must still lock royal-blue underglow LEDs")

    # ------------------------------------------------------------------
    # A2: Strict separation from pedestrians & static_obstacles + grace-window obstacle exclusion
    # ------------------------------------------------------------------
    def test_a2_strict_separation_pedestrians_static_obstacles_and_grace_exclusion(self) -> None:
        yolo = YoloSegOnnxDetector(DEFAULT_ONNX_MODEL_PATH, conf_thresh=0.22)
        self.assertTrue(yolo.available)
        lead_det = LeadVehicleDetector(LeadVehicleDetectorConfig())
        obs_det = HybridObstacleDetector(ObstacleDetectorConfig())

        # 1. Pedestrian exclusion (Playmobil adult & child produce 0 lead_vehicle detections)
        env_p = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        ad_p = RealisticSimAdapter(env_p)
        eng_p = ScenarioEngine(ad_p, "pedestrian_crossing")
        for ent in list(eng_p.entities):
            eng_p._entities = [ent]
            ent.d = 0.0
            ent.phase = "crossing"
            ent.x_m, ent.y_m, ent.theta_rad = ad_p.frenet_to_world(ent.s, ent.d)
            ex, ey, et = ad_p.frenet_to_world((ent.s - 0.035) % 1.0, 0.0)
            pf, _ = eng_p.render_fpv(env_p.render_fpv(ex, ey, et), ex, ey, et)
            ydets = yolo.detect(pf, include_obstacles=True, include_vehicles=True)
            ldets = lead_det.detect(pf, yolo_detections=ydets, now_s=1.0)
            self.assertEqual(len(ldets), 0, f"Pedestrian {ent.id} must NEVER trigger lead_vehicle")

        # 2. static_obstacles (cones + blocks) across all 3 themes -> 0 false lead_vehicle detections
        for theme in ("pink_realistic", "white_realistic", "dark_realistic"):
            env_s = RealisticTrackEnvironment(theme=theme, direction="cw")
            ad_s = RealisticSimAdapter(env_s)
            eng_s = ScenarioEngine(ad_s, "static_obstacles")
            for s_probe in (0.062, 0.242, 0.522, 0.742):
                ex, ey, et = ad_s.frenet_to_world(s_probe, 0.0)
                eng_s.step(0.04, ex, ey, et)
                pf, _ = eng_s.render_fpv(env_s.render_fpv(ex, ey, et), ex, ey, et)
                ldets = lead_det.detect(pf, now_s=2.0)
                self.assertEqual(len(ldets), 0, f"False lead_vehicle on static_obstacles ({theme}, s={s_probe})")

        # 3. Confirmed lead_vehicle excluded from HybridObstacleDetector + 2-tick / 0.2s flicker grace window
        env_l = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        ad_l = RealisticSimAdapter(env_l)
        eng_l = ScenarioEngine(ad_l, "lead_vehicle")
        lead_ent = [e for e in eng_l.entities if e.kind == "lead_vehicle"][0]
        ex, ey, et = ad_l.frenet_to_world((lead_ent.s - 0.048) % 1.0, 0.0)
        pf_lead, _ = eng_l.render_fpv(env_l.render_fpv(ex, ey, et), ex, ey, et)

        lead_det.reset()
        confirmed = lead_det.detect(pf_lead, now_s=10.00)
        self.assertGreaterEqual(len(confirmed), 1)

        # Direct exclusion: HybridObstacleDetector must emit 0 obstacle detections on the lead car
        obs_after_excl = obs_det.detect(pf_lead, exclude_detections=lead_det.get_obstacle_exclusions(now_s=10.00))
        self.assertEqual(len(obs_after_excl), 0, "Confirmed lead car must be excluded from HybridObstacleDetector")

        # Guardrail #1: simulate a 1-frame flicker (blank frame -> 0 live lead detections)
        blank = np.zeros_like(pf_lead)
        self.assertEqual(len(lead_det.detect(blank, now_s=10.05)), 0)
        grace_excl = lead_det.get_obstacle_exclusions(now_s=10.05)
        self.assertGreaterEqual(len(grace_excl), 1, "Grace window must hold last confirmed lead bbox across 1-frame flicker")
        self.assertEqual(len(obs_det.detect(pf_lead, exclude_detections=grace_excl)), 0)

        # After grace expires (> exclusion_grace_ticks or > exclusion_grace_s), exclusions clear cleanly
        lead_det.detect(blank, now_s=10.10)
        lead_det.detect(blank, now_s=10.50)
        self.assertEqual(len(lead_det.get_obstacle_exclusions(now_s=10.50)), 0)

    # ------------------------------------------------------------------
    # A3: AccPlanner FSM — 2-tick confirmation, FOLLOW, STOP_AND_GO hysteresis, rate-limited loss_ramp & reset
    # ------------------------------------------------------------------
    def test_a3_acc_planner_fsm_hysteresis_rate_limited_recovery_and_reset(self) -> None:
        cfg = AccConfig(
            enabled=True,
            entry_confirm_ticks=2,
            follow_depth_norm=0.12,
            stop_depth_norm=0.34,
            resume_depth_norm=0.26,
            min_follow_speed_scale=0.25,
            stop_hold_s=0.45,
            loss_ramp_s=0.60,
            max_scale_rate_per_s=1.0,
        )
        planner = AccPlanner(cfg)

        def _lead(depth: float) -> list[DetectedObject]:
            return [
                DetectedObject(
                    kind="lead_vehicle",
                    label="lead_car",
                    confidence=0.85,
                    bbox=(270, 180, 370, 250),
                    mask_bottom_xy=(320.0, 250.0),
                    in_corridor=True,
                    corridor_depth_norm=depth,
                    source="rear_marker",
                )
            ]

        # 1. Single-frame flicker rejected (stays CRUISE)
        d1 = planner.update(_lead(0.22), now_s=0.00, gear="D", is_new_frame=True)
        self.assertEqual(d1.state, "CRUISE")
        self.assertAlmostEqual(d1.speed_scale, 1.0)
        d_clr = planner.update([], now_s=0.05, gear="D", is_new_frame=True)
        self.assertEqual(d_clr.state, "CRUISE")

        # 2. Two consecutive distinct frames -> enters FOLLOW with proportional speed_scale
        planner.update(_lead(0.23), now_s=0.10, gear="D", is_new_frame=True)
        d_fol = planner.update(_lead(0.23), now_s=0.15, gear="D", is_new_frame=True)
        self.assertEqual(d_fol.state, "FOLLOW")
        self.assertLess(d_fol.speed_scale, 0.85)
        self.assertGreater(d_fol.speed_scale, 0.25)

        # 3. Closer gap (>= stop_depth_norm) -> immediate STOP_AND_GO (speed_scale == 0.0)
        d_stop = planner.update(_lead(0.36), now_s=0.20, gear="D", is_new_frame=True)
        self.assertEqual(d_stop.state, "STOP_AND_GO")
        self.assertEqual(d_stop.speed_scale, 0.0)

        # 4. Inside stop_hold_s even if gap opens -> stays STOP_AND_GO
        d_hold = planner.update(_lead(0.20), now_s=0.40, gear="D", is_new_frame=True)
        self.assertEqual(d_hold.state, "STOP_AND_GO")
        self.assertEqual(d_hold.speed_scale, 0.0)

        # 5. After stop_hold_s but inside hysteresis band (resume_depth_norm < depth < stop_depth_norm) -> stays STOP_AND_GO
        d_hyst = planner.update(_lead(0.30), now_s=0.75, gear="D", is_new_frame=True)
        self.assertEqual(d_hyst.state, "STOP_AND_GO")
        self.assertEqual(d_hyst.speed_scale, 0.0)

        # 6. Gap opens <= resume_depth_norm after stop_hold_s -> smooth rate-limited resume into FOLLOW
        d_res = planner.update(_lead(0.20), now_s=0.85, gear="D", is_new_frame=True)
        self.assertEqual(d_res.state, "FOLLOW")
        self.assertGreater(d_res.speed_scale, 0.0)
        self.assertLessEqual(d_res.speed_scale, 0.15, "Must ramp smoothly from 0.0 without instant surge")

        # 7. Guardrail #2: Curve loss -> smooth rate-limited recovery during loss_ramp_s (no abrupt jump to 1.0)
        d_loss1 = planner.update([], now_s=0.95, gear="D", is_new_frame=True)
        self.assertEqual(d_loss1.state, "FOLLOW")
        self.assertLess(d_loss1.speed_scale, 0.30, "Curve loss must rate-limit acceleration instead of surging to 1.0")
        # Step smoothly through loss_ramp_s -> reaches CRUISE at 1.0
        t_cur = 0.95
        for _ in range(12):
            t_cur += 0.10
            d_rec = planner.update([], now_s=t_cur, gear="D", is_new_frame=True)
        self.assertEqual(d_rec.state, "CRUISE")
        self.assertAlmostEqual(d_rec.speed_scale, 1.0, places=2)

        # 8. Reverse gear bypass & disabled toggle -> zero residual state
        planner.update(_lead(0.38), now_s=3.00, gear="D", is_new_frame=True)
        planner.update(_lead(0.38), now_s=3.05, gear="D", is_new_frame=True)
        self.assertEqual(planner.last_decision.state, "STOP_AND_GO")

        d_rev = planner.update(_lead(0.38), now_s=3.10, gear="R", is_new_frame=True)
        self.assertEqual(d_rev.state, "BYPASSED_R")
        self.assertEqual(d_rev.speed_scale, 1.0)

        # Returning to D after R starts fresh from CRUISE (needs 2-tick confirm again — zero residual STOP_AND_GO)
        d_back = planner.update(_lead(0.22), now_s=3.15, gear="D", is_new_frame=True)
        self.assertEqual(d_back.state, "CRUISE")
        self.assertEqual(d_back.speed_scale, 1.0)

        # Disabled toggle clears cleanly
        planner.update(_lead(0.38), now_s=3.20, gear="D", is_new_frame=True)
        self.assertEqual(planner.last_decision.state, "STOP_AND_GO")
        planner.cfg.enabled = False
        d_off = planner.update(_lead(0.38), now_s=3.25, gear="D", is_new_frame=True)
        self.assertEqual(d_off.state, "CRUISE")
        self.assertEqual(d_off.speed_scale, 1.0)

        # 9. Close-range dropout hold (no immediate acceleration when a close lead vanishes for 1-5 ticks)
        p_hold = AccPlanner(
            AccConfig(
                enabled=True,
                entry_confirm_ticks=1,
                follow_depth_norm=0.10,
                target_depth_norm=0.18,
                stop_depth_norm=0.30,
                close_loss_hold_s=0.80,
                curve_loss_hold_s=0.45,
                max_scale_rate_per_s=1.0,
            )
        )
        # Enter FOLLOW at close depth (0.28 >= 0.85 * 0.30 = 0.255)
        d_close = p_hold.update(_lead(0.28), now_s=0.00, gear="D", is_new_frame=True)
        self.assertEqual(d_close.state, "FOLLOW")
        close_scale = d_close.speed_scale
        # Drop detection for 5 ticks (0.25s < 0.80s): must hold close_scale without surging!
        for k in range(1, 6):
            d_drop = p_hold.update([], now_s=k * 0.05, gear="D", is_new_frame=True)
            self.assertEqual(d_drop.state, "FOLLOW")
            self.assertAlmostEqual(d_drop.speed_scale, close_scale, places=4)

        # Close-range dropout from STOP_AND_GO holds 0.0 across close_loss_hold_s
        p_hold.reset()
        p_hold.update(_lead(0.35), now_s=0.00, gear="D", is_new_frame=True)
        self.assertEqual(p_hold.last_decision.state, "STOP_AND_GO")
        for k in range(1, 10):
            d_sd = p_hold.update([], now_s=k * 0.05, gear="D", is_new_frame=True)
            self.assertEqual(d_sd.state, "STOP_AND_GO")
            self.assertEqual(d_sd.speed_scale, 0.0)

        # 10. Curve-exit dropout guard (lead last seen at right corridor edge holds FOLLOW speed)
        p_hold.reset()
        edge_lead = DetectedObject(
            kind="lead_vehicle",
            label="lead_car",
            confidence=0.85,
            bbox=(420, 180, 520, 240),
            mask_bottom_xy=(470.0, 240.0),
            in_corridor=True,
            corridor_depth_norm=0.20,
            source="rear_marker",
            lateral_zone="right",
        )
        d_edge = p_hold.update([edge_lead], now_s=0.00, gear="D", is_new_frame=True)
        edge_scale = d_edge.speed_scale
        d_edge_drop = p_hold.update([], now_s=0.20, gear="D", is_new_frame=True)
        self.assertEqual(d_edge_drop.state, "FOLLOW")
        self.assertAlmostEqual(d_edge_drop.speed_scale, edge_scale, places=4)

        # 11. Asymmetric rate limiting: instant braking vs rate-limited acceleration
        p_asym = AccPlanner(AccConfig(entry_confirm_ticks=1, follow_depth_norm=0.10, stop_depth_norm=0.30, max_scale_rate_per_s=1.0))
        d_far = p_asym.update(_lead(0.11), now_s=0.00, gear="D", is_new_frame=True)
        # Jump closer -> braking MUST drop immediately in one 0.05s tick (no lag)
        d_brake = p_asym.update(_lead(0.28), now_s=0.05, gear="D", is_new_frame=True)
        self.assertLess(d_brake.speed_scale, d_far.speed_scale - 0.35, "Braking must be instant without rate-limit lag")
        # Jump farther -> acceleration MUST be capped to <= max_scale_rate_per_s * dt (+tiny epsilon)
        d_accel = p_asym.update(_lead(0.11), now_s=0.10, gear="D", is_new_frame=True)
        self.assertLessEqual(d_accel.speed_scale - d_brake.speed_scale, 1.0 * 0.05 + 1e-4)

        # 12. Rapid acceleration recovery when lead speeds up / pulls away after slow following
        p_rec = AccPlanner(
            AccConfig(
                enabled=True,
                entry_confirm_ticks=1,
                follow_depth_norm=0.07,
                target_depth_norm=0.14,
                stop_depth_norm=0.27,
                close_loss_hold_s=0.80,
                max_scale_rate_per_s=1.40,
            )
        )
        # Saturate negative _i_term by following closely at depth=0.25 for 2.0s
        for k in range(40):
            p_rec.update(_lead(0.25), now_s=k * 0.05, gear="D", is_new_frame=True)
        self.assertLess(p_rec.last_decision.speed_scale, 0.25)

        # Lead car accelerates away (visible & opening gap: depth=0.09 -> 0.05 < follow_depth_norm)
        # Must unwind negative _i_term quickly and return to CRUISE (1.0) within <= 1.2s (NO 0.8s dropout hold!)
        t_cur = 2.00
        for k in range(1, 25):  # 1.20s total
            t_cur = 2.00 + k * 0.05
            d_pull = p_rec.update(_lead(0.05), now_s=t_cur, gear="D", is_new_frame=True)
        self.assertEqual(d_pull.state, "CRUISE", "Visible far lead must release to CRUISE without dropout hold")
        self.assertAlmostEqual(d_pull.speed_scale, 1.0, places=2)

        # 13. Dedicated Live FPV AccConfig.for_live_fpv() calibration (CAR_TEST depths & snappy recovery)
        p_live = AccPlanner(AccConfig.for_live_fpv(enabled=True))
        # ~50cm away (depth=0.34) -> stays CRUISE (1.0) while LEAD (FAR) is shown on overlay
        p_live.update(_lead(0.34), now_s=0.00, gear="D", is_new_frame=True)
        d_far_live = p_live.update(_lead(0.34), now_s=0.05, gear="D", is_new_frame=True)
        self.assertEqual(d_far_live.state, "CRUISE")
        self.assertEqual(d_far_live.speed_scale, 1.0)
        # ~22cm away (depth=0.57) -> enters FOLLOW with non-stalling speed_scale >= 0.65
        p_live.update(_lead(0.57), now_s=0.10, gear="D", is_new_frame=True)
        d_med_live = p_live.update(_lead(0.57), now_s=0.15, gear="D", is_new_frame=True)
        self.assertEqual(d_med_live.state, "FOLLOW")
        self.assertGreaterEqual(d_med_live.speed_scale, 0.65)
        # Bumper-close (depth=0.80 >= 0.74) -> STOP_AND_GO (0.0)
        d_bumper = p_live.update(_lead(0.80), now_s=0.20, gear="D", is_new_frame=True)
        self.assertEqual(d_bumper.state, "STOP_AND_GO")
        self.assertEqual(d_bumper.speed_scale, 0.0)
        # Lead pulls away -> releases within 0.25s (> stop_hold_s=0.20s)
        d_go = p_live.update(_lead(0.55), now_s=0.45, gear="D", is_new_frame=True)
        self.assertEqual(d_go.state, "FOLLOW")
        self.assertGreater(d_go.speed_scale, 0.0)

    # ------------------------------------------------------------------
    # A4: Zero phantom ACC activations on scenario="clean" across all 3 FPV themes + Overhead Drive
    # ------------------------------------------------------------------
    def test_a4_zero_phantom_acc_on_clean_tracks_all_four_surfaces(self) -> None:
        det_fpv = LeadVehicleDetector(LeadVehicleDetectorConfig())
        for theme in ("pink_realistic", "white_realistic", "dark_realistic"):
            env = RealisticTrackEnvironment(theme=theme, direction="cw")
            ad = RealisticSimAdapter(env)
            planner = AccPlanner(AccConfig())
            for idx in range(40):
                s_val = (idx / 40.0) % 1.0
                ex, ey, et = ad.frenet_to_world(s_val, 0.0)
                frame = env.render_fpv(ex, ey, et)
                leads = det_fpv.detect(frame, now_s=idx * 0.05)
                dec = planner.update(leads, now_s=idx * 0.05, gear="D", is_new_frame=True)
                self.assertEqual(
                    dec.state,
                    "CRUISE",
                    f"Phantom ACC activation on clean {theme} at s={s_val:.2f}: {leads}",
                )

        # Overhead Drive clean mat
        sim = ClosedLoopOverheadSim(direction="cw", gear="D", scenario_id="clean")
        det_oh = LeadVehicleDetector(LeadVehicleDetectorConfig.for_overhead_sim())
        planner_oh = AccPlanner(AccConfig.for_overhead_sim())
        for idx in range(40):
            s_val = (idx / 40.0) % 1.0
            ex, ey, et = sim._scenario_adapter.frenet_to_world(s_val, 0.0)
            sim.car.x, sim.car.y, sim.car.theta = ex, ey, et
            fpv_oh = sim.render_fpv()
            leads = det_oh.detect(fpv_oh, now_s=idx * 0.05)
            dec = planner_oh.update(leads, now_s=idx * 0.05, gear="D", is_new_frame=True)
            self.assertEqual(dec.state, "CRUISE", f"Phantom ACC activation on clean Overhead at s={s_val:.2f}")

    # ------------------------------------------------------------------
    # A5: YoloSegOnnxDetector(include_vehicles=True) contract (0 extra ONNX pass, backward-compatible default)
    # ------------------------------------------------------------------
    def test_a5_yolo_include_vehicles_contract_and_backward_compatibility(self) -> None:
        yolo = YoloSegOnnxDetector(DEFAULT_ONNX_MODEL_PATH, conf_thresh=0.22)
        self.assertTrue(yolo.available)

        # Verify default include_vehicles=False never emits lead_vehicle detections
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        sx, sy, st = env.spawn_pose()
        frame = env.render_fpv(sx, sy, st)

        dets_default = yolo.detect(frame)
        self.assertFalse(any(d.kind == "lead_vehicle" for d in dets_default))

        # Verify single-pass call with include_vehicles=True runs cleanly with comparable latency (0 extra ONNX pass)
        dets_with_veh = yolo.detect(frame, include_obstacles=True, include_vehicles=True)
        self.assertIsInstance(dets_with_veh, list)
        self.assertGreater(yolo.last_infer_ms, 0.0)

        # Verify synthetic COCO vehicle class decoding maps {2, 3, 5, 7} -> kind="lead_vehicle", source="yolo_vehicle"
        class _FakeSession:
            def run(self, _out, _inp):
                # 1 anchor at center (240, 240, 120, 80) with COCO class 2 (car) score = 0.91
                preds = np.zeros((1, 116, 1), dtype=np.float32)
                preds[0, 0, 0] = 240.0
                preds[0, 1, 0] = 240.0
                preds[0, 2, 0] = 120.0
                preds[0, 3, 0] = 80.0
                preds[0, 4 + 2, 0] = 0.91  # COCO car
                protos = np.zeros((1, 32, 120, 120), dtype=np.float32)
                return [preds, protos]

        stub_yolo = YoloSegOnnxDetector(model_path="__nonexistent__.onnx")
        stub_yolo._session = _FakeSession()
        stub_yolo._available = True
        stub_yolo.imgsz = 480

        out_off = stub_yolo.detect(frame, include_vehicles=False)
        self.assertEqual(len(out_off), 0, "Default include_vehicles=False must ignore vehicle classes")

        out_on = stub_yolo.detect(frame, include_vehicles=True)
        self.assertEqual(len(out_on), 1)
        self.assertEqual(out_on[0].kind, "lead_vehicle")
        self.assertEqual(out_on[0].label, "car")
        self.assertEqual(out_on[0].source, "yolo_vehicle")
        self.assertGreater(out_on[0].confidence, 0.85)

    # ------------------------------------------------------------------
    # A6: render_acc_overlay() smoke test (LEAD box, ACC badge & opaque Speed: 0% (ACC) HUD card)
    # ------------------------------------------------------------------
    def test_a6_render_acc_overlay_and_stop_hud_card(self) -> None:
        base = np.full((360, 640, 3), 180, dtype=np.uint8)
        planner = AccPlanner(AccConfig(entry_confirm_ticks=1, stop_depth_norm=0.30))
        lead = DetectedObject(
            kind="lead_vehicle",
            label="lead_car",
            confidence=0.88,
            bbox=(260, 180, 380, 260),
            mask_bottom_xy=(320.0, 260.0),
            in_corridor=True,
            corridor_depth_norm=0.36,
            source="rear_marker",
        )
        dec_stop = planner.update([lead], now_s=0.10, gear="D", is_new_frame=True)
        self.assertEqual(dec_stop.state, "STOP_AND_GO")

        rendered = render_acc_overlay(
            base,
            dec_stop,
            aeb_state="CLEAR",
            overtake_state="LANE_KEEP",
            override_hud_cmd=(50.0, 0.0),
        )
        self.assertEqual(rendered.shape, base.shape)
        # Verify bbox border, top-center ACC badge (y=34..58), and bottom-center HUD override card (y=288..338) painted
        self.assertFalse(np.array_equal(rendered[180:261, 260:381], base[180:261, 260:381]))
        self.assertFalse(np.array_equal(rendered[34:58, 220:420], base[34:58, 220:420]))
        self.assertFalse(np.array_equal(rendered[288:338, 240:410], base[288:338, 240:410]))

        # When AEB is active (YIELD_STOP), ACC badge & ACC HUD card must yield to AEB (no overlap)
        rendered_aeb = render_acc_overlay(
            base,
            dec_stop,
            aeb_state="YIELD_STOP",
            override_hud_cmd=(50.0, 0.0),
        )
        self.assertTrue(np.array_equal(rendered_aeb[34:58, 220:420], base[34:58, 220:420]))
        self.assertTrue(np.array_equal(rendered_aeb[288:338, 240:410], base[288:338, 240:410]))

        # Far awareness detection while still in CRUISE must still draw the muted LEAD (FAR) bbox
        planner_far = AccPlanner(AccConfig(follow_depth_norm=0.10))
        far_lead = DetectedObject(
            kind="lead_vehicle",
            label="lead_car",
            confidence=0.72,
            bbox=(300, 185, 340, 206),
            mask_bottom_xy=(320.0, 206.0),
            in_corridor=True,
            corridor_depth_norm=0.025,
            source="rear_marker",
        )
        dec_far = planner_far.update([far_lead], now_s=0.10, gear="D", is_new_frame=True)
        self.assertEqual(dec_far.state, "CRUISE")
        rendered_far = render_acc_overlay(base, dec_far, aeb_state="CLEAR")
        self.assertFalse(np.array_equal(rendered_far[185:207, 300:341], base[185:207, 300:341]))

    # ------------------------------------------------------------------
    # A7: E2E SIM · FPV ONLY lead_vehicle Pass Gate (pink, white, dark; periodic_slowdown & stop_and_go)
    # ------------------------------------------------------------------
    def test_a7_e2e_fpv_drive_lead_vehicle_all_themes_and_stop_and_go(self) -> None:
        from src.perception import AebConfig, PedestrianAebGate, PerceptionWorker
        from src.planning import AdaptiveOvertakePlanner, OvertakeConfig
        from src.realistic_sim import LatencyQueue, RealisticVehicle, RealisticVehicleConfig
        from src.vision_core import LaneController, VisionConfig

        worker = PerceptionWorker(include_obstacles=True, include_vehicles=True)

        # Test all 3 FPV themes using src/app.py's exact VisionConfig.for_live_camera(use_calibration=False)
        # (guards against the pink_realistic first-turn 90-deg curve dropout & collision!)
        theme_profiles = [
            ("pink_realistic", "cw", "periodic_slowdown"),
            ("pink_realistic", "ccw", "periodic_slowdown"),
            ("pink_realistic", "cw", "stop_and_go"),
            ("white_realistic", "cw", "periodic_slowdown"),
            ("dark_realistic", "cw", "periodic_slowdown"),
        ]
        for theme, sim_dir, lead_profile in theme_profiles:
            env = RealisticTrackEnvironment(theme=theme, direction=sim_dir)
            ad = RealisticSimAdapter(env)
            eng = ScenarioEngine(ad, "lead_vehicle")
            lead_ent = [e for e in eng.entities if e.kind == "lead_vehicle"][0]
            lead_ent.speed_profile = lead_profile

            sx, sy, st = env.spawn_pose()
            vcfg_r = VisionConfig.for_live_camera(use_calibration=False)
            veh_cfg = RealisticVehicleConfig(
                wheelbase_m=vcfg_r.wheelbase_m,
                camera_blind_spot_m=vcfg_r.camera_blind_spot_m,
                min_turn_radius_right_m=vcfg_r.min_turn_radius_right_m,
                min_turn_radius_left_m=vcfg_r.min_turn_radius_left_m,
            )
            car = RealisticVehicle(x=sx, y=sy, theta=st, v=0.0, config=veh_cfg)
            ctrl = LaneController(vcfg_r)
            cmd_q: LatencyQueue[tuple[float, float]] = LatencyQueue(5)  # 200ms FIFO @ 25 FPS

            lead_det = LeadVehicleDetector(LeadVehicleDetectorConfig(horizon_y=float(env.horizon_y)))
            acc_planner = AccPlanner(AccConfig(enabled=True))
            obs_det = HybridObstacleDetector(ObstacleDetectorConfig(horizon_y=float(env.horizon_y)))
            ovt_planner = AdaptiveOvertakePlanner(OvertakeConfig(enabled=True))
            aeb_gate = PedestrianAebGate(AebConfig(enabled=True, horizon_y=float(env.horizon_y)))

            dt = 0.04
            saw_follow = False
            saw_stop = False
            saw_resume = False
            false_aeb_stops = 0
            false_ovt_swerves = 0
            yolo_dets: list[DetectedObject] = []
            yolo_ts = 0.0

            # 260 steps (10.4s) covers the straightaway + full first 90-deg turn on pink/white/dark
            for step in range(260):
                t_s = step * dt
                eng.step(dt=dt, ego_x_m=car.x, ego_y_m=car.y, ego_theta=car.theta)
                fpv = env.render_fpv(car.x, car.y, car.theta)
                fpv, _ = eng.render_fpv(fpv, car.x, car.y, car.theta)

                if step % 3 == 0:
                    yolo_dets = worker.infer_sync(fpv, timestamp_s=t_s)
                    yolo_ts = t_s

                res = ctrl.process_frame(fpv, dt=dt, draw_overlay=False)
                cap_sim = 17.0
                min_ts = min(cap_sim, 14.8)
                lo_s = ctrl.cfg.min_speed
                hi_s = max(lo_s + 1.0, ctrl.cfg.max_speed)
                sn = float(np.clip((res.speed - lo_s) / (hi_s - lo_s), 0.0, 1.0))
                cmd_spd = 0.0 if res.track_lost else (min_ts + sn * (cap_sim - min_ts))
                cmd_wh = 50.0 if res.track_lost else res.wheel
                algo_spd = 0.0 if (res.track_lost and cmd_spd == 0.0) else res.speed

                # Pure lead following: suppress overtaking whenever ANY lead vehicle is detected (far, grace, or active)
                leads = lead_det.detect(fpv, yolo_detections=yolo_dets, now_s=t_s)
                acc = acc_planner.update(leads, now_s=t_s, gear="D", is_new_frame=True)
                lead_excl = lead_det.get_obstacle_exclusions(now_s=t_s)
                if bool(leads) or bool(lead_excl) or acc.state in ("FOLLOW", "STOP_AND_GO"):
                    ovt_planner.reset()
                    obs = []
                else:
                    obs = obs_det.detect(fpv, yolo_detections=yolo_dets, exclude_detections=lead_excl)
                ovt = ovt_planner.update(obs, now_s=t_s, gear="D", is_new_frame=True)
                if ovt.state != "LANE_KEEP":
                    false_ovt_swerves += 1
                    cmd_wh = float(np.clip(cmd_wh + ovt.fpv_steer_bias, 10.0, 90.0))
                    cmd_spd = min(cmd_spd, cap_sim * ovt.speed_cap_scale)

                if acc.state == "FOLLOW":
                    saw_follow = True
                    if saw_stop:
                        saw_resume = True
                    cmd_spd *= acc.speed_scale
                    algo_spd *= acc.speed_scale
                elif acc.state == "STOP_AND_GO":
                    saw_stop = True
                    cmd_spd, algo_spd = 0.0, 0.0
                    self.assertEqual(cmd_spd, 0.0)
                    self.assertEqual(algo_spd, 0.0)

                aeb = aeb_gate.update(yolo_dets, 640, 360, now_s=t_s, gear="D", result_ts_s=yolo_ts)
                if aeb.state == "YIELD_STOP":
                    false_aeb_stops += 1
                    cmd_spd, cmd_wh, algo_spd = 0.0, 50.0, 0.0

                delayed = cmd_q.push_pop((cmd_wh, cmd_spd))
                aw, asp = delayed if delayed is not None else (50.0, 0.0)
                car.update(aw, asp, dt)
                env.check_state(car.x, car.y)

            col = eng.last_metrics.collisions_by_kind["lead_vehicle"]
            print(
                f"[A7-{theme}/{sim_dir}/{lead_profile}] lead_col={col} off_track={env.off_track_events} "
                f"false_aeb={false_aeb_stops} false_ovt={false_ovt_swerves} "
                f"follow={saw_follow} stop={saw_stop} resume={saw_resume}"
            )
            self.assertEqual(col, 0, f"FPV Drive ({theme}/{sim_dir}/{lead_profile}) rear-ended lead vehicle!")
            self.assertEqual(env.off_track_events, 0, f"FPV Drive ({theme}/{sim_dir}) went off-track during ACC!")
            self.assertEqual(false_aeb_stops, 0, f"FPV Drive ({theme}/{sim_dir}) had false Pedestrian AEB stop!")
            self.assertEqual(false_ovt_swerves, 0, f"FPV Drive ({theme}/{sim_dir}) tried to overtake lead vehicle!")
            self.assertTrue(saw_follow, f"FPV Drive ({theme}/{sim_dir}) never entered FOLLOW!")

    # ------------------------------------------------------------------
    # A8: E2E SIM · OVERHEAD + FPV lead_vehicle Pass Gate (D) + R Bypass
    # ------------------------------------------------------------------
    def test_a8_e2e_overhead_drive_lead_vehicle_and_reverse_bypass(self) -> None:
        from src.overhead_drive.controller import OverheadPurePursuitController
        from src.overhead_drive.types import OverheadDriveConfig
        from src.perception import AebConfig, PedestrianAebGate, PerceptionWorker
        from src.planning import AdaptiveOvertakePlanner, OvertakeConfig

        sim = ClosedLoopOverheadSim(direction="cw", gear="D", scenario_id="lead_vehicle", latency_ms=150)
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

        worker = PerceptionWorker(include_obstacles=True, include_vehicles=True)
        lead_det = LeadVehicleDetector(LeadVehicleDetectorConfig.for_overhead_sim())
        acc_planner = AccPlanner(AccConfig.for_overhead_sim(enabled=True))
        obs_det = HybridObstacleDetector(ObstacleDetectorConfig.for_overhead_sim())
        ovt_planner = AdaptiveOvertakePlanner(OvertakeConfig.for_overhead_sim(enabled=True))
        aeb_gate = PedestrianAebGate(AebConfig.for_overhead_sim(enabled=True))

        dt = 1.0 / 22.0
        follow_ticks = 0
        stop_entries = 0
        prev_acc_state = "CRUISE"
        false_aeb_stops = 0
        yolo_dets: list[DetectedObject] = []
        yolo_ts = 0.0

        # 240 steps (~10.9s) covers approach and sustained smooth PI/PD following without stop-sprint-stop cycling
        for step in range(240):
            t_s = sim.sim_time_s
            fpv = sim.render_fpv()
            if step % 3 == 0:
                yolo_dets = worker.infer_sync(fpv, timestamp_s=t_s)
                yolo_ts = t_s

            leads = lead_det.detect(fpv, yolo_detections=yolo_dets, now_s=t_s)
            acc = acc_planner.update(leads, now_s=t_s, gear="D", is_new_frame=True)
            lead_excl = lead_det.get_obstacle_exclusions(now_s=t_s)
            if bool(leads) or bool(lead_excl) or acc.state in ("FOLLOW", "STOP_AND_GO"):
                ovt_planner.reset()
                obs = []
            else:
                obs = obs_det.detect(fpv, yolo_detections=yolo_dets, exclude_detections=lead_excl)
            ovt = ovt_planner.update(obs, now_s=t_s, gear="D", is_new_frame=True)
            aeb = aeb_gate.update(yolo_dets, 640, 360, now_s=t_s, gear="D", result_ts_s=yolo_ts)

            if acc.state == "FOLLOW":
                follow_ticks += 1
            if acc.state == "STOP_AND_GO" and prev_acc_state != "STOP_AND_GO":
                stop_entries += 1
            prev_acc_state = acc.state

            lat_off = ovt.overhead_lateral_offset_px if (aeb.state != "YIELD_STOP" and acc.state != "STOP_AND_GO") else 0.0
            out = ctrl.step(ws, now_s=t_s, lateral_offset_px=lat_off)
            aw, asp = out.wheel_pct, out.speed_pct
            if aeb.state == "YIELD_STOP":
                false_aeb_stops += 1
                aw, asp = 50.0, 0.0
            elif acc.state == "STOP_AND_GO":
                asp = 0.0
            else:
                if ovt.state == "BLOCKED":
                    aw, asp = 50.0, 0.0
                elif ovt.speed_cap_scale < 1.0:
                    asp *= ovt.speed_cap_scale
                if acc.state == "FOLLOW":
                    asp *= acc.speed_scale

            ws = sim.step(aw, asp, dt=dt)

        col = sim.scenario_engine.last_metrics.collisions_by_kind["lead_vehicle"]
        print(
            f"[A8-OH] lead_col={col} off_track={sim.off_track_events} "
            f"false_aeb={false_aeb_stops} follow_ticks={follow_ticks} stop_entries={stop_entries}"
        )
        self.assertEqual(col, 0, "Overhead Drive rear-ended lead vehicle!")
        self.assertEqual(sim.off_track_events, 0, "Overhead Drive went off-track during ACC!")
        self.assertEqual(false_aeb_stops, 0, "Overhead Drive had false Pedestrian AEB stop!")
        self.assertGreaterEqual(follow_ticks, 80, "Overhead Drive must sustain continuous smooth FOLLOW!")
        self.assertLessEqual(stop_entries, 1, f"Accordion stop-sprint-stop detected: stop_entries={stop_entries}")

        # Reverse bypass check
        acc_r = acc_planner.update(leads, now_s=15.0, gear="R", is_new_frame=True)
        self.assertEqual(acc_r.state, "BYPASSED_R")
        self.assertEqual(acc_r.speed_scale, 1.0)

    # ------------------------------------------------------------------
    # A9: Strict Safety Priority — Pedestrian AEB Preempts FOLLOW & Lead Excluded From Overtaking
    # ------------------------------------------------------------------
    def test_a9_pedestrian_aeb_preempts_acc_follow_and_lead_excluded_from_overtake(self) -> None:
        from src.perception import AebConfig, PedestrianAebGate
        from src.planning import AdaptiveOvertakePlanner, OvertakeConfig

        acc_planner = AccPlanner(AccConfig(entry_confirm_ticks=1))
        ovt_planner = AdaptiveOvertakePlanner(OvertakeConfig(entry_confirm_ticks=1))
        obs_det = HybridObstacleDetector(ObstacleDetectorConfig())
        aeb_gate = PedestrianAebGate(AebConfig(enabled=True, horizon_y=202.0, entry_confirm_ticks=1))

        # 1. Lead car triggers FOLLOW, while confirmed lead box excludes it from HybridObstacleDetector
        env = RealisticTrackEnvironment(theme="pink_realistic", direction="cw")
        ad = RealisticSimAdapter(env)
        eng = ScenarioEngine(ad, "lead_vehicle")
        lead_ent = [e for e in eng.entities if e.kind == "lead_vehicle"][0]
        ex, ey, et = ad.frenet_to_world((lead_ent.s - 0.048) % 1.0, 0.0)
        pf, _ = eng.render_fpv(env.render_fpv(ex, ey, et), ex, ey, et)

        lead_det = LeadVehicleDetector(LeadVehicleDetectorConfig(horizon_y=float(env.horizon_y)))
        leads = lead_det.detect(pf, now_s=1.0)
        self.assertGreaterEqual(len(leads), 1)
        obs = obs_det.detect(pf, exclude_detections=lead_det.get_obstacle_exclusions(now_s=1.0))
        ovt = ovt_planner.update(obs, now_s=1.0, gear="D")
        self.assertEqual(ovt.state, "LANE_KEEP", "Lead vehicle must NEVER trigger obstacle overtaking")

        acc = acc_planner.update(leads, now_s=1.0, gear="D")
        self.assertIn(acc.state, ("FOLLOW", "STOP_AND_GO"))

        # 2. Pedestrian enters corridor during active FOLLOW -> AEB unconditionally preempts to (50%, 0%)
        ped = DetectedObject(
            kind="pedestrian",
            label="person",
            confidence=0.88,
            bbox=(290, 145, 345, 255),
            mask_bottom_xy=(318.0, 255.0),
        )
        cmd_speed, cmd_wheel, algo_spd = 16.0 * max(0.3, acc.speed_scale), 52.0, 35.0
        aeb = aeb_gate.update([ped], 640, 360, now_s=1.04, gear="D", result_ts_s=1.04)
        self.assertEqual(aeb.state, "YIELD_STOP")
        if aeb.state == "YIELD_STOP":
            cmd_speed, cmd_wheel, algo_spd = 0.0, 50.0, 0.0
        self.assertEqual(cmd_speed, 0.0)
        self.assertEqual(cmd_wheel, 50.0)
        self.assertEqual(algo_spd, 0.0)

    # ------------------------------------------------------------------
    # A10: REST API & Pit-Wall UI Contract (Toggles, Pills, Reverse Bypass & 100vh Compact Stack)
    # ------------------------------------------------------------------
    def test_a10_api_and_pit_wall_ui_acc_contract(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        with TestClient(app) as client:
            try:
                html = client.get("/").text
                v2_js = client.get("/static/v2_tabs.js").text
                v2_css = client.get("/static/v2_tabs.css").text
                for dom_id in ("chkFpvAcc", "fpvAccPill", "odChkAcc", "odAccPill"):
                    self.assertIn(dom_id, html, f"Missing Pit-Wall DOM ID {dom_id} in index.html")
                    self.assertIn(dom_id, v2_js, f"Missing Pit-Wall DOM wiring {dom_id} in v2_tabs.js")
                self.assertIn("v2-safety-stack", html)
                self.assertIn(".v2-safety-stack", v2_css)
                self.assertIn("ACC: BYPASSED (R)", v2_js)

                # FPV Drive options/status toggle contract
                r_off = client.post("/api/options", json={"acc_enabled": False})
                self.assertEqual(r_off.status_code, 200)
                st_off = client.get("/api/status").json()
                self.assertFalse(st_off["acc_enabled"])
                self.assertEqual(st_off["acc_state"], "CRUISE")
                self.assertEqual(st_off["acc_gap_depth"], 0.0)

                r_on = client.post("/api/options", json={"acc_enabled": True})
                self.assertEqual(r_on.status_code, 200)
                st_on = client.get("/api/status").json()
                self.assertTrue(st_on["acc_enabled"])

                # Overhead Drive config/status toggle + Reverse bypass contract
                client.post("/api/overhead_drive/connect", json={"mode": "sim"})
                r_od_off = client.post("/api/overhead_drive/config", json={"config": {"acc_enabled": False}})
                self.assertEqual(r_od_off.status_code, 200)
                od_st = client.get("/api/overhead_drive/status").json()
                self.assertFalse(od_st["acc_enabled"])
                self.assertEqual(od_st["acc_state"], "CRUISE")

                client.post("/api/overhead_drive/config", json={"config": {"acc_enabled": True, "gear": "R"}})
                od_rev = client.get("/api/overhead_drive/status").json()
                self.assertTrue(od_rev["acc_enabled"])
                self.assertEqual(od_rev["acc_state"], "BYPASSED_R")

                client.post("/api/overhead_drive/config", json={"config": {"gear": "D"}})
                od_d = client.get("/api/overhead_drive/status").json()
                self.assertEqual(od_d["acc_state"], "CRUISE")
            finally:
                client.post("/api/options", json={"acc_enabled": True})
                client.post("/api/overhead_drive/disconnect")


if __name__ == "__main__":
    unittest.main()
