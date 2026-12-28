"""Automated verification suite (R1-R8) for the Overhead Smart Referee."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np

from src.referee import (
    CarDetection,
    LineGate,
    OverheadCarTracker,
    RaceEngine,
    RefereeConfig,
    RefereeProcessManager,
    SyntheticCarSpec,
    SyntheticOverheadSource,
    TrackProfile,
    build_track_mask_magic_wand,
    compute_padded_homography,
    load_profile,
    sample_sticker_color,
    save_profile,
    warp_topdown,
)


class TestOverheadSmartReferee(unittest.TestCase):
    """End-to-end tests R1-R8 for calibration, tracking, race engine, and worker IPC."""

    def _setup_tracker_and_engine(
        self,
        synth: SyntheticOverheadSource,
        cfg: RefereeConfig,
    ) -> tuple[OverheadCarTracker, RaceEngine]:
        tracker = OverheadCarTracker(cfg)
        bg_td = synth.ground_truth_bg_topdown()
        mask = synth.ground_truth_track_mask()
        tracker.set_background(bg_td)
        tracker.set_track_mask(mask)

        # Sample each car's roof sticker via Click-to-Sample
        init_td, _ = synth.step(dt=0.0, return_raw=False)
        for cid, (cx, cy, _) in synth.get_car_poses_topdown().items():
            prof = sample_sticker_color(init_td, (cx, cy), name=cid)
            tracker.set_car_color(cid, prof)

        engine = RaceEngine(cfg)
        engine.configure(
            cfg,
            sector_gates=synth.ground_truth_sector_gates(),
            shared_finish_line=synth.ground_truth_shared_finish_line(),
            track_mask=mask,
        )
        return tracker, engine

    # ------------------------------------------------------------------
    # R1: Padded Homography (14% outer margin) + Profile Save/Load
    # ------------------------------------------------------------------
    def test_r1_padded_homography_and_profile_persistence(self) -> None:
        synth = SyntheticOverheadSource(padding_ratio=0.14, perspective_tilt=True)
        corners = synth.ground_truth_corners_raw()
        H = compute_padded_homography(corners, dst_w=640, dst_h=360, padding_ratio=0.14)

        # Verify corners project accurately into the padded inset rectangle
        src_pts = np.array(corners, dtype=np.float32).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(src_pts, H).reshape(-1, 2)
        expected = np.array(
            [
                [640 * 0.14, 360 * 0.14],
                [640 * 0.86, 360 * 0.14],
                [640 * 0.86, 360 * 0.86],
                [640 * 0.14, 360 * 0.86],
            ],
            dtype=np.float32,
        )
        max_err = float(np.max(np.linalg.norm(proj - expected, axis=1)))
        self.assertLess(max_err, 1.0)

        # Verify Magic Wand produces a valid road mask on the white mat
        bg_td = warp_topdown(synth.ground_truth_bg_raw(), H, 640, 360)
        poses = synth.get_car_poses_topdown()
        seed_x, seed_y, _ = poses["Car A"]
        wand_mask = build_track_mask_magic_wand(bg_td, (int(seed_x), int(seed_y)), lab_tolerance=28.0)
        self.assertGreater(int(cv2.countNonZero(wand_mask)), 15000)

        # Verify save_profile / load_profile round-trip
        with tempfile.TemporaryDirectory() as tmp:
            profile = TrackProfile(
                name="lab_track_3",
                corners_src=corners,
                homography=H.tolist(),
                sector_gates=synth.ground_truth_sector_gates(),
                shared_finish_line=synth.ground_truth_shared_finish_line(),
            )
            save_profile(Path(tmp), profile, bg_td, wand_mask)
            loaded, loaded_bg, loaded_mask = load_profile(Path(tmp), "lab_track_3")
            self.assertEqual(loaded.name, "lab_track_3")
            self.assertEqual(len(loaded.sector_gates), 3)
            self.assertIsNotNone(loaded_bg)
            self.assertIsNotNone(loaded_mask)
            self.assertEqual(loaded_bg.shape, bg_td.shape)  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # R2: Hybrid Detection + Close Overtake + Stopped AEB Car + Lighting Drift
    # ------------------------------------------------------------------
    def test_r2_hybrid_detection_overtake_stopped_and_lighting_drift(self) -> None:
        cars = [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.10,
                speed_laps_per_s=0.22,
                sticker_bgr=(30, 30, 245),  # Red (wrap-around Hue)
                lane_offset_px=-8.0,
            ),
            SyntheticCarSpec(
                car_id="Car B",
                s_start=0.14,
                speed_laps_per_s=0.0,
                sticker_bgr=(35, 240, 45),  # Green
                lane_offset_px=8.0,
                stationary=True,  # Stopped AEB car!
            ),
        ]
        synth = SyntheticOverheadSource(
            perspective_tilt=True,
            lighting_drift_l=18.0,  # Global brightness shift
            cars=cars,
        )
        cfg = RefereeConfig()
        tracker, _ = self._setup_tracker_and_engine(synth, cfg)
        H = synth.ground_truth_homography()

        dt = 1.0 / 22.0
        for _ in range(90):
            raw, _ = synth.step(dt=dt, return_raw=True)
            td = warp_topdown(raw, H, cfg.proc_width, cfg.proc_height)
            dets = tracker.process_frame(td, dt=dt)
            poses = synth.get_car_poses_topdown()

            for cid in ("Car A", "Car B"):
                self.assertIn(cid, dets)
                self.assertFalse(dets[cid].lost, f"{cid} was lost!")
                self.assertTrue(dets[cid].detected, f"{cid} should remain detected")
                err = math.hypot(dets[cid].x - poses[cid][0], dets[cid].y - poses[cid][1])
                self.assertLess(err, 12.0, f"{cid} tracking error too high: {err:.1f}px")

    # ------------------------------------------------------------------
    # R3: Motion Blur / 3-Frame Sticker Dropout Resilience
    # ------------------------------------------------------------------
    def test_r3_motion_blur_3_frame_dropout_coasting(self) -> None:
        # Drop Car A sticker for 3 consecutive frames mid-lap
        cars = [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.02,
                speed_laps_per_s=0.25,
                sticker_bgr=(30, 30, 245),
                dropout_frames={30, 31, 32},
            )
        ]
        synth = SyntheticOverheadSource(perspective_tilt=False, cars=cars)
        cfg = RefereeConfig(max_coast_frames=5, target_laps=1, race_mode="pursuit")
        tracker, engine = self._setup_tracker_and_engine(synth, cfg)

        init_pos = {cid: (p[0], p[1]) for cid, p in synth.get_car_poses_topdown().items()}
        engine.start_race(0.0, ["Car A"], init_pos)

        dt = 1.0 / 22.0
        saw_coasting = False
        for i in range(120):
            td, t_sim = synth.step(dt=dt, return_raw=False)
            dets = tracker.process_frame(td, dt=dt)
            tel = engine.update(t_sim, dets)
            if i + 1 in (30, 31, 32):
                self.assertFalse(dets["Car A"].lost, "Kalman should coast instead of losing track")
                if not dets["Car A"].detected:
                    saw_coasting = True
            if engine.race_state == "FINISHED":
                break

        self.assertTrue(saw_coasting)
        self.assertEqual(engine.winner, "Car A")
        self.assertEqual(engine.get_telemetry()["Car A"].laps, 1)

    # ------------------------------------------------------------------
    # R4: Per-Car Start (Pursuit) + 3 Sectors + Unified t_race_start
    # ------------------------------------------------------------------
    def test_r4_pursuit_per_car_start_3_laps(self) -> None:
        cars = [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.05,
                speed_laps_per_s=0.24,  # Faster
                sticker_bgr=(30, 30, 245),
                lane_offset_px=-4.0,
            ),
            SyntheticCarSpec(
                car_id="Car B",
                s_start=0.55,
                speed_laps_per_s=0.20,  # Slower, starts on opposite side
                sticker_bgr=(35, 240, 45),
                lane_offset_px=4.0,
            ),
        ]
        synth = SyntheticOverheadSource(perspective_tilt=True, cars=cars)
        cfg = RefereeConfig(race_mode="pursuit", win_condition="laps", target_laps=3)
        tracker, engine = self._setup_tracker_and_engine(synth, cfg)
        H = synth.ground_truth_homography()

        init_pos = {cid: (p[0], p[1]) for cid, p in synth.get_car_poses_topdown().items()}
        engine.start_race(0.0, ["Car A", "Car B"], init_pos)

        dt = 1.0 / 22.0
        for _ in range(380):
            raw, t_sim = synth.step(dt=dt, return_raw=True)
            td = warp_topdown(raw, H, cfg.proc_width, cfg.proc_height)
            dets = tracker.process_frame(td, dt=dt)
            engine.update(t_sim, dets)
            if engine.race_state == "FINISHED":
                break

        tels = engine.get_telemetry()
        self.assertEqual(engine.race_state, "FINISHED")
        self.assertEqual(engine.winner, "Car A")
        self.assertEqual(tels["Car A"].laps, 3)
        self.assertIsNotNone(tels["Car A"].personal_line)
        self.assertIsNotNone(tels["Car B"].personal_line)
        self.assertGreaterEqual(tels["Car B"].laps, 2)
        self.assertEqual(tels["Car A"].fouls, 0)
        self.assertEqual(tels["Car B"].fouls, 0)

    # ------------------------------------------------------------------
    # R5: Edge Cases — Start-Line Jitter, Sector Jitter & Reverse Crossing
    # ------------------------------------------------------------------
    def test_r5_edge_cases_jitter_and_reverse(self) -> None:
        # 5a. Stationary jittering car on start line -> 0 false laps
        jitter_car = [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.0,
                speed_laps_per_s=0.0,
                stationary=True,
                jitter_px=2.5,
            )
        ]
        synth = SyntheticOverheadSource(perspective_tilt=False, cars=jitter_car)
        cfg = RefereeConfig(race_mode="shared", target_laps=1)
        tracker, engine = self._setup_tracker_and_engine(synth, cfg)
        init_pos = {cid: (p[0], p[1]) for cid, p in synth.get_car_poses_topdown().items()}
        engine.start_race(0.0, ["Car A"], init_pos)

        dt = 1.0 / 22.0
        for _ in range(80):
            td, t_sim = synth.step(dt=dt, return_raw=False)
            dets = tracker.process_frame(td, dt=dt)
            engine.update(t_sim, dets)

        self.assertEqual(engine.get_telemetry()["Car A"].laps, 0)

        # 5b. Sector-line duplicate jitter + Reverse across finish line
        engine2 = RaceEngine(RefereeConfig(race_mode="shared", target_laps=2, min_lap_cooldown_s=0.5))
        gates = [
            LineGate((100.0, 0.0), (100.0, 200.0), "S1"),
            LineGate((200.0, 0.0), (200.0, 200.0), "S2"),
            LineGate((300.0, 0.0), (300.0, 200.0), "S3"),
        ]
        finish = LineGate((400.0, 0.0), (400.0, 200.0), "Finish")
        engine2.configure(engine2.cfg, sector_gates=gates, shared_finish_line=finish)
        engine2.start_race(0.0, ["Car A"], {"Car A": (50.0, 100.0)})

        def _feed(x: float, t: float) -> None:
            det = CarDetection(
                car_id="Car A", x=x, y=100.0, vx=50.0, vy=0.0, heading_rad=0.0,
                is_moving=True, detected=True, lost=False, coast_frames=0,
                off_track_pct=0.0, is_off_track=False, off_track_event=False,
            )
            engine2.update(t, {"Car A": det})

        # Jitter across S1 three times before moving to S2 -> S3 -> Finish
        _feed(110.0, 0.2)  # cross S1
        _feed(90.0, 0.4)   # jitter back across S1 (should be deduplicated!)
        _feed(115.0, 0.6)  # cross S1 again (should be deduplicated!)
        _feed(210.0, 1.0)  # cross S2
        _feed(310.0, 1.4)  # cross S3 -> lap armed!
        _feed(410.0, 1.8)  # cross Finish forward -> Lap 1
        self.assertEqual(engine2.get_telemetry()["Car A"].laps, 1)

        # Now reverse back across Finish and forward again without sectors -> must stay 1
        _feed(390.0, 2.5)
        _feed(415.0, 3.2)
        self.assertEqual(engine2.get_telemetry()["Car A"].laps, 1)

    # ------------------------------------------------------------------
    # R6: Off-Track 80% + Parallax + Debounce (1 Event per Excursion)
    # ------------------------------------------------------------------
    def test_r6_off_track_80_pct_parallax_and_debounce(self) -> None:
        # Road half-width=28, parallax=10 -> legal half-width=38.
        # Car width=18 -> at lat=34 (~30% outside), must be 0 fouls.
        # At lat=62 (100% outside, still visible in 14% padding!), must be 1 foul.
        cars = [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.05,
                speed_laps_per_s=0.14,
                sticker_bgr=(30, 30, 245),
                excursions=[
                    (0.5, 1.3, 34.0),   # Edge riding (<80% off-track) -> 0 fouls
                    (2.0, 3.0, 62.0),   # Full off-track (>80%) -> exactly 1 foul
                ],
            )
        ]
        synth = SyntheticOverheadSource(
            padding_ratio=0.14,
            road_half_width_px=28.0,
            perspective_tilt=True,
            cars=cars,
        )
        cfg = RefereeConfig(
            off_track_threshold_pct=0.80,
            parallax_margin_px=10,
            off_track_debounce_frames=3,
        )
        tracker, engine = self._setup_tracker_and_engine(synth, cfg)
        H = synth.ground_truth_homography()

        init_pos = {cid: (p[0], p[1]) for cid, p in synth.get_car_poses_topdown().items()}
        engine.start_race(0.0, ["Car A"], init_pos)

        dt = 1.0 / 22.0
        fouls_after_edge = 0
        for _ in range(95):
            raw, t_sim = synth.step(dt=dt, return_raw=True)
            td = warp_topdown(raw, H, cfg.proc_width, cfg.proc_height)
            dets = tracker.process_frame(td, dt=dt)
            engine.update(t_sim, dets)
            if 1.4 <= t_sim <= 1.5:
                fouls_after_edge = engine.get_telemetry()["Car A"].fouls
            # Even during full excursion, car must remain visible (not LOST) thanks to padding
            self.assertFalse(dets["Car A"].lost, f"Car lost at t={t_sim:.2f}s (padding too small)")

        self.assertEqual(fouls_after_edge, 0, "Edge riding (<80%) must not trigger a foul")
        self.assertEqual(engine.get_telemetry()["Car A"].fouls, 1, "Full excursion must count as exactly 1 foul")

    # ------------------------------------------------------------------
    # R7: Head-to-Head Photo-Finish Sub-Frame Linear Interpolation
    # ------------------------------------------------------------------
    def test_r7_head_to_head_photo_finish_interpolation(self) -> None:
        cfg = RefereeConfig(race_mode="shared", win_condition="laps", target_laps=1)
        engine = RaceEngine(cfg)
        gates = [
            LineGate((100.0, 0.0), (100.0, 200.0), "S1"),
            LineGate((200.0, 0.0), (200.0, 200.0), "S2"),
            LineGate((300.0, 0.0), (300.0, 200.0), "S3"),
        ]
        finish = LineGate((400.0, 0.0), (400.0, 200.0), "Finish")
        engine.configure(cfg, sector_gates=gates, shared_finish_line=finish)
        engine.start_race(0.0, ["Car A", "Car B"], {"Car A": (50.0, 80.0), "Car B": (50.0, 120.0)})

        def _det(cid: str, x: float, y: float) -> CarDetection:
            return CarDetection(
                car_id=cid, x=x, y=y, vx=200.0, vy=0.0, heading_rad=0.0,
                is_moving=True, detected=True, lost=False, coast_frames=0,
                off_track_pct=0.0, is_off_track=False, off_track_event=False,
            )

        # Arm both cars through S1 -> S2 -> S3
        for x, t in ((110.0, 1.0), (210.0, 2.0), (310.0, 3.0)):
            engine.update(t, {"Car A": _det("Car A", x, 80.0), "Car B": _det("Car B", x, 120.0)})

        # Frame just before finish (t=4.00): Car B is closer to x=400 than Car A
        engine.update(4.00, {"Car A": _det("Car A", 392.0, 80.0), "Car B": _det("Car B", 397.0, 120.0)})
        # Same frame crosses x=400 (t=4.05): both cross, Car B crosses ~0.025s earlier!
        engine.update(4.05, {"Car A": _det("Car A", 402.0, 80.0), "Car B": _det("Car B", 407.0, 120.0)})

        self.assertEqual(engine.race_state, "FINISHED")
        self.assertEqual(engine.winner, "Car B")
        self.assertIsNotNone(engine.win_gap_s)
        self.assertAlmostEqual(float(engine.win_gap_s), 0.025, delta=0.005)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # R8: Multiprocessing Worker Isolation & Tear-Free SharedMemory
    # ------------------------------------------------------------------
    def test_r8_multiprocessing_worker_isolation_and_clean_shutdown(self) -> None:
        mgr = RefereeProcessManager()
        try:
            mgr.ensure_started()
            self.assertTrue(mgr.is_running())
            mgr.send_command({"action": "start_race"})

            # Wait up to 6s for first frames & status from spawned worker
            deadline = time.perf_counter() + 6.0
            jpeg_bytes = None
            status = {}
            while time.perf_counter() < deadline:
                _, jpg = mgr.get_latest_jpeg()
                st = mgr.get_status()
                if jpg is not None and st.get("race_state") == "RACING":
                    jpeg_bytes = jpg
                    status = st
                    break
                time.sleep(0.05)

            self.assertIsNotNone(jpeg_bytes, "Worker did not publish a JPEG frame")
            assert jpeg_bytes is not None
            # Verify intact JPEG SOI and EOI markers (tear-free!)
            self.assertTrue(jpeg_bytes.startswith(b"\xff\xd8"))
            self.assertTrue(jpeg_bytes.endswith(b"\xff\xd9"))
            self.assertEqual(status.get("race_state"), "RACING")
            self.assertTrue(status.get("running"))
        finally:
            mgr.shutdown()

        self.assertFalse(mgr.is_running())

    def test_r8b_fastapi_referee_endpoints(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        with TestClient(app) as client:
            r_html = client.get("/")
            self.assertEqual(r_html.status_code, 200)
            self.assertIn("Overhead Referee", r_html.text)

            r_st = client.get("/api/referee/status")
            self.assertEqual(r_st.status_code, 200)
            self.assertFalse(r_st.json()["running"])

            r_start = client.post("/api/referee/start", json={"source": "synthetic"})
            self.assertEqual(r_start.status_code, 200)
            self.assertTrue(r_start.json()["ok"])

            r_cfg = client.post(
                "/api/referee/config",
                json={"config": {"off_track_threshold_pct": 0.80, "parallax_margin_px": 10}},
            )
            self.assertEqual(r_cfg.status_code, 200)

            r_stop = client.post("/api/referee/stop")
            self.assertEqual(r_stop.status_code, 200)
            self.assertFalse(r_stop.json()["running"])

    # ------------------------------------------------------------------
    # R9: Solo Mode (Stickerless), Stable LPM & OverheadWorldState Contract
    # ------------------------------------------------------------------
    def test_r9_solo_mode_and_stable_lpm(self) -> None:
        from src.referee.vision_layer import OverheadVisionLayer

        # Stickerless dark car (body_bgr == sticker_bgr, no color profile sampled!)
        cars = [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.05,
                speed_laps_per_s=0.25,  # 4.0 s/lap -> 15.0 LPM
                body_bgr=(45, 45, 50),
                sticker_bgr=(45, 45, 50),
            )
        ]
        synth = SyntheticOverheadSource(perspective_tilt=True, cars=cars)
        cfg = RefereeConfig(
            participant_mode="solo",
            race_mode="pursuit",
            win_condition="laps",
            target_laps=2,
            min_lap_cooldown_s=1.0,
        )
        vision = OverheadVisionLayer(cfg)
        vision.set_corners(synth.ground_truth_corners_raw())
        vision.set_background_raw(synth.ground_truth_bg_raw())
        vision.set_track_mask(synth.ground_truth_track_mask())

        # Frame 0 stationary check: heading_valid must be False and heading_rad must be None
        raw0, t0 = synth.step(dt=0.0, return_raw=True)
        _, dets0, ws0 = vision.step(raw0, timestamp_s=t0, dt=1.0 / 22.0, source="synthetic")
        self.assertIn("Car A", ws0.cars)
        self.assertNotIn("Car B", ws0.cars)
        self.assertFalse(ws0.cars["Car A"].heading_valid)
        self.assertIsNone(ws0.cars["Car A"].heading_rad)
        self.assertIsInstance(ws0.to_dict(), dict)

        engine = RaceEngine(cfg)
        engine.configure(
            cfg,
            sector_gates=synth.ground_truth_sector_gates(),
            shared_finish_line=synth.ground_truth_shared_finish_line(),
            track_mask=synth.ground_truth_track_mask(),
        )
        init_pos = {"Car A": (dets0["Car A"].x, dets0["Car A"].y)}
        engine.start_race(0.0, ["Car A", "Car B"], init_pos)  # Car B must be ignored in solo

        dt = 1.0 / 22.0
        lpm_before_lap1: list[float] = []
        lpm_between_lap1_and_2: set[float] = set()
        for _ in range(260):
            raw, t_sim = synth.step(dt=dt, return_raw=True)
            _, dets, ws = vision.step(raw, timestamp_s=t_sim, dt=dt, source="synthetic")
            tels = engine.update(t_sim, dets)
            self.assertNotIn("Car B", tels)
            tel_a = tels["Car A"]
            if tel_a.laps == 0:
                lpm_before_lap1.append(tel_a.lpm)
            elif tel_a.laps == 1:
                lpm_between_lap1_and_2.add(tel_a.lpm)
            if engine.race_state == "FINISHED":
                break

        self.assertTrue(all(v == 0.0 for v in lpm_before_lap1))
        # LPM must not jitter between lap 1 and lap 2 (single constant value)
        self.assertEqual(len(lpm_between_lap1_and_2), 1)
        tel_final = engine.get_telemetry()["Car A"]
        self.assertEqual(tel_final.laps, 2)
        self.assertAlmostEqual(tel_final.lpm, 15.0, delta=0.8)
        self.assertEqual(tel_final.final_lpm, tel_final.lpm)

    # ------------------------------------------------------------------
    # R10: Spur-Pruned Centerline, Hairpin-Safe Auto-Sectors & Shared Line
    # ------------------------------------------------------------------
    def test_r10_centerline_auto_sectors_and_shared_line(self) -> None:
        from src.referee.calibration import (
            auto_place_sectors_from_finish,
            extract_ordered_centerline,
        )

        synth = SyntheticOverheadSource(perspective_tilt=False)
        mask = synth.ground_truth_track_mask()

        # Inject a stray dead-end spur & a small internal hole to verify spur pruning + hole fill
        noisy_mask = mask.copy()
        cv2.line(noisy_mask, (160, 180), (110, 180), 255, 8)  # dead-end spur
        cv2.circle(noisy_mask, (320, 90), 5, 0, -1)  # small internal speck

        wps, mean_hw = extract_ordered_centerline(noisy_mask, num_waypoints=200)
        self.assertEqual(len(wps), 200)
        self.assertGreater(mean_hw, 15.0)
        # Closed loop check: last waypoint smoothly connects back to first
        close_gap = math.hypot(wps[-1][0] - wps[0][0], wps[-1][1] - wps[0][1])
        self.assertLess(close_gap, 18.0)

        # Broken non-closed mask must degrade gracefully (has_centerline=False)
        broken_mask = np.zeros_like(mask)
        cv2.line(broken_mask, (100, 180), (500, 180), 255, 30)
        wps_broken, _ = extract_ordered_centerline(broken_mask)
        self.assertEqual(wps_broken, [])

        # Auto-place S1/S2/S3 from a slightly angled Shared Finish Line
        shared_fin = synth.ground_truth_shared_finish_line()
        angled_fin = LineGate(
            p1=(shared_fin.p1[0] + 6.0, shared_fin.p1[1] - 4.0),
            p2=(shared_fin.p2[0] - 6.0, shared_fin.p2[1] + 4.0),
            label="Finish",
        )
        gates = auto_place_sectors_from_finish(
            wps, angled_fin, mask, parallax_margin_px=10, max_half_len_px=52.0
        )
        self.assertEqual(len(gates), 3)
        for idx, g in enumerate(gates, start=1):
            self.assertEqual(g.label, f"S{idx}")
            gate_len = math.hypot(g.p2[0] - g.p1[0], g.p2[1] - g.p1[1])
            self.assertLessEqual(gate_len, 105.0)  # clamped <= 2 * 52px
            self.assertGreaterEqual(gate_len, 45.0)

        # Verify 2-car Shared-Line race works end-to-end with auto-placed sectors
        cfg = RefereeConfig(
            participant_mode="head_to_head",
            race_mode="shared",
            win_condition="laps",
            target_laps=1,
        )
        tracker, engine = self._setup_tracker_and_engine(synth, cfg)
        engine.configure(cfg, sector_gates=gates, shared_finish_line=angled_fin, track_mask=mask)
        init_pos = {cid: (p[0], p[1]) for cid, p in synth.get_car_poses_topdown().items()}
        engine.start_race(0.0, ["Car A", "Car B"], init_pos)

        dt = 1.0 / 22.0
        for _ in range(200):
            td, t_sim = synth.step(dt=dt, return_raw=False)
            dets = tracker.process_frame(td, dt=dt)
            engine.update(t_sim, dets)
            if engine.race_state == "FINISHED":
                break

        self.assertEqual(engine.race_state, "FINISHED")
        self.assertEqual(engine.winner, "Car A")

    # ------------------------------------------------------------------
    # R11: Typed Informational Off-Track Fouls & 30s AEB Stop Compatibility
    # ------------------------------------------------------------------
    def test_r11_typed_foul_events_and_aeb_stop_compatibility(self) -> None:
        # Part A: Stationary AEB car inside track for 30s (660 frames @ 22 FPS) -> 0 fouls
        aeb_car = [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.10,
                speed_laps_per_s=0.0,
                stationary=True,
                body_bgr=(45, 45, 50),
                sticker_bgr=(30, 30, 245),
            )
        ]
        synth_aeb = SyntheticOverheadSource(perspective_tilt=False, cars=aeb_car)
        cfg_aeb = RefereeConfig(participant_mode="solo", race_mode="pursuit", win_condition="timed", race_duration_s=60.0)
        tracker_aeb, engine_aeb = self._setup_tracker_and_engine(synth_aeb, cfg_aeb)
        init_pos = {cid: (p[0], p[1]) for cid, p in synth_aeb.get_car_poses_topdown().items()}
        engine_aeb.start_race(0.0, ["Car A"], init_pos)

        dt_aeb = 0.10
        for _ in range(300):  # 30.0 seconds stopped on track
            td, t_sim = synth_aeb.step(dt=dt_aeb, return_raw=False)
            dets = tracker_aeb.process_frame(td, dt=dt_aeb)
            engine_aeb.update(t_sim, dets)
            self.assertFalse(dets["Car A"].lost, "Stopped AEB car must stay tracked for 30s")

        tel_aeb = engine_aeb.get_telemetry()["Car A"]
        self.assertEqual(tel_aeb.fouls, 0)
        self.assertEqual(tel_aeb.foul_events, [])

        # Part B: Full >=80% off-track excursion triggers exactly 1 typed informational FoulEvent
        dt = 1.0 / 22.0
        cars_foul = [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.05,
                speed_laps_per_s=0.20,
                sticker_bgr=(30, 30, 245),
                excursions=[(0.6, 1.4, 52.0)],  # 100% outside legal_mask, inside 14% padding
            ),
            SyntheticCarSpec(
                car_id="Car B",
                s_start=0.55,
                speed_laps_per_s=0.15,  # slower, clean
                sticker_bgr=(35, 240, 45),
            ),
        ]
        synth_f = SyntheticOverheadSource(perspective_tilt=False, cars=cars_foul)
        cfg_f = RefereeConfig(
            participant_mode="head_to_head",
            race_mode="pursuit",
            win_condition="laps",
            target_laps=1,
            off_track_threshold_pct=0.80,
            parallax_margin_px=10,
            off_track_debounce_frames=3,
        )
        tracker_f, engine_f = self._setup_tracker_and_engine(synth_f, cfg_f)
        init_f = {cid: (p[0], p[1]) for cid, p in synth_f.get_car_poses_topdown().items()}
        engine_f.start_race(0.0, ["Car A", "Car B"], init_f)

        for _ in range(180):
            td, t_sim = synth_f.step(dt=dt, return_raw=False)
            dets = tracker_f.process_frame(td, dt=dt)
            engine_f.update(t_sim, dets)
            if engine_f.race_state == "FINISHED":
                break

        tel_a = engine_f.get_telemetry()["Car A"]
        self.assertEqual(tel_a.fouls, 1)
        self.assertEqual(len(tel_a.foul_events), 1)
        ev = tel_a.foul_events[0]
        self.assertEqual(ev["foul_type"], "off_track")
        self.assertEqual(ev["penalty_s"], 0.0)
        self.assertGreaterEqual(ev["value"], 0.80)
        self.assertGreater(ev["race_elapsed_s"], 0.5)
        # Informational only: faster Car A still wins despite 1 foul
        self.assertEqual(engine_f.winner, "Car A")

    # ------------------------------------------------------------------
    # R12: 4-Corner ArUco Auto-Corners (Marker Centers) & Manual Fallback
    # ------------------------------------------------------------------
    def test_r12_aruco_auto_corners_and_manual_fallback(self) -> None:
        from src.referee import detect_aruco_corners

        synth = SyntheticOverheadSource(
            padding_ratio=0.14,
            perspective_tilt=True,
            draw_aruco_corners=True,
        )
        raw_bg = synth.ground_truth_bg_raw()
        gt_corners = synth.ground_truth_corners_raw()

        det_corners, found, missing = detect_aruco_corners(raw_bg)
        self.assertIsNotNone(det_corners)
        self.assertEqual(found, [0, 1, 2, 3])
        self.assertEqual(missing, [])
        assert det_corners is not None

        # Verify detected marker centers match ground-truth corners within < 2.5 px
        errs = [
            math.hypot(d[0] - g[0], d[1] - g[1])
            for d, g in zip(det_corners, gt_corners)
        ]
        self.assertLess(max(errs), 2.5)

        # Verify padded Homography from ArUco centers projects accurately
        H = compute_padded_homography(det_corners, dst_w=640, dst_h=360, padding_ratio=0.14)
        self.assertEqual(H.shape, (3, 3))

        # Graceful fallback when a corner marker is occluded (< 4 markers)
        occluded = raw_bg.copy()
        tl_x, tl_y = int(round(gt_corners[0][0])), int(round(gt_corners[0][1]))
        cv2.rectangle(occluded, (tl_x - 30, tl_y - 30), (tl_x + 30, tl_y + 30), (200, 200, 200), -1)
        det_occ, found_occ, missing_occ = detect_aruco_corners(occluded)
        self.assertIsNone(det_occ)
        self.assertIn(0, missing_occ)
        self.assertEqual(len(found_occ), 3)

    # ------------------------------------------------------------------
    # R13: Auto Track Mask, Clear Step & Windows Camera Discovery
    # ------------------------------------------------------------------
    def test_r13_auto_track_mask_clear_step_and_camera_discovery(self) -> None:
        from src.referee import auto_detect_track_mask, parse_dshow_video_devices

        # 1. Auto track mask on white/black-bordered synthetic track
        synth = SyntheticOverheadSource(perspective_tilt=False)
        bg_td = synth.ground_truth_bg_topdown()
        gt_mask = synth.ground_truth_track_mask()

        auto_mask = auto_detect_track_mask(bg_td)
        self.assertIsNotNone(auto_mask)
        assert auto_mask is not None
        inter = int(cv2.countNonZero(cv2.bitwise_and(auto_mask, gt_mask)))
        union = int(cv2.countNonZero(cv2.bitwise_or(auto_mask, gt_mask)))
        iou = inter / max(1, union)
        self.assertGreater(iou, 0.85)

        # 2. Dark featureless frame -> auto_detect_track_mask returns None (non-destructive fallback)
        dark_img = np.full((360, 640, 3), 30, dtype=np.uint8)
        self.assertIsNone(auto_detect_track_mask(dark_img))

        # 3. DirectShow ffmpeg device parser (1-to-1 aligned with CAP_DSHOW indices)
        sample_stderr = (
            '[in#0] "Integrated Camera" (video)\n'
            '[in#0]   Alternative name "@device_pnp_1"\n'
            '[in#0] "USB Camera" (video)\n'
            '[in#0] "Microphone (Usb Audio Device)" (audio)\n'
        )
        cams = parse_dshow_video_devices(sample_stderr)
        self.assertEqual(
            cams,
            [
                {"index": 0, "name": "Integrated Camera"},
                {"index": 1, "name": "USB Camera"},
            ],
        )

    # ------------------------------------------------------------------
    # R14: Isolated Race Artifact Export (JSON, CSV, raw & overlay MP4s)
    # ------------------------------------------------------------------
    def test_r14_isolated_race_artifact_export(self) -> None:
        import csv
        import json
        from src.referee import RaceArtifactRecorder

        synth = SyntheticOverheadSource(perspective_tilt=True)
        H = synth.ground_truth_homography()

        with tempfile.TemporaryDirectory() as tmp:
            rec = RaceArtifactRecorder(base_dir=Path(tmp))
            out_dir = rec.start(participant_mode="solo", fps=20.0, record_video=True)
            self.assertTrue(rec.active)

            # Enqueue 12 frames (raw unwarped vs topdown annotated overlay)
            for idx in range(12):
                raw_fr, _ = synth.step(dt=1.0 / 20.0, return_raw=True)
                ov_fr = warp_topdown(raw_fr, H, 640, 360)
                cv2.rectangle(ov_fr, (0, 0), (640, 28), (18, 22, 30), -1)
                cv2.putText(ov_fr, f"REFEREE | SOLO | F{idx}", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                rec.enqueue_frames(raw_fr, ov_fr)
                # Mutate raw_fr after enqueue to verify recorder copied safely
                raw_fr[:] = 0

            summary = {
                "source": "synthetic",
                "participant_mode": "solo",
                "race_mode": "pursuit",
                "win_condition": "laps",
                "race_elapsed_s": 12.0,
                "winner": "Car A",
                "win_gap_s": None,
                "win_reason": "Car A finished",
                "cars": {
                    "Car A": {
                        "laps": 3,
                        "lpm": 15.0,
                        "final_lpm": 15.0,
                        "best_lap_s": 3.9,
                        "last_lap_s": 4.0,
                        "fouls": 0,
                        "finished": True,
                        "finish_time_s": 12.0,
                    }
                },
            }
            final_dir = rec.finalize(summary)
            self.assertEqual(final_dir, out_dir)
            self.assertFalse(rec.active)

            # Verify summary.json & summary.csv
            s_json = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s_json["recorded_fps"], 20.0)
            self.assertEqual(s_json["recorded_frames"], 12)
            self.assertEqual(s_json["cars"]["Car A"]["lpm"], 15.0)

            with (out_dir / "summary.csv").open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["car_id"], "Car A")
            self.assertEqual(rows[0]["laps"], "3")

            # Open BOTH exported MP4s back with cv2.VideoCapture and verify frames
            cap_raw = cv2.VideoCapture(str(out_dir / "raw_overhead.mp4"))
            cap_ov = cv2.VideoCapture(str(out_dir / "overlay_overhead.mp4"))
            try:
                self.assertTrue(cap_raw.isOpened())
                self.assertTrue(cap_ov.isOpened())
                ok_r, fr_r = cap_raw.read()
                ok_o, fr_o = cap_ov.read()
                self.assertTrue(ok_r and fr_r is not None)
                self.assertTrue(ok_o and fr_o is not None)
                # Raw must NOT be all-black (proving .copy() protected it from post-enqueue mutation)
                self.assertGreater(float(np.mean(fr_r)), 40.0)
                # Overlay top HUD bar (y=0..25) is dark (18,22,30), whereas raw top-left is studio floor (~95+)
                self.assertLess(float(np.mean(fr_o[:24, :200])), 40.0)
                self.assertGreater(float(np.mean(fr_r[:24, :200])), 60.0)
            finally:
                cap_raw.release()
                cap_ov.release()

    # ------------------------------------------------------------------
    # R15: Synthetic Solo Live Worker — Parked -> ARMED -> Cross Start -> Lap & LPM
    # ------------------------------------------------------------------
    def test_r15_synthetic_solo_armed_start_line_and_laps(self) -> None:
        mgr = RefereeProcessManager()
        try:
            mgr.ensure_started()
            mgr.send_command({"action": "set_source", "source": "synthetic"})
            mgr.send_command(
                {
                    "action": "update_config",
                    "config": {
                        "participant_mode": "solo",
                        "race_mode": "shared",
                        "win_condition": "laps",
                        "target_laps": 1,
                        "record_race": False,
                    },
                }
            )
            # Wait for parked Solo status
            t0 = time.perf_counter()
            parked_pos = None
            while time.perf_counter() - t0 < 5.0:
                st = mgr.get_status()
                ws = mgr.get_world_state()
                if (
                    st.get("running")
                    and st.get("participant_mode") == "solo"
                    and st.get("has_shared_line")
                    and ws
                    and list(ws.get("cars", {}).keys()) == ["Car A"]
                ):
                    car_a = ws["cars"]["Car A"]
                    parked_pos = (car_a["x"], car_a["y"])
                    break
                time.sleep(0.05)

            self.assertIsNotNone(parked_pos, "Solo synthetic should render only Car A")
            time.sleep(0.25)
            ws2 = mgr.get_world_state()
            assert ws2 is not None and parked_pos is not None
            car_a2 = ws2["cars"]["Car A"]
            # Must remain parked while IDLE
            self.assertLess(math.hypot(car_a2["x"] - parked_pos[0], car_a2["y"] - parked_pos[1]), 2.0)

            # Start Race -> transitions ARMED -> RACING on Start/Finish crossing -> FINISHED at 1 lap
            mgr.send_command({"action": "start_race"})
            saw_racing = False
            finished_st: dict = {}
            deadline = time.perf_counter() + 14.0
            while time.perf_counter() < deadline:
                st = mgr.get_status()
                if st.get("race_state") == "RACING" and st.get("race_elapsed_s", 0.0) > 0.0:
                    saw_racing = True
                if st.get("race_state") == "FINISHED":
                    finished_st = st
                    break
                time.sleep(0.08)

            self.assertTrue(saw_racing, "Race did not transition from ARMED to RACING on Start/Finish crossing")
            self.assertEqual(finished_st.get("race_state"), "FINISHED")
            self.assertEqual(finished_st.get("winner"), "Car A")
            cars = finished_st.get("cars", {})
            self.assertEqual(list(cars.keys()), ["Car A"])
            self.assertEqual(cars["Car A"]["laps"], 1)
            self.assertGreater(cars["Car A"]["lpm"], 0.0)
            self.assertIsNotNone(finished_st.get("last_export_id"))
        finally:
            mgr.shutdown()

    # ------------------------------------------------------------------
    # R16: Uploaded Video Starts PAUSED on Frame 0 and Supports Seek
    # ------------------------------------------------------------------
    def test_r16_uploaded_video_paused_frame0_and_seek(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app
        from src.referee.worker import UPLOADS_DIR

        test_fname = "test_r16_upload.mp4"
        uploaded_dest = UPLOADS_DIR / test_fname
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / test_fname
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 15.0, (320, 180))
            for i in range(12):
                frame = np.full((180, 320, 3), (20 + i * 15, 60, 100), dtype=np.uint8)
                writer.write(frame)
            writer.release()

            with TestClient(app) as client:
                try:
                    with vid_path.open("rb") as fh:
                        resp = client.post(
                            "/api/referee/upload_video",
                            files={"file": (test_fname, fh, "video/mp4")},
                        )
                    self.assertEqual(resp.status_code, 200)
                    body = resp.json()
                    self.assertTrue(body["ok"])
                    self.assertEqual(body["source"], f"upload:{test_fname}")

                    # Wait for worker to load frame 0 in PAUSED state
                    st = {}
                    deadline = time.perf_counter() + 6.0
                    while time.perf_counter() < deadline:
                        st = client.get("/api/referee/status").json()
                        if st.get("source") == f"upload:{test_fname}" and st.get("video_total_frames", 0) >= 10:
                            break
                        time.sleep(0.08)

                    self.assertEqual(st.get("source"), f"upload:{test_fname}")
                    self.assertTrue(st.get("video_paused"), "Uploaded video must start PAUSED on Frame 0")
                    self.assertEqual(st.get("video_frame"), 0)

                    # Seek to frame 5 while paused
                    r_seek = client.post("/api/referee/video_seek", json={"frame": 5})
                    self.assertEqual(r_seek.status_code, 200)
                    deadline = time.perf_counter() + 4.0
                    while time.perf_counter() < deadline:
                        st = client.get("/api/referee/status").json()
                        if st.get("video_frame") == 5:
                            break
                        time.sleep(0.06)
                    self.assertEqual(st.get("video_frame"), 5)
                    self.assertTrue(st.get("video_paused"))
                finally:
                    client.post("/api/referee/stop")
                    if uploaded_dest.exists():
                        uploaded_dest.unlink()

    # ------------------------------------------------------------------
    # R17: Race Export ZIP Download Endpoint
    # ------------------------------------------------------------------
    def test_r17_race_export_zip_download(self) -> None:
        import io
        import shutil
        import zipfile
        from fastapi.testclient import TestClient
        from src.app import app
        from src.referee.exporter import EXPORTS_ROOT, RaceArtifactRecorder

        rec = RaceArtifactRecorder(base_dir=EXPORTS_ROOT)
        out_dir = rec.start(participant_mode="solo", fps=20.0, record_video=True)
        try:
            fr = np.full((180, 320, 3), 120, dtype=np.uint8)
            for _ in range(4):
                rec.enqueue_frames(fr, fr)
            final_dir = rec.finalize({"winner": "Car A", "cars": {"Car A": {"laps": 1, "lpm": 10.0}}})
            self.assertIsNotNone(final_dir)
            assert final_dir is not None
            race_id = final_dir.name

            with TestClient(app) as client:
                resp = client.get(f"/api/referee/exports/{race_id}/download")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("content-type"), "application/zip")
                self.assertIn(f"{race_id}.zip", resp.headers.get("content-disposition", ""))

                with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
                    names = set(zf.namelist())
                    self.assertTrue(
                        {"summary.json", "summary.csv", "raw_overhead.mp4", "overlay_overhead.mp4"}.issubset(names)
                    )
                    for fname in ("summary.json", "summary.csv", "raw_overhead.mp4", "overlay_overhead.mp4"):
                        self.assertGreater(zf.getinfo(fname).file_size, 0)

                # Safety: reject invalid race_id / non-existent export
                bad = client.get("/api/referee/exports/uploads/download")
                self.assertEqual(bad.status_code, 400)
                missing = client.get("/api/referee/exports/nonexistent_race_999/download")
                self.assertEqual(missing.status_code, 404)
        finally:
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # R18: End-to-End ZIP Download Using Exact last_export_id from /status
    # ------------------------------------------------------------------
    def test_r18_end_to_end_export_zip_from_status_id(self) -> None:
        import io
        import shutil
        import zipfile
        from fastapi.testclient import TestClient
        from src.app import app
        from src.referee.exporter import EXPORTS_ROOT

        created_dir: Path | None = None
        with TestClient(app) as client:
            try:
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
                time.sleep(0.3)
                client.post("/api/referee/race/start", json={})

                st: dict = {}
                deadline = time.perf_counter() + 14.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/referee/status").json()
                    if st.get("race_state") == "FINISHED" and st.get("last_export_id"):
                        break
                    time.sleep(0.1)

                export_id = st.get("last_export_id")
                self.assertIsNotNone(export_id, "Finished race must populate last_export_id")
                assert isinstance(export_id, str)
                self.assertNotIn("/", export_id)
                self.assertNotIn("\\", export_id)
                created_dir = EXPORTS_ROOT / export_id

                dl = client.get(f"/api/referee/exports/{export_id}/download")
                self.assertEqual(dl.status_code, 200)
                self.assertEqual(dl.headers.get("content-type"), "application/zip")
                with zipfile.ZipFile(io.BytesIO(dl.content), "r") as zf:
                    names = set(zf.namelist())
                    self.assertTrue(
                        {"summary.json", "summary.csv", "raw_overhead.mp4", "overlay_overhead.mp4"}.issubset(names)
                    )
                    for fname in ("summary.json", "summary.csv", "raw_overhead.mp4", "overlay_overhead.mp4"):
                        self.assertGreater(zf.getinfo(fname).file_size, 0)
            finally:
                client.post("/api/referee/stop")
                if created_dir is not None and created_dir.exists():
                    shutil.rmtree(created_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # R19: User-Drawn Custom Start/Finish Line Preserved on Start Race
    # ------------------------------------------------------------------
    def test_r19_custom_shared_finish_line_preserved_on_start_race(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        # Place custom finish line on the left side of the synthetic oval (s ~ 0.50, x ~ 160, y ~ 180)
        custom_p1 = [125.0, 180.0]
        custom_p2 = [195.0, 180.0]

        with TestClient(app) as client:
            try:
                client.post("/api/referee/start", json={"source": "synthetic"})
                client.post(
                    "/api/referee/config",
                    json={"config": {"participant_mode": "solo", "race_mode": "shared", "record_race": False}},
                )
                time.sleep(0.3)

                r_line = client.post(
                    "/api/referee/shared_line",
                    json={"gate": {"p1": custom_p1, "p2": custom_p2, "label": "Finish"}, "auto_sectors": True},
                )
                self.assertEqual(r_line.status_code, 200)

                # Wait for custom finish line to be applied and Car A to park behind it (left side, x < 300)
                st: dict = {}
                deadline = time.perf_counter() + 4.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/referee/status").json()
                    sf = st.get("shared_finish_line")
                    if sf and abs(sf["p1"][0] - 125.0) < 1.0:
                        break
                    time.sleep(0.08)

                sf = st.get("shared_finish_line")
                self.assertIsNotNone(sf)
                self.assertAlmostEqual(sf["p1"][0], 125.0, delta=0.5)
                self.assertAlmostEqual(sf["p2"][0], 195.0, delta=0.5)

                ws = client.get("/api/referee/world_state").json().get("world_state") or {}
                car_a_x = ws.get("cars", {}).get("Car A", {}).get("x", 999.0)
                self.assertLess(car_a_x, 300.0, "Car A should park behind the custom left-side Start/Finish line")

                # Press Start Race and verify custom finish line is NOT reset to default
                client.post("/api/referee/race/start", json={})
                time.sleep(0.4)
                st_after = client.get("/api/referee/status").json()
                sf_after = st_after.get("shared_finish_line")
                self.assertIsNotNone(sf_after)
                self.assertAlmostEqual(sf_after["p1"][0], 125.0, delta=0.5)
                self.assertAlmostEqual(sf_after["p2"][0], 195.0, delta=0.5)
                self.assertEqual(st_after.get("sector_count"), 3)
            finally:
                client.post("/api/referee/stop")

    # ------------------------------------------------------------------
    # R20: Auto 4C & Auto Mask Exclusivity & Clear Feedback Messages
    # ------------------------------------------------------------------
    def test_r20_auto_calibration_mode_transitions_and_feedback(self) -> None:
        from fastapi.testclient import TestClient
        from src.app import app

        with TestClient(app) as client:
            try:
                client.post("/api/referee/start", json={"source": "synthetic"})
                time.sleep(0.4)

                # 1. Auto 4C on synthetic (has ArUco markers) -> corners_mode == "auto"
                client.post("/api/referee/auto_corners", json={})
                st: dict = {}
                deadline = time.perf_counter() + 4.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/referee/status").json()
                    if st.get("corners_mode") == "auto":
                        break
                    time.sleep(0.08)
                self.assertEqual(st.get("corners_mode"), "auto")
                self.assertTrue(st.get("aruco_calibrated"))
                self.assertIn("ArUco", st.get("last_message", ""))

                # 2. Manual 4C overrides Auto -> corners_mode == "manual", aruco_calibrated == False
                client.post(
                    "/api/referee/corners",
                    json={"corners": [[90, 50], [550, 50], [550, 310], [90, 310]]},
                )
                deadline = time.perf_counter() + 4.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/referee/status").json()
                    if st.get("corners_mode") == "manual":
                        break
                    time.sleep(0.08)
                self.assertEqual(st.get("corners_mode"), "manual")
                self.assertFalse(st.get("aruco_calibrated"))

                # 3. Auto Mask -> mask_mode == "auto"
                client.post("/api/referee/auto_mask", json={})
                deadline = time.perf_counter() + 4.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/referee/status").json()
                    if st.get("mask_mode") == "auto":
                        break
                    time.sleep(0.08)
                self.assertEqual(st.get("mask_mode"), "auto")
                self.assertIn("Auto track mask", st.get("last_message", ""))

                # 4. Manual Magic Wand overrides Auto Mask -> mask_mode == "manual"
                client.post("/api/referee/mask/magic_wand", json={"x": 480.0, "y": 180.0, "tolerance": 28.0})
                deadline = time.perf_counter() + 4.0
                while time.perf_counter() < deadline:
                    st = client.get("/api/referee/status").json()
                    if st.get("mask_mode") == "manual":
                        break
                    time.sleep(0.08)
                self.assertEqual(st.get("mask_mode"), "manual")
            finally:
                client.post("/api/referee/stop")

    # ------------------------------------------------------------------
    # R21: Pink/Shadowed Mat Auto Mask & Magic Wand with Border Glare Gap
    # ------------------------------------------------------------------
    def test_r21_pink_mat_auto_mask_and_magic_wand_with_glare_gap(self) -> None:
        from src.referee.calibration import auto_detect_track_mask, build_track_mask_magic_wand
        from src.referee.vision_layer import extract_ordered_centerline

        # Build a dim pink mat (L ~ 115-135) with strong left-to-right room shadow gradient
        bg = np.zeros((360, 640, 3), dtype=np.uint8)
        for x in range(640):
            shade = 0.78 + 0.22 * (x / 639.0)
            bg[:, x] = (int(150 * shade), int(120 * shade), int(185 * shade))

        # Draw dark continuous outer & inner oval borders + internal dashed centerline
        cv2.ellipse(bg, (320, 180), (220, 115), 0, 0, 360, (35, 30, 40), 3)
        cv2.ellipse(bg, (320, 180), (155, 58), 0, 0, 360, (35, 30, 40), 3)
        for deg in range(0, 360, 15):
            a0 = math.radians(deg)
            a1 = math.radians(deg + 7)
            p0 = (int(320 + 188 * math.cos(a0)), int(180 + 86 * math.sin(a0)))
            p1 = (int(320 + 188 * math.cos(a1)), int(180 + 86 * math.sin(a1)))
            cv2.line(bg, p0, p1, (40, 35, 45), 2)

        # Punch a 12px glare gap into the outer border (would leak without progressive gap-sealing!)
        cv2.circle(bg, (320, 65), 6, (140, 112, 172), -1)

        # 1. Auto Mask must recover the full closed ring & 200-pt centerline
        m_auto = auto_detect_track_mask(bg)
        self.assertIsNotNone(m_auto, "Auto Mask failed on dim pink mat with 12px border gap")
        assert m_auto is not None
        cl_a, hw_a = extract_ordered_centerline(m_auto)
        self.assertEqual(len(cl_a), 200)
        self.assertGreater(hw_a, 15.0)

        # 2. Magic Wand single click on shadowed left side (L < 145) must cover the FULL loop
        m_wand = build_track_mask_magic_wand(bg, (132.0, 180.0))
        cl_w, hw_w = extract_ordered_centerline(m_wand)
        self.assertEqual(len(cl_w), 200)
        self.assertGreater(hw_w, 15.0)

    # ------------------------------------------------------------------
    # R22: Pursuit Mode Counts Lap 1 for Both Cars Even When Starting Right Before a Sector
    # ------------------------------------------------------------------
    def test_r22_pursuit_first_lap_both_cars_and_armed_sector_crossing(self) -> None:
        # Place Car B intentionally at s_start=0.49 (1% before S2=0.50) so it crosses S2
        # while the engine is still ARMED waiting for Car A/B initial movement.
        cars = [
            SyntheticCarSpec(
                car_id="Car A",
                s_start=0.96,
                speed_laps_per_s=0.18,
                body_bgr=(55, 55, 65),
                sticker_bgr=(35, 35, 245),
                lane_offset_px=-4.0,
            ),
            SyntheticCarSpec(
                car_id="Car B",
                s_start=0.49,
                speed_laps_per_s=0.165,
                body_bgr=(65, 60, 50),
                sticker_bgr=(40, 235, 50),
                lane_offset_px=4.0,
            ),
        ]
        synth = SyntheticOverheadSource(cars=cars)
        cfg = RefereeConfig(
            participant_mode="head_to_head",
            race_mode="pursuit",
            win_condition="laps",
            target_laps=3,
        )
        engine = RaceEngine(cfg)
        engine.configure(
            cfg,
            sector_gates=synth.ground_truth_sector_gates(),
            shared_finish_line=synth.ground_truth_shared_finish_line(),
            track_mask=synth.ground_truth_track_mask(),
        )
        synth.park_behind_start("pursuit", synth.ground_truth_shared_finish_line())
        init_poses = {cid: (p[0], p[1]) for cid, p in synth.get_car_poses_topdown().items()}
        engine.start_race(t_now=0.0, car_ids=["Car A", "Car B"], initial_positions=init_poses, armed=True)

        dt = 1.0 / 22.0
        t = 0.0
        # 1 full lap for Car B at 0.165 laps/s is ~6.06s; run 6.8s (must count Lap 1 for BOTH cars!)
        for _ in range(int(round(6.8 / dt))):
            t += dt
            synth.step(dt=dt, return_raw=False)
            poses = synth.get_car_poses_topdown()
            dets = {
                cid: CarDetection(
                    car_id=cid,
                    x=p[0],
                    y=p[1],
                    vx=0.0,
                    vy=0.0,
                    heading_rad=p[2],
                    is_moving=True,
                    detected=True,
                    lost=False,
                    coast_frames=0,
                    off_track_pct=0.0,
                    is_off_track=False,
                    off_track_event=False,
                )
                for cid, p in poses.items()
            }
            engine.update(t_now=t, detections=dets)

        tel = engine.get_telemetry()
        self.assertEqual(tel["Car A"].laps, 1, f"Car A should complete Lap 1 in 6.8s, got {tel['Car A'].laps}")
        self.assertEqual(tel["Car B"].laps, 1, f"Car B should complete Lap 1 in 6.8s (not miss S2 during ARMED), got {tel['Car B'].laps}")
        self.assertIsNotNone(tel["Car A"].personal_line)
        self.assertIsNotNone(tel["Car B"].personal_line)

    # ------------------------------------------------------------------
    # R26: Solo FG-Only True Stroke-Thickness Filter (Curved 3px Border Strip vs Real Car)
    # ------------------------------------------------------------------
    def test_r26_solo_fg_thickness_filter_rejects_curved_border_strip_keeps_car(self) -> None:
        cfg = RefereeConfig(
            participant_mode="solo",
            fg_only_single_car=True,
            car_length_px=34,
            car_width_px=18,
            fg_delta_e_thresh=18.0,
        )
        tracker = OverheadCarTracker(cfg)
        bg = np.full((360, 640, 3), 235, dtype=np.uint8)  # Bright white mat
        track_mask = np.zeros((360, 640), dtype=np.uint8)
        cv2.rectangle(track_mask, (80, 60), (560, 300), 255, -1)
        tracker.set_background(bg)
        tracker.set_track_mask(track_mask)

        # 1. Curved/diagonal 3px high-contrast black border misalignment strip (large bbox ~90x55, area > min_area)
        strip_frame = bg.copy()
        pts = np.array([[180, 120], [215, 130], [245, 150], [265, 175]], dtype=np.int32)
        cv2.polylines(strip_frame, [pts], isClosed=False, color=(15, 15, 15), thickness=3)
        dets_strip = tracker.process_frame(strip_frame, dt=0.05)
        self.assertFalse(
            dets_strip["Car A"].detected,
            "Thin 3px curved high-contrast border shift strip must be rejected by stroke-thickness filter",
        )

        # 2. Real RC car-sized blob (34x18) on the same mat must be detected accurately
        car_frame = bg.copy()
        cv2.rectangle(car_frame, (300, 170), (334, 188), (25, 40, 210), -1)
        dets_car = tracker.process_frame(car_frame, dt=0.05)
        self.assertTrue(dets_car["Car A"].detected, "Real 34x18 car blob must survive stroke-thickness filter")
        self.assertAlmostEqual(dets_car["Car A"].x, 317.0, delta=4.0)
        self.assertAlmostEqual(dets_car["Car A"].y, 179.0, delta=4.0)


if __name__ == "__main__":
    unittest.main()
