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


if __name__ == "__main__":
    unittest.main()
