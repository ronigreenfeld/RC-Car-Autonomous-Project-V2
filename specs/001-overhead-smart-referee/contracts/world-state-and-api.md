# Interface Contracts: Overhead Smart Referee Completion

**Feature**: `specs/001-overhead-smart-referee/spec.md` (GitHub Issue `#2`)  
**Date**: 2026-12-18

---

## Contract A: Shared Overhead Vision & Map Layer (`OverheadWorldState`)

The Shared Overhead Vision & Map Layer (`src/referee/vision_layer.py`) exposes a read-only per-frame `OverheadWorldState` consumed by `RaceEngine` (Issue `#2`) and reusable by future overhead driving controllers (Issues `#3`, `#4`):

```python
@dataclass(frozen=True)
class OverheadWorldState:
    timestamp_s: float
    frame_id: int
    source: str
    cars: dict[str, CarPose]
    track: TrackGeometry
```

**Invariants**:
- Strictly read-only & JSON-serializable (`to_dict()`): consumers never mutate `OverheadWorldState`, camera handles, or track masks.
- Exposed via the non-blocking worker state output channel (published alongside `RefereeSnapshot` / `get_world_state()` on `RefereeProcessManager`, not trapped inside an internal worker call) so future overhead driving (`#3`, `#4`) can subscribe cleanly without camera conflicts.
- `cars` contains only active participants (`{"Car A"}` in `solo` mode; `{"Car A", "Car B"}` in `head_to_head` mode).
- `CarPose.heading_rad` is `Optional[float]` (`None` when stationary/unknown at startup) paired with `heading_valid: bool`, so future overhead driving controllers never assume `0.0 rad` while stationary.
- `track.centerline_waypoints` is an ordered, spur-pruned, cyclically smoothed closed loop (`list[tuple[float, float]]`) whenever `track.has_centerline` is `True`; if the mask does not form a valid closed loop, degrades gracefully (`has_centerline=False`, manual sectors remain usable).
- `CarPose.confidence` is `1.0` on direct detection, decays linearly `(1.0 - coast_frames / (max_coast_frames + 1))` during Kalman coasting, and `0.0` when `status == "LOST"`.

---

## Contract B: Referee HTTP API Extensions (`/api/referee/*`)

All existing endpoints in `src/referee/router.py` remain backwards-compatible. New and extended endpoints:

| Method | Endpoint | Request Payload | Response | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/referee/cameras` | — | `{"cameras": [{"index": 0, "name": "Integrated Camera"}, {"index": 1, "name": "USB Camera"}]}` | Non-blocking Windows DirectShow camera name discovery (1-to-1 index aligned with `cv2.CAP_DSHOW`, manual index fallback preserved) |
| `POST` | `/api/referee/auto_corners` | `{}` | `{"ok": true}` (worker updates `last_message` surfaced prominently in UI with detected IDs `0..3` or manual fallback reason) | Optional 4-corner ArUco (`DICT_4X4_50`, IDs `0=TL,1=TR,2=BR,3=BL`) using **marker centers** + 14% padded Homography |
| `POST` | `/api/referee/auto_mask` | `{}` | `{"ok": true}` (worker updates `last_message` surfaced in UI) | Optional closed-border + internal-dash track loop mask detection & spur-pruned centerline extraction |
| `POST` | `/api/referee/shared_line` | `{"gate": {"p1": [x1,y1], "p2": [x2,y2], "label": "Finish"}, "auto_sectors": true}` | `{"ok": true}` | Sets virtual Shared Start/Finish line and optionally auto-places `S1, S2, S3` evenly along `centerline_waypoints` with smoothed tangents and hairpin-safe clamped gate lengths |
| `POST` | `/api/referee/clear_step` | `{"step": "corners" \| "mask" \| "sectors" \| "shared_line" \| "colors"}` | `{"ok": true, "step": "..."}` | Clears a single calibration step without resetting others |
| `GET` | `/api/referee/exports` | — | `{"exports": [{"id": "20261218_135500_solo", "files": ["summary.json", "summary.csv", "raw_overhead.mp4", "overlay_overhead.mp4"]}]}` | Lists recent exported race bundles under `runs/referee/` |
| `GET` | `/api/referee/status` | — | Extended `RefereeSnapshot` JSON | Adds `has_centerline`, `aruco_calibrated`, `recording_active`, `last_export_dir`, `dropped_rec_frames`, `cameras`, and per-car `lpm` + `foul_events` |

---

## Contract C: Exported Race Artifact Bundle (`runs/referee/<race_id>/`)

Created automatically inside the isolated referee worker process when `record_race=True` and a race finishes:

```text
runs/referee/<YYYYMMDD_HHMMSS>_<participant_mode>/
├── summary.json           # Machine-readable race verdict, config, per-car laps, LPM, lap times, typed foul events
├── summary.csv            # Flat per-car summary table (car_id, laps, lpm, final_lpm, best_lap_s, last_lap_s, fouls, finished, finish_time_s)
├── raw_overhead.mp4       # Clean unwarped source video (replayable via Recorded Video mode)
└── overlay_overhead.mp4   # Aligned top-down video with referee overlays (mask, finish line, sectors, car boxes, laps, fouls, LPM)
```

### `summary.json` Schema (Minimal)
```json
{
  "race_id": "20261218_135500_solo",
  "timestamp_utc": "2026-12-18T11:55:00Z",
  "source": "usb:1",
  "participant_mode": "solo",
  "race_mode": "pursuit",
  "win_condition": "laps",
  "race_elapsed_s": 36.12,
  "winner": "Car A",
  "win_gap_s": null,
  "win_reason": "Car A reached 3 laps in 36.120s",
  "recorded_fps": 22.0,
  "dropped_rec_frames": 0,
  "cars": {
    "Car A": {
      "laps": 3,
      "lpm": 4.98,
      "final_lpm": 4.98,
      "last_lap_s": 11.95,
      "best_lap_s": 11.82,
      "fouls": 0,
      "foul_events": []
    }
  }
}
```

