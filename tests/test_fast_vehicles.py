"""Fast vehicles: capture at full rate, detection on every frame that matters, and no duplicates.

Reported from the gate: a bike or auto crossing at speed was missed, or detected only when it was
already at the barrier, and its plate was never read. These tests cover the parts of that chain
that can be tested without a real camera and real models:

- the camera source hands frames over in order (not just the newest), counts the ones it had to
  drop, and reports the capture backend;
- the pipeline's detection-rate cap is off for replays and on for a live camera;
- a vehicle that is in view for 3-5 frames still produces exactly one passage, and a single-frame
  false box produces none;
- the motion gate can be restricted to a gate zone, and a vehicle ROI is mapped back correctly;
- the tiled second pass is rate-limited, so it cannot make the frames around a fast vehicle the
  slowest ones;
- the speed-test script's bookkeeping (detection rate, missed passages, plate exact match,
  wrong auto-accept) is right.
"""
# pylint: disable=redefined-outer-name,import-outside-toplevel,invalid-name,protected-access

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_ai.config import CameraConfig, LineConfig, Settings
from vision_ai.db import Database
from vision_ai.detectors import Detection, YoloxVehicleDetector
from vision_ai.engine import CameraPipeline, CameraWorker, Engine
from vision_ai.evidence import EvidenceStore
from vision_ai.imaging import MotionGate
from vision_ai.source import CameraSource

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "validation"))
import speed_eval  # type: ignore[import-not-found]  # pylint: disable=wrong-import-position,wrong-import-order,import-error

FPS = 10.0
LINE = LineConfig(x1=0.0, y1=0.5, x2=1.0, y2=0.5, in_side="right", margin=0.02)
DOWN = ((260, 40, 380, 160), (260, 330, 380, 450))


def _pipeline(tmp_path, make_bundle, sc, settings: Settings | None = None, live: bool = False):
    s = settings or Settings()
    s.detection.motion_gate = False
    s.testing.active = False
    return CameraPipeline(
        CameraConfig(
            id="gate", name="Gate", source="rtsp://192.168.1.20/1", mode="line", line=LINE
        ),
        make_bundle(sc),
        Database(),
        EvidenceStore(tmp_path / "ev"),
        lambda: s,
        live=live,
    )


# ---- B: capture ---------------------------------------------------------------------------------
def _write_clip(path: Path, frames: int = 30, fps: float = 40.0) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (160, 120))
    for i in range(frames):
        img = np.full((120, 160, 3), 20, np.uint8)
        cv2.putText(img, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out.write(img)
    out.release()


def test_camera_source_hands_frames_over_in_order(tmp_path):
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    src = CameraSource(str(clip), buffer_frames=3).start()
    try:
        deadline = time.time() + 3.0
        while src.status().frames < 4 and time.time() < deadline:
            time.sleep(0.02)
        first = src.new_frames(-1, limit=1)
        assert len(first) == 1
        _, fid, ts = first[0]
        second = src.new_frames(fid, limit=2)
        assert all(f[1] > fid for f in second)  # never a frame it already handed over
        assert second[0][1] == fid + 1  # in capture order, not "the newest one"
        assert second[0][2] >= ts
        status = src.status()
        assert status.frames >= fid
        assert status.backend  # e.g. FFMPEG, V4L2, MSMF: reported for the log and the status page
    finally:
        src.stop()


def test_camera_worker_runs_the_gate_from_a_live_stream(tmp_path, phone_camera, gate_scene):
    """End to end over a real MJPEG stream: frames are consumed in order, processed without a
    frame-rate sleep, and the status reports read / processed / dropped / backend."""
    scene_cls, _, make_bundle = gate_scene
    sc = scene_cls([])
    cam = CameraConfig(id="gate", name="Gate", source=f"http://{phone_camera}/video", mode="in")
    engine = Engine(Database(), EvidenceStore(tmp_path / "ev"), bundle=make_bundle(sc))
    engine.settings.detection.motion_gate = False
    worker = CameraWorker(cam, engine)
    worker.start()
    try:
        deadline = time.time() + 8.0
        while time.time() < deadline and worker.frames_processed < 10:
            time.sleep(0.05)
        status = worker.status()
        assert status["connected"], status.get("camera_error")
        assert status["frames_read"] >= status["frames_processed"] >= 10
        assert status["frames_read"] - status["frames_processed"] == status["frames_dropped"]
        assert status["capture_backend"]  # e.g. FFMPEG
        assert status["camera_fps"] > 5
        assert status["pipeline"]["counters"]["frames"] >= 10
    finally:
        worker.stop()


def test_camera_source_counts_frames_it_had_to_drop(tmp_path):
    clip = tmp_path / "clip.mp4"
    _write_clip(clip)
    src = CameraSource(str(clip), buffer_frames=2).start()
    try:
        time.sleep(0.6)  # nobody consumes: the 2-frame buffer must overflow
        status = src.status()
        assert status.dropped > 0
        assert status.buffered <= 2
    finally:
        src.stop()


# ---- C: detection rate --------------------------------------------------------------------------
def test_detection_rate_cap_applies_to_live_cameras_only(tmp_path, gate_scene):
    scene_cls, vehicle_cls, make_bundle = gate_scene
    sc = scene_cls([vehicle_cls(0, 40, *DOWN, reads=["TN45AB1234"])])
    s = Settings()
    s.processing.max_fps = 5.0
    for live, expect_skips in ((True, True), (False, False)):
        pipe = _pipeline(tmp_path / f"live{live}", make_bundle, sc, s, live=live)
        for i in range(20):
            pipe.process_frame(sc.frame(i), 1_700_000_000 + i / FPS)
        skipped = pipe.stats.skipped_rate
        if expect_skips:
            assert skipped > 0 and pipe.stats.processed < 20
        else:
            # A replay keeps the clip's own stride: every frame it is given is processed.
            assert skipped == 0 and pipe.stats.processed == 20


# ---- D/E: a vehicle that is only in view for a few frames ---------------------------------------
@pytest.mark.parametrize("last_frame", [16, 13])  # 7 frames (0.7 s) and 4 frames (0.4 s)
def test_fast_vehicle_in_a_few_frames_is_one_passage(tmp_path, gate_scene, last_frame):
    scene_cls, vehicle_cls, make_bundle = gate_scene
    sc = scene_cls(
        [vehicle_cls(10, last_frame, *DOWN, reads=["TN45AB1234"], label="motorcycle", conf=0.30)]
    )
    pipe = _pipeline(tmp_path, make_bundle, sc)
    events = []
    for i in range(30):
        events += pipe.process_frame(sc.frame(i), 1_700_000_000 + i / FPS)
    events += pipe.flush()
    assert len(events) == 1
    e = events[0]
    assert (e["direction"], e["vehicle_type"]) == ("IN", "motorcycle")
    assert e["plate"] == "TN45AB1234" and e["status"] == "accepted"
    assert pipe.stats.tracks_started == 1  # one track, not one per frame


def test_a_single_frame_box_is_not_a_passage(tmp_path, gate_scene):
    scene_cls, vehicle_cls, make_bundle = gate_scene
    sc = scene_cls([vehicle_cls(12, 12, *DOWN, reads=["TN45AB1234"])])
    pipe = _pipeline(tmp_path, make_bundle, sc)
    events = []
    for i in range(20):
        events += pipe.process_frame(sc.frame(i), 1_700_000_000 + i / FPS)
    events += pipe.flush()
    assert not events
    assert pipe.stats.tracks_noise == 1


def test_a_fast_passage_with_too_few_good_reads_is_reviewed_not_registered(tmp_path, gate_scene):
    scene_cls, vehicle_cls, make_bundle = gate_scene
    # Four frames only (0.3 s in view), and every read is weak: the vehicle is logged (it did
    # cross), the plate is not trusted.
    sc = scene_cls([vehicle_cls(10, 13, *DOWN, reads=["TN45AB1234"], ocr_conf=0.55, conf=0.30)])
    pipe = _pipeline(tmp_path, make_bundle, sc)
    events = []
    for i in range(20):
        events += pipe.process_frame(sc.frame(i), 1_700_000_000 + i / FPS)
    events += pipe.flush()
    assert len(events) == 1
    e = events[0]
    assert e["status"] == "pending" and e["plate"] == "" and e["plate_candidate"] == "TN45AB1234"


# ---- C: gate zone ------------------------------------------------------------------------------
def test_motion_outside_the_gate_zone_is_ignored():
    gate = MotionGate(threshold=0.004)
    still = np.zeros((240, 320, 3), np.uint8)
    gate.roi = (160, 120, 320, 240)  # bottom-right quadrant is the zone
    gate.moved(still)
    changed_outside = still.copy()
    changed_outside[0:100, 0:150] = 255
    assert gate.moved(changed_outside) is False
    changed_inside = still.copy()
    changed_inside[150:230, 170:310] = 255
    assert gate.moved(changed_inside) is True


def test_vehicle_roi_is_mapped_back_to_frame_coordinates(tmp_path, gate_scene):
    scene_cls, _, make_bundle = gate_scene
    sc = scene_cls([])

    class CropDetector:
        name = "crop"

        def __init__(self):
            self.shapes = []

        def predict(self, frame):
            self.shapes.append(frame.shape[:2])
            return [Detection((10, 10, 50, 50), 0.9, "car")]

    pipe = _pipeline(tmp_path, make_bundle, sc)
    detector = CropDetector()
    pipe.bundle.vehicle = detector  # type: ignore[assignment]
    s = Settings()
    s.detection.vehicle_roi = [0.5, 0.5, 1.0, 1.0]
    frame = np.zeros((480, 640, 3), np.uint8)
    dets = pipe._detect_vehicles(frame, s)
    assert detector.shapes == [(240, 320)]  # the detector saw the zone, not the frame
    assert dets[0].box == (330, 250, 370, 290)  # ... and the box comes back in frame coordinates


def test_tiled_second_pass_is_rate_limited():
    det = YoloxVehicleDetector.__new__(YoloxVehicleDetector)
    det.tiling = "when_empty"
    det.tile_grid = 2
    det.tile_min_frame_width = 0
    det.tile_min_interval_s = 0.2
    det._last_tile = 0.0
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert det._tiling_due(frame, []) is True
    det._last_tile = time.monotonic()
    assert det._tiling_due(frame, []) is False
    det._last_tile = time.monotonic() - 1.0
    assert det._tiling_due(frame, []) is True
    assert det._tiling_due(frame, [Detection((0, 0, 20, 20), 0.9, "car")]) is False


# ---- G: the speed-test script ------------------------------------------------------------------
def _event(ts: float, plate: str, status: str = "accepted", candidate: str | None = None) -> dict:
    return {"ts": ts, "plate": plate, "status": status, "plate_candidate": candidate or plate}


def test_truth_file_accepts_two_and_three_columns(tmp_path):
    two = tmp_path / "two.csv"
    two.write_text("ts,plate\n12.5,TN45AB1234\n31,\n", encoding="utf-8")
    rows = speed_eval.load_truth(two)
    assert [(r.ts, r.plate) for r in rows] == [(12.5, "TN45AB1234"), (31.0, "")]

    three = tmp_path / "three.csv"
    three.write_text("ts,class,plate\n4.0,bike,tn-45 ab-1234\n", encoding="utf-8")
    rows = speed_eval.load_truth(three)
    assert rows[0].plate == "TN45AB1234"


def test_speed_report_counts_found_missed_and_wrong_accepts():
    truth = [
        speed_eval.TruthRow(10.0, "TN45AB1234"),
        speed_eval.TruthRow(20.0, "TN09C4567"),
        speed_eval.TruthRow(30.0, ""),
    ]
    events = [
        _event(10.5, "TN45AB1234"),  # right
        _event(19.0, "TN09C4568"),  # wrong, and trusted: must be counted
        _event(41.0, "TN00ZZ0000"),  # nothing in truth
    ]
    result = speed_eval.RunResult(
        frames_total=100, frames_processed=100, latencies_ms=[10.0] * 100, events=events
    )
    summary = speed_eval.summarise(result, truth, tolerance=3.0)
    assert (summary["matched"], summary["truth"]) == (2, 3)
    assert summary["detection_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert summary["exact"] == 1 and summary["plates_scored"] == 2
    assert summary["wrong_auto_accepted"] == 1
    assert summary["extra_events"] == 1
    assert [m["ts"] for m in summary["missed"]] == [30.0]
    text = speed_eval.format_table("run", summary)
    assert "2/3 found" in text and "missed  t=30.0s" in text


def test_speed_report_counts_a_right_candidate_that_was_not_trusted():
    truth = [speed_eval.TruthRow(5.0, "TN45AB1234")]
    events = [_event(5.2, "", status="pending", candidate="TN45AB1234")]
    summary = speed_eval.summarise(
        speed_eval.RunResult(frames_total=1, frames_processed=1, latencies_ms=[5.0], events=events),
        truth,
    )
    assert summary["exact"] == 0 and summary["candidate_right"] == 1
    assert summary["wrong_auto_accepted"] == 0


def test_legacy_profile_is_the_old_gate_and_its_stride():
    old = speed_eval.legacy_settings(Settings())
    assert old.processing.max_fps == 8.0
    assert old.tracking.min_hits == 3 and old.ocr.min_sharpness == 10.0
    assert speed_eval.stride_for(old, 25.0) == 3  # 25 fps clip, 8 fps gate: 2 frames skipped
    assert speed_eval.stride_for(Settings(), 10.0) == 1


def test_speed_run_measures_latency_and_events(tmp_path, gate_scene):
    scene_cls, vehicle_cls, make_bundle = gate_scene
    sc = scene_cls([vehicle_cls(0, 30, *DOWN, reads=["TN45AB1234"])])

    def frames():
        for i in range(40):
            sc.i = i
            yield sc.frame(i), i / FPS, True

    s = Settings()
    s.detection.motion_gate = False
    result = speed_eval.run_frames(
        frames(), make_bundle(sc), s, _camera(), evidence_dir=tmp_path / "ev2"
    )
    assert result.frames_total == 40 and result.frames_processed == 40
    assert len(result.latencies_ms) == 40
    assert len(result.events) == 1
    summary = speed_eval.summarise(result, [speed_eval.TruthRow(1.5, "TN45AB1234")], tolerance=2.0)
    assert summary["matched"] == 1 and summary["exact"] == 1


def _camera() -> CameraConfig:
    return CameraConfig(
        id="gate", name="Gate", source="rtsp://192.168.1.20/1", mode="line", line=LINE
    )
