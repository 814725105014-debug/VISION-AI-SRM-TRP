"""Two-wheelers, auto-rickshaws and the first vehicle of the day.

These are the failure modes reported from the gate:

- a bike (or a scooter) is small, thin and half hidden by its rider, so it scores far lower than a
  car. The vehicle detector's lowest threshold was 0.22 per class, but the tracker only *started* a
  track from 0.50: a bike first seen at 0.3-0.45 could never start a track. With one frame in three
  it also never reached 3 hits, so it was dropped as noise;
- an auto-rickshaw has no COCO class at all: it arrives as car/truck/motorcycle, or not at all;
- the first vehicle after start-up arrived while the models were still loading, or while the gate
  was still sampling at its idle rate, so it was never seen.

The scenes below are scripted (fake detector/OCR), so they test the pipeline's logic, not model
accuracy. Model accuracy is measured with `python -m vision_ai evaluate ...` on labelled footage.
"""
# pylint: disable=redefined-outer-name,import-outside-toplevel,invalid-name,protected-access

from __future__ import annotations

import cv2
import numpy as np
import pytest

from vision_ai.config import CameraConfig, LineConfig, Settings
from vision_ai.db import Database
from vision_ai.detectors import Detection, YoloxVehicleDetector
from vision_ai.engine import CameraPipeline
from vision_ai.evidence import EvidenceStore

FPS = 10.0
LINE = LineConfig(x1=0.0, y1=0.5, x2=1.0, y2=0.5, in_side="right", margin=0.02)
DOWN = ((260, 40, 380, 160), (260, 330, 380, 450))


@pytest.fixture
def rig(tmp_path, gate_scene):
    scene_cls, vehicle_cls, make_bundle = gate_scene

    def build(
        vehicles,
        *,
        settings: Settings | None = None,
        frames: int | None = None,
        mode: str = "line",
        plate_factory=None,
        vehicle_type=None,
    ):
        sc = scene_cls(vehicles)
        bundle = make_bundle(sc)
        if plate_factory is not None:
            bundle.plate = plate_factory(sc)
        if vehicle_type is not None:
            bundle.vehicle_type = vehicle_type
        db = Database()
        ev = EvidenceStore(tmp_path / f"evidence-{len(vehicles)}-{len(sc.vehicles)}")
        cam = CameraConfig(
            id="gate", name="Gate", source="rtsp://192.168.1.20/stream1", mode=mode, line=LINE
        )
        s = settings or Settings()
        s.detection.motion_gate = False
        s.testing.active = False
        pipe = CameraPipeline(cam, bundle, db, ev, lambda: s, live=False)
        last = frames if frames is not None else max(v.end for v in vehicles) + 25
        events = []
        for i in range(last):
            events += pipe.process_frame(sc.frame(i), 1_700_000_000 + i / FPS)
        events += pipe.flush()
        return events, db, pipe, ev

    return build, vehicle_cls


def test_low_scoring_motorcycle_still_starts_a_track(rig):
    build, V = rig
    # 0.30 is below the old tracker start threshold (0.50) but above the motorcycle threshold
    # (0.22). Before 0.13 this vehicle produced no event at all.
    events, *_ = build([V(0, 30, *DOWN, reads=["TN45AB1234"], label="motorcycle", conf=0.30)])
    assert len(events) == 1
    assert (events[0]["vehicle_type"], events[0]["direction"], events[0]["plate"]) == (
        "motorcycle",
        "IN",
        "TN45AB1234",
    )


def test_tracker_threshold_never_filters_out_a_detected_vehicle():
    s = Settings()
    # The tracker must be able to start a track from the lowest class threshold; otherwise a
    # detected bike is thrown away between the detector and the tracker (the 0.13 bug).
    # pylint: disable-next=no-member  # nested settings are inferred as FieldInfo by pylint 4
    assert s.tracking.high_thresh <= s.detection.min_vehicle_conf


def test_legacy_high_thresh_setting_still_lets_a_bike_start_a_track(rig):
    build, V = rig
    s = Settings()
    s.tracking.high_thresh = 0.50  # a value stored by an older version / dashboard
    events, *_ = build(
        [V(0, 30, *DOWN, reads=["TN45AB1234"], label="motorcycle", conf=0.30)], settings=s
    )
    assert len(events) == 1 and events[0]["vehicle_type"] == "motorcycle"


def test_first_vehicle_of_the_day_is_not_dropped(rig):
    build, V = rig
    # Seen for only 5 frames (0.5 s) at a low score, the way a bike crosses just as the gate
    # starts: the first track is confirmed on its first hit instead of after 3.
    events, _, pipe, _ = build(
        [V(0, 5, *DOWN, reads=["TN45AB1234"], label="motorcycle", conf=0.28)]
    )
    assert len(events) == 1
    assert events[0]["plate"] == "TN45AB1234"
    assert pipe.tracker._created == 1  # one track, not a new one on every frame


def test_vehicle_entering_half_out_of_frame_keeps_one_track(rig):
    build, V = rig
    # The bike is first seen cut off by the left edge, then moves into the picture: consecutive
    # boxes share little (IoU < match_iou), which used to start a new track every frame.
    entry = (-90, 20, 120, 200)  # first seen cut off by the left edge, above the line
    inside = (85, 70, 295, 270)  # next processed frame: most of the vehicle is in view now
    far = (215, 240, 425, 420)  # across the line
    events, _, pipe, _ = build(
        [
            V(0, 0, entry, entry, reads=["TN45AB1234"], label="motorcycle", conf=0.45),
            V(1, 20, inside, far, reads=["TN45AB1234"], label="motorcycle", conf=0.45),
        ],
        frames=45,
    )
    assert len(events) == 1
    assert events[0]["direction"] == "IN"  # one passage, not two one-sided halves
    assert pipe.tracker._created == 1
    assert pipe.stats.tracks_started == 1


def test_auto_rickshaw_is_detected_and_labelled(rig):
    build, V = rig

    class TypeModel:
        calls = 0

        def predict(self, _img):
            self.calls += 1
            return {"car": 0.1, "auto": 0.88, "none": 0.0}

    model = TypeModel()
    # YOLOX has no auto-rickshaw class: the auto arrives as a low-scoring "car".
    events, *_ = build(
        [V(0, 30, *DOWN, reads=["TN09C4567"], label="car", conf=0.30)], vehicle_type=model
    )
    assert len(events) == 1
    assert events[0]["vehicle_type"] == "auto_rickshaw"
    assert model.calls == 1


class CropOnlyPlateDetector:
    """Models the zoomed second look: the plate is found only when the detector is given a crop
    of the vehicle, never in the whole frame (which is how a small bike plate behaves)."""

    name = "crop-only-plate"

    def __init__(self, sc) -> None:
        self.sc = sc
        self.calls = 0

    def predict(self, img: np.ndarray) -> list[Detection]:
        self.calls += 1
        h, w = img.shape[:2]
        if w >= 600 and h >= 440:  # the whole frame: it misses the small plate
            return []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = np.zeros((h, w), bool)
        for idx in range(len(self.sc.vehicles)):
            level = self.sc.grey(idx)
            mask |= (gray == level) & (level not in (25, 200))
        if not mask.any():
            return []
        ys, xs = np.where(mask)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        if box[2] - box[0] < 20:  # a fragment, not a plate
            return []
        return [Detection(box, 0.8, "plate")]


def test_small_bike_plate_is_found_by_the_zoomed_second_look(rig):
    build, V = rig
    # The full-frame detector never sees this bike's plate; the zoomed pass does, on enough frames
    # for the reads to agree, and the plate is accepted.
    events, _, pipe, _ = build(
        [V(0, 30, *DOWN, reads=["TN46AD9007"], label="motorcycle", conf=0.4)],
        plate_factory=CropOnlyPlateDetector,
    )
    assert len(events) == 1
    assert events[0]["plate"] == "TN46AD9007"
    assert events[0]["status"] == "accepted"
    assert pipe.stats.zoom_reads >= 2


def test_bike_plate_read_only_from_an_enlarged_crop_goes_to_review(rig):
    build, V = rig
    # The reader only managed the number from the enlarged crop. That may support a plate, but it
    # must never auto-accept: it goes to the review queue with the number as a candidate.
    events, *_ = build(
        [V(0, 30, *DOWN, reads=["TN45AB1234"], label="motorcycle", conf=0.5, mode="upscaled")]
    )
    assert len(events) == 1
    e = events[0]
    assert e["status"] == "pending"
    assert e["plate"] == "" and e["plate_candidate"] == "TN45AB1234"
    assert "plain plate crop" in e["status_reason"]


def test_bike_plate_read_from_a_turned_crop_can_still_be_trusted(rig):
    build, V = rig
    # A plate the detector found again in the turned picture is a detection, not image processing:
    # it may auto-accept (the v0.10 tilted-plate behaviour is unchanged).
    events, *_ = build(
        [V(0, 30, *DOWN, reads=["TN46AD9007"], label="motorcycle", conf=0.5, mode="tilt-30")]
    )
    assert len(events) == 1 and events[0]["status"] == "accepted"


# ---- the zoomed (tiled) detector pass ---------------------------------------------------------
def _tiler(grid=2, overlap=0.1):
    det = YoloxVehicleDetector.__new__(YoloxVehicleDetector)  # no ONNX session needed
    det.tile_grid = grid
    det.tile_overlap = overlap
    return det


def test_tiles_cover_the_picture_without_leaving_it():
    frame = np.zeros((600, 1000, 3), np.uint8)
    tiles = _tiler()._tiles(frame)
    assert len(tiles) == 4
    for tile, (x, y), (w, h) in tiles:
        assert x >= 0 and y >= 0 and x + w <= 1000 and y + h <= 600
        assert tile.shape[:2] == (h, w)
        assert w >= 500 and h >= 300  # at least one grid cell, plus overlap


def test_tile_border_detections_are_dropped_but_picture_edge_is_kept():
    det = _tiler()
    # Tile 0 of a 2x2 grid on a 1000x600 frame starts at (0,0), is 550x330;
    # tile 1 starts at (450,0) (inner border on its left).
    assert det._cut_by_tile((100, 100, 300, 250), (550, 330), (0, 0), (1000, 600)) is False
    assert det._cut_by_tile((540, 100, 550, 250), (550, 330), (0, 0), (1000, 600)) is True
    assert det._cut_by_tile((0, 100, 100, 250), (550, 330), (0, 0), (1000, 600)) is False
    assert det._cut_by_tile((0, 100, 100, 250), (550, 330), (450, 0), (1000, 600)) is True
