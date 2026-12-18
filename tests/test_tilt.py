"""The second look for tilted plates (vision_ai/tilt.py) and its use in the photo test."""

from __future__ import annotations

import cv2
import numpy as np

from vision_ai import tilt
from vision_ai.config import CameraConfig, Settings
from vision_ai.db import Database
from vision_ai.detectors import Detection, ModelBundle, PlateRead
from vision_ai.engine import CameraPipeline
from vision_ai.evidence import EvidenceStore
from vision_ai.photo import read_photo
from vision_ai.plates import is_valid_indian

PLATE = "TN46AD9007"
VEHICLE = (100, 100, 500, 420)


def tilted_frame(angle: float) -> tuple[np.ndarray, tuple[float, float]]:
    """A dark frame with a white plate turned `angle` degrees anticlockwise inside VEHICLE;
    turning the picture by -`angle` levels it."""
    img = np.full((480, 640, 3), 30, np.uint8)
    centre = (300.0, 300.0)
    pts = cv2.boxPoints((centre, (160, 44), -angle)).astype(np.int32)
    cv2.fillPoly(img, [pts], (235, 235, 235))
    return img, centre


class LevelPlateDetector:
    """Finds a white plate only when it is level (it fills its bounding box); otherwise it
    boxes a dark patch, like the real detector boxing something next to a tilted plate."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, img: np.ndarray) -> list[Detection]:
        self.calls += 1
        mask = (img[:, :, 0] > 128).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for x, y, w, h, area in stats[1:n]:
            if w > 40 and area / (w * h) > 0.9:
                out.append(Detection((int(x), int(y), int(x + w), int(y + h)), 0.8, "plate"))
        return out or [Detection((140, 380, 200, 410), 0.6, "plate")]


class BrightnessReader:
    """Reads the plate when the crop is mostly white, nonsense otherwise."""

    def read(self, img: np.ndarray, *, det_conf: float = 0.0, **_kw) -> PlateRead | None:
        white = float((img[:, :, 0] > 128).mean())
        text, conf = (PLATE, 0.96) if white > 0.6 else ("UP77TA7776", 0.3)
        return PlateRead(
            raw=text,
            normalized=text,
            corrected=text,
            char_confs=[conf] * len(text),
            confidence=conf,
            min_char_conf=conf,
            det_conf=det_conf,
            valid=is_valid_indian(text),
        )


class MissesTiltedPlates(LevelPlateDetector):
    """Like a live camera: nothing at all is found on a tilted plate."""

    def predict(self, img: np.ndarray) -> list[Detection]:
        return [d for d in super().predict(img) if d.box != (140, 380, 200, 410)]


class OneVehicle:
    def predict(self, _img: np.ndarray) -> list[Detection]:
        return [Detection(VEHICLE, 0.9, "motorcycle")]


def test_turned_boxes_map_back_around_the_original() -> None:
    img = np.zeros((300, 400, 3), np.uint8)
    turned, m = tilt.turn(img, 25.0)
    assert turned.shape == img.shape  # same canvas: the plate keeps its size for the detector
    corners = np.array([[150, 120], [250, 120], [250, 160], [150, 160]], np.float64)
    moved = corners @ m[:, :2].T + m[:, 2]
    box = (moved[:, 0].min(), moved[:, 1].min(), moved[:, 0].max(), moved[:, 1].max())
    x1, y1, x2, y2 = tilt.back_to_frame(box, m, (0, 0), img.shape)  # type: ignore[arg-type]
    assert x1 <= 151 and y1 <= 121 and x2 >= 249 and y2 >= 159


def test_search_finds_a_tilted_plate_only_at_the_right_angle() -> None:
    frame, centre = tilted_frame(20.0)
    det = LevelPlateDetector()
    assert all(d.box == (140, 380, 200, 410) for d in det.predict(frame))  # missed when tilted

    found = [
        f
        for f in tilt.search(frame, VEHICLE, det, (-20.0, 20.0))  # type: ignore[arg-type]
        if f.det.box != (140, 380, 200, 410)
    ]
    plates = [f for f in found if float((f.image[:, :, 0] > 128).mean()) > 0.6]
    assert [p.angle for p in plates] == [-20.0]
    x1, y1, x2, y2 = plates[0].det.box
    assert x1 < centre[0] < x2 and y1 < centre[1] < y2  # mapped back onto the frame


def test_small_vehicles_are_not_searched() -> None:
    frame, _ = tilted_frame(20.0)
    det = LevelPlateDetector()
    assert not tilt.search(frame, (100, 100, 180, 200), det)  # type: ignore[arg-type]
    assert det.calls == 0


def test_only_confident_valid_turned_readings_are_used() -> None:
    frame, _ = tilted_frame(20.0)
    found = tilt.search(frame, VEHICLE, LevelPlateDetector(), (-20.0,))  # type: ignore[arg-type]
    hit = tilt.best_read(BrightnessReader(), found, 0.8, 0.5)  # type: ignore[arg-type]
    assert hit is not None and hit[1].corrected == PLATE and hit[1].mode == "tilt-20"
    assert tilt.best_read(BrightnessReader(), found, 0.97, 0.5) is None  # type: ignore[arg-type]


def test_photo_test_reads_a_tilted_plate_instead_of_the_wrong_patch() -> None:
    frame, _ = tilted_frame(30.0)  # levelled by one of the default angles (-30)
    bundle = ModelBundle(
        vehicle=OneVehicle(),  # type: ignore[arg-type]
        plate=LevelPlateDetector(),  # type: ignore[arg-type]
        reader=BrightnessReader(),  # type: ignore[arg-type]
        version="fake@test",
    )
    s = Settings()
    found, _, _ = read_photo(frame, bundle, s, tilt_search=False)
    assert [f.plate for f in found] == ["UP77TA7776"] and not found[0].clear

    found, summary, _ = read_photo(frame, bundle, s)
    assert [f.plate for f in found] == [PLATE]
    assert found[0].clear and summary["tilted_plates"] == 1
    assert "tilted" in found[0].notes[0] and not found[0].reasons


def run_live(tmp_path, tilt_live: bool, two_wheelers: bool = False) -> tuple[list[dict], object]:
    frame, _ = tilted_frame(30.0)
    det = MissesTiltedPlates()
    bundle = ModelBundle(
        vehicle=OneVehicle(),  # type: ignore[arg-type]
        plate=det,  # type: ignore[arg-type]
        reader=BrightnessReader(),  # type: ignore[arg-type]
        version="fake@test",
    )
    s = Settings()
    s.detection.motion_gate = False
    s.testing.active = False
    s.ocr.tilt_search_live = tilt_live
    s.ocr.tilt_search_two_wheelers = two_wheelers  # the two-wheeler second look (0.13)
    cam = CameraConfig(id="lane", name="Lane", source="rtsp://192.168.1.20/stream1", mode="in")
    pipe = CameraPipeline(
        cam, bundle, Database(), EvidenceStore(tmp_path / "ev"), lambda: s, live=False
    )
    events = []
    for i in range(12):
        events += pipe.process_frame(frame, 1_700_000_000 + i / 5)
    events += pipe.flush()
    return events, pipe


def test_live_cameras_look_for_tilted_plates_only_when_switched_on(tmp_path) -> None:
    events, pipe = run_live(tmp_path / "off", False, two_wheelers=False)
    assert [e["plate_candidate"] for e in events] == [""]
    assert pipe.stats.tilt_reads == 0  # type: ignore[attr-defined]

    events, pipe = run_live(tmp_path / "on", True)
    assert [e["plate_candidate"] for e in events] == [PLATE]
    assert 1 <= pipe.stats.tilt_reads <= 3  # type: ignore[attr-defined]  # a few tries per vehicle


def test_two_wheelers_get_a_second_look_even_when_the_live_tilt_search_is_off(tmp_path) -> None:
    # 0.13: a motorcycle's plate is small and tilted; the zoomed/turned second look now runs for
    # two-wheelers by default, without the "about twice the CPU for every vehicle" live setting.
    events, pipe = run_live(tmp_path / "bike", False, two_wheelers=True)
    assert [e["plate_candidate"] for e in events] == [PLATE]
    assert pipe.stats.zoom_reads + pipe.stats.tilt_reads >= 1  # type: ignore[attr-defined]
