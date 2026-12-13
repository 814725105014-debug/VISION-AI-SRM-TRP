"""End-to-end with the real ONNX models (skipped when `models/` is not installed).

The only photo in the repository is a non-Indian car (`assets/test_image.png`, plate 5AU5341).
A short clip is synthesised by sliding that photo down across a virtual line, and replayed through
the real pipeline. This proves the models load offline and the whole chain works; it says nothing
about accuracy on Indian plates at the real gate (that needs recorded gate footage).
"""
# pylint: disable=redefined-outer-name,import-outside-toplevel,invalid-name  # pytest fixtures, scene names

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_ai import models
from vision_ai.config import CameraConfig, LineConfig, Settings
from vision_ai.db import Database
from vision_ai.detectors import load_models
from vision_ai.engine import replay_video
from vision_ai.evidence import EvidenceStore

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def _installed() -> bool:
    try:
        for name in ("yolox-nano", "yolo-v9-t-384-plate", "cct-s-v2-global"):
            models.resolve(name, MODELS)
        return True
    except models.ModelMissingError:
        return False


pytestmark = pytest.mark.skipif(
    not _installed(), reason="models not installed (python -m vision_ai models download)"
)


@pytest.fixture(scope="module")
def bundle():
    s = Settings()
    return load_models(s.detection, s.ocr, MODELS)


def make_clip(path: Path, frames: int = 40) -> None:
    car = cv2.imread(str(ROOT / "assets" / "test_image.png"))
    assert car is not None
    h, w = car.shape[:2]
    canvas_h = 900
    out = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10.0, (w, canvas_h))
    for i in range(frames):
        frame = np.full((canvas_h, w, 3), 90, np.uint8)
        y = int(-h * 0.2 + (canvas_h - h * 0.8) * i / (frames - 1))
        top, bottom = max(0, y), min(canvas_h, y + h)
        frame[top:bottom] = car[top - y : bottom - y]
        out.write(frame)
    out.release()


def test_models_verify_against_pinned_hashes():
    for name in ("yolox-nano", "yolo-v9-t-384-plate", "cct-xs-v2-global", "cct-s-v2-global"):
        assert not models.verify(name, MODELS)


def test_real_models_read_sample_plate(bundle):
    img = cv2.imread(str(ROOT / "assets" / "test_image.png"))
    plates = bundle.plate.predict(img)
    assert plates
    x1, y1, x2, y2 = plates[0].box
    read = bundle.reader.read(img[y1:y2, x1:x2], det_conf=plates[0].confidence)
    assert read is not None and read.corrected == "5AU5341"
    assert len(read.char_confs) == len("5AU5341")  # padding slots are not counted
    assert {d.label for d in bundle.vehicle.predict(img)} & {"car", "truck"}


def test_real_pipeline_on_synthetic_clip(bundle, tmp_path):
    clip = tmp_path / "clip.avi"
    make_clip(clip)
    s = Settings()
    s.detection.motion_gate = False
    cam = CameraConfig(
        id="replay",
        name="replay",
        source="rtsp://192.168.1.20/stream1",  # stands for a real gate camera
        mode="line",
        line=LineConfig(x1=0, y1=0.5, x2=1, y2=0.5, in_side="right"),
    )
    db = Database(tmp_path / "r.db")
    events, pipe = replay_video(clip, cam, bundle, db, EvidenceStore(tmp_path / "ev"), s)
    plated = [e for e in events if e["plate_candidate"]]
    assert len(plated) == 1, [
        (e["plate_candidate"], e["direction"], e["vehicle_type"]) for e in events
    ]
    e = plated[0]
    assert e["plate_candidate"] == "5AU5341" and e["direction"] == "IN"
    assert e["status"] == "pending"  # a non-Indian plate is never auto-accepted
    assert e["frame_image"] and e["plate_image"]
    assert pipe.timer.summary()["vehicle_detection"]["n"] > 0
