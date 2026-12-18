"""Accuracy-first detector settings and overlapping small-plate search."""
# pylint: disable=protected-access  # inject lightweight inference doubles into the wrapper

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from vision_ai.config import DetectionSettings
from vision_ai.detectors import Detection, PlateDetector, PlateReader


class _DetectorStub:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, _frame: np.ndarray) -> list:
        self.calls += 1
        # Full-frame and top-left passes are empty; report one plate in the top-right tile.
        if self.calls == 3:
            return [
                SimpleNamespace(
                    bounding_box=SimpleNamespace(x1=20, y1=30, x2=80, y2=50),
                    confidence=0.9,
                )
            ]
        return []


def test_accuracy_defaults_select_tiny_and_tiled_plate_search():
    detection = DetectionSettings()
    assert detection.vehicle_model == "yolox-tiny"
    assert detection.plate_tiled_search is True


def test_tiled_plate_detection_maps_boxes_to_full_frame_coordinates():
    detector = PlateDetector.__new__(PlateDetector)
    detector.conf = 0.4
    detector.tiled_search = True
    detector._det = _DetectorStub()

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    result = detector.predict(frame)

    assert detector._det.calls == 5  # full frame, followed by four overlapping tiles
    assert result == [Detection((532, 30, 592, 50), 0.9, "plate")]


def test_tiled_search_skips_extra_passes_for_small_frames():
    detector = PlateDetector.__new__(PlateDetector)
    detector.conf = 0.4
    detector.tiled_search = True
    detector._det = _DetectorStub()

    assert detector.predict(np.zeros((240, 320, 3), dtype=np.uint8)) == []
    assert detector._det.calls == 1


def test_tiled_search_can_be_disabled_for_speed():
    detector = PlateDetector.__new__(PlateDetector)
    detector.conf = 0.4
    detector.tiled_search = False
    detector._det = _DetectorStub()

    assert detector.predict(np.zeros((720, 1280, 3), dtype=np.uint8)) == []
    assert detector._det.calls == 1


class _OCRStub(PlateReader):
    def _run(self, images: list[np.ndarray]) -> list[tuple[str, list[float]]]:
        assert len(images) == 2
        return [("TN45AB1234", [0.8] * 10), ("TN45AB1234", [0.95] * 10)]


def test_ocr_returns_ranked_preprocessing_candidates(monkeypatch):
    monkeypatch.setattr("vision_ai.detectors.sharpness", lambda _image: 10.0)
    reader = _OCRStub.__new__(_OCRStub)

    result = reader.read(
        np.full((32, 120, 3), 120, dtype=np.uint8),
        low_light_enhance=False,
        contrast_boost=False,
        two_row_split=False,
    )

    assert result is not None
    assert result.mode == "blur_restored"
    candidates = result.extras["variant_candidates"]
    assert [candidate["mode"] for candidate in candidates] == ["blur_restored", "single"]
    assert candidates[0]["corrected_text"] == "TN45AB1234"
    assert candidates[0]["confidence"] == 0.95
