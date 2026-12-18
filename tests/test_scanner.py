"""Image scanning exports OCR diagnostics and retains unreadable/unassociated detections."""
# pylint: disable=too-few-public-methods  # focused test doubles

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from vision_ai.__main__ import build_parser
from vision_ai.config import Settings
from vision_ai.detectors import Detection, ModelBundle, PlateRead
from vision_ai.scanner import scan_images


class VehicleStub:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections

    def predict(self, _frame: np.ndarray) -> list[Detection]:
        return self.detections


class PlateStub:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections

    def predict(self, _frame: np.ndarray) -> list[Detection]:
        return self.detections


class ReaderStub:
    def read(self, _image, **kwargs) -> PlateRead:
        assert kwargs["extended_img"] is not None
        return PlateRead(
            raw="TN45AB1234",
            normalized="TN45AB1234",
            corrected="TN45AB1234",
            char_confs=[0.9] * 10,
            confidence=0.9,
            min_char_conf=0.9,
            det_conf=0.95,
            sharpness=50.0,
            mode="single",
            valid=True,
            extras={
                "variant_candidates": [
                    {
                        "mode": "single",
                        "corrected_text": "TN45AB1234",
                        "confidence": 0.9,
                    },
                    {
                        "mode": "blur_restored",
                        "corrected_text": "TN45AB123O",
                        "confidence": 0.72,
                    },
                ]
            },
        )


class BundleStub:
    def __init__(self, vehicles: list[Detection], plates: list[Detection]) -> None:
        self.vehicle = VehicleStub(vehicles)
        self.plate = PlateStub(plates)
        self.reader = ReaderStub()
        self.vehicle_type = None
        self.version = "test-models"


def _scan(tmp_path: Path, vehicles: list[Detection], plates: list[Detection]):
    source = tmp_path / "input.jpg"
    cv2.imwrite(str(source), np.full((120, 160, 3), 120, dtype=np.uint8))
    return scan_images(
        source,
        tmp_path / "result",
        cast(ModelBundle, BundleStub(vehicles, plates)),
        Settings(),
    )


def test_scan_command_accepts_folder_and_review_options():
    args = build_parser().parse_args(
        ["scan", "images", "--recursive", "--detect-only", "--out", "review"]
    )
    assert (args.input, args.recursive, args.detect_only, args.out) == (
        "images",
        True,
        True,
        "review",
    )


def test_scan_exports_candidate_text_boxes_crops_and_annotation(tmp_path: Path):
    vehicle = Detection((10, 10, 150, 115), 0.91, "car")
    plate = Detection((48, 72, 100, 92), 0.95, "plate")

    rows = _scan(tmp_path, [vehicle], [plate])

    assert len(rows) == 1
    row = rows[0]
    assert row["corrected_text"] == "TN45AB1234"
    assert row["valid_indian_format"] is True
    assert row["plate_status"] == "candidate"
    assert row["direction"] == "UNKNOWN"
    assert [candidate["mode"] for candidate in json.loads(row["ocr_candidates"])] == [
        "single",
        "blur_restored",
    ]
    assert Path(row["plate_crop"]).is_file()
    assert Path(row["vehicle_crop"]).is_file()
    assert (tmp_path / "result" / "annotated" / "00001_input_annotated.jpg").is_file()
    with (tmp_path / "result" / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_row = next(csv.DictReader(stream))
        assert csv_row["corrected_text"] == "TN45AB1234"
        assert json.loads(csv_row["ocr_candidates"])[1]["corrected_text"] == "TN45AB123O"
    assert (tmp_path / "result" / "results.json").is_file()
    manifest = json.loads((tmp_path / "result" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["models"]["version"] == "test-models"
    assert manifest["models"]["plate_tiled_search"] is True
    assert manifest["status_counts"] == {"candidate": 1}


def test_scan_keeps_vehicle_row_and_crop_when_no_plate_was_detected(tmp_path: Path):
    vehicle = Detection((10, 10, 150, 115), 0.91, "truck")

    rows = _scan(tmp_path, [vehicle], [])

    assert len(rows) == 1
    assert rows[0]["plate_status"] == "not_detected"
    assert rows[0]["vehicle_type"] == "truck"
    assert Path(rows[0]["vehicle_crop"]).is_file()


def test_scan_keeps_plate_without_vehicle_as_unknown(tmp_path: Path):
    plate = Detection((48, 72, 100, 92), 0.95, "plate")

    rows = _scan(tmp_path, [], [plate])

    assert len(rows) == 1
    assert rows[0]["vehicle_type"] == "unknown"
    assert rows[0]["corrected_text"] == "TN45AB1234"
    assert rows[0]["vehicle_crop"] == ""


def test_scan_recurses_into_subfolders_without_overwriting_annotations(tmp_path: Path):
    source = tmp_path / "images"
    (source / "day").mkdir(parents=True)
    (source / "night").mkdir()
    for folder in ("day", "night"):
        cv2.imwrite(str(source / folder / "same.jpg"), np.zeros((120, 160, 3), dtype=np.uint8))

    rows = scan_images(
        source,
        tmp_path / "batch",
        cast(ModelBundle, BundleStub([], [])),
        Settings(),
        recursive=True,
    )

    assert len(rows) == 2
    annotations = list((tmp_path / "batch" / "annotated").glob("*.jpg"))
    assert len(annotations) == 2
