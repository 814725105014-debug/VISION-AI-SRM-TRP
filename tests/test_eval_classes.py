"""Per-class evaluation: bike / auto / car detection rate and plate exact-match accuracy."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from vision_ai.evaluation import evaluate_by_class, normalise_class

ROOT = Path(__file__).resolve().parents[1]


def _event(ts, vehicle_type, plate="", candidate="", status="accepted"):
    return {
        "ts": ts,
        "vehicle_type": vehicle_type,
        "plate": plate,
        "plate_candidate": candidate or plate,
        "status": status,
    }


def test_alias_names_are_understood():
    assert normalise_class("bike") == normalise_class("two-wheeler") == "motorcycle"
    assert normalise_class("auto") == normalise_class("three-wheeler") == "auto_rickshaw"
    assert normalise_class("lorry") == "truck"
    assert normalise_class("Car") == "car"


def test_per_class_detection_and_plate_accuracy():
    truth = [
        {"ts": 10.0, "vehicle_class": "bike", "plate": "TN45AB1234"},
        {"ts": 20.0, "vehicle_class": "auto", "plate": "TN09C4567"},
        {"ts": 30.0, "vehicle_class": "car", "plate": "KA01MN4321"},
        {"ts": 40.0, "vehicle_class": "bike", "plate": "TN46AD9007"},  # never detected
    ]
    events = [
        _event(10.4, "motorcycle", "TN45AB1234"),
        # the auto was detected but its plate was read wrong; it stayed in review
        _event(20.3, "auto_rickshaw", "", "TN09C4561", status="pending"),
        _event(29.7, "car", "KA01MN4321"),
        _event(70.0, "car", "MH12DE1433"),  # a false event, outside every truth window
    ]
    report = evaluate_by_class(truth, events, tolerance=5.0)

    bikes = report["by_class"]["motorcycle"]
    assert (bikes["truth"], bikes["detected"], bikes["detection_rate"]) == (2, 1, 0.5)
    assert bikes["exact_plate_accuracy"] == 1.0

    autos = report["by_class"]["auto_rickshaw"]
    assert (autos["detected"], autos["exact_plate_accuracy"]) == (1, 0.0)
    assert autos["wrong_auto_accepted"] == 0  # it was not trusted, so it is not dangerous

    assert report["by_class"]["car"]["exact_plate_accuracy"] == 1.0
    assert (report["all"]["truth"], report["all"]["detected"], report["all"]["detection_rate"]) == (
        4,
        3,
        0.75,
    )
    assert report["all"]["exact_plate_matches"] == 2
    assert [m["vehicle_class"] for m in report["missed"]] == ["motorcycle"]


def test_wrong_plate_that_was_trusted_is_counted():
    truth = [{"ts": 5.0, "vehicle_class": "bike", "plate": "TN45AB1234"}]
    events = [_event(5.2, "motorcycle", "TN45AB1239")]  # accepted, but wrong
    report = evaluate_by_class(truth, events)
    assert report["by_class"]["motorcycle"]["wrong_auto_accepted"] == 1
    assert report["all"]["wrong_auto_accepted"] == 1


def test_table_shows_every_class_with_samples():
    spec = importlib.util.spec_from_file_location(
        "class_eval", ROOT / "tools" / "validation" / "class_eval.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = evaluate_by_class(
        [
            {"ts": 1.0, "vehicle_class": "bike", "plate": "TN45AB1234"},
            {"ts": 2.0, "vehicle_class": "car", "plate": "KA01MN4321"},
        ],
        [_event(1.1, "motorcycle", "TN45AB1234"), _event(2.1, "car", "KA01MN4321")],
    )
    text = module.format_table(report)
    assert "motorcycle" in text and "car" in text
    assert "100.0%" in text  # both read exactly
    assert "all" in text
