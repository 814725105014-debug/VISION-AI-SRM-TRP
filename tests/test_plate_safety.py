"""Wrong plates must never be auto-registered.

Reported from the gate: wrong characters (0/O, 1/I, 8/B, 5/S, 2/Z), wrong length, wrong state code,
and bad reads accepted instead of queued for review. These tests cover the layers that stop that:

- `vision_ai/plates.py`: Indian format + state code + RTO number + BH year, and the look-alike
  repair (how many characters it had to change, and when a reading is ambiguous);
- `vision_ai/voting.py`: confidence-weighted per-character voting, the number of repairs a plate
  needed, close-call positions, and whether the plain crop supported the number;
- `vision_ai/recognition.py`: the accept/review decision;
- the pipeline: a bad read stays out of `plate` (the trusted field) and keeps only
  `plate_candidate` + a reason, which is what the review queue shows.
"""
# pylint: disable=redefined-outer-name,import-outside-toplevel,invalid-name,protected-access

from __future__ import annotations

import numpy as np
import pytest

from vision_ai.config import CameraConfig, LineConfig, RecognitionSettings, Settings
from vision_ai.db import Database
from vision_ai.detectors import PlateRead, PlateReader
from vision_ai.engine import CameraPipeline
from vision_ai.evidence import EvidenceStore
from vision_ai.imaging import deskew, plate_tilt_deg, upscale_for_ocr
from vision_ai.plates import (
    correct_indian,
    invalid_reason,
    is_valid_indian,
    repair_count,
    repair_options,
)
from vision_ai.recognition import decide
from vision_ai.voting import vote

FPS = 10.0
LINE = LineConfig(x1=0.0, y1=0.5, x2=1.0, y2=0.5, in_side="right", margin=0.02)
DOWN = ((260, 40, 380, 160), (260, 330, 380, 450))


# ---- Indian format --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "plate", ["TN45AB1234", "TN4SAB1234", "MH12DE1433", "DL1CAB1234", "22BH1234AA", "TG09AB1234"]
)
def test_valid_plates(plate):
    assert is_valid_indian(plate)


@pytest.mark.parametrize(
    "plate,reason",
    [
        ("TN00AB1234", "RTO number 00 does not exist"),
        ("ZZ45AB1234", "unknown state code ZZ"),
        ("19BH1234AA", "BH year 19 is before 2021"),
        ("TN45AO1234", "I or O in the series letters"),
    ],
)
def test_invalid_plates_say_why(plate, reason):
    assert not is_valid_indian(plate)
    assert invalid_reason(plate) == reason


def test_repair_reports_how_many_characters_changed():
    assert repair_count("TN45AB1Z34", "TN45AB1234") == 1
    # Two look-alike characters wrong: 2 is exactly where a person should look.
    two = correct_indian("TN45AB1Z3S")
    assert two == "TN45AB1235" and repair_count("TN45AB1Z3S", two) == 2


def test_ambiguous_reading_exposes_both_interpretations():
    # TN45ABI234 can become TN45AB1234 or TN4SAB1234; both are legal, so the alternatives are
    # exposed for the review decision instead of being hidden.
    options = repair_options("TN45ABI234")
    assert "TN45AB1234" in options and "TN4SAB1234" in options
    assert correct_indian("TN45ABI234") == "TN45AB1234"  # the common layout wins the tie


# ---- voting ----------------------------------------------------------------------------------
def read(text: str, conf: float = 0.95, mode: str = "single") -> PlateRead:
    norm = "".join(ch for ch in text.upper() if ch.isalnum())
    corrected = correct_indian(norm)
    return PlateRead(
        raw=text,
        normalized=norm,
        corrected=corrected,
        char_confs=[conf] * len(norm),
        confidence=conf,
        min_char_conf=conf,
        det_conf=0.9,
        sharpness=400.0,
        mode=mode,
        valid=is_valid_indian(corrected),
    )


def test_lookalike_reads_agree_on_one_plate():
    reads = [read("TN45AB1Z34"), read("TN45AB1234"), read("TN45AB1I34")] * 4
    v = vote(reads, min_char_agreement=0.6)
    assert v.plate == "TN45AB1234" and v.valid
    assert v.repairs == 1 and v.weak_positions == 0
    assert v.plain_support == v.support == 12


def test_close_call_between_two_characters_is_flagged():
    reads = [read("TN45AB1234"), read("TN45AB123S")] * 5
    v = vote(reads, min_char_agreement=0.6)
    assert v.weak_positions >= 1
    assert "too close to call" in decide(v, RecognitionSettings()).reason


def test_invalid_consensus_falls_back_to_a_single_valid_read_for_review_only():
    reads = [read("TN45AB123X"), read("TN45AB123X"), read("TN45AB1234")]
    v = vote(reads)
    assert v.plate == "TN45AB1234" and v.fallback_used
    d = decide(v, RecognitionSettings())
    assert d.status == "pending"
    assert "character vote itself did not form a valid plate" in d.reason


def test_two_repairs_need_a_person():
    v = vote([read("TN45AB1Z3S")] * 4)
    d = decide(v, RecognitionSettings())
    assert v.repairs == 2
    assert d.status == "pending" and "look-alike character(s) repaired" in d.reason


def test_variant_only_reads_never_auto_accept():
    v = vote([read("TN45AB1234", mode="upscaled")] * 5)
    d = decide(v, RecognitionSettings())
    assert v.valid and v.plain_support == 0
    assert d.status == "pending" and "plain plate crop" in d.reason


def test_turned_and_zoomed_reads_are_real_detections_and_may_accept():
    for mode in ("tilt+15", "tilt-30", "zoom"):
        assert decide(vote([read("TN45AB1234", mode=mode)] * 3), RecognitionSettings()).status == (
            "accepted"
        )


def test_weakest_character_threshold():
    reads = []
    for _ in range(4):
        r = read("TN45AB1234")
        r.char_confs[3] = 0.45  # one character below min_char_conf (0.60)
        r.min_char_conf = 0.45
        reads.append(r)
    v = vote(reads)
    d = decide(v, RecognitionSettings())
    assert v.min_char_conf < 0.60 and d.status == "pending" and "weakest character" in d.reason


# ---- reader alignment ------------------------------------------------------------------------
def test_separators_do_not_shift_character_confidences():
    """The reader's padding/separator characters must not move the per-character confidences: they
    are indexed by plate position, and a shift made the per-character check meaningless."""
    reader = PlateReader.__new__(PlateReader)
    reader.name = "stub"
    text = "TN-45 AB-1234"
    confs = [0.95] * len(text)
    reader._run = lambda _imgs: [(text, list(confs))]  # type: ignore[method-assign]
    cands = reader._candidates([("single", [np.zeros((20, 80, 3), np.uint8)])], 0.9, 100.0, True)
    assert len(cands) == 1
    c = cands[0]
    assert c.normalized == "TN45AB1234" and c.corrected == "TN45AB1234"
    assert len(c.char_confs) == len(c.corrected) == 10


# ---- pipeline --------------------------------------------------------------------------------
@pytest.fixture
def build(tmp_path, gate_scene):
    scene_cls, vehicle_cls, make_bundle = gate_scene

    def run(reads, *, ocr_conf=0.95, settings: Settings | None = None):
        sc = scene_cls([vehicle_cls(0, 30, *DOWN, reads=reads, ocr_conf=ocr_conf)])
        s = settings or Settings()
        s.detection.motion_gate = False
        s.testing.active = False
        pipe = CameraPipeline(
            CameraConfig(
                id="gate", name="Gate", source="rtsp://192.168.1.20/1", mode="line", line=LINE
            ),
            make_bundle(sc),
            Database(),
            EvidenceStore(tmp_path / "ev"),
            lambda: s,
            live=False,
        )
        events = []
        for i in range(60):
            events += pipe.process_frame(sc.frame(i), 1_700_000_000 + i / FPS)
        events += pipe.flush()
        return events

    return run


def test_similar_characters_are_merged_into_one_correct_plate(build):
    events = build(["TN45AB1234", "TN45A81234", "TN45AB1Z34", "TN45ABI234"])
    assert len(events) == 1
    e = events[0]
    assert (e["status"], e["plate"], e["plate_candidate"]) == (
        "accepted",
        "TN45AB1234",
        "TN45AB1234",
    )


def test_a_close_call_character_is_reviewed_and_the_setting_controls_it(build):
    # The last character is split between 4, 5 and 6: no single character is confident, however
    # sure the OCR was of each reading. (min_char_conf is lowered so the close-call rule is the
    # only one in play.)
    reads = ["TN45AB1234", "TN45AB1235", "TN45AB1236"]
    s = Settings()
    s.recognition.min_char_conf = 0.25
    e = build(reads, settings=s)[0]
    assert e["status"] == "pending" and "too close to call" in e["status_reason"]
    # ... and the pipeline really passes the configured rule to the vote:
    s.recognition.min_char_agreement = 0.30
    e = build(reads, settings=s)[0]
    assert (e["status"], e["plate"]) == ("accepted", "TN45AB1234")


def test_wrong_state_code_goes_to_review(build):
    events = build(["ZZ45AB1234"])
    e = events[0]
    assert e["status"] == "pending" and e["plate"] == "" and e["format_valid"] is False
    assert "Indian" in e["status_reason"]


def test_two_lookalike_repairs_go_to_review(build):
    events = build(["TN45AB1Z3S"])
    e = events[0]
    assert e["status"] == "pending" and e["plate"] == ""
    assert e["plate_candidate"] == "TN45AB1235"
    assert "look-alike" in e["status_reason"]


def test_low_confidence_bad_read_is_never_registered(build):
    events = build(["TN45AB1234"], ocr_conf=0.55)
    e = events[0]
    assert e["status"] == "pending" and e["plate"] == ""
    assert e["plate_candidate"] == "TN45AB1234"


# ---- crop handling for small / tilted bike plates --------------------------------------------
def _plate_crop(angle: float, width: int = 200, height: int = 56) -> np.ndarray:
    import cv2

    img: np.ndarray = np.full((height, width, 3), 30, np.uint8)
    cv2.putText(img, "TN45AB1234", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 2)
    if not angle:
        return img
    m = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (width, height), borderMode=cv2.BORDER_REPLICATE)


def test_small_crops_are_enlarged_but_large_ones_are_not():
    small = np.zeros((20, 70, 3), np.uint8)
    big = np.zeros((120, 400, 3), np.uint8)
    assert upscale_for_ocr(small, 64).shape[0] == 64
    assert upscale_for_ocr(big, 64) is None


def test_a_level_plate_is_never_turned_and_a_tilted_one_is():
    assert plate_tilt_deg(_plate_crop(0.0)) == 0.0
    for true_angle in (-12.0, 12.0):
        img = _plate_crop(true_angle)
        measured = plate_tilt_deg(img)
        assert abs(abs(measured) - abs(true_angle)) < 4.0
        assert abs(measured + true_angle) < 4.0  # the turn straightens it back
        straightened, applied = deskew(img, 18.0)
        assert applied == measured
        # The crop is clearly straighter than it was (the measurement on a rendered, low-contrast
        # crop is approximate; it does not always reach zero).
        assert abs(plate_tilt_deg(straightened)) < abs(measured) - 1.0
