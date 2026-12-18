"""Hard-condition tests (0.15): moving-vehicle-only registration, deblurring, night handling,
wrong-format review, duplicate suppression and the PaddleOCR adapter.

The pipeline tests use the same scripted gate scene as `test_pipeline.py`; the image tests use
synthetic plate pictures (white plate, black characters) so they need no model download.
"""

# pylint: disable=redefined-outer-name,invalid-name,import-outside-toplevel

from __future__ import annotations

import cv2
import numpy as np
import pytest

from vision_ai.config import CameraConfig, LineConfig, Settings
from vision_ai.db import Database
from vision_ai.detectors import PlateRead
from vision_ai.engine import CameraPipeline
from vision_ai.enhance import deblur, enhance_plate, line_psf, night_enhance
from vision_ai.enhance import stats as crop_stats
from vision_ai.evidence import EvidenceStore
from vision_ai.motion import MotionInfo, TrackMotion
from vision_ai.ocr_paddle import ChainReader, PaddlePlateReader, clean_text
from vision_ai.registration import decide_registration
from vision_ai.voting import VoteResult

FPS = 10.0
LINE = LineConfig(x1=0.0, y1=0.5, x2=1.0, y2=0.5, in_side="right", margin=0.02)
DOWN = ((260, 40, 380, 160), (260, 330, 380, 450))


@pytest.fixture
def rig(tmp_path, gate_scene):
    scene_cls, vehicle_cls, make_bundle = gate_scene

    def build(vehicles, *, settings: Settings | None = None, frames=None):
        sc = scene_cls(vehicles)
        db = Database()
        ev = EvidenceStore(tmp_path / "evidence")
        cam = CameraConfig(
            id="gate", name="Gate", source="rtsp://192.168.1.20/stream1", mode="line", line=LINE
        )
        s = settings or Settings()
        s.detection.motion_gate = False
        s.testing.active = False
        pipe = CameraPipeline(cam, make_bundle(sc), db, ev, lambda: s, live=False)
        last = frames if frames is not None else max(v.end for v in vehicles) + 25
        events = []
        for i in range(last):
            events += pipe.process_frame(sc.frame(i), 1_700_000_000 + i / FPS)
        events += pipe.flush()
        return events, db, pipe, ev

    return build, vehicle_cls


# ---- 1. moving vehicle only -----------------------------------------------------------------
def test_parked_vehicle_is_never_registered(rig):
    build, V = rig
    s = Settings()
    s.motion.parked_after_s = 1.0
    parked = V(0, 80, DOWN[1], DOWN[1], reads=["TN45AB1234"])  # appears and never moves
    events, _db, pipe, _ = build([parked], settings=s, frames=90)
    assert events == []
    assert pipe.stats.tracks_parked >= 1  # dropped as parked, not counted as a passage
    assert pipe.stats.events == 0


def test_moving_vehicle_is_registered(rig):
    build, V = rig
    events, _db, pipe, _ = build([V(0, 30, *DOWN, reads=["TN45AB1234"])])
    assert len(events) == 1
    assert (events[0]["direction"], events[0]["status"]) == ("IN", "accepted")
    assert events[0]["plate"] == "TN45AB1234"
    assert pipe.stats.tracks_parked == 0


def test_motion_record_separates_moving_from_parked():
    motion = TrackMotion(window_s=1.0, min_travel=0.25, min_diff_share=0.5, parked_after_s=2.0)
    # A vehicle crossing the picture: centroid travel far above 25% of the box diagonal.
    info = None
    for i in range(6):
        box = (100.0, 20.0 + i * 30, 220.0, 140.0 + i * 30)
        info = motion.update(box, None, 1000.0 + i / 10)
    assert info is not None and info.moving and not info.parked and info.travel > 0.25

    still = TrackMotion(window_s=1.0, min_travel=0.25, min_diff_share=0.5, parked_after_s=2.0)
    for i in range(40):  # 4 s in the same place: no travel, no frame difference
        info = still.update((100.0, 20.0, 220.0, 140.0), None, 2000.0 + i / 10)
    assert info.moving is False and info.parked is True and info.still_for_s >= 2.0


# ---- 4/5. deblurring and night handling on plate crops --------------------------------------
def _plate(text: str = "TN45AB1234", *, height: int = 48) -> np.ndarray:
    """A white plate with black characters: enough structure for a blur score."""
    img = np.full((height, height * 3, 3), 235, np.uint8)
    cv2.putText(
        img, text, (8, int(height * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, height / 45, (20, 20, 20), 2
    )
    return img


def test_blurred_plate_crop_is_sharpened():
    sharp = _plate()
    blurred = cv2.filter2D(sharp, -1, line_psf(15, 0.0))
    before = crop_stats(blurred).sharpness
    after_img, info = deblur(blurred.astype(np.uint8), method="richardson_lucy", iterations=6)
    after = crop_stats(after_img).sharpness
    assert info.deblur is True
    assert after > before * 1.5  # the blur score really improved
    assert after_img.shape == blurred.shape  # the crop keeps its size and colour type


def test_deblur_is_skipped_for_a_sharp_crop():
    sharp = _plate()
    _, info = enhance_plate(sharp, night=False, deblur_enabled=True, deblur_min_sharpness=10.0)
    assert info.deblur is False  # nothing to fix, nothing is touched


def test_dark_plate_crop_is_lifted_and_glare_is_clipped():
    plate = (_plate().astype(np.int16) * 0.25).astype(np.uint8)  # a night crop
    plate[4:16, 20:80] = 255  # a headlight blob
    before = crop_stats(plate)
    out, info = night_enhance(plate, denoise=True)
    after = crop_stats(out)
    assert info.night is True
    assert after.brightness > before.brightness + 20  # the plate is readable now
    assert out.shape == plate.shape
    assert after.glare_share <= before.glare_share  # highlights were compressed, not amplified


# ---- 8. registration rules ------------------------------------------------------------------
def _accepted_vote() -> VoteResult:
    return VoteResult(
        plate="TN45AB1234",
        confidence=0.95,
        min_char_conf=0.9,
        char_confs=[0.9] * 10,
        support=4,
        total=4,
        agreement=1.0,
        valid=True,
        plain_support=4,
    )


def test_registration_needs_movement_but_a_crossing_is_evidence():
    cfg = Settings().recognition
    still = MotionInfo(False, False, 0.0, 0.0, 0.0, frames=6)
    moving = MotionInfo(True, False, 0.8, 0.2, 0.0, frames=6)
    assert decide_registration(_accepted_vote(), cfg, motion=still).status == "pending"
    assert "not seen moving" in decide_registration(_accepted_vote(), cfg, motion=still).reason
    assert decide_registration(_accepted_vote(), cfg, motion=moving).status == "accepted"
    # The line judge's crossing stands in for the motion record (a synthetic static box in the
    # tests, a vehicle that was already past the line when it was first detected).
    assert (
        decide_registration(_accepted_vote(), cfg, motion=still, require_movement=False).status
        == "accepted"
    )


# ---- 9/8. wrong format and duplicates -------------------------------------------------------
def test_wrong_format_read_is_sent_to_review(rig):
    build, V = rig
    events, _db, _, _ = build([V(0, 30, *DOWN, reads=["AB1234"])])  # not an Indian registration
    assert len(events) == 1
    e = events[0]
    assert (e["status"], e["plate"]) == ("pending", "")
    assert "format" in e["status_reason"]
    assert e["plate_candidate"]  # kept for the reviewer


def test_duplicate_passage_is_suppressed(rig):
    build, V = rig
    first = V(0, 30, *DOWN, reads=["TN45AB1234"])
    second = V(36, 66, *DOWN, reads=["TN45AB1234"])  # same plate, inside the cooldown window
    events, _db, pipe, _ = build([first, second], frames=90)
    assert [e["plate"] for e in events] == ["TN45AB1234"]
    assert pipe.stats.merged == 1
    assert pipe.stats.events == 1


# ---- 6. PaddleOCR adapter -------------------------------------------------------------------
def test_paddle_reader_restricts_text_and_joins_two_rows():
    def recogniser(img):
        # Two stacked rows: the top half is brighter than the bottom half.
        return "TN-45" if float(img.mean()) > 225 else "ab 1234"

    reader = PaddlePlateReader(recognizer=recogniser)
    img = np.full((80, 150, 3), 255, np.uint8)  # squarish, like a two-line bike plate
    img[44:] = 200  # the bottom row is a little greyer, so the stub can tell the halves apart
    read = reader.read(img, two_row_split=True)
    assert read is not None
    # Alphanumerics only, upper case, both rows joined top to bottom, and it is a valid plate.
    assert read.normalized == "TN45AB1234"
    assert read.mode == "two_row" and read.valid


def test_clean_text_keeps_only_alphanumerics():
    assert clean_text(" tn-45 ab 1234 ") == "TN45AB1234"


def test_chain_reader_prefers_the_better_reading():
    class Reader:
        """Stands in for a reader: returns the same reading for every crop."""

        def __init__(self, read):
            self._read = read

        def read(self, _plate_img, **_kwargs):  # a stub: the crop does not matter
            return self._read

    def make(text, valid, conf):
        return PlateRead(
            raw=text,
            normalized=text,
            corrected=text,
            char_confs=[conf] * len(text),
            confidence=conf,
            min_char_conf=conf,
            mode="single",
            valid=valid,
        )

    chain = ChainReader(
        [Reader(make("TN45AB123X", False, 0.6)), Reader(make("TN45AB1234", True, 0.8))],
        names=["paddle", "fast"],
    )
    best = chain.read(np.zeros((40, 120, 3), np.uint8))
    assert best is not None and best.corrected == "TN45AB1234"
    assert best.extras["engine"] == "fast"
