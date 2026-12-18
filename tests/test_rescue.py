"""Fast vehicles: the rescue views of a plate crop, the stacked last look, and the rule that
decides when a reconstructed view may be trusted.

The scenes here are synthetic on purpose: they test the decision logic and the image handling, not
the OCR model. The model's behaviour on blurred plates is measured in
tools/validation/motion_eval.py (results in docs/reports/VISION_AI_v0.13_Update.md).
"""
# pylint: disable=import-outside-toplevel,invalid-name,protected-access  # test locals

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from vision_ai import deblur
from vision_ai.config import Settings
from vision_ai.detectors import PlateRead, PlateReader
from vision_ai.plates import extract_indian, find_indian
from vision_ai.recognition import RECONSTRUCTED_FRAMES, decide
from vision_ai.voting import vote


# ---- helpers ------------------------------------------------------------------------------------
def plate_crop(width: int = 200, height: int = 64, text: str = "TN45AB1234") -> np.ndarray:
    img = np.full((height, width, 3), 235, np.uint8)
    cv2.rectangle(img, (1, 1), (width - 2, height - 2), (20, 20, 20), 2)
    fs = height / 90
    cv2.putText(
        img,
        text,
        (6, int(height * 0.78)),
        cv2.FONT_HERSHEY_SIMPLEX,
        fs,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return img


def smeared(img: np.ndarray, length: int) -> np.ndarray:
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0 / length
    return cv2.filter2D(img, -1, kernel)


def stub_reader(per_image) -> tuple[PlateReader, list[int]]:
    """A PlateReader whose OCR is a function of the image index inside each batch."""
    reader = PlateReader.__new__(PlateReader)
    calls: list[int] = []

    def run(images):
        calls.append(len(images))
        return [per_image(i) for i in range(len(images))]

    reader._run = run  # type: ignore[method-assign]
    return reader, calls


# ---- image handling -----------------------------------------------------------------------------
def test_motion_kernel_is_a_normalised_straight_line():
    kernel = deblur.motion_kernel(7)
    assert float(kernel.sum()) == pytest.approx(1.0, abs=1e-6)
    row = kernel[kernel.shape[0] // 2]
    assert all(float(v) == pytest.approx(1 / 7, abs=1e-3) for v in row)  # a flat horizontal line
    assert float(kernel.sum(axis=1).max()) == pytest.approx(1.0)  # nothing off the row
    turned = deblur.motion_kernel(9, angle=45)
    assert float(turned.sum()) == pytest.approx(1.0, abs=1e-6)


def grey(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)


def test_wiener_deblur_restores_a_smeared_plate_best_with_the_matching_kernel():
    sharp = plate_crop()
    blurred = smeared(sharp, 7)
    reference = grey(sharp)
    corr = {
        length: float(
            np.corrcoef(reference.ravel(), grey(deblur.wiener_deblur(blurred, length)).ravel())[
                0, 1
            ]
        )
        for length in (3, 7, 11)
    }
    blurred_corr = float(np.corrcoef(reference.ravel(), grey(blurred).ravel())[0, 1])
    assert corr[7] > corr[3] and corr[7] > corr[11]  # the right length is the best restoration
    assert corr[7] > blurred_corr  # ... and better than not deblurring at all


def test_streak_tells_a_smeared_plate_from_a_sharp_one():
    # No border in this crop: borders are equally strong in both directions and would hide the
    # horizontal-only loss the check is about.
    sharp = plate_crop()[8:56, 8:192]
    blurred = smeared(sharp, 9)
    assert deblur.streak(blurred) < 0.5 < deblur.streak(sharp)
    assert deblur.looks_smeared(blurred) and not deblur.looks_smeared(sharp)


def test_deblur_lengths_form_a_ladder_within_the_crop():
    assert deblur.deblur_lengths(200) == (3, 5, 7, 9)  # the smear a gate camera can produce
    assert deblur.deblur_lengths(200, max_px=15, top_px=15) == (3, 5, 7, 9, 11, 13, 15)
    assert max(deblur.deblur_lengths(40)) <= 8  # a fifth of a small crop is the limit
    assert not deblur.deblur_lengths(20)  # too small to deblur


def test_upscale_reaches_the_width_the_reader_likes_and_caps_the_scale():
    small = plate_crop(width=60)
    bigger, scale = deblur.upscale(small, min_width=160)
    assert bigger.shape[1] >= 160 and scale > 1
    tiny = plate_crop(width=10)
    limited, scale = deblur.upscale(tiny, min_width=160, max_scale=4.0)
    assert scale == pytest.approx(4.0) and limited.shape[1] == 40


def test_binarize_returns_three_channels():
    out = deblur.binarize(plate_crop())
    assert out.ndim == 3 and out.shape[2] == 3


def test_stack_averages_aligned_frames_and_enlarges_them():
    frame = plate_crop(width=120)
    shots = []
    for k in range(3):
        shifted = cv2.warpAffine(
            frame,
            np.float32([[1, 0, 0.4 * k], [0, 1, -0.3 * k]]),
            (frame.shape[1], frame.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        shots.append(shifted)
    stacked = deblur.stack(shots)
    assert stacked is not None
    assert stacked.shape[0] == frame.shape[0] * 2 and stacked.shape[1] == frame.shape[1] * 2


def test_stack_needs_two_frames_of_the_same_plate():
    assert deblur.stack([plate_crop()]) is None
    other = np.full((64, 200, 3), 30, np.uint8)  # a completely different picture
    assert deblur.stack([plate_crop(), other]) is None


# ---- plate text inside a noisy reading ----------------------------------------------------------
@pytest.mark.parametrize(
    "raw,plate",
    [
        ("TN45AB1234", "TN45AB1234"),
        ("IND TN45AB1234 2024", "TN45AB1234"),  # sticker or watermark around the plate
        ("TNTN45ABI234", "TN45AB1234"),  # look-alike repaired inside the window
        ("MH12DE1433", "MH12DE1433"),
        ("", ""),
        ("HELLO", ""),
    ],
)
def test_extract_indian_finds_the_registration_inside_a_noisy_reading(raw, plate):
    assert extract_indian(raw) == plate


def test_find_indian_reports_where_the_plate_was():
    found = find_indian("XX TN45AB1234 YY")
    assert found is not None
    plate, start, end = found
    assert plate == "TN45AB1234" and end - start == len(plate)


# ---- the reader's rescue views ------------------------------------------------------------------
def read_with(per_image, img):
    """read() with the two-row split off, so image 0 is always the plain crop and the rest are
    rescue views (a two-row plate joins two images into one reading)."""
    reader, calls = stub_reader(per_image)
    return reader.read(img, det_conf=0.9, two_row_split=False), reader, calls


def test_a_good_plain_reading_is_never_replaced_by_a_more_confident_rescue_view():
    # Image 0 is the crop as the camera saw it; every later image is a rescue view.
    def per_image(i):
        return ("TN45AB1234", [0.90] * 10) if i == 0 else ("TN45AB9999", [0.99] * 10)

    read, _reader, calls = read_with(per_image, plate_crop(width=90))
    assert read is not None
    assert read.corrected == "TN45AB1234" and read.rescue is False
    assert calls == [1]  # a clear, valid reading: no second look was even attempted


def test_a_weak_plain_reading_is_replaced_by_a_rescue_view():
    def per_image(i):
        return ("TN45AB12", [0.31] * 8) if i == 0 else ("TN45AB1234", [0.93] * 10)

    read, _reader, calls = read_with(per_image, smeared(plate_crop(width=90), 7))
    assert read is not None
    assert read.corrected == "TN45AB1234" and read.valid and read.rescue
    assert len(calls) == 2  # the ladder of rescue views was read in one batch


def test_the_second_look_tries_a_ladder_of_smear_lengths_and_a_thresholded_copy():
    def per_image(i):
        return ("TN45AB12", [0.31] * 8) if i == 0 else ("TN45AB1234", [0.93] * 10)

    _rescue, _reader, calls = read_with(per_image, smeared(plate_crop(width=200), 7))
    # 1 plain image, then 4 deblur lengths (3, 5, 7, 9) and one thresholded copy. This crop is
    # already 200 px wide, so it is not enlarged first.
    assert calls == [1, 5]


def test_rescue_views_can_be_switched_off():
    reader, calls = stub_reader(
        lambda i: ("TN45AB12", [0.3] * 8) if i == 0 else ("TN45AB1234", [0.9] * 10)
    )
    read = reader.read(
        smeared(plate_crop(width=90), 7),
        rescue_variants=False,
        retry_when_weak=False,
        two_row_split=False,
    )
    assert calls == [1]  # one image: the crop itself
    assert read is not None and not read.valid  # nothing rescued it, as asked


def test_stacked_read_is_labelled_and_carries_the_frame_count():
    reader, calls = stub_reader(lambda _i: ("TN45AB1234", [0.9] * 10))
    read = reader.read_stacked([plate_crop(width=120) for _ in range(3)], det_conf=0.8)
    assert read is not None and read.mode == "stack" and read.rescue is True
    assert read.extras["stacked"] == 3 and read.det_conf == 0.8
    assert calls  # the stack went through the same reader


# ---- when a reconstructed view may be trusted ---------------------------------------------------
def _read(text: str, *, ts: float, conf: float = 0.9, rescue: bool = False) -> PlateRead:
    return PlateRead(
        raw=text,
        normalized=text,
        corrected=text,
        char_confs=[conf] * len(text),
        confidence=conf,
        min_char_conf=conf,
        det_conf=0.9,
        sharpness=400.0,
        mode="deblur5" if rescue else "single",
        valid=True,
        ts=ts,
        extras={"rescue": "deblur5"} if rescue else {},
    )


def test_one_frame_of_a_reconstructed_view_goes_to_review():
    v = vote([_read("TN45AB1234", ts=1.0, rescue=True)])
    assert v.support_plain == 0 and v.rescue_frames == 1
    d = decide(v, Settings().recognition)
    assert d.status == "pending"
    assert "reconstructed" in d.reason


def test_three_frames_of_agreeing_reconstructed_views_are_accepted():
    reads = [_read("TN45AB1234", ts=1.0 + i, rescue=True) for i in range(RECONSTRUCTED_FRAMES)]
    v = vote(reads)
    assert v.rescue_frames == RECONSTRUCTED_FRAMES and v.support_plain == 0
    assert decide(v, Settings().recognition).status == "accepted"


def test_a_clear_reading_supports_the_number_against_rescue_readings():
    reads = [
        _read("TN45AB1234", ts=1.0),
        _read("TN45AB1234", ts=2.0, rescue=True),
        _read("TN45AB1234", ts=3.0, rescue=True),
    ]
    v = vote(reads)
    assert v.support_plain == 1
    assert decide(v, Settings().recognition).status == "accepted"


def test_the_clear_view_rule_can_be_switched_off():
    cfg = Settings().recognition
    cfg.require_clear_view = False
    cfg.min_reads = 1
    v = vote([_read("TN45AB1234", ts=1.0, rescue=True)])
    assert decide(v, cfg).status == "accepted"


# ---- the gate pipeline keeps a fast vehicle's frames --------------------------------------------
def test_is_fast_measures_speed_against_the_vehicle_own_width():
    from vision_ai.engine import _is_fast
    from vision_ai.tracker import Track

    def track(width: int, vx: float) -> Track:
        return Track(
            track_id=1,
            box=(100.0, 100.0, 100.0 + width, 200.0),
            first_seen=0.0,
            last_seen=1.0,
            velocity=(vx, 0.0, vx, 0.0),
        )

    assert _is_fast(track(100, 150), 1.0)  # 1.5 widths per second
    assert not _is_fast(track(100, 50), 1.0)  # half a width per second
    assert _is_fast(track(40, 50), 1.0)  # a small, distant vehicle at the same speed


def _pipeline_with_reader(reader: Any) -> Any:
    from types import SimpleNamespace

    from vision_ai.engine import CameraPipeline, PipelineStats
    from vision_ai.metrics import StageTimer

    pipe: Any = CameraPipeline.__new__(CameraPipeline)
    pipe.stats = PipelineStats()
    pipe.timer = StageTimer()
    pipe.bundle = SimpleNamespace(reader=reader)
    return pipe


def test_small_plate_frames_are_kept_for_a_fast_vehicle_only():
    from types import SimpleNamespace

    from vision_ai.config import OcrSettings
    from vision_ai.engine import TrackState

    pipe = _pipeline_with_reader(SimpleNamespace())
    s = Settings()
    frame = np.zeros((480, 640, 3), np.uint8)
    fast, slow = TrackState(fast=True), TrackState(fast=False)
    for _ in range(10):
        pipe._keep_for_stack(frame, fast, (120, 400, 150, 418), s)
        pipe._keep_for_stack(frame, slow, (120, 400, 150, 418), s)
    assert len(fast.small_crops) == OcrSettings().frame_stack_reads  # capped, not unbounded
    assert not slow.small_crops  # an ordinary vehicle is not stacked


def test_stacked_last_look_runs_once_and_adds_the_reading():
    from vision_ai.engine import TrackState
    from vision_ai.tracker import Track

    class StackingReader:
        name = "stacking"

        def __init__(self) -> None:
            self.calls = 0

        def read_stacked(self, crops, *, det_conf=0.0, **_options):  # pylint: disable=W0613
            self.calls += 1
            read = _read("TN45AB1234", ts=9.5, rescue=True, conf=0.9)
            read.mode = "stack"
            return read

    reader = StackingReader()
    pipe = _pipeline_with_reader(reader)
    st = TrackState(fast=True, small_crops=[plate_crop(width=40) for _ in range(3)])
    st.plate_det_confs = [0.8]
    t = Track(track_id=1, box=(100.0, 380.0, 200.0, 440.0), first_seen=0.0, last_seen=9.5)
    pipe._stacked_read(t, st, Settings())
    assert reader.calls == 1 and pipe.stats.stack_reads == 1
    assert st.reads and st.reads[0].mode == "stack" and st.consensus == "TN45AB1234"
    assert not st.small_crops  # consumed: a second look happens only once

    pipe._stacked_read(t, st, Settings())
    assert reader.calls == 1  # nothing left to stack


def test_a_reader_without_stacking_is_simply_skipped():
    from types import SimpleNamespace

    from vision_ai.engine import TrackState
    from vision_ai.tracker import Track

    pipe = _pipeline_with_reader(SimpleNamespace())  # no read_stacked attribute
    st = TrackState(fast=True, small_crops=[plate_crop(width=40) for _ in range(3)])
    t = Track(track_id=1, box=(100.0, 380.0, 200.0, 440.0), first_seen=0.0, last_seen=9.5)
    pipe._stacked_read(t, st, Settings())
    assert not st.reads and pipe.stats.stack_reads == 0


def test_fast_motion_settings_have_safe_defaults():
    from vision_ai.config import OcrSettings, ProcessingSettings, RecognitionSettings

    ocr, processing, recognition = OcrSettings(), ProcessingSettings(), RecognitionSettings()
    assert ocr.rescue_variants and ocr.retry_when_weak
    assert ocr.frame_stack_reads >= 2 and ocr.upscale_min_width >= 64
    assert processing.fast_motion_boost and processing.fast_motion_fps > processing.max_fps
    assert recognition.require_clear_view
