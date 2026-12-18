"""Unit tests: tracker, voting, direction, recognition, camera policy, models, evaluation."""
# pylint: disable=redefined-outer-name,import-outside-toplevel,invalid-name,line-too-long  # pytest fixtures, scene names

from __future__ import annotations

import sys

import pytest

from vision_ai import models
from vision_ai.cameras import CameraSourceError, open_address, redact, validate_source
from vision_ai.config import LineConfig, RecognitionSettings, Settings
from vision_ai.detectors import PlateRead
from vision_ai.direction import LineJudge, fixed_direction
from vision_ai.evaluation import cer, evaluate_events
from vision_ai.recognition import decide
from vision_ai.tracker import Tracker, TrackInput, iou
from vision_ai.voting import levenshtein, similar, vote


# ---- tracker ------------------------------------------------------------------------------------
def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert round(iou((0, 0, 10, 10), (5, 0, 15, 10)), 3) == 0.333


def test_tracker_keeps_one_id_for_a_moving_vehicle():
    tr = Tracker(min_hits=2)
    ids = set()
    for i in range(20):
        x = 10 + i * 8
        active, _ = tr.update([TrackInput((x, 100, x + 100, 180), 0.9, "car")], i * 0.1)
        ids |= {t.track_id for t in active}
    assert ids == {1}
    assert tr.tracks[1].confirmed and tr.tracks[1].label == "car"


def test_tracker_low_confidence_keeps_track_alive_but_does_not_start_one():
    tr = Tracker(min_hits=2, high_thresh=0.5, low_thresh=0.2)
    for i in range(3):
        tr.update([TrackInput((100, 100, 200, 200), 0.9, "car")], i * 0.1)
    for i in range(3, 10):  # partly hidden: weak detections only
        active, ended = tr.update([TrackInput((100, 100, 200, 200), 0.3, "car")], i * 0.1)
        assert [t.track_id for t in active] == [1] and not ended
    _, _ = tr.update([TrackInput((400, 100, 500, 200), 0.3, "car")], 1.0)
    assert list(tr.tracks) == [1]  # weak detection elsewhere did not create a track


def test_tracker_ends_track_after_max_lost_and_new_vehicle_gets_new_id():
    tr = Tracker(min_hits=1, max_lost_s=0.5)
    tr.update([TrackInput((0, 0, 50, 50), 0.9, "car")], 0.0)
    _, ended = tr.update([], 0.6)
    assert [t.track_id for t in ended] == [1]
    active, _ = tr.update([TrackInput((0, 0, 50, 50), 0.9, "car")], 0.7)
    assert [t.track_id for t in active] == [2]


def test_tracker_majority_label():
    tr = Tracker(min_hits=1)
    for i, lab in enumerate(["car", "truck", "car", "car"]):
        tr.update([TrackInput((0, 0, 50, 50), 0.9, lab)], i * 0.1)
    assert tr.tracks[1].label == "car"


# ---- voting -------------------------------------------------------------------------------------
def read(text: str, conf: float = 0.9, confs: list[float] | None = None) -> PlateRead:
    from vision_ai.plates import is_valid_indian

    return PlateRead(
        text,
        text,
        text,
        confs or [conf] * len(text),
        conf,
        min(confs or [conf]),
        det_conf=0.8,
        sharpness=300,
        valid=is_valid_indian(text),
    )


def test_levenshtein_and_similar():
    assert levenshtein("TN45AB1234", "TN45A81234") == 1
    assert levenshtein("ABC", "") == 3
    assert similar("TN45AB1234", "TN45AB123", 1)
    assert not similar("TN45AB1234", "KA01MN4321", 1)


def test_vote_groups_one_char_noise_and_votes_per_position():
    v = vote(
        [read("TN45AB1234"), read("TN45A81234", 0.7), read("TN45AB1234"), read("TN45AB1Z34", 0.6)]
    )
    assert v.plate == "TN45AB1234" and v.support == 4 and v.valid and v.agreement == 1.0


def test_vote_separates_really_different_plates():
    v = vote([read("TN45AB1234"), read("TN45AB1234"), read("KA01MN4321", 0.95)])
    assert v.plate == "TN45AB1234" and v.support == 2 and v.agreement < 1
    assert {c["plate"] for c in v.candidates} == {"TN45AB1234", "KA01MN4321"}


def test_vote_weak_character_is_reported():
    v = vote([read("TN45AB1234", 0.9, [0.95] * 9 + [0.3])])
    assert v.min_char_conf == pytest.approx(0.3)


def test_vote_empty():
    v = vote([])
    assert v.plate == "" and v.total == 0


# ---- recognition decision -------------------------------------------------------------------------
def test_decision_outcomes():
    cfg = RecognitionSettings()
    assert decide(vote([read("TN45AB1234")] * 3), cfg).status == "accepted"
    assert decide(vote([read("TN45AB1234")]), cfg).status == "pending"  # one read only
    assert decide(vote([read("TN45AB1234", 0.6)] * 3), cfg).status == "pending"
    assert decide(vote([read("5AU5341")] * 3), cfg).status == "pending"  # not an Indian format
    assert decide(vote([read("TN45AB1234", 0.2)]), cfg).status == "rejected"
    assert decide(vote([]), cfg).status == "pending"


# ---- direction ------------------------------------------------------------------------------------
def judge(in_side="left") -> LineJudge:
    return LineJudge(
        LineConfig(x1=0, y1=0.5, x2=1, y2=0.5, in_side=in_side, margin=0.02), (1000, 1000)
    )


def test_line_crossing_up_is_left_side():
    j = judge("left")  # line drawn left->right, left side = top of the image
    for i, y in enumerate(range(900, 100, -100)):
        j.update(1, (500, y), i)
    d = j.decide(1)
    assert (d.direction, d.passage) == ("IN", True)


def test_line_crossing_down_with_in_side_left_is_out():
    j = judge("left")
    for i, y in enumerate(range(100, 900, 100)):
        j.update(1, (500, y), i)
    assert j.decide(1).direction == "OUT"


def test_region_requires_three_observed_frames_and_a_crossing():
    line = LineConfig(x1=0.1, y1=0.5, x2=0.9, y2=0.5, in_side="right", margin=0.02)
    roi = [(0.25, 0.2), (0.75, 0.2), (0.75, 0.8), (0.25, 0.8)]

    too_quick = LineJudge(line, (1000, 1000), roi)
    too_quick.update(1, (500, 400), 0.0)
    too_quick.update(1, (500, 600), 0.1)
    assert too_quick.decide(1).passage is False

    qualified = LineJudge(line, (1000, 1000), roi)
    for i, y in enumerate([400, 420, 440, 560, 580]):
        qualified.update(2, (500, y), i / 10)
    assert qualified.decide(2).direction == "IN"


def test_region_rejects_a_crossing_outside_the_polygon():
    line = LineConfig(x1=0.0, y1=0.5, x2=1.0, y2=0.5, in_side="right", margin=0.02)
    roi = [(0.25, 0.2), (0.75, 0.2), (0.75, 0.8), (0.25, 0.8)]
    j = LineJudge(line, (1000, 1000), roi)
    for i, y in enumerate([400, 420, 440, 560, 580]):
        j.update(1, (100, y), i / 10)
    assert j.decide(1).passage is False


def test_line_extension_outside_finite_endpoints_is_not_a_crossing():
    j = LineJudge(
        LineConfig(x1=0.25, y1=0.5, x2=0.75, y2=0.5, in_side="right", margin=0.02),
        (1000, 1000),
        [(0.05, 0.1), (0.2, 0.1), (0.2, 0.9), (0.05, 0.9)],
    )
    for i, y in enumerate([900, 700, 300, 100]):
        j.update(1, (100, y), i)  # ROI includes it, but the finite gate segment does not
    assert j.decide(1).passage is False


def test_finite_gate_endpoint_counts_as_part_of_the_gate_line():
    j = LineJudge(
        LineConfig(x1=0.25, y1=0.5, x2=0.75, y2=0.5, in_side="left", margin=0.02),
        (1000, 1000),
        [(0.2, 0.1), (0.8, 0.1), (0.8, 0.9), (0.2, 0.9)],
    )
    for i, y in enumerate([900, 700, 300, 100]):
        j.update(1, (250, y), i)
    assert j.decide(1).direction == "IN"


def test_line_stopping_on_the_line_and_reversing():
    j = judge()
    for i, y in enumerate(
        [900, 700, 520, 505, 495, 510, 700, 900]
    ):  # never clears the dead band upward
        j.update(1, (500, y), i)
    assert j.decide(1).passage is False
    j2 = judge()
    for i, y in enumerate([900, 700, 300, 200, 300, 700, 900]):  # crossed, then came back
        j2.update(2, (500, y), i)
    d = j2.decide(2)
    assert (d.direction, d.passage) == ("UNKNOWN", True)


def test_line_record_uncrossed_option():
    j = judge()
    j.update(1, (500, 900), 0)
    assert j.decide(1, record_uncrossed=True).passage is True


def test_fixed_direction():
    assert fixed_direction("in").direction == "IN"
    assert fixed_direction("out").direction == "OUT"


# ---- camera policy ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "src",
    [
        "demo",
        "0",
        "192.168.1.7:8080",
        "rtsp://admin:pw@192.168.1.20:554/stream1",
        "http://10.0.0.5/video",
        "rtsp://cam:{env:GATE_PW}@172.16.0.9/s1",
    ],
)
def test_allowed_sources(tmp_path, src):
    assert validate_source(src, data_dir=tmp_path, allowed_hosts=[])


@pytest.mark.parametrize(
    "src,msg",
    [
        ("rtsp://8.8.8.8/stream", "not allowed"),
        ("http://example.com/cam", "not allowed"),
        ("file:///etc/passwd", "not allowed"),
        ("ftp://192.168.1.2/x", "not allowed"),
        pytest.param(
            "C:\\Windows\\win.ini",
            "inside",
            marks=pytest.mark.skipif(sys.platform != "win32", reason="Windows absolute path"),
        ),
        pytest.param(
            "/etc/passwd",
            "inside",
            marks=pytest.mark.skipif(sys.platform == "win32", reason="POSIX absolute path"),
        ),
        ("../../secret.mp4", "inside"),
        ("12", "0-9"),
        ("", "Enter"),
    ],
)
def test_rejected_sources(tmp_path, src, msg):
    with pytest.raises(CameraSourceError, match=msg):
        validate_source(src, data_dir=tmp_path, allowed_hosts=[])


def test_allowed_hostname_and_video_folder(tmp_path):
    assert validate_source(
        "rtsp://nvr.campus.local/1", data_dir=tmp_path, allowed_hosts=["nvr.campus.local"]
    )
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "gate.mp4").write_bytes(b"x")
    assert validate_source("gate.mp4", data_dir=tmp_path, allowed_hosts=[]).endswith("gate.mp4")


def test_redaction_never_shows_credentials():
    assert (
        redact("rtsp://admin:s3cret@192.168.1.20:554/stream1?token=abc")
        == "rtsp://192.168.1.20:554/stream1"
    )
    assert "s3cret" not in redact("http://u:s3cret@10.0.0.1/video")  # trufflehog:ignore (fake)


def test_env_placeholder_expanded_only_when_opening(monkeypatch):
    monkeypatch.setenv("GATE_PW", "hunter22")
    assert (
        open_address("rtsp://cam:{env:GATE_PW}@172.16.0.9/s1")
        == "rtsp://cam:hunter22@172.16.0.9/s1"
    )
    monkeypatch.delenv("GATE_PW")
    with pytest.raises(CameraSourceError):
        open_address("rtsp://cam:{env:GATE_PW}@172.16.0.9/s1")


# ---- settings -----------------------------------------------------------------------------------
def test_settings_merge_validates():
    s = Settings().merged({"recognition": {"accept_conf": 0.9}})
    assert s.recognition.accept_conf == 0.9
    with pytest.raises(ValueError):
        Settings().merged({"recognition": {"accept_conf": 7}})
    with pytest.raises(ValueError):
        Settings().merged({"nonsense": {}})
    with pytest.raises(ValueError):
        Settings().merged({"tracking": {"unknown_key": 1}})


# ---- models -------------------------------------------------------------------------------------
def test_missing_model_says_how_to_install(tmp_path):
    with pytest.raises(models.ModelMissingError, match="models download"):
        models.resolve("yolox-nano", tmp_path)


def test_tampered_model_is_detected(tmp_path):
    path = models.local_path("yolox-nano", "onnx", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the real model")
    problems = models.verify("yolox-nano", tmp_path)
    assert problems and "does not match" in problems[0]


# ---- evaluation ---------------------------------------------------------------------------------
def test_cer():
    assert cer("TN45AB1234", "TN45AB1234") == 0
    assert cer("TN45AB1234", "TN45A81234") == pytest.approx(0.1)
    assert cer("TN45AB1234", "") == 1.0


def test_evaluate_events_counts():
    truth = [
        {"ts": 10, "plate": "TN45AB1234", "direction": "IN"},
        {"ts": 50, "plate": "KA01MN4321", "direction": "OUT"},
        {"ts": 90, "plate": "TN01G1234", "direction": "IN"},  # missed
    ]
    ev = [
        {
            "ts": 11,
            "plate": "TN45AB1234",
            "plate_candidate": "TN45AB1234",
            "direction": "IN",
            "status": "accepted",
        },
        {
            "ts": 13,
            "plate": "",
            "plate_candidate": "TN45AB1234",
            "direction": "IN",
            "status": "pending",
        },  # duplicate
        {
            "ts": 51,
            "plate": "KA01MN4327",
            "plate_candidate": "KA01MN4327",
            "direction": "IN",
            "status": "accepted",
        },
        {
            "ts": 200,
            "plate": "",
            "plate_candidate": "XX",
            "direction": "IN",
            "status": "pending",
        },  # false event
    ]
    r = evaluate_events(truth, ev, tolerance=5)
    assert r["matched"] == 2 and r["missed_vehicle_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert r["duplicate_event_rate"] == 0.25 and r["false_event_rate"] == 0.25
    assert r["exact_plate_accuracy"] == 0.5 and r["wrong_plate_rate"] == 0.5
    assert r["direction_accuracy"] == 0.5
    assert r["trusted_wrong_rate"] == 0.5


# ---- single instance ------------------------------------------------------------------------------
def test_only_one_instance_per_data_folder(tmp_path):
    from vision_ai.instance import AlreadyRunningError, InstanceLock

    with InstanceLock(tmp_path):
        with pytest.raises(AlreadyRunningError):
            InstanceLock(tmp_path).acquire()
        InstanceLock(tmp_path / "other").acquire()  # a different folder is fine
    with InstanceLock(tmp_path):  # released after the first copy stops
        pass


# ---- two-row plates and OCR defaults ------------------------------------------------------------
def _stub_reader(results):
    """A PlateReader whose OCR returns scripted (text, confs) lists, one list per _run call."""
    from vision_ai.detectors import PlateReader

    reader = PlateReader.__new__(PlateReader)
    calls = []

    def run(images):
        calls.append(len(images))
        return results[len(calls) - 1]

    reader._run = run  # type: ignore[method-assign]  # pylint: disable=protected-access
    return reader, calls


def test_two_row_plate_is_read_from_extended_crop_when_box_holds_only_top_row():
    import numpy as np

    top_only = np.full((20, 80, 3), 200, np.uint8)  # wide box: detector saw only "TN 37"
    extended = np.full((48, 120, 3), 200, np.uint8)
    reader, calls = _stub_reader(
        [[("TN37", [0.9] * 4)], [("TN37", [0.9] * 4), ("LR9978", [0.9] * 6)]]
    )
    r = reader.read(top_only, extended_img=extended)
    assert r is not None and (r.corrected, r.mode, r.valid) == ("TN37LR9978", "two_row_ext", True)
    assert calls == [1, 2]


def test_extended_crop_is_not_read_when_the_plate_is_already_valid():
    import numpy as np

    img = np.full((20, 80, 3), 200, np.uint8)
    reader, calls = _stub_reader([[("TN45AB1234", [0.9] * 10)]])
    r = reader.read(img, extended_img=np.full((48, 120, 3), 200, np.uint8))
    assert r is not None and (r.corrected, r.mode) == ("TN45AB1234", "single")
    assert calls == [1]  # no extra OCR cost for normal plates


def test_extended_plate_crop_covers_the_area_below_the_box():
    import numpy as np

    from vision_ai.engine import _extended_plate_crop

    frame = np.zeros((480, 640, 3), np.uint8)
    c = _extended_plate_crop(frame, (100, 100, 200, 120))
    assert c is not None and c.shape[0] >= 20 + 28 and c.shape[1] > 100


def test_ocr_defaults_follow_validation():
    o = Settings().ocr
    # pylint: disable-next=no-member  # pydantic field defaults confuse pylint's inference
    assert (o.ocr_model, o.min_plate_width_px, o.two_row_extend) == ("cct-xs-in", 60, True)


def test_partial_top_row_reads_do_not_outvote_the_full_plate():
    def pr(text):
        return PlateRead(
            raw=text,
            normalized=text,
            corrected=text,
            char_confs=[0.9] * len(text),
            confidence=0.9,
            min_char_conf=0.9,
            valid=len(text) == 10,
        )

    v = vote([pr("TN37")] * 8 + [pr("TN37LR9978")] * 3)
    assert v.plate == "TN37LR9978" and v.support == 3
    assert vote([pr("TN37")] * 3).plate == "TN37"  # only partial reads: kept for review


def test_one_sided_reason_only_for_tracks_ending_or_starting_at_the_line():
    j = LineJudge(
        LineConfig(x1=0, y1=0.5, x2=1, y2=0.5, in_side="right", margin=0.02), (640, 480)
    )
    assert "approaching" in j.one_sided_reason([(320, 100), (320, 230)])
    assert "moving away" in j.one_sided_reason([(320, 250), (320, 400)])
    assert j.one_sided_reason([(320, 100), (320, 150)]) is None
    assert j.one_sided_reason([(320, 236), (320, 238)]) is None


def test_vehicle_type_refinement():
    from vision_ai.detectors import refine_vehicle_type

    assert refine_vehicle_type("truck", {"auto": 0.9, "none": 0.0}) == ("auto_rickshaw", False)
    assert refine_vehicle_type("bus", {"auto": 0.2, "none": 0.1}) == ("bus", False)
    assert refine_vehicle_type("truck", {"auto": 0.0, "none": 0.9}) == ("truck", True)
    assert refine_vehicle_type("car", None) == ("car", False)


def test_bundled_models_ship_with_the_program_and_verify():
    for name in ("cct-xs-in", "vehicle-type-in"):
        assert models.REGISTRY[name].bundled
        paths = models.resolve(name)  # never needs the models folder or the internet
        assert all(p.is_file() for p in paths.values())
        assert not models.verify(name)
        assert models.version_tag(name) != name  # tagged with the file hash


def test_tracker_keeps_a_fast_close_vehicle_as_one_track():
    t = Tracker(min_hits=1)
    t.update([TrackInput((300, 150, 360, 200), 0.9, "car")], 0.0)
    # Next processed frame: much bigger and lower; IoU with the prediction is tiny.
    active, _ = t.update([TrackInput((305, 175, 395, 255), 0.9, "car")], 0.3)
    assert len(active) == 1


def test_tracker_does_not_merge_a_different_sized_neighbour():
    t = Tracker(min_hits=1)
    t.update([TrackInput((300, 150, 360, 200), 0.9, "car")], 0.0)
    active, _ = t.update(
        [
            TrackInput((300, 150, 360, 200), 0.9, "car"),
            TrackInput((330, 160, 600, 470), 0.9, "bus"),
        ],
        0.3,
    )
    assert len(active) == 2
