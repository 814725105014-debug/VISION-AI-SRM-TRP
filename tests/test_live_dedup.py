"""Live video sharing, camera grids, cross-camera duplicates and the Excel writer."""

import datetime as dt
import threading
import time

import numpy as np

from vision_ai import dedup, live
from vision_ai.config import CameraConfig, Settings
from vision_ai.db import Database
from vision_ai.xlsx import read_xlsx_rows, write_xlsx


def _event(camera_id, plate, direction="IN", status="pending", **kw):
    now = time.time()
    e = {
        "ts": now,
        "first_seen": now - 2,
        "last_seen": now,
        "camera_id": camera_id,
        "direction": direction,
        "direction_reason": "",
        "status": status,
        "plate": plate if status == "accepted" else "",
        "plate_candidate": plate,
        "plate_raw": plate,
        "plate_normalized": plate,
        "ocr_confidence": 0.8,
        "min_char_confidence": 0.6,
        "char_confidences": [],
        "det_confidence": 0.7,
        "agreement": 0.8,
        "format_valid": True,
        "status_reason": "",
        "candidates": [],
        "reads": 3,
        "vehicle_type": "car",
    }
    e.update(kw)
    return e


def _gate_db():
    db = Database()
    for cid, gate, source in (
        ("front", "Main gate", "rtsp://192.168.1.20/a"),
        ("rear", "Main gate", "rtsp://192.168.1.21/a"),
        ("west", "West gate", "rtsp://192.168.1.22/a"),
        ("clip", "Main gate", "clip.mp4"),
    ):
        db.save_camera(CameraConfig(id=cid, name=cid, gate=gate, source=source, mode="in"))
    return db


def _merge(db, cam_id, event):
    with dedup.LOCK:
        merged = dedup.merge_duplicate(db, db.get_camera(cam_id), event, Settings())
        if merged is None:
            db.insert_event(event)
        return merged


def test_two_cameras_of_one_gate_record_one_passage():
    db = _gate_db()
    assert _merge(db, "front", _event("front", "TN45AB1234", test=0)) is None
    merged = _merge(db, "rear", _event("rear", "TN45AB1284", test=0))  # one character off
    assert merged is not None and merged["merged_tracks"] == 2
    assert len(db.recent_events(["front", "rear"], 0)) == 1


def test_other_gates_directions_and_trusted_different_plates_stay_apart():
    db = _gate_db()
    _merge(db, "front", _event("front", "TN45AB1234", status="accepted", test=0))
    assert _merge(db, "west", _event("west", "TN45AB1234", test=0)) is None  # another gate
    assert _merge(db, "rear", _event("rear", "TN45AB1234", "OUT", test=0)) is None
    # both read with confidence, and different: two vehicles, not one
    assert _merge(db, "rear", _event("rear", "TN45AB1235", status="accepted", test=0)) is None
    # a recorded video at the same gate never merges into a real camera's event
    assert _merge(db, "clip", _event("clip", "TN45AB1234", test=1)) is None


def test_cameras_finishing_the_same_vehicle_at_once_still_give_one_event():
    db = _gate_db()
    barrier = threading.Barrier(2)

    def finish(cam):
        barrier.wait()
        _merge(db, cam, _event(cam, "TN45AB1234", test=0))

    threads = [threading.Thread(target=finish, args=(c,)) for c in ("front", "rear")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(db.recent_events(["front", "rear"], 0)) == 1


def test_viewers_of_one_camera_share_one_encode():
    shared = live.SharedFrames()
    calls = []

    def make():
        calls.append(1)
        return b"jpeg"

    for _ in range(5):
        assert shared.get(("cam", 960, False), 41, make) == b"jpeg"
    assert len(calls) == 1
    shared.get(("cam", 960, False), 42, make)  # a new camera frame: encoded again
    assert len(calls) == 2


def test_grid_puts_each_camera_in_its_tile():
    composer = live.GridComposer()
    red = np.zeros((720, 1280, 3), np.uint8)
    red[:, :, 2] = 255
    tall = np.zeros((480, 270, 3), np.uint8)  # portrait phone video: letterboxed, not stretched
    tall[:, :, 1] = 255
    out = composer.compose([("a", 1, red), ("b", 1, tall), ("c", -1, None)], 2, 2, 1280)
    assert out.shape == (720, 1280, 3)
    assert out[180, 320, 2] == 255  # top-left tile: camera a
    assert out[180, 960, 1] == 255 and out[180, 660, 1] < 50  # top-right: b, with side bars
    assert out[540, 320].sum() < 60  # camera c has no picture yet: dark tile


def test_grid_request_is_cleaned():
    ids, cols, rows = live.parse_grid("a, b,a,,c", 9, 0)
    assert ids == ["a", "b", "c"] and (cols, rows) == (4, 1)
    ids, _, _ = live.parse_grid(",".join(str(i) for i in range(30)), 4, 4)
    assert len(ids) == 16


def test_excel_file_round_trip(tmp_path):
    when = dt.datetime(2026, 12, 15, 9, 30)
    path = write_xlsx(
        tmp_path / "r.xlsx",
        [
            ("Results", [["Plate", "Time", "OK"], ["TN 45 <AB> & 1234", when, True]]),
            ("Two", [["x"]]),
        ],
    )
    rows = read_xlsx_rows(path, 1)
    assert rows[0] == ["Plate", "Time", "OK"]
    assert rows[1][0] == "TN 45 &lt;AB&gt; &amp; 1234"  # stored escaped, as Excel expects
    assert abs(float(rows[1][1]) - 46371.395833) < 1e-5  # an Excel date, not text


# ---- the ways one vehicle used to be logged twice (v0.13.1) ------------------------------------
def test_a_broken_track_with_one_reading_is_one_passage():
    """The usual duplicate: the track breaks, the second piece has no plate, two events."""
    db = _gate_db()
    now = time.time()
    first = _event("front", "TN45AB1234", status="accepted", first_seen=now - 6, last_seen=now - 4)
    _merge(db, "front", first)
    # the same vehicle, four tenths of a second later, read nothing
    second = _event(
        "front", "", status="pending", first_seen=now - 3.6, last_seen=now - 1, ts=now - 2
    )
    merged = _merge(db, "front", second)
    assert merged is not None  # folded into the event that has the number
    assert merged["plate_candidate"] == "TN45AB1234"
    assert len(db.recent_events(["front"], 0)) == 1


def test_two_blank_pieces_are_merged_only_when_they_touch():
    db = _gate_db()
    now = time.time()
    _merge(db, "front", _event("front", "", first_seen=now - 6, last_seen=now - 4))
    touching = _event("front", "", first_seen=now - 3.5, last_seen=now - 2)
    assert _merge(db, "front", touching) is not None  # one broken track
    far = _event("front", "", first_seen=now + 40, last_seen=now + 42)
    assert _merge(db, "front", far) is None  # another vehicle, minutes later


def test_readings_that_differ_only_by_look_alike_characters_are_one_vehicle():
    db = _gate_db()
    now = time.time()
    _merge(db, "front", _event("front", "TN45AB1234", first_seen=now - 4, last_seen=now - 2))
    # the second piece read B as 8: the same plate, not a second vehicle
    same = _event("front", "TN45A81234", first_seen=now - 1.5, last_seen=now)
    merged = _merge(db, "front", same)
    assert merged is not None
    assert len(db.recent_events(["front"], 0)) == 1


def test_merge_gap_zero_keeps_blank_tracks_apart_when_asked_to():
    db = _gate_db()
    now = time.time()
    settings = Settings()
    settings.events.merge_gap_s = 0.0
    db.save_settings(settings)
    _merge(db, "front", _event("front", "TN45AB1234", first_seen=now - 4, last_seen=now - 2))
    blank = _event("front", "", first_seen=now - 1.5, last_seen=now)
    with dedup.LOCK:
        merged = dedup.merge_duplicate(db, db.get_camera("front"), blank, db.load_settings())
    assert merged is None
