"""End-to-end pipeline tests on scripted scenes: one event per passage, direction, voting,
deduplication, evidence, and the three recognition outcomes."""
# pylint: disable=redefined-outer-name,import-outside-toplevel,invalid-name,protected-access  # pytest fixtures, scene names

from __future__ import annotations

import pytest

from vision_ai.config import CameraConfig, LineConfig, Settings
from vision_ai.db import Database
from vision_ai.engine import CameraPipeline
from vision_ai.evidence import EvidenceStore

FPS = 10.0
# Horizontal line across the middle; IN side is below the line (vehicles drive down the image).
LINE = LineConfig(x1=0.0, y1=0.5, x2=1.0, y2=0.5, in_side="right", margin=0.02)
REGION = [(0.25, 0.10), (0.75, 0.10), (0.75, 0.90), (0.25, 0.90)]
DOWN = ((260, 40, 380, 160), (260, 330, 380, 450))  # top -> bottom: crosses into the IN side
UP = (DOWN[1], DOWN[0])


@pytest.fixture
def rig(tmp_path, gate_scene):
    scene_cls, vehicle_cls, make_bundle = gate_scene

    def build(
        vehicles,
        *,
        mode="line",
        settings: Settings | None = None,
        frames=None,
        line=LINE,
        region=None,
    ):
        sc = scene_cls(vehicles)
        db = Database()
        ev = EvidenceStore(tmp_path / "evidence")
        cam = CameraConfig(
            id="gate",
            name="Gate",
            source="rtsp://192.168.1.20/stream1",
            mode=mode,
            line=line,
            region=region or [],
        )
        s = settings or Settings()
        s.detection.motion_gate = False
        s.testing.active = False  # these scenes stand in for a live gate
        pipe = CameraPipeline(cam, make_bundle(sc), db, ev, lambda: s, live=False)
        last = frames if frames is not None else max(v.end for v in vehicles) + 25
        events = []
        for i in range(last):
            events += pipe.process_frame(sc.frame(i), 1_700_000_000 + i / FPS)
        events += pipe.flush()
        return events, db, pipe, ev

    return build, vehicle_cls


def test_one_vehicle_crossing_in_gives_exactly_one_accepted_event(rig):
    build, V = rig
    events, db, _, ev = build([V(0, 30, *DOWN, reads=["TN45AB1234"])])
    assert len(events) == 1
    e = events[0]
    assert (e["direction"], e["status"], e["plate"], e["vehicle_type"]) == (
        "IN",
        "accepted",
        "TN45AB1234",
        "car",
    )
    assert db.count_events(db_q()) == 1
    # Evidence: full frame, plate crop and vehicle crop on disk, found through the store.
    for kind in ("frame", "plate", "vehicle"):
        assert ev.resolve(e[f"{kind}_image"]) is not None
    assert e["model_version"] == "fake@test" and e["reads"] >= 2


def test_driving_the_other_way_is_out(rig):
    build, V = rig
    events, *_ = build([V(0, 30, *UP, reads=["TN45AB1234"])])
    assert [e["direction"] for e in events] == ["OUT"]


@pytest.mark.parametrize(
    ("path", "direction"), [(DOWN, "IN"), (UP, "OUT")]
)
def test_region_and_line_allow_real_entries_and_exits(rig, path, direction):
    build, V = rig
    events, *_ = build(
        [V(0, 30, *path, reads=["TN45AB1234"])], line=LINE, region=REGION
    )
    assert [event["direction"] for event in events] == [direction]


def test_vehicle_crossing_the_line_extension_outside_gate_endpoints_is_ignored(rig):
    build, V = rig
    outside_lane = ((40, 40, 160, 160), (40, 330, 160, 450))
    gate_segment = LineConfig(
        x1=0.35, y1=0.5, x2=0.65, y2=0.5, in_side="right", margin=0.02
    )
    outside_roi = [(0.05, 0.1), (0.2, 0.1), (0.2, 0.9), (0.05, 0.9)]
    events, _, pipe, _ = build(
        [V(0, 30, *outside_lane, reads=["TN45AB1234"])],
        line=gate_segment,
        region=outside_roi,
    )
    assert events == []
    assert pipe.stats.tracks_no_crossing == 1


def test_public_road_vehicle_crossing_line_but_outside_polygon_is_ignored(rig):
    build, V = rig
    road_vehicle = ((40, 40, 160, 160), (40, 330, 160, 450))
    events, _, pipe, _ = build(
        [V(0, 30, *road_vehicle, reads=["TN45AB1234"])], region=REGION
    )
    assert events == []
    assert pipe.stats.tracks_no_crossing == 1


def test_one_character_ocr_noise_does_not_split_the_vehicle(rig):
    build, V = rig
    reads = ["TN45AB1234", "TN45A81234", "TN45AB1234", "TN45AB1Z34", "TN45AB1234"]
    events, *_ = build([V(0, 30, *DOWN, reads=reads)])
    assert len(events) == 1
    assert events[0]["plate"] == "TN45AB1234"
    assert events[0]["status"] == "accepted"


def test_vehicle_that_never_crosses_is_not_logged_even_with_legacy_setting(rig):
    build, V = rig
    parked = ((260, 40, 380, 160), (270, 50, 390, 170))  # stays in the top half
    s = Settings()
    s.events.record_uncrossed = True
    events, _, pipe, _ = build(
        [V(0, 30, *parked, reads=["TN45AB1234"])], settings=s, region=REGION
    )
    assert events == []
    assert pipe.stats.tracks_no_crossing == 1


def test_vehicle_turning_back_inside_region_before_gate_line_is_ignored(rig):
    build, V = rig
    approach_end = (260, 100, 380, 220)  # road-contact point stops before the line at y=240
    approach = V(0, 15, DOWN[0], approach_end, reads=["TN45AB1234"])
    retreat = V(16, 31, approach_end, DOWN[0], reads=["TN45AB1234"])
    events, _, pipe, _ = build([approach, retreat], region=REGION)
    assert events == []
    assert pipe.stats.tracks_no_crossing == 1


def test_crossing_and_reversing_is_unknown_for_review(rig):
    build, V = rig
    # Down across the line, then back up: two separate vehicle segments that keep one track.
    down = V(0, 20, *DOWN, reads=["TN45AB1234"])
    back = V(21, 40, DOWN[1], DOWN[0], reads=["TN45AB1234"])
    events, *_ = build([down, back])
    assert len(events) == 1
    assert events[0]["direction"] == "UNKNOWN"
    assert "returned" in events[0]["direction_reason"]


def test_jitter_on_the_line_is_not_a_crossing(rig):
    build, V = rig
    on_line = ((260, 180, 380, 243), (262, 182, 382, 245))  # bottom edge sits on the line
    events, *_ = build([V(0, 30, *on_line, reads=["TN45AB1234"])])
    assert events == []


def test_two_vehicles_two_events(rig):
    build, V = rig
    a = V(0, 30, (60, 40, 180, 160), (60, 330, 180, 450), reads=["TN45AB1234"])
    b = V(5, 35, (420, 330, 540, 450), (420, 40, 540, 160), reads=["KA01MN4321"], label="bus")
    events, *_ = build([a, b])
    got = sorted((e["plate"], e["direction"], e["vehicle_type"]) for e in events)
    assert got == [("KA01MN4321", "OUT", "bus"), ("TN45AB1234", "IN", "car")]


def test_unreadable_plate_after_real_region_crossing_stays_pending_for_review(rig):
    build, V = rig
    events, *_ = build([V(0, 30, *DOWN, reads=[""])], region=REGION)
    assert len(events) == 1
    assert events[0]["status"] == "pending" and events[0]["plate"] == ""
    assert "no plate" in events[0]["status_reason"]


def test_roi_crossing_with_unreadable_plate_is_kept_even_if_type_model_is_uncertain(
    rig, monkeypatch
):
    from vision_ai.engine import CameraPipeline

    build, V = rig
    monkeypatch.setattr(CameraPipeline, "_classify", lambda *_args: {"none": 0.99})
    events, _, _, _ = build([V(0, 30, *DOWN, reads=[""])], region=REGION)
    assert len(events) == 1 and events[0]["direction"] == "IN"
    assert events[0]["status"] == "pending"


def test_low_confidence_is_pending_and_keeps_candidate_out_of_plate(rig):
    build, V = rig
    events, *_ = build([V(0, 30, *DOWN, reads=["TN45AB1234"], ocr_conf=0.6)])
    e = events[0]
    assert e["status"] == "pending"
    assert e["plate"] == "" and e["plate_candidate"] == "TN45AB1234"


def test_very_low_confidence_single_read_is_rejected(rig):
    build, V = rig
    s = Settings()
    s.ocr.max_reads_per_track = 1
    events, *_ = build([V(0, 30, *DOWN, reads=["TN45AB1234"], ocr_conf=0.2)], settings=s)
    assert events[0]["status"] == "rejected"


def test_foreign_format_is_never_auto_accepted(rig):
    build, V = rig
    events, *_ = build([V(0, 30, *DOWN, reads=["5AU5341"])])
    assert events[0]["status"] == "pending"
    assert "Indian" in events[0]["status_reason"]


def test_fixed_in_and_out_cameras(rig):
    build, V = rig
    sideways = ((40, 200, 160, 320), (480, 200, 600, 320))  # never crosses the (unused) line
    events, *_ = build([V(0, 30, *sideways, reads=["TN45AB1234"])], mode="in")
    assert [e["direction"] for e in events] == ["IN"]
    events, *_ = build([V(0, 30, *sideways, reads=["TN45AB1234"])], mode="out")
    assert [e["direction"] for e in events] == ["OUT"]


def test_short_flicker_is_noise(rig):
    build, V = rig
    events, _, pipe, _ = build([V(0, 1, *DOWN, reads=["TN45AB1234"])], frames=30)
    assert events == [] and pipe.stats.tracks_noise >= 1


def test_broken_track_is_merged_not_duplicated(rig):
    build, V = rig
    # The vehicle disappears for 2 s mid-crossing (occlusion): two tracks, one passage.
    first = V(0, 14, DOWN[0], (260, 160, 380, 280), reads=["TN45AB1234"])
    second = V(35, 50, (260, 200, 380, 320), DOWN[1], reads=["TN45AB1234"])
    _, db, pipe, _ = build([first, second], mode="in")
    assert db.count_events(db_q()) == 1
    assert pipe.stats.merged == 1
    assert db.list_events(db_q())[0]["merged_tracks"] == 2


def test_ocr_stops_once_plate_is_settled(rig):
    build, V = rig
    s = Settings()
    s.ocr.settle_reads = 3
    _, _, pipe, _ = build([V(0, 60, *DOWN, reads=["TN45AB1234"])], settings=s)
    assert pipe.bundle.reader.calls == 3  # not one OCR call per frame


def test_plate_without_vehicle_box_still_tracked(rig):
    build, V = rig
    events, *_ = build([V(0, 30, *DOWN, reads=["TN45AB1234"], vehicle_visible=False)])
    assert len(events) == 1
    assert events[0]["vehicle_type"] == "unknown" and events[0]["plate"] == "TN45AB1234"


def db_q():
    from vision_ai.db import EventQuery

    return EventQuery(limit=1000)


def test_vehicle_waiting_longer_than_max_age_is_logged_when_it_crosses(rig):
    build, V = rig
    s = Settings()
    s.tracking.max_track_age_s = 5.0
    top = DOWN[0]
    # Waits 10 s before the line (e.g. security check at the barrier), then drives through.
    wait = V(0, 100, top, top, reads=["TN45AB1234"])
    drive = V(101, 125, top, DOWN[1], reads=["TN45AB1234"])
    events, _, pipe, _ = build([wait, drive], settings=s)
    assert [(e["direction"], e["plate"]) for e in events] == [("IN", "TN45AB1234")]
    assert pipe.stats.tracks_no_crossing == 0


def test_vehicle_standing_after_crossing_is_decided_at_max_age(rig):
    build, V = rig
    s = Settings()
    s.tracking.max_track_age_s = 5.0
    cross = V(0, 20, *DOWN, reads=["TN45AB1234"])
    stand = V(21, 140, DOWN[1], DOWN[1], reads=["TN45AB1234"])
    events, *_ = build([cross, stand], settings=s, frames=141)
    assert [e["direction"] for e in events] == ["IN"]
    # Decided once the age limit passed (about 5 s in), not when the vehicle left at 14 s.
    assert events[0]["last_seen"] < 1_700_000_000 + 8


def test_waiting_vehicle_plate_is_read_after_it_crosses(rig):
    build, V = rig
    s = Settings()
    s.tracking.max_track_age_s = 5.0
    top = DOWN[0]
    past = (260, 170, 380, 290)  # bottom edge (the road contact point) already past the line
    # Plate unreadable while waiting and crossing (too far / covered); readable only afterwards.
    wait = V(0, 100, top, top, reads=["TN45AB1234"], show_plate=False)
    cross = V(101, 110, top, past, reads=["TN45AB1234"], show_plate=False)
    drive = V(111, 130, past, DOWN[1], reads=["TN45AB1234"])
    events, *_ = build([wait, cross, drive], settings=s)
    assert [(e["direction"], e["plate"], e["status"]) for e in events] == [
        ("IN", "TN45AB1234", "accepted")
    ]


def test_legacy_no_region_keeps_one_sided_review_behavior(rig):
    build, V = rig
    near = (260, 110, 380, 230)  # bottom edge 10 px before the line
    events, _, pipe, _ = build([V(0, 20, DOWN[0], near, reads=["TN45AB1234"])])
    assert [(event["direction"], event["plate"]) for event in events] == [
        ("UNKNOWN", "TN45AB1234")
    ]
    assert pipe.stats.tracks_one_sided == 1


def test_region_mode_does_not_infer_a_passage_from_a_nearby_track(rig):
    build, V = rig
    near = (260, 110, 380, 230)
    events, _, pipe, _ = build(
        [V(0, 20, DOWN[0], near, reads=["TN45AB1234"])], region=REGION
    )
    assert events == [] and pipe.stats.tracks_no_crossing == 1


def test_legacy_no_region_merges_one_sided_tracks_after_a_gap(rig):
    build, V = rig
    before = V(0, 20, DOWN[0], (260, 110, 380, 230), reads=["TN45AB1234"])
    after = V(45, 65, (260, 140, 380, 260), DOWN[1], reads=["TN45AB1234"])
    _, db, pipe, _ = build([before, after])
    rows = db.list_events(db_q())
    assert len(rows) == 1 and rows[0]["direction"] == "UNKNOWN"
    assert rows[0]["merged_tracks"] == 2 and pipe.stats.tracks_one_sided == 2


def test_legacy_no_region_infers_a_missed_crossing_for_review(rig):
    build, V = rig
    stop = V(0, 20, DOWN[0], (260, 110, 380, 230), reads=["TN45AB1234"])
    go = V(40, 70, (260, 100, 380, 220), DOWN[1], reads=["TN45AB1234"])
    _, db, _, _ = build([stop, go])
    rows = db.list_events(db_q())
    assert [(row["direction"], row["merged_tracks"]) for row in rows] == [("IN", 2)]


def test_evidence_photo_is_the_closest_view(rig, monkeypatch):
    from vision_ai import engine

    build, V = rig
    s = Settings()
    s.ocr.settle_reads = 2  # OCR stops early, while the vehicle is still far away
    grow = V(0, 30, (280, 40, 360, 120), (200, 280, 440, 460), reads=["TN45AB1234"])
    widths = []
    real = engine.CameraPipeline._closer_evidence

    def spy(self, frame, t, st, s_):
        real(self, frame, t, st, s_)
        widths.append(st.evidence_vehicle_w)

    monkeypatch.setattr(engine.CameraPipeline, "_closer_evidence", spy)
    events, *_ = build([grow], settings=s)
    assert len(events) == 1 and events[0]["reads"] == 2
    assert widths and widths[-1] > widths[0]  # photo replaced as the plate came closer


# ---- v0.8: cut-off plates, vehicle type, fast close vehicles --------------------------------
def test_plate_cut_off_by_the_picture_edge_is_not_read(rig):
    build, V = rig
    # The vehicle drives out at the bottom: its plate box ends on the last row of the picture.
    edge = (260, 350, 380, 488)  # plate box: rows 458-480, touching the bottom edge
    s = Settings()
    s.ocr.settle_reads = 50  # keep reading to the end, so the cut-off frames are reached
    s.ocr.max_reads_per_track = 100
    events, _, pipe, _ = build([V(0, 30, DOWN[0], edge, reads=["TN45AB1234"])], settings=s)
    assert len(events) == 1 and events[0]["plate"] == "TN45AB1234"
    assert pipe.stats.ocr_skipped_edge > 0  # the cut-off frames were skipped, not read


class _TypeModel:
    def __init__(self, probs):
        self.probs = probs
        self.calls = 0

    def predict(self, _img):
        self.calls += 1
        return self.probs


def test_vehicle_type_model_marks_auto_rickshaws(rig):
    build, V = rig
    model = _TypeModel({"car": 0.1, "auto": 0.85, "none": 0.0})

    def run(vehicles, **kw):
        import vision_ai.engine as eng

        orig = eng.CameraPipeline.__init__

        def init(self, *a, **k):
            orig(self, *a, **k)
            self.bundle.vehicle_type = model

        eng.CameraPipeline.__init__ = init
        try:
            return build(vehicles, **kw)
        finally:
            eng.CameraPipeline.__init__ = orig

    events, *_ = run([V(0, 30, *DOWN, reads=["TN45AB1234"], label="truck")])
    assert events[0]["vehicle_type"] == "auto_rickshaw" and model.calls == 1


def test_not_a_vehicle_without_a_plate_is_not_logged(rig, monkeypatch):
    build, V = rig
    import vision_ai.engine as eng

    model = _TypeModel({"car": 0.05, "auto": 0.0, "none": 0.95})
    orig = eng.CameraPipeline.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.bundle.vehicle_type = model

    monkeypatch.setattr(eng.CameraPipeline, "__init__", init)
    # A roadside planter "truck" with no plate: dropped. The same with a plate read: logged.
    events, _, pipe, _ = build([V(0, 30, *DOWN, reads=[""], show_plate=False, label="truck")])
    assert events == [] and pipe.stats.tracks_not_vehicle == 1
    events, *_ = build([V(0, 30, *DOWN, reads=["TN45AB1234"], label="truck")])
    assert len(events) == 1


def test_fast_growing_close_vehicle_stays_one_vehicle(rig):
    build, V = rig
    # Comes close to the camera quickly: the box grows several-fold in a second.
    events, *_ = build(
        [V(0, 10, (290, 150, 350, 200), (120, 200, 520, 470), reads=["TN45AB1234"])], mode="in"
    )
    assert len(events) == 1
