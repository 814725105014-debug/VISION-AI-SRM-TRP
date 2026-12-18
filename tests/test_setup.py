"""First-run setup from the dashboard: only with no accounts, only on the gate PC itself."""
# pylint: disable=redefined-outer-name  # pytest fixtures

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from vision_ai.auth import hash_password
from vision_ai.config import CameraConfig, Settings
from vision_ai.db import Database
from vision_ai.engine import Engine
from vision_ai.evidence import EvidenceStore
from vision_ai.server import create_app

H = {"X-VisionAI": "1"}
GOOD = {"username": "admin", "password": "long-enough-pass"}


@pytest.fixture
def app_db(tmp_path, gate_scene):
    scene_cls, _, make_bundle = gate_scene
    db = Database(tmp_path / "v.db")
    engine = Engine(db, EvidenceStore(tmp_path / "evidence"), bundle=make_bundle(scene_cls([])))
    yield create_app(engine, data_dir=tmp_path, firebase_enabled=False), db
    engine.stop()


def local(app) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))


def test_first_admin_is_created_and_signed_in(app_db):
    app, db = app_db
    c = local(app)
    assert c.get("/api/health").json()["users_configured"] is False
    r = c.post("/api/setup", json=GOOD, headers=H)
    assert r.status_code == 200, r.text
    assert r.json() == {"username": "admin", "role": "admin"}
    assert c.get("/api/me").json()["role"] == "admin"  # the session cookie was set
    assert db.get_user("admin")["role"] == "admin"


def test_setup_refused_once_an_account_exists(app_db):
    app, db = app_db
    db.upsert_user("someone", hash_password("another-long-pass"), "security")
    assert local(app).post("/api/setup", json=GOOD, headers=H).status_code == 409
    assert db.get_user("admin") is None


def test_setup_refused_from_another_computer(app_db):
    app, db = app_db
    remote = TestClient(app, base_url="http://192.168.1.50:8000", client=("192.168.1.80", 50000))
    assert remote.post("/api/setup", json=GOOD, headers=H).status_code == 403
    # a reverse proxy on the PC makes the client look local, but the address the browser used is not
    proxied = TestClient(app, base_url="http://gate.college.local", client=("127.0.0.1", 50000))
    assert proxied.post("/api/setup", json=GOOD, headers=H).status_code == 403
    assert db.count_users() == 0


@pytest.mark.parametrize(
    "body",
    [
        {"username": "admin", "password": "short"},
        {"username": "a", "password": "long-enough-pass"},
        {"username": "bad name", "password": "long-enough-pass"},
    ],
)
def test_setup_validates_input(app_db, body):
    app, db = app_db
    assert local(app).post("/api/setup", json=body, headers=H).status_code == 422
    assert db.count_users() == 0


def test_setup_needs_csrf_header(app_db):
    app, _ = app_db
    assert local(app).post("/api/setup", json=GOOD).status_code == 403


def test_logos_are_served_without_login(app_db):
    app, _ = app_db
    c = local(app)
    for name in ("vision-ai-logo.png", "srm-logo.png", "srm-mark.png", "favicon.png"):
        r = c.get(f"/static/{name}")
        assert r.status_code == 200, name
        assert r.headers["content-type"] == "image/png"
    assert c.get("/static/../server.py").status_code == 404


def test_camera_gate_defaults_and_is_saved(tmp_path):

    assert CameraConfig(id="a", name="A", source="demo").gate == "Main gate"
    db = Database(tmp_path / "v.db")
    db.save_camera(
        CameraConfig(id="h1", name="Entry 1", gate="Hostel gate", source="demo", mode="in")
    )
    assert db.get_camera("h1").gate == "Hostel gate"


def test_analytics_has_per_camera_and_same_time_yesterday(tmp_path):
    import time  # pylint: disable=import-outside-toplevel

    from vision_ai.db import start_of_day  # pylint: disable=import-outside-toplevel

    db = Database(tmp_path / "v.db")
    now = time.time()
    for cam, d in (("e1", "IN"), ("e1", "IN"), ("x1", "OUT")):
        db.insert_event(
            {
                "ts": now,
                "first_seen": now,
                "last_seen": now,
                "camera_id": cam,
                "direction": d,
                "status": "accepted",
            }
        )
    a = db.analytics(start_of_day(now), days=1)
    assert a["by_camera"]["e1"]["IN"] == 2
    assert a["by_camera"]["x1"]["OUT"] == 1
    assert a["entries_yesterday_by_now"] == 0


def test_update_moves_old_default_plate_reader_to_the_indian_one(tmp_path):
    path = tmp_path / "v.db"
    db = Database(path)
    old = Settings()
    old.ocr.ocr_model = "cct-s-v2-global"  # what a 0.7 installation stored
    old.ocr.min_plate_width_px = 70  # a setting someone changed: must survive
    old.recognition.min_agreement = 0.6  # the old (v0.7) default
    db.save_settings(old)
    with db.tx() as conn:
        conn.execute("DELETE FROM schema_migrations WHERE version = 4")
    db.close()
    s = Database(path).load_settings()
    assert (s.ocr.ocr_model, s.ocr.min_plate_width_px) == ("cct-xs-in", 70)
    assert s.recognition.min_agreement == 0.7


def test_update_switches_unchanged_nano_defaults_to_accuracy_first(tmp_path):
    path = tmp_path / "accuracy.db"
    db = Database(path)
    old = Settings()
    old.detection.vehicle_model = "yolox-nano"
    db.save_settings(old)
    with db.tx() as conn:
        conn.execute("DELETE FROM schema_migrations WHERE version = 9")
    db.close()

    migrated = Database(path).load_settings()
    assert migrated.detection.vehicle_model == "yolox-tiny"
    assert migrated.detection.plate_tiled_search is True


def test_update_preserves_custom_nano_detection_settings(tmp_path):
    path = tmp_path / "custom-accuracy.db"
    db = Database(path)
    custom = Settings()
    custom.detection.vehicle_model = "yolox-nano"
    custom.detection.vehicle_conf = 0.42
    db.save_settings(custom)
    with db.tx() as conn:
        conn.execute("DELETE FROM schema_migrations WHERE version = 9")
    db.close()

    migrated = Database(path).load_settings()
    assert migrated.detection.vehicle_model == "yolox-nano"
    assert migrated.detection.vehicle_conf == 0.42


def test_update_marks_earlier_video_camera_events_as_tests(tmp_path):
    path = tmp_path / "v.db"
    db = Database(path)
    db.save_camera(CameraConfig(id="vid", name="Video", source="/data/videos/delhi.MP4"))
    db.save_camera(CameraConfig(id="gate", name="Gate", source="rtsp://192.168.1.20/s"))
    db.save_camera(CameraConfig(id="usb", name="USB", source="0"))
    db.save_camera(CameraConfig(id="video-wall", name="Real cam", source="rtsp://192.168.1.9/s"))
    base = {"ts": 1.0, "first_seen": 1.0, "last_seen": 1.0, "status": "pending", "direction": "IN"}
    cams = ("vid", "gate", "usb", "video-old-clip", "video-wall")  # video-old-clip: removed
    ids = {cam: db.insert_event({**base, "camera_id": cam})["id"] for cam in cams}
    with db.tx() as conn:  # as a 0.8.0 database: no test column yet
        conn.execute("DROP INDEX idx_events_test_ts")
        conn.execute("ALTER TABLE events DROP COLUMN test")
        conn.execute("DELETE FROM schema_migrations WHERE version = 5")
    db.close()
    db = Database(path)
    assert {cam: db.get_event(i)["test"] for cam, i in ids.items()} == {
        "vid": 1,
        "gate": 0,
        "usb": 0,
        "video-old-clip": 1,
        "video-wall": 0,  # an existing real camera keeps its events, whatever its name
    }
    assert CameraConfig(id="d", name="d", source="demo").is_test
    assert not CameraConfig(id="h", name="h", source="http://192.168.1.7:8080/video").is_test
