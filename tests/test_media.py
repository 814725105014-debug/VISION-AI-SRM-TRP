"""Trying the system without a camera: photo reading and uploaded test videos."""
# pylint: disable=redefined-outer-name  # pytest fixtures

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vision_ai.auth import hash_password
from vision_ai.db import Database
from vision_ai.engine import Engine
from vision_ai.evidence import EvidenceStore
from vision_ai.server import create_app, safe_video_name

H = {"X-VisionAI": "1"}
PW = "correct-horse-battery"


@pytest.fixture
def media(tmp_path, gate_scene):
    scene_cls, _, make_bundle = gate_scene
    db = Database(tmp_path / "v.db")
    for name, role in (("admin", "admin"), ("op", "operator"), ("guard", "security")):
        db.upsert_user(name, hash_password(PW), role)
    engine = Engine(db, EvidenceStore(tmp_path / "evidence"), bundle=make_bundle(scene_cls([])))
    app = create_app(engine, data_dir=tmp_path, firebase_enabled=False)

    def client(user: str) -> TestClient:
        c = TestClient(app)
        r = c.post("/api/login", json={"username": user, "password": PW}, headers=H)
        assert r.status_code == 200, r.text
        return c

    yield client, engine, tmp_path
    engine.stop()


def png(w: int = 320, h: int = 200) -> bytes:
    return cv2.imencode(".png", np.full((h, w, 3), 90, np.uint8))[1].tobytes()


def small_video(path) -> bytes:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (160, 120))
    for i in range(15):
        out.write(np.full((120, 160, 3), i * 10, np.uint8))
    out.release()
    return path.read_bytes()


@pytest.mark.parametrize(
    "name,expected",
    [
        ("gate.mp4", "gate.mp4"),
        ("Gate Day 1.MOV", "Gate-Day-1.MOV"),
        ("../../etc/clip.mp4", "clip.mp4"),
        ("C:\\Users\\x\\clip.avi", "clip.avi"),
        ("notes.txt", None),
        (".mp4", None),
        ("clip.mp4.exe", None),
    ],
)
def test_safe_video_name(name, expected):
    assert safe_video_name(name) == expected


def test_photo_needs_operator_and_csrf(media):
    client, *_ = media
    assert client("guard").post("/api/test/photo", content=png(), headers=H).status_code == 403
    assert client("op").post("/api/test/photo", content=png()).status_code == 403  # no header


def test_photo_rejects_non_images(media):
    client, *_ = media
    r = client("op").post("/api/test/photo", content=b"not a picture", headers=H)
    assert r.status_code == 422
    assert "photo" in r.json()["detail"]
    assert client("op").post("/api/test/photo", content=b"", headers=H).status_code == 422


def test_photo_is_read_and_nothing_is_saved(media):
    client, engine, _ = media
    r = client("op").post("/api/test/photo", content=png(), headers=H)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["width"] == 320 and body["height"] == 200
    assert body["plates"] == []
    assert body["image"].startswith("data:image/jpeg;base64,")
    assert engine.db.query("SELECT COUNT(*) AS n FROM events")[0]["n"] == 0


def test_photo_without_models(media):
    client, engine, _ = media
    engine.bundle = None
    assert client("op").post("/api/test/photo", content=png(), headers=H).status_code == 503


def test_video_upload_list_use_and_delete(media, tmp_path):
    client, _, data_dir = media
    admin = client("admin")
    assert client("op").get("/api/videos").status_code == 403

    data = small_video(tmp_path / "src.avi")
    r = admin.post("/api/videos", params={"name": "gate test.avi"}, content=data, headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "gate-test.avi"
    assert (data_dir / "videos" / "gate-test.avi").is_file()
    # a second upload with the same name does not overwrite the first
    r2 = admin.post("/api/videos", params={"name": "gate test.avi"}, content=data, headers=H)
    assert r2.json()["name"] == "gate-test-1.avi"

    names = [v["name"] for v in admin.get("/api/videos").json()]
    assert set(names) == {"gate-test.avi", "gate-test-1.avi"}

    cam = {"id": "testclip", "name": "Test clip", "mode": "in", "source": "gate-test.avi"}
    assert admin.post("/api/cameras", json=cam, headers=H).status_code == 200
    assert admin.delete("/api/videos/gate-test.avi", headers=H).status_code == 409
    assert admin.delete("/api/videos/gate-test-1.avi", headers=H).status_code == 200
    assert admin.delete("/api/videos/gate-test-1.avi", headers=H).status_code == 404


def test_video_upload_rejects_bad_files(media):
    client, _, data_dir = media
    admin = client("admin")
    bad_ext = admin.post("/api/videos", params={"name": "x.exe"}, content=b"MZ", headers=H)
    assert bad_ext.status_code == 422
    empty = admin.post("/api/videos", params={"name": "x.mp4"}, content=b"", headers=H)
    assert empty.status_code == 422
    junk = admin.post("/api/videos", params={"name": "x.mp4"}, content=b"junk" * 100, headers=H)
    assert junk.status_code == 422
    assert not list((data_dir / "videos").iterdir())  # nothing half-written is left behind
