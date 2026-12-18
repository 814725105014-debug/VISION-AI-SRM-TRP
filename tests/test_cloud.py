"""Campus cloud: Supabase sign-in mapping, and the event/photo upload queue (with a fake device
client: no network is used)."""
# pylint: disable=redefined-outer-name,protected-access  # pytest fixtures, test doubles

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vision_ai import cloud
from vision_ai.auth import hash_password
from vision_ai.config import CloudSettings, Settings
from vision_ai.db import Database
from vision_ai.engine import Engine
from vision_ai.evidence import EvidenceStore
from vision_ai.gate_uploader import GateClient, RetryableError, UploadError
from vision_ai.server import create_app

H = {"X-VisionAI": "1"}
CFG = CloudSettings(
    supabase_login=True,
    supabase_url="https://example.supabase.co",
    publishable_key="sb_publishable_test",
    campus_id="srm-trp",
)


def supabase_says(monkeypatch, status: int, meta: dict | None = None) -> list[dict]:
    seen: list[dict] = []

    def fake(url, headers, body, timeout=10.0):  # same shape as _post_json
        del timeout
        seen.append({"url": url, "headers": headers, "body": body})
        if status != 200:
            return status, {"error": "invalid_grant"}
        return 200, {"access_token": "jwt", "user": {"email": body["email"], "app_metadata": meta}}

    monkeypatch.setattr(cloud, "_post_json", fake)
    return seen


@pytest.mark.parametrize(
    ("meta", "role"),
    [
        ({"campus_id": "srm-trp", "role": "head_admin"}, "admin"),
        ({"campus_id": "srm-trp", "role": "admin"}, "admin"),
        ({"campus_id": "srm-trp", "role": "operator"}, "operator"),
        ({"campus_id": "srm-trp", "role": "security"}, "security"),
        ({"campus_id": "srm-trp", "role": "student"}, None),
        ({"campus_id": "srm-trp"}, None),
        ({"campus_id": "other-campus", "role": "admin"}, None),
        ({}, None),
    ],
)
def test_supabase_role_needs_this_campus_and_a_known_role(monkeypatch, meta, role):
    seen = supabase_says(monkeypatch, 200, meta)
    assert cloud.supabase_role(CFG, "a@srmtrp.edu.in", "pw") == role
    assert seen[0]["url"] == "https://example.supabase.co/auth/v1/token?grant_type=password"
    assert seen[0]["headers"]["apikey"] == "sb_publishable_test"
    assert "Authorization" not in seen[0]["headers"]


def test_wrong_password_and_missing_config(monkeypatch):
    supabase_says(monkeypatch, 400)
    assert cloud.supabase_role(CFG, "a@srmtrp.edu.in", "bad") is None
    with pytest.raises(cloud.CloudUnavailableError):
        cloud.supabase_role(CloudSettings(supabase_login=True), "a@b.c", "pw")


def test_only_email_names_go_to_supabase():
    assert cloud.is_cloud_user(CFG, "warden@srmtrp.edu.in")
    assert not cloud.is_cloud_user(CFG, "admin")
    assert not cloud.is_cloud_user(CloudSettings(), "warden@srmtrp.edu.in")  # login off


def test_cloud_urls_must_be_https():
    with pytest.raises(ValueError, match="https"):
        CloudSettings(supabase_url="http://example.supabase.co")


@pytest.fixture
def app(tmp_path, gate_scene):
    scene_cls, _, make_bundle = gate_scene
    db = Database(tmp_path / "v.db")
    db.upsert_user("admin", hash_password("correct-horse-battery"), "admin")
    evidence = EvidenceStore(tmp_path / "evidence")
    engine = Engine(db, evidence, bundle=make_bundle(scene_cls([])))
    engine.apply_settings(Settings.model_validate({"cloud": CFG.model_dump()}))
    yield TestClient(create_app(engine, data_dir=tmp_path, firebase_enabled=False)), db
    engine.stop()


def test_dashboard_sign_in_with_a_campus_account(app, monkeypatch):
    client, db = app
    supabase_says(monkeypatch, 200, {"campus_id": "srm-trp", "role": "operator"})
    r = client.post(
        "/api/login", json={"username": "Warden@SRMTRP.edu.in", "password": "x"}, headers=H
    )
    assert r.status_code == 200, r.text
    assert r.json() == {"username": "warden@srmtrp.edu.in", "role": "operator"}
    assert client.get("/api/me").json()["role"] == "operator"
    # The role follows Supabase at the next sign-in.
    supabase_says(monkeypatch, 200, {"campus_id": "srm-trp", "role": "security"})
    client.post("/api/login", json={"username": "warden@srmtrp.edu.in", "password": "x"}, headers=H)
    assert db.get_user("warden@srmtrp.edu.in")["role"] == "security"
    # The local mirror cannot be used with a local password.
    monkeypatch.setattr(cloud, "_post_json", lambda *_a, **_k: (400, None))
    bad = client.post(
        "/api/login", json={"username": "warden@srmtrp.edu.in", "password": "x"}, headers=H
    )
    assert bad.status_code == 401


def test_campus_sign_in_refused_or_offline(app, monkeypatch):
    client, db = app
    supabase_says(monkeypatch, 200, {"campus_id": "srm-trp", "role": "student"})
    r = client.post("/api/login", json={"username": "s@srmtrp.edu.in", "password": "x"}, headers=H)
    assert r.status_code == 401
    assert db.get_user("s@srmtrp.edu.in") is None  # no mirror for refused accounts

    def offline(*_a, **_k):
        raise cloud.CloudUnavailableError("no route")

    monkeypatch.setattr(cloud, "_post_json", offline)
    r = client.post("/api/login", json={"username": "s@srmtrp.edu.in", "password": "x"}, headers=H)
    assert r.status_code == 503
    # Local accounts still work without the internet.
    ok = client.post(
        "/api/login", json={"username": "admin", "password": "correct-horse-battery"}, headers=H
    )
    assert ok.status_code == 200
    assert "cloud" in client.get("/api/status").json()


# ---- upload queue ------------------------------------------------------------------------------
class FakeClient:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.photos: list[tuple] = []
        self.fail: Exception | None = None

    def register_event(self, event: dict) -> dict:
        if self.fail:
            raise self.fail
        self.events.append(event)
        return {"ok": True}

    def upload_event_media(self, path, event_id, kind, **kw):
        self.photos.append((event_id, kind, path.read_bytes(), kw["file_name"]))


@pytest.fixture
def queue(tmp_path):
    db = Database(tmp_path / "v.db")
    store = EvidenceStore(tmp_path / "evidence")
    settings = {
        "s": Settings.model_validate({"cloud": {"upload": True, "api_url": "https://w.dev"}})
    }
    sync = cloud.CloudSync(db, store, lambda: settings["s"], tmp_path)
    fake = FakeClient()
    sync.client = lambda: fake  # type: ignore[method-assign]
    return db, store, sync, fake, settings


def add_event(db, store, **kw) -> dict:
    now = time.time()
    e = {"ts": now, "first_seen": now, "last_seen": now, "camera_id": "main-in"}
    e |= {"direction": "IN", "status": "accepted", "plate": "TN46AD9007", "vehicle_type": "car"}
    e |= {"ocr_confidence": 0.97, "plate_candidate": "XX", "candidates": [{"plate": "secret"}]}
    e.update(kw)
    saved = db.insert_event(e)
    patch = {
        f"{k}_image": store.save(saved["id"], k, f"{k}-jpeg".encode(), now)
        for k in ("plate", "vehicle", "frame")
    }
    return db.update_event(saved["id"], patch)


def test_events_and_crops_are_sent_once(queue):
    db, store, sync, fake, _ = queue
    ev = add_event(db, store)
    assert sync.run_once() == {"state": "ok", "events": 1, "photos": 2, "failed": 0}
    assert fake.events == [cloud.event_report(ev)]
    assert set(fake.events[0]) == {
        "event_id",
        "occurred_at",
        "camera_id",
        "direction",
        "vehicle_type",
        "plate",
        "status",
        "ocr_confidence",
    }  # no candidates, boxes or raw readings
    assert sorted((k, b) for _, k, b, _ in fake.photos) == [
        ("plate-crop", b"plate-jpeg"),
        ("vehicle-crop", b"vehicle-jpeg"),
    ]  # the full frame only when asked for
    assert sync.run_once()["events"] == 0  # nothing twice
    # A review changes the event: it is reported again.
    time.sleep(0.01)
    db.update_event(ev["id"], {"status": "corrected", "plate": "TN46AD9008"})
    assert sync.run_once()["events"] == 1
    assert fake.events[-1]["status"] == "corrected"
    assert sync.counts() == {"sent": 1}


def test_trials_stay_local_and_upload_can_be_off(queue):
    db, store, sync, fake, settings = queue
    add_event(db, store, test=True)
    assert sync.run_once()["events"] == 0
    settings["s"] = settings["s"].merged({"cloud": {"upload": False}})
    add_event(db, store)
    assert sync.run_once() == {"state": "off"}
    assert not fake.events


def test_failures_are_retried_or_given_up(queue):
    db, store, sync, fake, _ = queue
    ev = add_event(db, store)
    fake.fail = RetryableError("connection reset")
    assert sync.run_once()["state"] == "offline"
    row = db.query("SELECT state, tries FROM cloud_sync")[0]
    assert (row[0], row[1]) == ("retry", 1)
    assert sync.due(sync.get_settings().cloud) == []  # waits before the next try
    db.query("UPDATE cloud_sync SET next_try = 0")
    fake.fail = UploadError(422, "invalid_request", "bad event")
    assert sync.run_once()["failed"] == 1
    assert db.query("SELECT state FROM cloud_sync")[0][0] == "failed"
    fake.fail = None
    assert sync.run_once()["events"] == 0  # a refused event is not sent again
    assert sync.status()["progress"] == {"failed": 1}
    assert sync.due(sync.get_settings().cloud) == []
    assert db.get_event(ev["id"])["status"] == "accepted"  # the local record is untouched


def test_not_activated_says_what_to_do(tmp_path):
    db = Database(tmp_path / "v.db")
    s = Settings.model_validate({"cloud": {"upload": True, "api_url": "https://w.dev"}})
    sync = cloud.CloudSync(db, EvidenceStore(tmp_path / "e"), lambda: s, tmp_path)
    assert sync.run_once() == {"state": "not activated"}
    assert "cloud activate" in sync.last_error


def test_end_to_end_with_the_real_worker_code(tmp_path):
    """The app's upload queue against the real Worker code (Node dev server with an in-memory
    Supabase and R2): activate, report the event, upload both crops, photos verified."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = Path(__file__).resolve().parent.parent / "cloud/tools/dev_worker_server.mjs"
    env = dict(os.environ, PORT=str(port))
    with subprocess.Popen([node, str(server)], env=env, stdout=subprocess.DEVNULL) as proc:
        try:
            check_end_to_end(f"http://127.0.0.1:{port}", tmp_path)
        finally:
            proc.terminate()


def check_end_to_end(url: str, tmp_path) -> None:
    for _ in range(100):
        try:
            with urllib.request.urlopen(url + "/v1/health", timeout=1):
                break
        except OSError:
            time.sleep(0.1)
    db = Database(tmp_path / "v.db")
    store = EvidenceStore(tmp_path / "evidence")
    GateClient.activate(
        url, "dev-gate-pc", "vac_" + "d" * 40, creds_path=cloud.credentials_path(tmp_path)
    )
    s = Settings.model_validate({"cloud": {"upload": True}})
    sync = cloud.CloudSync(db, store, lambda: s, tmp_path)
    ev = add_event(db, store)
    assert sync.run_once() == {"state": "ok", "events": 1, "photos": 2, "failed": 0}
    with urllib.request.urlopen(url + "/__mock/state") as r:
        state = json.loads(r.read())
    media = [m for m in state["db"]["event_media"] if m["event_id"] == ev["id"]]
    assert sorted((m["kind"], m["status"]) for m in media) == [
        ("plate-crop", "ready"),
        ("vehicle-crop", "ready"),
    ]
    assert all(m["storage_key"].startswith("campus/srm-trp/gates/main-gate/") for m in media)


# ---- Firebase sign-in -------------------------------------------------------------------------
FB = CloudSettings(firebase_login=True, firebase_api_key="AIza" + "x" * 35)


def firebase_says(monkeypatch, status: int, message: str = "") -> list[dict]:
    seen: list[dict] = []

    def fake(url, headers, body, timeout=10.0):  # same shape as _post_json
        del timeout
        seen.append({"url": url, "headers": headers, "body": body})
        if status == 200:
            return 200, {"email": body["email"], "idToken": "jwt", "localId": "u1"}
        return status, {"error": {"code": status, "message": message}}

    monkeypatch.setattr(cloud, "_post_json", fake)
    return seen


def test_firebase_checks_the_password_with_the_web_key(monkeypatch):
    seen = firebase_says(monkeypatch, 200)
    assert cloud.firebase_password_ok(FB, "guard@srmtrp.edu.in", "pw")
    assert seen[0]["url"].startswith(cloud.FIREBASE_SIGN_IN + "?key=AIza")
    assert seen[0]["body"]["returnSecureToken"] is True
    for msg in ("INVALID_LOGIN_CREDENTIALS", "EMAIL_NOT_FOUND", "USER_DISABLED"):
        firebase_says(monkeypatch, 400, msg)
        assert not cloud.firebase_password_ok(FB, "guard@srmtrp.edu.in", "bad")
    firebase_says(monkeypatch, 400, "API key not valid. Please pass a valid API key.")
    with pytest.raises(cloud.CloudUnavailableError):
        cloud.firebase_password_ok(FB, "guard@srmtrp.edu.in", "pw")


def test_firebase_settings_are_checked():
    with pytest.raises(ValueError, match="not both"):
        CloudSettings(firebase_login=True, supabase_login=True)
    with pytest.raises(ValueError):
        CloudSettings(firebase_api_key="not-a-key")
    assert cloud.is_cloud_user(FB, "guard@srmtrp.edu.in")


@pytest.fixture
def fb_app(tmp_path, gate_scene):
    scene_cls, _, make_bundle = gate_scene
    db = Database(tmp_path / "v.db")
    db.upsert_user("admin", hash_password("correct-horse-battery"), "admin")
    evidence = EvidenceStore(tmp_path / "evidence")
    engine = Engine(db, evidence, bundle=make_bundle(scene_cls([])))
    engine.apply_settings(Settings.model_validate({"cloud": FB.model_dump()}))
    yield TestClient(create_app(engine, data_dir=tmp_path, firebase_enabled=False)), db, engine
    engine.stop()


def login(client, name, pw="x"):
    return client.post("/api/login", json={"username": name, "password": pw}, headers=H)


def test_new_firebase_account_waits_for_an_administrator(fb_app, monkeypatch):
    client, db, _ = fb_app
    firebase_says(monkeypatch, 200)
    r = login(client, "Guard@SRMTRP.edu.in")
    assert r.status_code == 403
    assert "administrator" in r.json()["detail"]
    mirror = db.get_user("guard@srmtrp.edu.in")
    assert mirror["disabled"] and mirror["role"] == "security"
    # The administrator allows it as an operator (Settings -> Users).
    db.upsert_user("guard@srmtrp.edu.in", None, "operator", disabled=False)
    r = login(client, "guard@srmtrp.edu.in")
    assert r.status_code == 200 and r.json()["role"] == "operator"
    # Firebase does not change the role VISION AI gave.
    assert login(client, "guard@srmtrp.edu.in").json()["role"] == "operator"
    # Switched off again: refused even with the right password.
    db.upsert_user("guard@srmtrp.edu.in", None, "operator", disabled=True)
    assert login(client, "guard@srmtrp.edu.in").status_code == 403
    # A wrong password never reveals whether the account is waiting.
    firebase_says(monkeypatch, 400, "INVALID_LOGIN_CREDENTIALS")
    assert login(client, "guard@srmtrp.edu.in").status_code == 401


def test_firebase_default_role_lets_new_accounts_in_but_never_as_admin(fb_app, monkeypatch):
    client, db, engine = fb_app
    s = engine.get_settings()
    engine.apply_settings(s.merged({"cloud": {"firebase_default_role": "security"}}))
    firebase_says(monkeypatch, 200)
    r = login(client, "new@srmtrp.edu.in")
    assert r.status_code == 200 and r.json()["role"] == "security"
    with pytest.raises(ValueError):
        s.merged({"cloud": {"firebase_default_role": "admin"}})
    assert login(client, "admin", "correct-horse-battery").status_code == 200  # local still works
    assert db.get_user("new@srmtrp.edu.in")["role"] == "security"


def test_admin_can_add_a_campus_email_in_advance(fb_app, monkeypatch):
    client, db, _ = fb_app
    assert login(client, "admin", "correct-horse-battery").status_code == 200
    r = client.post(
        "/api/users",
        json={"username": "Warden@SRMTRP.edu.in", "role": "operator", "disabled": False},
        headers=H,
    )
    assert r.status_code == 200, r.text
    assert db.get_user("warden@srmtrp.edu.in")["role"] == "operator"
    firebase_says(monkeypatch, 200)
    other = TestClient(client.app)
    r = login(other, "warden@srmtrp.edu.in")
    assert r.status_code == 200 and r.json()["role"] == "operator"  # no waiting step
    bad = client.post("/api/users", json={"username": "a b@x", "role": "admin"}, headers=H)
    assert bad.status_code == 422
