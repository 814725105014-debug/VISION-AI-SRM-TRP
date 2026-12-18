"""The desktop login uses Firebase identity and maps only the configured UID to admin."""
# pylint: disable=unused-argument  # fixture-compatible fake interfaces.

from __future__ import annotations

from fastapi.testclient import TestClient

from vision_ai.db import Database
from vision_ai.engine import Engine
from vision_ai.evidence import EvidenceStore
from vision_ai.firebase_cloud import FirebaseError
from vision_ai.server import create_app

H = {"X-VisionAI": "1"}


class FakeFirebase:
    configured = True

    def __init__(self):
        self.signed_in = False
        self.sync_started = False

    def sign_in(self, email, password):
        if (
            email.lower() != "814725105014@trp.srmtrichy.edu.in"
            or password != "firebase-test-password"
        ):
            raise FirebaseError("INVALID_LOGIN_CREDENTIALS")
        self.signed_in = True
        return {"uid": "1lmQetYFNbfIyXRSOOgYPYE9uTs2", "email": email.lower(), "role": "admin"}

    def start_sync(self, db):
        self.sync_started = True

    def sign_out(self):
        self.signed_in = False

    def smoke_test(self):
        if not self.signed_in:
            raise FirebaseError("Sign in to Firebase to enable cloud sync")

    def status(self, db=None):
        return {
            "provider": "Firebase Auth + Supabase",
            "signed_in": self.signed_in,
            "connected": self.signed_in,
            "last_sync_at": None,
            "pending_events": 0,
            "last_error": "",
        }


def test_firebase_admin_login_creates_local_session_and_cloud_status(tmp_path, gate_scene):
    scene_cls, _, make_bundle = gate_scene
    db = Database(tmp_path / "vision.db")
    engine = Engine(db, EvidenceStore(tmp_path / "evidence"), bundle=make_bundle(scene_cls([])))
    firebase = FakeFirebase()
    app = create_app(engine, data_dir=tmp_path, firebase_client=firebase)
    try:
        c = TestClient(app)
        health = c.get("/api/health").json()
        assert health["firebase_auth_required"] is True
        assert health["firebase_configured"] is True
        response = c.post(
            "/api/login",
            json={
                "username": "814725105014@trp.srmtrichy.edu.in",
                "password": "firebase-test-password",
            },
            headers=H,
        )
        assert response.status_code == 200, response.text
        assert response.json() == {"username": "814725105014@trp.srmtrichy.edu.in", "role": "admin"}
        assert firebase.sync_started is True
        assert c.get("/api/me").json()["role"] == "admin"
        smoke = c.post("/api/cloud/smoke-test", headers=H)
        assert smoke.status_code == 200, smoke.text
        assert "synthetic" in smoke.json()["message"]
        sync = c.get("/api/status").json()["cloud_sync"]
        assert sync["provider"] == "Firebase Auth + Supabase"
        assert sync["signed_in"] is True
        assert c.get("/api/users").status_code == 403
        c.post("/api/logout", headers=H)
        assert firebase.signed_in is False
        assert c.get("/api/me").status_code == 401
    finally:
        engine.stop()


def test_firebase_auth_is_required_in_production_mode(tmp_path, gate_scene):
    scene_cls, _, make_bundle = gate_scene
    db = Database(tmp_path / "vision.db")
    engine = Engine(db, EvidenceStore(tmp_path / "evidence"), bundle=make_bundle(scene_cls([])))
    app = create_app(engine, data_dir=tmp_path, firebase_client=FakeFirebase())
    try:
        c = TestClient(app)
        assert (
            c.post(
                "/api/setup", json={"username": "admin", "password": "password-long"}, headers=H
            ).status_code
            == 410
        )
        assert c.post("/api/cloud/smoke-test", headers=H).status_code == 401
        assert (
            c.post(
                "/api/login",
                json={"username": "someone@example.test", "password": "wrong"},
                headers=H,
            ).status_code
            == 401
        )
        assert db.count_users() == 0
    finally:
        engine.stop()
