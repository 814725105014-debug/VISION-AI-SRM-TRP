"""Firebase-provisioned staff identities are authorized by local roles and status."""
# pylint: disable=unused-argument  # fixture-compatible fake interfaces

from __future__ import annotations

from fastapi.testclient import TestClient

from vision_ai.db import Database
from vision_ai.engine import Engine
from vision_ai.evidence import EvidenceStore
from vision_ai.firebase_cloud import FirebaseError
from vision_ai.server import create_app

H = {"X-VisionAI": "1"}
ADMIN_EMAIL = "814725105014@trp.srmtrichy.edu.in"
ADMIN_UID = "1lmQetYFNbfIyXRSOOgYPYE9uTs2"


class FakeFirebase:
    configured = True

    def __init__(self):
        self.accounts = {
            ADMIN_EMAIL: {"uid": ADMIN_UID, "password": "firebase-test-password", "verified": True}
        }
        self.signed_in = False
        self.sync_started = False
        self.reset_sent = []

    def sign_in(self, email, password):
        account = self.accounts.get(email.lower())
        if not account or account["password"] != password:
            raise FirebaseError("INVALID_LOGIN_CREDENTIALS")
        if not account["verified"]:
            raise FirebaseError("Verify your Firebase email before signing in")
        admin = account["uid"] == ADMIN_UID
        self.signed_in = admin
        return {"uid": account["uid"], "email": email.lower(), "role": "admin" if admin else ""}

    def create_user(self, email, password):
        if email.lower() in self.accounts:
            raise FirebaseError("A Firebase account already uses this email")
        uid = f"staff-uid-{len(self.accounts)}"
        self.accounts[email.lower()] = {"uid": uid, "password": password, "verified": False}
        return {"uid": uid, "email": email.lower(), "verification_sent": True}

    def send_password_reset(self, email):
        self.reset_sent.append(email)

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


def make_client(tmp_path, gate_scene):
    scene_cls, _, make_bundle = gate_scene
    db = Database(tmp_path / "vision.db")
    engine = Engine(db, EvidenceStore(tmp_path / "evidence"), bundle=make_bundle(scene_cls([])))
    firebase = FakeFirebase()
    client = TestClient(create_app(engine, data_dir=tmp_path, firebase_client=firebase))
    return client, db, engine, firebase


def test_firebase_admin_login_and_staff_provisioning(tmp_path, gate_scene):
    client, db, engine, firebase = make_client(tmp_path, gate_scene)
    try:
        health = client.get("/api/health").json()
        assert health["firebase_auth_required"] and health["firebase_configured"]
        response = client.post(
            "/api/login",
            json={"username": ADMIN_EMAIL, "password": "firebase-test-password"},
            headers=H,
        )
        assert response.status_code == 200, response.text
        assert response.json() == {"username": ADMIN_EMAIL, "role": "admin"}
        assert firebase.sync_started
        assert client.get("/api/users").status_code == 200

        email = "guard@example.test"
        created = client.post(
            "/api/users",
            json={"username": email, "password": "initial-password-123", "role": "operator"},
            headers=H,
        )
        assert created.status_code == 200, created.text
        assert created.json()["verification_sent"]
        assert db.get_user(email)["firebase_uid"] == firebase.accounts[email]["uid"]
        assert "firebase_uid" not in client.get("/api/users").json()[-1]
        assert (
            client.post(
                "/api/login",
                json={"username": email, "password": "initial-password-123"},
                headers=H,
            ).status_code
            == 401
        )
        firebase.accounts[email]["verified"] = True
        login = client.post(
            "/api/login", json={"username": email, "password": "initial-password-123"}, headers=H
        )
        assert login.status_code == 200 and login.json()["role"] == "operator"
        assert client.get("/api/audit").status_code == 403

        admin = TestClient(client.app)
        assert (
            admin.post(
                "/api/login",
                json={"username": ADMIN_EMAIL, "password": "firebase-test-password"},
                headers=H,
            ).status_code
            == 200
        )
        disabled = admin.post(
            "/api/users", json={"username": email, "role": "security", "disabled": True}, headers=H
        )
        assert disabled.status_code == 200
        assert client.get("/api/me").status_code == 401
        assert admin.post(f"/api/users/{email}/password-reset", headers=H).status_code == 200
        assert firebase.reset_sent == [email]
        assert admin.delete(f"/api/users/{email}", headers=H).status_code == 409
    finally:
        engine.stop()


def test_firebase_auth_setup_remains_required(tmp_path, gate_scene):
    client, db, engine, _ = make_client(tmp_path, gate_scene)
    try:
        assert (
            client.post(
                "/api/setup", json={"username": "admin", "password": "password-long"}, headers=H
            ).status_code
            == 410
        )
        assert client.post("/api/cloud/smoke-test", headers=H).status_code == 401
        assert (
            client.post(
                "/api/login",
                json={"username": "someone@example.test", "password": "wrong"},
                headers=H,
            ).status_code
            == 401
        )
        assert db.count_users() == 0
    finally:
        engine.stop()
