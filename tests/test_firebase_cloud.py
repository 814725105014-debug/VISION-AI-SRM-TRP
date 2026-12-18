"""Firebase sign-in, token handling and Supabase metadata sync tests."""
# pylint: disable=protected-access, unused-argument  # inspect private state in focused unit tests.

from __future__ import annotations

from vision_ai import firebase_cloud as fb


def configured(monkeypatch):
    monkeypatch.setattr(fb, "FIREBASE_API_KEY", "public-test-api-key")
    monkeypatch.setattr(fb, "FIREBASE_PROJECT_ID", "vision-ai-test")
    monkeypatch.setattr(fb, "FIREBASE_ADMIN_UID", "expected-admin-uid")
    monkeypatch.setattr(fb, "FIREBASE_ADMIN_EMAIL", "admin@example.test")
    return fb.FirebaseCloud()


def test_firebase_login_checks_fixed_uid_and_verified_email(monkeypatch):
    cloud = configured(monkeypatch)
    calls = []
    responses = [
        {
            "localId": "expected-admin-uid",
            "email": "admin@example.test",
            "idToken": "firebase-id-token",
            "refreshToken": "firebase-refresh-token",
            "expiresIn": "3600",
        },
        {"users": [{"localId": "expected-admin-uid", "emailVerified": True}]},
    ]

    def fake_http(url, payload, *, token=""):
        calls.append((url, payload, token))
        return responses.pop(0)

    monkeypatch.setattr(cloud, "_http_json", fake_http)
    result = cloud.sign_in("ADMIN@example.test", "a-password-not-persisted")
    assert result == {"uid": "expected-admin-uid", "email": "admin@example.test", "role": "admin"}
    assert "accounts:signInWithPassword" in calls[0][0]
    assert calls[0][1]["password"] == "a-password-not-persisted"
    assert "accounts:lookup" in calls[1][0]
    assert calls[1][1] == {"idToken": "firebase-id-token"}
    state = cloud.status()
    assert state["signed_in"] is True
    assert "firebase-id-token" not in str(state)
    assert "firebase-refresh-token" not in str(state)


def test_firebase_login_rejects_other_uid_before_lookup(monkeypatch):
    cloud = configured(monkeypatch)
    calls = []

    def fake_http(url, _payload, **_kwargs):
        calls.append(url)
        return {
            "localId": "some-other-uid",
            "email": "admin@example.test",
            "idToken": "id-token",
            "refreshToken": "refresh-token",
            "expiresIn": "3600",
        }

    monkeypatch.setattr(cloud, "_http_json", fake_http)
    try:
        cloud.sign_in("admin@example.test", "pw")
    except fb.FirebaseError as exc:
        assert "not authorized" in str(exc)
    else:
        raise AssertionError("non-admin Firebase UID was accepted")
    assert len(calls) == 1
    assert cloud.status()["signed_in"] is False


def test_firebase_login_rejects_unverified_email(monkeypatch):
    cloud = configured(monkeypatch)
    replies = [
        {
            "localId": "expected-admin-uid",
            "email": "admin@example.test",
            "idToken": "id-token",
            "refreshToken": "refresh-token",
            "expiresIn": "3600",
        },
        {"users": [{"localId": "expected-admin-uid", "emailVerified": False}]},
    ]
    monkeypatch.setattr(cloud, "_http_json", lambda *_args, **_kwargs: replies.pop(0))
    try:
        cloud.sign_in("admin@example.test", "pw")
    except fb.FirebaseError as exc:
        assert "Verify your Firebase email" in str(exc)
    else:
        raise AssertionError("unverified Firebase account was accepted")
    assert cloud.status()["signed_in"] is False


def test_supabase_payload_contains_only_reviewed_metadata():
    fields = {
        "event_id": "event-123",
        "event_time": "2026-12-16T12:00:00.000Z",
        "reviewed_at": "2026-12-16T12:00:00.000Z",
        "updated_at": "2026-12-16T12:00:00.000Z",
        "camera_id": "north",
        "direction": "IN",
        "vehicle_type": "car",
        "plate": "TN45AB1234",
        "status": "confirmed",
    }
    assert not {"frame_image", "plate_image", "vehicle_image", "video", "photo"} & fields.keys()
    cloud = fb.FirebaseCloud()
    cloud._id_token = "fake-token"
    cloud._refresh_token = "fake-refresh"
    cloud._expires_at = 9999999999
    captured = []
    cloud._supabase_call = lambda action, values=None: captured.append((action, values))
    cloud._supabase_write(fields)
    assert captured == [("upsert", fields)]


def test_timestamp_is_iso_utc():
    assert fb._timestamp(0) == "1970-01-01T00:00:00.000Z"


def test_supabase_probe_sends_firebase_token_and_public_key(monkeypatch):
    cloud = configured(monkeypatch)
    cloud._id_token = "mock-id-token"
    cloud._refresh_token = "mock-refresh-token"
    cloud._expires_at = 9999999999
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b'{"ok":true}'

    def fake_urlopen(req, **kwargs):
        captured["timeout"] = kwargs["timeout"]
        captured["url"] = req.full_url
        captured["method"] = req.method
        captured["headers"] = dict(req.header_items())
        captured["body"] = req.data
        return Response()

    monkeypatch.setattr(fb.urllib.request, "urlopen", fake_urlopen)
    cloud._supabase_probe()
    assert "/functions/v1/firebase-reviewed-sync" in captured["url"]
    assert captured["method"] == "POST"
    assert captured["headers"]["Authorization"] == "Bearer mock-id-token"
    assert captured["headers"]["Apikey"] == fb.SUPABASE_PUBLISHABLE_KEY
    assert fb.json.loads(captured["body"]) == {"action": "probe"}
    assert cloud.status()["connected"] is True


def test_sync_worker_pushes_reviewed_metadata_only(monkeypatch):
    cloud = configured(monkeypatch)
    cloud._id_token = "test-id-token"
    cloud._refresh_token = "test-refresh-token"
    cloud._expires_at = 9999999999
    cloud._last_probe_at = 9999999999
    cloud._backend_connected = True
    captured = []

    class FakeDb:
        done = False

        def pending_cloud_events(self, limit):
            if self.done:
                return []
            return [
                {
                    "id": "event-id",
                    "ts": 1.0,
                    "camera_id": "main-gate",
                    "direction": "IN",
                    "vehicle_type": "car",
                    "plate": "TN45AB1234",
                    "status": "confirmed",
                    "reviewed_at": 2.0,
                    "updated_at": 3.0,
                    "action": "upsert",
                }
            ]

        def note_cloud_attempt(self, event_id):
            assert event_id == "event-id"

        def mark_cloud_synced(self, event_id, local_updated_at, *, deleted=False):
            self.done = True
            cloud._stop.set()
            assert event_id == "event-id" and local_updated_at == 3.0 and not deleted

        def note_cloud_error(self, *_args):
            raise AssertionError("unexpected sync error")

        def count_pending_cloud_events(self):
            return 0 if self.done else 1

    monkeypatch.setattr(cloud, "_supabase_write", captured.append)
    cloud._sync_loop(FakeDb())
    assert len(captured) == 1
    fields = captured[0]
    assert fields["event_id"] == "event-id"
    assert fields["status"] == "confirmed"
    assert not {"frame_image", "plate_image", "vehicle_image", "video"} & fields.keys()
