"""Firebase Authentication with Supabase-backed reviewed-event metadata sync.

No Firebase Admin/service-account key is used. Firebase signs users in; the Supabase Edge Function
verifies Firebase ID tokens and writes only allowlisted event metadata. Tokens stay in process
memory and are never written to SQLite or logs.
"""
# pylint: disable=line-too-long, broad-exception-caught  # safe sync failures must not stop local work.

from __future__ import annotations

import contextlib
import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any

from vision_ai.firebase_config import (
    FIREBASE_ADMIN_EMAIL,
    FIREBASE_ADMIN_UID,
    FIREBASE_API_KEY,
    FIREBASE_PROJECT_ID,
    SUPABASE_PUBLISHABLE_KEY,
    SUPABASE_URL,
)

_LOG = logging.getLogger(__name__)
_TIMEOUT_S = 12
_SYNC_INTERVAL_S = 60


class FirebaseError(RuntimeError):
    """A safe-to-display Firebase error without token or password material."""


class FirebaseCloud:
    """Signs in the configured admin and retries the local reviewed-event outbox while online."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._id_token = ""
        self._refresh_token = ""
        self._expires_at = 0.0
        self._uid = ""
        self._email = ""
        self._last_sync_at: float | None = None
        self._last_error = ""
        self._backend_connected = False
        self._last_probe_at: float | None = None
        self._pending = 0

    @property
    def auth_configured(self) -> bool:
        return bool(FIREBASE_API_KEY and FIREBASE_PROJECT_ID and FIREBASE_ADMIN_UID)

    @property
    def configured(self) -> bool:
        return bool(self.auth_configured and SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY)

    def _http_json(self, url: str, payload: dict[str, Any], *, token: str = "") -> dict[str, Any]:
        headers = {"content-type": "application/json"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
                code = body.get("error", {}).get("message", "")
            except (ValueError, AttributeError):
                code = ""
            # Only allow known Firebase error identifiers to escape; never echo request data.
            safe_codes = {
                "EMAIL_NOT_FOUND",
                "INVALID_PASSWORD",
                "INVALID_LOGIN_CREDENTIALS",
                "USER_DISABLED",
                "EMAIL_EXISTS",
                "INVALID_EMAIL",
                "WEAK_PASSWORD",
                "OPERATION_NOT_ALLOWED",
                "INVALID_ID_TOKEN",
                "TOKEN_EXPIRED",
                "PROJECT_NOT_FOUND",
                "PERMISSION_DENIED",
                "NOT_FOUND",
            }
            messages = {
                "PERMISSION_DENIED": "Supabase sync rejected access",
                "NOT_FOUND": "Firebase authentication request target was not found",
                "EMAIL_EXISTS": "A Firebase account already uses this email",
                "INVALID_EMAIL": "Enter a valid email address",
                "WEAK_PASSWORD": "Firebase rejected the password; choose a stronger password",
                "OPERATION_NOT_ALLOWED": (
                    "Enable Firebase email/password sign-in in project settings"
                ),
                "USER_DISABLED": "This Firebase account is disabled",
            }
            message = messages.get(code, code if code in safe_codes else "Firebase request failed")
            raise FirebaseError(message) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise FirebaseError("Firebase is unreachable; check the internet connection") from None
        except (ValueError, UnicodeDecodeError):
            raise FirebaseError("Firebase returned an invalid response") from None

    def sign_in(self, email: str, password: str) -> dict[str, str]:
        """Authenticate verified Firebase users; only the fixed admin identity can sync."""
        if not self.auth_configured:
            raise FirebaseError("Firebase is not configured in this build")
        encoded_key = urllib.parse.quote(FIREBASE_API_KEY, safe="")
        auth_url = f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={encoded_key}"
        signed = self._http_json(
            auth_url,
            {"email": email.strip().lower(), "password": password, "returnSecureToken": True},
        )
        uid = str(signed.get("localId", ""))
        normalized_email = str(signed.get("email", "")).strip().lower()
        is_admin = uid == FIREBASE_ADMIN_UID
        if is_admin and normalized_email != FIREBASE_ADMIN_EMAIL.lower():
            raise FirebaseError("The configured Firebase administrator identity did not match")
        if normalized_email == FIREBASE_ADMIN_EMAIL.lower() and not is_admin:
            raise FirebaseError(
                "This Firebase account is not authorized: email reserved for the administrator"
            )
        lookup = self._http_json(
            f"https://identitytoolkit.googleapis.com/v1/accounts:lookup?key={encoded_key}",
            {"idToken": signed.get("idToken", "")},
        )
        users = lookup.get("users", [])
        if not users or not users[0].get("emailVerified", False):
            raise FirebaseError("Verify your Firebase email before signing in")
        if is_admin:
            with self._lock:
                self._id_token = str(signed["idToken"])
                self._refresh_token = str(signed["refreshToken"])
                self._expires_at = time.time() + int(signed.get("expiresIn", "3600"))
                self._uid = uid
                self._email = normalized_email
                self._last_error = ""
        return {"uid": uid, "email": normalized_email, "role": "admin" if is_admin else ""}

    def create_user(self, email: str, password: str) -> dict[str, str | bool]:
        """Create a Firebase email/password user and request verification."""
        if not self.auth_configured:
            raise FirebaseError("Firebase account creation is not configured")
        key = urllib.parse.quote(FIREBASE_API_KEY, safe="")
        signed = self._http_json(
            f"https://identitytoolkit.googleapis.com/v1/accounts:signUp?key={key}",
            {"email": email.strip().lower(), "password": password, "returnSecureToken": True},
        )
        uid = str(signed.get("localId", ""))
        sent = True
        try:
            self._http_json(
                f"https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode?key={key}",
                {"requestType": "VERIFY_EMAIL", "idToken": str(signed.get("idToken", ""))},
            )
        except FirebaseError:
            sent = False
        return {
            "uid": uid,
            "email": str(signed.get("email", email)).lower(),
            "verification_sent": sent,
        }

    def send_password_reset(self, email: str) -> None:
        if not self.auth_configured:
            raise FirebaseError("Firebase password reset is not configured")
        key = urllib.parse.quote(FIREBASE_API_KEY, safe="")
        self._http_json(
            f"https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode?key={key}",
            {"requestType": "PASSWORD_RESET", "email": email.strip().lower()},
        )

    def sign_out(self) -> None:
        with self._lock:
            self._id_token = ""
            self._refresh_token = ""
            self._expires_at = 0.0
            self._uid = ""
            self._email = ""
            self._backend_connected = False
            self._last_probe_at = None
            self._last_error = ""

    def _token(self) -> str:
        with self._lock:
            if not self._id_token or not self._refresh_token:
                raise FirebaseError("Sign in to Firebase to enable cloud sync")
            if self._expires_at > time.time() + 90:
                return self._id_token
            refresh = self._refresh_token
        encoded_key = urllib.parse.quote(FIREBASE_API_KEY, safe="")
        url = f"https://securetoken.googleapis.com/v1/token?key={encoded_key}"
        form = urllib.parse.urlencode(
            {"grant_type": "refresh_token", "refresh_token": refresh}
        ).encode()
        req = urllib.request.Request(
            url,
            data=form,
            headers={"content-type": "application/x-www-form-urlencoded"},
        )
        try:
            with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
            raise FirebaseError("Firebase session expired; sign in again") from None
        with self._lock:
            self._id_token = str(data["id_token"])
            self._refresh_token = str(data.get("refresh_token", refresh))
            self._expires_at = time.time() + int(data.get("expires_in", "3600"))
            return self._id_token

    def _supabase_call(self, action: str, fields: dict[str, Any] | None = None) -> None:
        token = self._token()
        body = {"action": action, **(fields or {})}
        url = f"{SUPABASE_URL}/functions/v1/firebase-reviewed-sync"
        req = urllib.request.Request(
            url,
            data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
            headers={
                "authorization": f"Bearer {token}",
                "apikey": SUPABASE_PUBLISHABLE_KEY,
                "content-type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as response:
                result = json.loads(response.read().decode("utf-8"))
            if result.get("ok") is not True:
                raise FirebaseError("Supabase sync request was rejected")
            with self._lock:
                self._backend_connected = True
                self._last_probe_at = time.time()
                self._last_error = ""
        except urllib.error.HTTPError as exc:
            try:
                result = json.loads(exc.read().decode("utf-8"))
                code = result.get("error", "")
            except (ValueError, AttributeError):
                code = ""
            messages = {
                "firebase_auth_required": "Supabase sync requires a Firebase session",
                "invalid_firebase_token": "Firebase session expired; sign in again",
                "firebase_account_not_authorized": "This Firebase account is not authorized",
                "database_write_failed": "Supabase database write failed; sync will retry",
            }
            message = messages.get(code, "Supabase sync request failed")
            with self._lock:
                self._backend_connected = False
                self._last_probe_at = time.time()
                self._last_error = message
            raise FirebaseError(message) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            with self._lock:
                self._backend_connected = False
                self._last_probe_at = time.time()
                self._last_error = "Supabase is unreachable; check the internet connection"
            raise FirebaseError("Supabase is unreachable; sync will retry") from None
        except (ValueError, UnicodeDecodeError):
            raise FirebaseError("Supabase returned an invalid response") from None

    def _supabase_probe(self) -> None:
        self._supabase_call("probe")

    def _supabase_write(self, fields: dict[str, Any]) -> None:
        self._supabase_call("upsert", fields)

    def _supabase_delete(self, doc_id: str) -> None:
        self._supabase_call("delete", {"event_id": doc_id})

    def smoke_test(self) -> None:
        """Round-trip synthetic metadata through Firebase verification and Supabase."""
        now = _timestamp(time.time())
        event_id = f"smoke-test-{uuid.uuid4().hex}"
        fields = {
            "event_id": event_id,
            "event_time": now,
            "camera_id": "synthetic-smoke-test",
            "direction": "UNKNOWN",
            "vehicle_type": "synthetic",
            "plate": "TEST0000",
            "status": "pending",
            "reviewed_at": now,
            "updated_at": now,
        }
        self._supabase_write(fields)
        # Always attempt cleanup after a successful write; this test must not leave a row behind.
        self._supabase_delete(event_id)

    def start_sync(self, db) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._sync_loop, args=(db,), name="firebase-event-sync", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.sign_out()

    def _sync_loop(self, db) -> None:
        while not self._stop.is_set():
            with self._lock:
                authenticated = bool(self._id_token and self._refresh_token)
            if not authenticated:
                self._stop.wait(_SYNC_INTERVAL_S)
                continue
            try:
                with self._lock:
                    probe_due = (
                        self._last_probe_at is None
                        or time.time() - self._last_probe_at >= _SYNC_INTERVAL_S
                    )
                if probe_due:
                    self._supabase_probe()
                # Limit each sync cycle to five rows per minute to control free-tier usage.
                rows = db.pending_cloud_events(limit=5)
                with self._lock:
                    self._pending = len(rows)
                for row in rows:
                    if self._stop.is_set():
                        break
                    db.note_cloud_attempt(row["id"])
                    try:
                        deleting = row["action"] == "delete"
                        if deleting:
                            self._supabase_delete(row["id"])
                        else:
                            fields = {
                                "event_id": row["id"],
                                "event_time": _timestamp(row["ts"]),
                                "camera_id": row["camera_id"],
                                "direction": row["direction"],
                                "vehicle_type": row["vehicle_type"],
                                "plate": row["plate"],
                                "status": row["status"],
                                "reviewed_at": _timestamp(row["reviewed_at"] or row["updated_at"]),
                                "updated_at": _timestamp(row["updated_at"]),
                            }
                            self._supabase_write(fields)
                        db.mark_cloud_synced(row["id"], row["updated_at"], deleted=deleting)
                        with self._lock:
                            self._last_sync_at = time.time()
                            self._last_error = ""
                    except FirebaseError as exc:
                        db.note_cloud_error(row["id"], str(exc))
                        with self._lock:
                            self._last_error = str(exc)
                            self._backend_connected = False
                            self._last_probe_at = time.time()
                with self._lock:
                    self._pending = db.count_pending_cloud_events()
            except FirebaseError as exc:
                with self._lock:
                    self._last_error = str(exc)
                    self._backend_connected = False
                    self._last_probe_at = time.time()
            except Exception:  # sync must never stop camera processing or local persistence
                _LOG.exception("Cloud sync cycle failed")
                with self._lock:
                    self._last_error = "Cloud sync failed; local data remains safe"
                    self._backend_connected = False
            self._stop.wait(_SYNC_INTERVAL_S)

    def status(self, db=None) -> dict[str, Any]:
        with self._lock:
            signed_in = bool(self._id_token)
            last_sync = self._last_sync_at
            error = self._last_error
            backend_connected = self._backend_connected
            pending = self._pending
        if db is not None:
            with contextlib.suppress(Exception):
                pending = db.count_pending_cloud_events()
        return {
            "provider": "Firebase Auth + Supabase" if self.configured else "not_configured",
            "signed_in": signed_in,
            "connected": signed_in and backend_connected and not error,
            "last_sync_at": last_sync,
            "pending_events": pending,
            "last_error": error,
        }


def _timestamp(value: float) -> str:
    return (
        datetime.fromtimestamp(float(value), timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )
