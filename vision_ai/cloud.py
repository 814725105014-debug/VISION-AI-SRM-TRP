"""Optional campus cloud: Firebase or Supabase sign-in, evidence upload to Cloudflare R2.

All are off by default; the gate keeps working fully offline either way.

Firebase sign-in (`cloud.firebase_login`): a username with an "@" is checked against Firebase
Authentication (e-mail and password accounts added in the Firebase console), with the web
apiKey. Firebase only checks the password; who may do what is decided here. The first time an
account signs in it gets a local mirror with `cloud.firebase_default_role`; with "none" (the
default) the mirror is disabled and the person is told to wait until an administrator allows the
account and gives it a role in Settings -> Users. An account an administrator disables stays out.

Supabase sign-in (`cloud.supabase_login`): a username with an "@" is checked against Supabase
Auth with the project's publishable key. The account's `app_metadata` decides access:
`campus_id` must be this gate's campus, and `role` maps to a local role (head_admin/admin ->
admin, operator -> operator, security -> security; anything else gets no access). A local mirror
row keeps the role, so sessions, the audit log and role checks work as for local accounts.

Local accounts (names without "@") always sign in locally, also when the internet is down.

Upload (`cloud.upload`): a background thread reports each finished event to the campus Worker
(`POST /v1/events`) and uploads its plate and vehicle photos (optionally the full frame) through
short-lived presigned URLs, with the gate device credentials created by `vision-ai cloud activate`.
Only the event's own status is sent: pending and rejected readings stay marked as such. Trial
results (testing phase, videos) stay on this PC unless `cloud.include_tests` is on. Progress is
kept in the `cloud_sync` table, so nothing is sent twice and failed sends are retried.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from vision_ai.auth import hash_password
from vision_ai.config import CloudSettings
from vision_ai.db import Database
from vision_ai.evidence import EvidenceStore
from vision_ai.gate_uploader import DeviceCredentials, GateClient, RetryableError, UploadError

log = logging.getLogger("vision_ai.cloud")

ROLE_FROM_CLOUD = {
    "head_admin": "admin",
    "admin": "admin",
    "operator": "operator",
    "security": "security",
}
MEDIA_KIND = {"plate": "plate-crop", "vehicle": "vehicle-crop", "frame": "full-frame"}
MAX_TRIES = 8
BATCH = 25
_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}$")


class CloudSignInError(Exception):
    """A campus sign-in that cannot go ahead; `status` and `detail` are what the dashboard shows."""

    status = 503
    detail = "Campus sign-in unreachable; use a local account."


class AccountWaitingError(CloudSignInError):
    """The password is right, but an administrator has not allowed this account (yet)."""

    status = 403
    detail = "An administrator has to allow this account (Settings, Users)."


class CloudUnavailableError(CloudSignInError):
    """The cloud could not be reached or answered with an error that is not about the user."""


def credentials_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "cloud" / "device.json"


def is_cloud_user(cfg: CloudSettings, username: str) -> bool:
    return (cfg.supabase_login or cfg.firebase_login) and bool(_EMAIL.match(username))


FIREBASE_SIGN_IN = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"
# Firebase's answers that mean "not this e-mail and password" (not a configuration problem).
FIREBASE_REFUSED = (
    "EMAIL_NOT_FOUND",
    "INVALID_PASSWORD",
    "INVALID_LOGIN_CREDENTIALS",
    "INVALID_EMAIL",
    "USER_DISABLED",
    "TOO_MANY_ATTEMPTS_TRY_LATER",
    "MISSING_PASSWORD",
)


def firebase_password_ok(cfg: CloudSettings, email: str, password: str) -> bool:
    """True when Firebase Authentication accepts this e-mail and password. Raises
    CloudUnavailableError when Firebase is not reachable or the apiKey is wrong."""
    if not cfg.firebase_api_key:
        raise CloudUnavailableError("Firebase sign-in is not configured")
    status, data = _post_json(
        f"{FIREBASE_SIGN_IN}?key={cfg.firebase_api_key}",
        {"Content-Type": "application/json"},
        {"email": email, "password": password, "returnSecureToken": True},
    )
    if status == 200 and isinstance(data, dict) and data.get("email", "").lower() == email:
        return True
    reason = (
        str(((data or {}).get("error") or {}).get("message", "")) if isinstance(data, dict) else ""
    )
    if status == 400 and reason.split(" ", maxsplit=1)[0] in FIREBASE_REFUSED:
        return False
    raise CloudUnavailableError(f"Firebase answered {status} {reason}".strip())


def _post_json(url: str, headers: dict, body: dict, timeout: float = 10.0) -> tuple[int, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, json.loads(res.read() or b"null")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"null")
        except ValueError:
            return exc.code, None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise CloudUnavailableError(str(exc)) from exc


def supabase_role(cfg: CloudSettings, email: str, password: str) -> str | None:
    """The local role for this Supabase account, or None if the e-mail or password is wrong or
    the account has no access to this campus. Raises CloudUnavailableError when Supabase is not
    reachable or not configured."""
    if not cfg.supabase_url or not cfg.publishable_key:
        raise CloudUnavailableError("Supabase sign-in is not configured")
    status, data = _post_json(
        f"{cfg.supabase_url}/auth/v1/token?grant_type=password",
        {"apikey": cfg.publishable_key, "Content-Type": "application/json"},
        {"email": email, "password": password},
    )
    if status in (400, 401, 403, 422):
        return None
    if status != 200 or not isinstance(data, dict) or not isinstance(data.get("user"), dict):
        raise CloudUnavailableError(f"Supabase answered {status}")
    meta = data["user"].get("app_metadata") or {}
    if meta.get("campus_id") != cfg.campus_id:
        return None
    return ROLE_FROM_CLOUD.get(str(meta.get("role", "")))


def cloud_sign_in(db: Database, cfg: CloudSettings, email: str, password: str) -> dict | None:
    """Check the account with Firebase or Supabase and keep its local mirror in step. Returns
    the local user row, or None when access is refused. A mirror an administrator disabled stays
    disabled. Raises AccountWaitingError for a Firebase account not yet allowed."""
    name = email.strip().lower()
    if cfg.firebase_login:
        return _firebase_sign_in(db, cfg, name, password)
    role = supabase_role(cfg, name, password)
    if role is None:
        return None
    mirror = db.get_user(name)
    if mirror is None:
        # The mirror's own password is random and never shown: it can only sign in via Supabase.
        db.upsert_user(name, hash_password(secrets.token_urlsafe(32)), role)
    elif mirror["role"] != role:
        db.upsert_user(name, None, role, disabled=bool(mirror["disabled"]))
    return db.get_user(name)


def _firebase_sign_in(db: Database, cfg: CloudSettings, name: str, password: str) -> dict | None:
    if not firebase_password_ok(cfg, name, password):
        return None
    mirror = db.get_user(name)
    if mirror is None:
        waiting = cfg.firebase_default_role == "none"
        role = "security" if waiting else cfg.firebase_default_role
        db.upsert_user(name, hash_password(secrets.token_urlsafe(32)), role, disabled=waiting)
        db.audit(name, "cloud_account_added", {"role": role, "waiting": waiting}, "")
        mirror = db.get_user(name)
    if mirror is not None and mirror["disabled"]:
        raise AccountWaitingError(name)  # new, or switched off by an administrator
    return mirror


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).isoformat()


def event_report(event: dict) -> dict:
    """What the cloud is told about one event (no photos, no candidates, no track boxes)."""
    return {
        "event_id": event["id"],
        "occurred_at": _iso(event["ts"]),
        "camera_id": event["camera_id"],
        "direction": event["direction"],
        "vehicle_type": event["vehicle_type"],
        "plate": re.sub(r"[^A-Z0-9]", "", str(event.get("plate") or "").upper())[:16],
        "status": event["status"],
        "ocr_confidence": round(float(event.get("ocr_confidence") or 0), 4),
    }


class CloudSync:
    """Sends finished events and their photos to the campus cloud on a background thread."""

    def __init__(
        self, db: Database, store: EvidenceStore, settings_getter, data_dir: str | Path
    ) -> None:
        self.db, self.store, self.get_settings = db, store, settings_getter
        self.creds_path = credentials_path(data_dir)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_run = 0.0
        self.last_error = ""
        self.last_result: dict = {}

    # ---- the client -------------------------------------------------------------------------
    def client(self):
        """A device client, or None while this PC has not been activated."""
        if not self.creds_path.is_file():
            return None
        return GateClient(DeviceCredentials.load(self.creds_path), timeout=60.0, max_retries=2)

    # ---- progress ---------------------------------------------------------------------------
    def due(self, cfg: CloudSettings, limit: int = BATCH) -> list[str]:
        rows = self.db.query(
            "SELECT e.id FROM events e LEFT JOIN cloud_sync c ON c.event_id = e.id "
            "WHERE (? OR e.test = 0) AND (c.event_id IS NULL "
            "  OR (c.state = 'sent' AND e.updated_at > c.sent_version) "
            "  OR (c.state = 'retry' AND c.next_try <= ?)) "
            "ORDER BY e.ts LIMIT ?",
            (int(cfg.include_tests), time.time(), limit),
        )
        return [r[0] for r in rows]

    def _mark(self, event_id: str, state: str, version: float = 0.0, error: str = "") -> None:
        now = time.time()
        with self.db.tx() as con:
            row = con.execute(
                "SELECT tries FROM cloud_sync WHERE event_id = ?", (event_id,)
            ).fetchone()
            tries = 0 if state == "sent" else (row[0] if row else 0) + 1
            if state == "retry" and tries >= MAX_TRIES:
                state = "failed"
            wait = min(3600.0, 30.0 * 2**tries)
            con.execute(
                "INSERT INTO cloud_sync (event_id, sent_version, state, tries, next_try, error, "
                "updated_at) VALUES (?,?,?,?,?,?,?) ON CONFLICT(event_id) DO UPDATE SET "
                "sent_version = CASE WHEN excluded.state = 'sent' THEN excluded.sent_version "
                "ELSE cloud_sync.sent_version END, state = excluded.state, "
                "tries = excluded.tries, next_try = excluded.next_try, "
                "error = excluded.error, updated_at = excluded.updated_at",
                (event_id, version, state, tries, now + wait, error[:300], now),
            )

    def counts(self) -> dict:
        rows = self.db.query("SELECT state, COUNT(*) FROM cloud_sync GROUP BY state")
        return {r[0]: r[1] for r in rows}

    # ---- one pass ---------------------------------------------------------------------------
    def send(self, client, cfg: CloudSettings, event: dict) -> int:
        """Report one event and upload its photos. Returns how many photos were uploaded."""
        client.register_event(event_report(event))
        sent = 0
        for kind in cfg.upload_kinds:
            path = self.store.resolve(event.get(f"{kind}_image"))
            if path is None:
                continue  # never saved, or already removed by retention
            client.upload_event_media(
                path,
                event["id"],
                MEDIA_KIND[kind],
                camera_id=event["camera_id"],
                content_type="image/jpeg",
                file_name=f"{event['id']}_{kind}.jpg",
            )
            sent += 1
        return sent

    def run_once(self) -> dict:
        """Send what is due. Stops at the first network failure and tries again next round."""
        cfg = self.get_settings().cloud
        self.last_run = time.time()
        if not cfg.upload:
            return self._done({"state": "off"})
        client = self.client()
        if client is None:
            return self._done({"state": "not activated"}, "Run `vision-ai cloud activate` first.")
        result: dict[str, Any] = {"state": "ok", "events": 0, "photos": 0, "failed": 0}
        for event_id in self.due(cfg):
            event = self.db.get_event(event_id)
            if event is None:
                continue
            try:
                result["photos"] += self.send(client, cfg, event)
            except UploadError as exc:
                if exc.status in (401, 403):  # device revoked or clock wrong: affects every event
                    self._mark(event_id, "retry", error=f"{exc.status} {exc}")
                    return self._done({**result, "state": "refused"}, f"Cloud refused: {exc}")
                retry = exc.status >= 500 or exc.status == 429
                self._mark(event_id, "retry" if retry else "failed", error=f"{exc.status} {exc}")
                result["failed"] += 1
                continue
            except (RetryableError, OSError) as exc:
                self._mark(event_id, "retry", error=str(exc))
                return self._done({**result, "state": "offline"}, f"Cloud not reachable: {exc}")
            self._mark(event_id, "sent", version=float(event["updated_at"]))
            result["events"] += 1
        return self._done(result)

    def _done(self, result: dict, error: str = "") -> dict:
        self.last_result, self.last_error = result, error
        return result

    # ---- thread -----------------------------------------------------------------------------
    def status(self) -> dict:
        cfg = self.get_settings().cloud
        return {
            "login": cfg.supabase_login,
            "upload": cfg.upload,
            "activated": self.creds_path.is_file(),
            "last_run": self.last_run or None,
            "last_result": self.last_result,
            "last_error": self.last_error,
            "progress": self.counts(),
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception as exc:  # pylint: disable=broad-exception-caught
                log.exception("cloud upload failed")
                self.last_error = str(exc)
            self._stop.wait(self.get_settings().cloud.interval_s)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="cloud-sync", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
