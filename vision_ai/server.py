"""FastAPI app: authenticated dashboard API, live MJPEG video, server-sent events.

Security model (see docs/vision-ai-security.md):
- every route except `/`, `/api/login` and `/api/health` needs a signed-in user;
- roles: security < operator < admin (see vision_ai.auth);
- session cookie is HttpOnly + SameSite=Strict; state-changing requests must also carry the
  `X-VisionAI: 1` header, which a cross-site form or image tag cannot add (CSRF defence);
- cameras can only be added by admins and must pass vision_ai.cameras.validate_source; the
  browser never receives a camera's credentials;
- images are served by event id + kind, never by a path from the client.
"""
# pylint: disable=too-many-lines,too-many-statements  # HTTP routes and auth policies are co-located.
# pylint: disable=import-outside-toplevel  # heavy/optional modules load only when needed
# ruff: noqa: PLR0912, PLR0915

import asyncio
import base64
import csv
import io
import json
import queue
import re
import secrets
import threading
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Annotated, Literal

import cv2
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from vision_ai import __version__, live, testdata
from vision_ai import models as model_registry
from vision_ai.auth import (
    MIN_LOGIN_LENGTH,
    LoginThrottle,
    dummy_verify,
    has_role,
    hash_password,
    new_token,
    token_hash,
    verify_password,
)
from vision_ai.cameras import CameraSourceError, redact, validate_source
from vision_ai.cloud import CloudSignInError, CloudSync, cloud_sign_in, is_cloud_user
from vision_ai.config import CameraConfig, LineConfig
from vision_ai.db import DIRECTIONS, VEHICLE_CATEGORIES, EventQuery, start_of_day
from vision_ai.detectors import VEHICLE_TYPES
from vision_ai.engine import Engine, public_event
from vision_ai.evidence import KINDS, RetentionWorker
from vision_ai.firebase_cloud import FirebaseCloud, FirebaseError
from vision_ai.firebase_config import FIREBASE_ADMIN_UID
from vision_ai.metrics import SystemMonitor
from vision_ai.photo import MAX_PHOTO_BYTES, PhotoError, annotate, decode_photo, read_photo
from vision_ai.plates import normalize
from vision_ai.source import check_source
from vision_ai.vehicles import (
    MAX_CSV_BYTES,
    MAX_NOTE,
    MAX_OWNER,
    clean_plate,
    clean_text,
    parse_csv,
    to_csv_rows,
    with_vehicles,
)

STATIC = Path(__file__).resolve().parent / "static"
COOKIE = "vai_session"
CSRF_HEADER = "x-visionai"
LOCAL_CLIENTS = {"127.0.0.1", "::1", "localhost"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_VIDEO_BYTES = 2 * 1024**3


def safe_video_name(name: str) -> str | None:
    """A plain file name for an uploaded video, or None if the extension is not a video."""
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(name.replace("\\", "/")).name).strip(".-")[:80]
    if not base or Path(base).suffix.lower() not in VIDEO_EXTS or not Path(base).stem:
        return None
    return base


# ---- request bodies ------------------------------------------------------------------------
class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class ClearBody(BaseModel):
    include_real: bool = False


class ReviewBody(BaseModel):
    action: Literal["confirm", "correct", "reject"]
    plate: str | None = Field(None, max_length=16)
    direction: Literal["IN", "OUT", "UNKNOWN"] | None = None
    vehicle_type: str | None = Field(None, max_length=32)
    note: str = Field("", max_length=500)


class CameraBody(BaseModel):
    id: str = Field("", max_length=64)  # empty: made from the name; tidied to a-z, 0-9, - and _
    name: str = Field(min_length=1, max_length=60)
    gate: str | None = Field(None, min_length=1, max_length=40)  # omit to keep (new: "Main gate")
    source: str | None = Field(None, max_length=500)  # omit to keep the stored address
    mode: Literal["in", "out", "line"] = "line"
    line: LineConfig | None = None
    enabled: bool = True


class SourceTestBody(BaseModel):
    source: str = Field(min_length=1, max_length=500)


class SetupBody(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_.-]{3,32}$")
    password: str = Field(min_length=MIN_LOGIN_LENGTH, max_length=256)


class VehicleBody(BaseModel):
    plate: str = Field(min_length=1, max_length=24)
    owner: str = Field("", max_length=MAX_OWNER)
    category: Literal[VEHICLE_CATEGORIES]  # type: ignore[valid-type]
    note: str = Field("", max_length=MAX_NOTE)


class UserBody(BaseModel):
    # A local name, or a campus e-mail (Firebase/Supabase sign-in checks its password).
    username: str = Field(
        max_length=64,
        pattern=r"^([A-Za-z0-9_.-]{3,32}|[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]+)$",
    )
    password: str | None = Field(None, max_length=256)
    role: Literal["admin", "operator", "security"] = "security"
    disabled: bool = False


# pylint: disable=too-many-statements
def create_app(
    engine: Engine,
    *,
    data_dir: Path = Path("data"),
    secure_cookies: bool = False,
    retention: RetentionWorker | None = None,
    cloud: CloudSync | None = None,
    firebase_enabled: bool = True,
    firebase_client: FirebaseCloud | None = None,
) -> FastAPI:
    # pylint: disable=R0915
    db = engine.db
    firebase_cloud = firebase_client or (FirebaseCloud() if firebase_enabled else None)
    throttle = LoginThrottle()
    monitor = SystemMonitor(Path(data_dir))
    usage_cache = {"at": 0.0, "bytes": 0}
    setup_lock = threading.Lock()
    app = FastAPI(
        title="VISION AI", version=__version__, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.firebase_cloud = firebase_cloud

    @app.exception_handler(RequestValidationError)
    async def readable_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default is a list the dashboard can only show as "Unprocessable Entity".
        return JSONResponse({"detail": _readable_errors(exc.errors())}, status_code=422)

    # Logos and favicon; public on purpose (the sign-in page shows them).
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        unsafe = request.method not in ("GET", "HEAD", "OPTIONS")
        if unsafe and request.headers.get(CSRF_HEADER) != "1":
            return JSONResponse({"detail": "Missing X-VisionAI header."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'none'"
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ---- auth helpers -----------------------------------------------------------------------
    def client_of(request: Request) -> str:
        return request.client.host if request.client else ""

    def current_user(request: Request) -> dict:
        token = request.cookies.get(COOKIE)
        user = db.session_user(token_hash(token)) if token else None
        if not user:
            raise HTTPException(401, "Please sign in.")
        return user

    def need(role: str):
        def dep(user: Annotated[dict, Depends(current_user)]) -> dict:
            if not has_role(user["role"], role):
                raise HTTPException(403, f"This needs the {role} role.")
            return user

        return dep

    Security = Annotated[dict, Depends(need("security"))]  # noqa: N806  # pylint: disable=invalid-name
    Operator = Annotated[dict, Depends(need("operator"))]  # noqa: N806  # pylint: disable=invalid-name
    Admin = Annotated[dict, Depends(need("admin"))]  # noqa: N806  # pylint: disable=invalid-name

    def audit(user: dict, action: str, request: Request, **detail) -> None:
        db.audit(user["username"], action, detail, client_of(request))

    # ---- pages and session ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/health")
    def health() -> dict:
        if firebase_cloud is not None:
            auth_configured = getattr(firebase_cloud, "auth_configured", firebase_cloud.configured)
            return {
                "ok": True,
                "users_configured": auth_configured,
                "firebase_auth_required": True,
                "firebase_configured": auth_configured,
                "cloud_sync_configured": firebase_cloud.configured,
                "cloud_sync": firebase_cloud.status(db),
            }
        return {
            "ok": True,
            "users_configured": db.count_users() > 0,
            "firebase_auth_required": False,
        }

    @app.post("/api/setup")
    def first_admin(body: SetupBody, request: Request, response: Response) -> dict:
        """Create the first administrator from the dashboard. Only while no account exists, and
        only from this PC, so nobody on the network can claim the system first."""
        if firebase_cloud is not None:
            raise HTTPException(410, "Create and manage accounts in Firebase Authentication.")
        # Both checks: a reverse proxy on this PC would make every client look local.
        if client_of(request) not in LOCAL_CLIENTS or request.url.hostname not in LOCAL_CLIENTS:
            raise HTTPException(403, "The first account can only be created on the gate PC itself.")
        with setup_lock:
            if db.count_users() > 0:
                raise HTTPException(409, "An account already exists. Sign in instead.")
            db.upsert_user(body.username, hash_password(body.password), "admin")
        db.audit(body.username, "first_admin_created", {}, client_of(request))
        return login(LoginBody(username=body.username, password=body.password), request, response)

    # pylint: disable=too-many-branches,too-many-statements
    @app.post("/api/login")
    def login(body: LoginBody, request: Request, response: Response) -> dict:
        client = client_of(request)
        username = body.username.strip().lower()
        keys = (f"u:{username}", f"c:{client}")
        wait = throttle.blocked(*keys)
        if wait > 0:
            raise HTTPException(
                429, f"Too many failed attempts. Try again in {int(wait // 60) + 1} min."
            )
        if firebase_cloud is not None:
            try:
                identity = firebase_cloud.sign_in(username, body.password)
            except FirebaseError as exc:
                throttle.failure(*keys)
                message = str(exc)
                if message in {"EMAIL_NOT_FOUND", "INVALID_PASSWORD", "INVALID_LOGIN_CREDENTIALS"}:
                    message = "Wrong email or password."
                db.audit(username, "login_failed", {"provider": "firebase"}, client)
                status_code = (
                    503 if "unreachable" in message or "not configured" in message else 401
                )
                raise HTTPException(status_code, message) from None
            username = identity["email"]
            existing = db.get_user(username)
            if identity["role"] == "admin":
                db.upsert_user(
                    username,
                    None if existing else hash_password(secrets.token_urlsafe(40)),
                    "admin",
                    firebase_uid=identity["uid"],
                    email_verified=True,
                )
                user = db.get_user(username)
                firebase_cloud.start_sync(db)
            else:
                if not existing or existing.get("firebase_uid") != identity["uid"]:
                    throttle.failure(*keys)
                    db.audit(
                        username,
                        "login_denied",
                        {"provider": "firebase", "reason": "not_approved"},
                        client,
                    )
                    raise HTTPException(
                        403,
                        "This verified Firebase account has not been added by an administrator.",
                    )
                if existing["disabled"]:
                    throttle.failure(*keys)
                    raise HTTPException(403, "This account is disabled on this installation.")
                db.upsert_user(
                    username,
                    None,
                    existing["role"],
                    firebase_uid=identity["uid"],
                    email_verified=True,
                )
                user = db.get_user(username)
        elif is_cloud_user(engine.settings.cloud, username):
            try:
                user = cloud_sign_in(db, engine.settings.cloud, username, body.password)
            except CloudSignInError as exc:
                raise HTTPException(exc.status, exc.detail) from exc
            if user is None or user["disabled"]:
                throttle.failure(*keys)
                db.audit(username, "login_failed", {"provider": "cloud"}, client)
                raise HTTPException(401, "Wrong username or password.")
        else:
            user = db.get_user(body.username)
            if not user:
                dummy_verify(body.password)
            ok = (
                user is not None
                and not user["disabled"]
                and verify_password(body.password, user["password_hash"])
            )
            if not ok or user is None:
                throttle.failure(*keys)
                db.audit(body.username, "login_failed", {}, client)
                raise HTTPException(401, "Wrong username or password.")
        if user is None:
            raise HTTPException(401, "Account could not be provisioned; contact an administrator.")
        throttle.success(*keys)
        token, hashed = new_token()
        ttl = engine.settings.security.session_hours * 3600
        db.create_session(hashed, user["username"], ttl, client)
        provider = (
            "firebase"
            if firebase_cloud
            else ("campus_cloud" if is_cloud_user(engine.settings.cloud, username) else "local")
        )
        db.audit(user["username"], "login", {"provider": provider}, client)
        response.set_cookie(
            COOKIE,
            token,
            max_age=int(ttl),
            httponly=True,
            samesite="strict",
            secure=secure_cookies,
            path="/",
        )
        return {"username": user["username"], "role": user["role"]}

    @app.post("/api/logout")
    def logout(request: Request, response: Response) -> dict:
        token = request.cookies.get(COOKIE)
        session_user = db.session_user(token_hash(token)) if token else None
        if token:
            db.delete_session(token_hash(token))
        if firebase_cloud is not None and session_user and session_user["role"] == "admin":
            firebase_cloud.sign_out()
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @app.get("/api/me")
    def me(user: Security) -> dict:
        return {**user, **({"auth_provider": "firebase"} if firebase_cloud is not None else {})}

    # ---- status -----------------------------------------------------------------------------
    @app.get("/api/status")
    def status(user: Security) -> dict:
        if time.time() - usage_cache["at"] > 60:
            usage_cache["bytes"], usage_cache["at"] = engine.evidence.usage_bytes(), time.time()
        out = engine.status()
        out["system"] = monitor.snapshot()
        out["database"] = db.health()
        out["storage"] = {
            "evidence_bytes": usage_cache["bytes"],
            "limit_bytes": engine.settings.storage.max_storage_gb * 1024**3,
            "retention_last_run": retention.last_run if retention else None,
        }
        out["user"] = user
        out["testing"] = engine.settings.testing.active
        out["app_version"] = __version__
        out["cloud"] = cloud.status() if cloud else None
        out["cloud_sync"] = (
            firebase_cloud.status(db)
            if firebase_cloud is not None
            else {
                "provider": "disabled",
                "signed_in": False,
                "connected": False,
                "last_sync_at": None,
                "pending_events": 0,
                "last_error": "",
            }
        )
        return out

    @app.post("/api/cloud/smoke-test")
    def cloud_smoke_test(_: Admin) -> dict:
        if firebase_cloud is None or not firebase_cloud.configured:
            raise HTTPException(
                503, "Firebase login is available, but Supabase metadata sync is not configured."
            )
        try:
            firebase_cloud.smoke_test()
        except FirebaseError as exc:
            raise HTTPException(503, str(exc)) from None
        return {
            "ok": True,
            "message": "Firebase token verified; synthetic Supabase write and cleanup succeeded.",
        }

    # ---- events -----------------------------------------------------------------------------
    def event_query(  # noqa: PLR0913 - FastAPI query parameters
        plate: str = "",
        start: float | None = None,
        end: float | None = None,
        direction: str | None = None,
        vehicle_type: str | None = None,
        status: str | None = None,
        camera_id: str | None = None,
        limit: int = Query(50, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        # True: trial results only (Test tab). Not given: real results, plus the trial results
        # while the testing phase is on (they are shown with a TEST mark).
        test: bool | None = None,
    ) -> EventQuery:
        if direction and direction not in DIRECTIONS:
            raise HTTPException(422, "direction must be IN, OUT or UNKNOWN")
        if vehicle_type and vehicle_type not in VEHICLE_TYPES:
            raise HTTPException(422, "unknown vehicle type")
        if test is None:
            test = None if engine.settings.testing.active else False
        return EventQuery(
            plate[:16], start, end, direction, vehicle_type, status, camera_id, limit, offset, test
        )

    Q = Annotated[EventQuery, Depends(event_query)]  # noqa: N806  # pylint: disable=invalid-name

    @app.get("/api/events")
    def list_events(q: Q, _: Security) -> dict:
        items = with_vehicles(db, [public_event(e) for e in db.list_events(q)])
        return {"items": items, "total": db.count_events(q)}

    @app.get("/api/events.csv")
    def export_csv(q: Q, user: Security, request: Request) -> StreamingResponse:
        audit(user, "export_csv", request, filters=q.__dict__)
        cols = [
            "id",
            "ts_local",
            "direction",
            "vehicle_type",
            "plate",
            "plate_candidate",
            "plate_raw",
            "status",
            "status_reason",
            "ocr_confidence",
            "min_char_confidence",
            "det_confidence",
            "vehicle_confidence",
            "reads",
            "agreement",
            "format_valid",
            "camera_id",
            "track_id",
            "direction_reason",
            "model_version",
            "reviewed_by",
        ]

        def rows() -> Iterator[str]:
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(cols)
            yield buf.getvalue()
            for e in db.iter_events(q):
                buf.seek(0)
                buf.truncate()
                e["ts_local"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["ts"]))
                w.writerow([_csv_safe(e.get(c, "")) for c in cols])
                yield buf.getvalue()

        name = f"vision-ai-events-{time.strftime('%Y%m%d-%H%M')}.csv"
        return StreamingResponse(
            rows(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.get("/api/events/{event_id}")
    def get_event(event_id: str, _: Security) -> dict:
        e = db.get_event(event_id)
        if not e:
            raise HTTPException(404, "Event not found")
        out = with_vehicles(db, [public_event(e)])[0]
        out["reviews"] = db.reviews_for(event_id)
        return out

    @app.get("/api/events/{event_id}/image/{kind}")
    def event_image(event_id: str, kind: str, _: Security) -> FileResponse:
        if kind not in KINDS:
            raise HTTPException(404, "Unknown image kind")
        e = db.get_event(event_id)
        path = engine.evidence.resolve(e.get(f"{kind}_image")) if e else None
        if not path:
            raise HTTPException(404, "Image not available")
        return FileResponse(
            path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.get("/api/plates/{plate}/history")
    def plate_history(plate: str, _: Security) -> dict:
        p = normalize(plate)[:16]
        items = with_vehicles(db, [public_event(e) for e in db.plate_history(p)])
        return {"plate": p, "items": items, "vehicle": db.get_vehicle(p)}

    @app.delete("/api/events/{event_id}")
    def delete_event(event_id: str, user: Admin, request: Request) -> dict:
        e = db.delete_event(event_id)
        if not e:
            raise HTTPException(404, "Event not found")
        for kind in KINDS:
            engine.evidence.delete(e.get(f"{kind}_image"))
        audit(
            user,
            "delete_event",
            request,
            event_id=event_id,
            plate=e["plate"] or e["plate_candidate"],
        )
        return {"ok": True}

    # ---- review -----------------------------------------------------------------------------
    @app.get("/api/review")
    def review_queue(
        _: Operator,
        status: str = "pending",
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> dict:
        q = EventQuery(status=status, limit=limit, offset=offset)
        items = with_vehicles(db, [public_event(e) for e in db.list_events(q)])
        return {"items": items, "total": db.count_events(q)}

    @app.post("/api/events/{event_id}/review")
    def review(event_id: str, body: ReviewBody, user: Operator, request: Request) -> dict:
        e = db.get_event(event_id)
        if not e:
            raise HTTPException(404, "Event not found")
        old_plate = e["plate"] or e["plate_candidate"]
        fields: dict = {"reviewed_by": user["username"], "reviewed_at": time.time()}
        if body.action == "reject":
            fields.update(status="rejected", plate="")
            new_plate = ""
        else:
            new_plate = (
                normalize(body.plate)
                if body.action == "correct" and body.plate
                else e["plate_candidate"]
            )
            if not new_plate:
                raise HTTPException(422, "Enter the plate number to confirm or correct.")
            changed = new_plate != e["plate_candidate"]
            fields.update(
                status="corrected" if (body.action == "correct" and changed) else "confirmed",
                plate=new_plate,
            )
        if body.direction and body.direction != e["direction"]:
            fields["direction"] = body.direction
            fields["direction_reason"] = f"set by {user['username']}"
        if body.vehicle_type:
            if body.vehicle_type not in VEHICLE_TYPES:
                raise HTTPException(422, "unknown vehicle type")
            fields["vehicle_type"] = body.vehicle_type
        updated = db.update_event(event_id, fields)
        db.add_review(
            {
                "event_id": event_id,
                "action": body.action,
                "old_plate": old_plate,
                "new_plate": new_plate,
                "old_status": e["status"],
                "new_status": fields["status"],
                "old_direction": e["direction"],
                "new_direction": fields.get("direction", e["direction"]),
                "old_vehicle_type": e["vehicle_type"],
                "new_vehicle_type": fields.get("vehicle_type", e["vehicle_type"]),
                "note": body.note,
                "username": user["username"],
            }
        )
        audit(
            user, f"review_{body.action}", request, event_id=event_id, old=old_plate, new=new_plate
        )
        assert updated is not None
        engine.publish({"type": "event_updated", "event": public_event(updated)})
        return public_event(updated)

    # ---- analytics --------------------------------------------------------------------------
    @app.get("/api/analytics")
    def analytics(_: Security, days: int = Query(7, ge=1, le=90)) -> dict:
        return db.analytics(start_of_day(), days, include_test=engine.settings.testing.active)

    # ---- settings ---------------------------------------------------------------------------
    @app.get("/api/settings")
    def get_settings(_: Admin) -> dict:
        return {
            "settings": engine.settings.model_dump(),
            "vehicle_types": VEHICLE_TYPES,
            "models": {
                name: {
                    "kind": spec.kind,
                    "licence": spec.licence,
                    "source": spec.source,
                    "note": spec.note,
                    "installed": _installed(name, engine.model_dir),
                }
                for name, spec in model_registry.REGISTRY.items()
            },
        }

    @app.put("/api/settings")
    def put_settings(patch: dict, user: Admin, request: Request) -> dict:
        try:
            new = engine.settings.merged(patch)
        except (ValidationError, ValueError) as exc:
            raise HTTPException(422, _clean_error(exc)) from exc
        engine.apply_settings(new, user["username"])
        audit(user, "settings_changed", request, patch=patch)
        return {"ok": True, "settings": new.model_dump()}

    # ---- cameras ----------------------------------------------------------------------------
    def camera_public(c: CameraConfig) -> dict:
        d = c.model_dump()
        d["address"] = redact(c.source)
        d["test"] = c.is_test  # recorded video or demo picture: its results are only a test
        d["video"] = Path(c.source).name if c.is_test and c.source != "demo" else ""
        d.pop("source")
        return d

    @app.get("/api/cameras")
    def cameras(_: Security) -> list[dict]:
        return [camera_public(c) for c in db.list_cameras()]

    @app.post("/api/cameras")
    def save_camera(body: CameraBody, user: Admin, request: Request) -> dict:
        cam_id = camera_slug(body.id)
        if not cam_id:  # a new camera without an ID: make one from its name
            taken = {c.id for c in db.list_cameras()}
            base = camera_slug(body.name) or "camera"
            cam_id = next(
                c
                for c in (base[:32], *(f"{base[:28]}-{n}" for n in range(2, 999)))
                if c not in taken
            )
        if not cam_id[0].isalnum():
            raise HTTPException(422, "Camera ID: start with a letter or a digit.")
        existing = db.get_camera(cam_id)
        if body.source is None and existing is None:
            raise HTTPException(422, "A new camera needs an address.")
        source = existing.source if (body.source is None and existing) else body.source
        try:
            source = validate_source(
                source or "",
                data_dir=Path(data_dir),
                allowed_hosts=engine.settings.security.allowed_camera_hosts,
            )
            cam = CameraConfig(
                id=cam_id,
                name=body.name,
                gate=(body.gate or (existing.gate if existing else "Main gate")).strip(),
                source=source,
                mode=body.mode,
                line=body.line or (existing.line if existing else LineConfig()),
                enabled=body.enabled,
            )
        except CameraSourceError as exc:
            raise HTTPException(422, str(exc)) from exc
        except ValidationError as exc:
            raise HTTPException(422, _clean_error(exc)) from exc
        db.save_camera(cam)
        audit(
            user, "camera_saved", request, camera=cam.id, address=redact(cam.source), mode=cam.mode
        )
        engine.reload_cameras()
        return camera_public(cam)

    @app.delete("/api/cameras/{camera_id}")
    def delete_camera(camera_id: str, user: Admin, request: Request) -> dict:
        cam = db.get_camera(camera_id)
        if not cam:
            raise HTTPException(404, "Camera not found")
        # A recorded video's results were only a test: saved to Excel, they go with it.
        saved = testdata.clear(db, engine.evidence, data_dir, user["username"], camera=cam)
        if not db.delete_camera(camera_id):
            raise HTTPException(404, "Camera not found")
        engine.reload_cameras()
        audit(user, "camera_deleted", request, camera=camera_id, test_events=saved["events"])
        return {"ok": True, "test": cam.is_test, "test_events_deleted": saved["events"], **saved}

    def clear_trials(user: dict, request: Request, include_real: bool) -> dict:
        saved = testdata.clear(
            db, engine.evidence, data_dir, user["username"], include_real=include_real
        )
        audit(user, "test_events_cleared", request, include_real=include_real, **saved)
        return {"ok": True, "deleted": saved["events"], **saved}

    @app.delete("/api/test-events")
    def clear_test_events(user: Operator, request: Request) -> dict:
        """Trial results only: saved to Excel first."""
        return clear_trials(user, request, include_real=False)

    @app.post("/api/testing/clear")
    def clear_testing(body: ClearBody, user: Admin, request: Request) -> dict:
        """Administrator: save to Excel and clear. Real results only on request, and only while
        the testing phase is on (from go-live, real results are kept)."""
        if body.include_real and not engine.settings.testing.active:
            raise HTTPException(409, "Real results can only be cleared during the testing phase")
        return clear_trials(user, request, include_real=body.include_real)

    @app.get("/api/testing/archives")
    def test_archives(_: Operator) -> dict:
        return {
            "items": testdata.list_archives(data_dir),
            "testing": engine.settings.testing.model_dump(),
            "trial_results": db.count_events(EventQuery(test=True)),
            "real_results": db.count_events(EventQuery(test=False)),
        }

    @app.get("/api/testing/archives/{name}/report.xlsx")
    def test_archive_report(name: str, _: Operator) -> FileResponse:
        path = testdata.report_path(data_dir, name)
        if path is None:
            raise HTTPException(404, "Report not found")
        return FileResponse(
            path,
            filename=path.name,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    @app.post("/api/cameras/test")
    async def test_source(body: SourceTestBody, user: Admin, request: Request) -> dict:
        try:
            source = validate_source(
                body.source,
                data_dir=Path(data_dir),
                allowed_hosts=engine.settings.security.allowed_camera_hosts,
            )
            from vision_ai.cameras import open_address  # noqa: PLC0415

            address = open_address(source)
        except CameraSourceError as exc:
            raise HTTPException(422, str(exc)) from exc
        audit(user, "camera_test", request, address=redact(source))
        result = await asyncio.to_thread(check_source, address, 10)
        result["source"] = redact(source)
        if result.get("error"):
            result["error"] = str(result["error"]).replace(str(address), redact(source))
        return result

    @app.post("/api/cameras/{camera_id}/test")
    async def test_camera(camera_id: str, user: Admin, request: Request) -> dict:
        cam = db.get_camera(camera_id)
        if not cam:
            raise HTTPException(404, "Camera not found")
        return await test_source(SourceTestBody(source=cam.source), user, request)

    @app.get("/api/cameras/{camera_id}/snapshot.jpg")
    def snapshot(
        camera_id: str,
        _: Security,
        width: int = Query(0, ge=0, le=1920),  # 0: full size; the camera grid asks for small tiles
        overlay: bool = Query(False),  # draw the vehicle and plate boxes, as on the live video
    ) -> Response:
        worker = engine.workers.get(camera_id)
        frame = None
        if worker:
            frame = worker.frame_with_overlay() if overlay else worker.snapshot()
        if frame is None:
            raise HTTPException(404, "No frame from this camera yet")
        h, w = frame.shape[:2]
        if width and w > width:
            frame = cv2.resize(frame, (width, max(1, int(h * width / w))))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80 if width else 85])
        if not ok:
            raise HTTPException(500, "Could not encode the frame")
        return Response(
            buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"}
        )

    app.include_router(live.video_routes(engine, need("security")))

    @app.get("/events")
    async def events(_: Security) -> StreamingResponse:
        q = engine.subscribe()

        async def stream() -> AsyncIterator[str]:
            try:
                yield "retry: 2000\n\n"
                idle = 0.0
                while True:
                    try:
                        event = q.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(0.25)
                        idle += 0.25
                        if idle >= 15:
                            idle = 0
                            yield ": ping\n\n"
                        continue
                    idle = 0
                    if isinstance(event.get("event"), dict):  # copy: subscribers share the dict
                        event = {**event, "event": with_vehicles(db, [dict(event["event"])])[0]}
                    yield f"data: {json.dumps(event, default=str)}\n\n"
            finally:
                engine.unsubscribe(q)

        return StreamingResponse(stream(), media_type="text/event-stream")

    # ---- registered vehicles ----------------------------------------------------------------
    @app.get("/api/vehicles")
    def list_vehicles(
        _: Security,
        q: str = Query("", max_length=80),
        category: str | None = Query(None),
        limit: int = Query(200, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ) -> dict:
        if category and category not in VEHICLE_CATEGORIES:
            raise HTTPException(422, f"category must be one of {VEHICLE_CATEGORIES}")
        items, total = db.list_vehicles(q.strip(), category, limit, offset)
        return {"items": items, "total": total, "counts": db.vehicle_counts()}

    @app.post("/api/vehicles")
    def save_vehicle(body: VehicleBody, user: Admin, request: Request) -> dict:
        plate = clean_plate(body.plate)
        if plate is None:
            raise HTTPException(422, "A plate has 4 to 12 letters and digits.")
        vehicle = {
            "plate": plate,
            "owner": clean_text(body.owner, MAX_OWNER),
            "category": body.category,
            "note": clean_text(body.note, MAX_NOTE),
        }
        result = db.save_vehicles([vehicle], user["username"])
        audit(user, "vehicle_saved", request, plate=plate, category=body.category)
        return {**result, "vehicle": db.get_vehicle(plate)}

    @app.delete("/api/vehicles/{plate}")
    def delete_vehicle(plate: str, user: Admin, request: Request) -> dict:
        p = normalize(plate)[:16]
        if not db.delete_vehicle(p):
            raise HTTPException(404, "Vehicle not found")
        audit(user, "vehicle_deleted", request, plate=p)
        return {"ok": True}

    @app.post("/api/vehicles/import")
    async def import_vehicles(request: Request, user: Admin) -> dict:
        data = b""
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_CSV_BYTES:
                raise HTTPException(413, "The file is larger than 2 MB.")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")  # Excel's "CSV" on Windows
        vehicles, problems = parse_csv(text)
        result = {"added": 0, "updated": 0}
        if vehicles:
            result = db.save_vehicles(vehicles, user["username"])
        audit(user, "vehicles_imported", request, **result, skipped=len(problems))
        return {**result, "skipped": len(problems), "problems": problems[:50]}

    @app.get("/api/vehicles.csv")
    def export_vehicles(user: Operator, request: Request) -> StreamingResponse:
        items, _ = db.list_vehicles(limit=1_000_000)
        audit(user, "vehicles_exported", request, count=len(items))
        buf = io.StringIO()
        csv.writer(buf).writerows([[_csv_safe(c) for c in r] for r in to_csv_rows(items)])
        name = f"vision-ai-vehicles-{time.strftime('%Y%m%d')}.csv"
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    # ---- users and audit --------------------------------------------------------------------
    # ---- trying the system with a photo or a video ------------------------------------------
    def videos_dir() -> Path:
        d = Path(data_dir) / "videos"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @app.post("/api/test/photo")
    async def test_photo(request: Request, user: Operator) -> dict:
        bundle = engine.bundle
        if bundle is None:
            raise HTTPException(503, "The AI models are not loaded yet. See System health.")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_PHOTO_BYTES:
                raise HTTPException(413, "The photo is larger than 25 MB.")
        try:
            img = decode_photo(bytes(data))
        except PhotoError as exc:
            raise HTTPException(422, str(exc)) from exc

        def work():
            found, summary, vehicles = read_photo(img, bundle, engine.settings)
            return found, summary, annotate(img, vehicles, found)

        found, summary, jpeg = await asyncio.to_thread(work)
        audit(user, "photo_tested", request, plates=len(found))
        return {
            **summary,
            "plates": [f.__dict__ for f in found],
            "image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
        }

    @app.get("/api/videos")
    def list_videos(_: Admin) -> list[dict]:
        used = {c.source for c in db.list_cameras()}
        out = []
        for f in sorted(videos_dir().iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
                st = f.stat()
                out.append(
                    {
                        "name": f.name,
                        "bytes": st.st_size,
                        "modified": st.st_mtime,
                        "in_use": any(u.endswith(f.name) for u in used),
                    }
                )
        return out

    @app.post("/api/videos")
    async def upload_video(request: Request, user: Admin, name: str = Query(..., max_length=120)):
        clean = safe_video_name(name)
        if clean is None:
            raise HTTPException(
                422, "Use a video file ending in " + ", ".join(sorted(VIDEO_EXTS)) + "."
            )
        folder = videos_dir()
        target = folder / clean
        n = 1
        while target.exists():
            target = folder / f"{Path(clean).stem}-{n}{Path(clean).suffix}"
            n += 1
        part = target.with_name(target.name + ".part")
        size = 0
        try:
            with open(part, "wb") as fh:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_VIDEO_BYTES:
                        raise HTTPException(413, "The video is larger than 2 GB.")
                    fh.write(chunk)
            if size == 0:
                raise HTTPException(422, "The file is empty.")
            part.replace(target)  # check under the real extension: some decoders go by it
            info = await asyncio.to_thread(check_source, str(target), 10)
            if not info.get("ok"):
                target.unlink(missing_ok=True)
                raise HTTPException(422, "This file could not be opened as a video.")
        finally:
            part.unlink(missing_ok=True)
        audit(user, "video_uploaded", request, name=target.name, bytes=size)
        return {
            "name": target.name,
            "bytes": size,
            "width": info.get("width"),
            "height": info.get("height"),
            "fps": info.get("fps"),
        }

    @app.delete("/api/videos/{name}")
    def delete_video(name: str, user: Admin, request: Request) -> dict:
        clean = safe_video_name(name)
        target = videos_dir() / clean if clean == name else None
        if target is None or not target.is_file():
            raise HTTPException(404, "Video not found")
        if any(c.source.endswith(target.name) for c in db.list_cameras()):
            raise HTTPException(
                409, "A camera uses this video. Remove or change that camera first."
            )
        target.unlink()
        audit(user, "video_deleted", request, name=target.name)
        return {"ok": True}

    @app.get("/api/users")
    def users(_: Admin) -> list[dict]:
        rows = db.list_users()
        return (
            [{key: value for key, value in row.items() if key != "firebase_uid"} for row in rows]
            if firebase_cloud is not None
            else rows
        )

    # pylint: disable=too-many-branches
    @app.post("/api/users")
    def save_user(body: UserBody, user: Admin, request: Request) -> dict:
        if firebase_cloud is not None:
            email = body.username.strip().lower()
            if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
                raise HTTPException(422, "Firebase staff accounts need a valid email address.")
            if body.role == "admin":
                raise HTTPException(422, "Only the configured Firebase administrator can be admin.")
            existing = db.get_user(email)
            if existing and existing.get("firebase_uid") == FIREBASE_ADMIN_UID:
                raise HTTPException(422, "The fixed Firebase administrator cannot be changed here.")
            if existing and body.password:
                raise HTTPException(422, "Use Reset email to change an existing Firebase password.")
            if not existing:
                if not body.password or len(body.password) < MIN_LOGIN_LENGTH:
                    raise HTTPException(
                        422, f"Initial password must be at least {MIN_LOGIN_LENGTH} characters."
                    )
                try:
                    created = firebase_cloud.create_user(email, body.password)
                except FirebaseError as exc:
                    status = (
                        503 if "unreachable" in str(exc) or "not configured" in str(exc) else 422
                    )
                    raise HTTPException(status, str(exc)) from None
                uid = str(created.get("uid", ""))
                if not uid:
                    raise HTTPException(502, "Firebase created no user ID.")
                db.upsert_user(
                    email,
                    hash_password(secrets.token_urlsafe(48)),
                    body.role,
                    body.disabled,
                    firebase_uid=uid,
                    email_verified=False,
                )
                audit(user, "firebase_user_created", request, target=email, role=body.role)
                return {
                    "ok": True,
                    "verification_sent": bool(created["verification_sent"]),
                    "message": "Account created. Verify the Firebase email before signing in."
                    if created["verification_sent"]
                    else "Account created, but Firebase could not send the verification email.",
                }
            if not existing.get("firebase_uid"):
                raise HTTPException(409, "A local account already uses this email.")
            if existing["role"] == "admin":
                raise HTTPException(422, "The fixed Firebase administrator cannot be changed here.")
            db.upsert_user(email, None, body.role, body.disabled)
        else:
            if "@" in body.username:
                body.username = body.username.lower()
                if not body.password and not db.get_user(body.username):
                    body.password = new_token()[0]
            existing = db.get_user(body.username)
            demoting = (
                existing and existing["role"] == "admin" and (body.role != "admin" or body.disabled)
            )
            if demoting and db.count_users("admin") <= 1:
                raise HTTPException(422, "Keep at least one active admin.")
            try:
                db.upsert_user(
                    body.username,
                    hash_password(body.password) if body.password else None,
                    body.role,
                    body.disabled,
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        audit(
            user,
            "user_saved",
            request,
            target=body.username,
            role=body.role,
            disabled=body.disabled,
        )
        return {"ok": True}

    @app.post("/api/users/{username}/password-reset")
    def reset_firebase_password(username: str, user: Admin, request: Request) -> dict:
        if firebase_cloud is None:
            raise HTTPException(404, "Password reset is for Firebase accounts only.")
        target = db.get_user(username.lower())
        if not target or not target.get("firebase_uid") or target["role"] == "admin":
            raise HTTPException(404, "Firebase staff account not found.")
        try:
            firebase_cloud.send_password_reset(target["username"])
        except FirebaseError as exc:
            raise HTTPException(503 if "unreachable" in str(exc) else 422, str(exc)) from None
        audit(user, "firebase_password_reset_sent", request, target=target["username"])
        return {"ok": True, "message": "Firebase password-reset email sent."}

    @app.delete("/api/users/{username}")
    def delete_user(username: str, user: Admin, request: Request) -> dict:
        if firebase_cloud is not None:
            raise HTTPException(
                409, "Disable Firebase accounts here; account deletion is retained for audit."
            )
        if username == user["username"]:
            raise HTTPException(422, "You cannot delete your own account.")
        target = db.get_user(username)
        if not target:
            raise HTTPException(404, "User not found")
        if target["role"] == "admin" and db.count_users("admin") <= 1:
            raise HTTPException(422, "Keep at least one active admin.")
        db.delete_user(username)
        audit(user, "user_deleted", request, target=username)
        return {"ok": True}

    @app.get("/api/audit")
    def audit_log(_: Admin, limit: int = Query(200, ge=1, le=5000)) -> list[dict]:
        return db.audit_entries(limit)

    @app.post("/api/retention/run")
    def run_retention(user: Admin, request: Request) -> dict:
        if retention is None:
            raise HTTPException(503, "Retention worker not running")
        result = retention.run_once()
        usage_cache["at"] = 0
        audit(user, "retention_run", request, **result)
        return result

    # ---- backwards compatibility with the prototype dashboard API ---------------------------
    @app.get("/api/entries")
    def legacy_entries(
        _: Security, limit: int = Query(100, ge=1, le=1000), q: str = ""
    ) -> list[dict]:
        return [public_event(e) for e in db.list_events(EventQuery(plate=q, limit=limit))]

    return app


def _installed(name: str, model_dir: Path) -> bool:
    try:
        model_registry.resolve(name, model_dir)
        return True
    except model_registry.ModelMissingError:
        return False


_FIELD_NAMES = {"id": "Camera ID", "name": "Name", "gate": "Gate", "source": "Address"}


def camera_slug(text: str) -> str:
    """'Phone Cam 1' -> 'phone-cam-1': the form camera IDs must have."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", text.strip().lower()).strip("-_")
    return slug[:32].rstrip("-_")


def _readable_errors(errors) -> str:
    parts = []
    for e in errors:
        loc = [str(p) for p in e.get("loc", ()) if p not in ("body", "query", "path")]
        key = loc[-1] if loc else ""
        field = _FIELD_NAMES.get(key, key.replace("_", " ").capitalize() or "Request")
        msg = e.get("msg", "is not valid")
        if e.get("type") == "string_pattern_mismatch":
            msg = "has characters that are not allowed"
        parts.append(f"{field}: {msg}")
    return "; ".join(parts) or "The request is not valid."


def _clean_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
    return str(exc)


def _csv_safe(value) -> str:
    """Stop spreadsheet formula injection: cells starting with = + - @ are prefixed with '."""
    if isinstance(value, (list, dict)):
        value = json.dumps(value)
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text
