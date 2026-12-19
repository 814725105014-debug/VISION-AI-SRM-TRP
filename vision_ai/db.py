"""SQLite database: the local source of truth on the gate PC.

- WAL mode + `synchronous=NORMAL`: readers never block the writer, and a power cut loses at most
  the last transaction instead of corrupting the file.
- Numbered migrations in `MIGRATIONS`, recorded in `schema_migrations`. Each runs in a transaction.
- One connection guarded by a lock (the app writes from a handful of threads, never heavily).
"""
# pylint: disable=too-many-lines  # schema migrations and database operations are kept together.

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vision_ai.config import CameraConfig, Settings

STATUSES = ("accepted", "pending", "rejected", "confirmed", "corrected")
DIRECTIONS = ("IN", "OUT", "UNKNOWN")
ROLES = ("admin", "operator", "security")
# Registered-vehicle categories. "blocked" raises an alert at the gate; the rest are labels.
VEHICLE_CATEGORIES = ("staff", "student", "college_bus", "visitor", "service", "blocked")

MIGRATIONS: list[tuple[int, str, str]] = [
    (
        1,
        "legacy entries table (prototype)",
        """
        CREATE TABLE IF NOT EXISTS entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate TEXT NOT NULL,
            confidence REAL NOT NULL,
            reads INTEGER NOT NULL DEFAULT 1,
            valid INTEGER NOT NULL DEFAULT 0,
            camera TEXT NOT NULL DEFAULT '',
            image TEXT,
            ts REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_entries_ts ON entries(ts);
        CREATE INDEX IF NOT EXISTS idx_entries_plate ON entries(plate);
        """,
    ),
    (
        2,
        "events, reviews, settings, cameras, users, sessions, audit log",
        """
        CREATE TABLE events (
            id TEXT PRIMARY KEY,
            ts REAL NOT NULL,
            first_seen REAL NOT NULL,
            last_seen REAL NOT NULL,
            camera_id TEXT NOT NULL,
            track_id INTEGER NOT NULL DEFAULT 0,
            direction TEXT NOT NULL DEFAULT 'UNKNOWN' CHECK (direction IN ('IN','OUT','UNKNOWN')),
            direction_reason TEXT NOT NULL DEFAULT '',
            vehicle_type TEXT NOT NULL DEFAULT 'unknown',
            vehicle_confidence REAL NOT NULL DEFAULT 0,
            plate TEXT NOT NULL DEFAULT '',
            plate_raw TEXT NOT NULL DEFAULT '',
            plate_normalized TEXT NOT NULL DEFAULT '',
            plate_candidate TEXT NOT NULL DEFAULT '',
            ocr_confidence REAL NOT NULL DEFAULT 0,
            min_char_confidence REAL NOT NULL DEFAULT 0,
            char_confidences TEXT NOT NULL DEFAULT '[]',
            det_confidence REAL NOT NULL DEFAULT 0,
            reads INTEGER NOT NULL DEFAULT 0,
            agreement REAL NOT NULL DEFAULT 0,
            format_valid INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK (status IN
                ('accepted','pending','rejected','confirmed','corrected')),
            status_reason TEXT NOT NULL DEFAULT '',
            candidates TEXT NOT NULL DEFAULT '[]',
            model_version TEXT NOT NULL DEFAULT '',
            frame_image TEXT,
            plate_image TEXT,
            vehicle_image TEXT,
            track_boxes TEXT NOT NULL DEFAULT '[]',
            merged_tracks INTEGER NOT NULL DEFAULT 1,
            reviewed_by TEXT,
            reviewed_at REAL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE INDEX idx_events_ts ON events(ts);
        CREATE INDEX idx_events_plate ON events(plate);
        CREATE INDEX idx_events_status ON events(status);
        CREATE INDEX idx_events_camera_ts ON events(camera_id, ts);

        CREATE TABLE reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
            action TEXT NOT NULL CHECK (action IN ('confirm','correct','reject')),
            old_plate TEXT NOT NULL,
            new_plate TEXT NOT NULL,
            old_status TEXT NOT NULL,
            new_status TEXT NOT NULL,
            old_direction TEXT NOT NULL DEFAULT '',
            new_direction TEXT NOT NULL DEFAULT '',
            old_vehicle_type TEXT NOT NULL DEFAULT '',
            new_vehicle_type TEXT NOT NULL DEFAULT '',
            note TEXT NOT NULL DEFAULT '',
            username TEXT NOT NULL,
            ts REAL NOT NULL
        );
        CREATE INDEX idx_reviews_event ON reviews(event_id);

        CREATE TABLE settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at REAL NOT NULL,
            updated_by TEXT NOT NULL DEFAULT ''
        );

        CREATE TABLE cameras (
            id TEXT PRIMARY KEY,
            config TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );

        CREATE TABLE users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('admin','operator','security')),
            disabled INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            last_login REAL
        );

        CREATE TABLE sessions (
            token_hash TEXT PRIMARY KEY,
            username TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL,
            client TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX idx_sessions_expiry ON sessions(expires_at);

        CREATE TABLE audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            username TEXT NOT NULL,
            action TEXT NOT NULL,
            detail TEXT NOT NULL DEFAULT '{}',
            client TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX idx_audit_ts ON audit_log(ts);

        -- Carry over prototype entries so nothing logged before the upgrade is lost.
        INSERT INTO events (id, ts, first_seen, last_seen, camera_id, plate, plate_raw,
                            plate_normalized, plate_candidate, ocr_confidence, reads, format_valid,
                            status, status_reason, plate_image, created_at, updated_at)
        SELECT 'legacy-' || id, ts, ts, ts, 'legacy', plate, plate, plate, plate, confidence, reads,
               valid, CASE WHEN valid = 1 THEN 'accepted' ELSE 'pending' END,
               'imported from prototype log', NULL, ts, ts
        FROM entries;
        """,
    ),
    (
        3,
        "registered vehicles",
        """
        CREATE TABLE vehicles (
            plate TEXT PRIMARY KEY,
            owner TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            updated_by TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX idx_vehicles_category ON vehicles(category);
        """,
    ),
    (
        4,
        "plate reader trained on Indian plates",
        # Installations still on a global plate reader (the earlier defaults) move to the one
        # fine-tuned on Indian plates, and the old default agreement (0.60) moves to the new 0.70.
        # Values someone changed are kept.
        """
        UPDATE settings SET value = json_set(value, '$.ocr.ocr_model', 'cct-xs-in')
        WHERE key = 'app'
          AND json_extract(value, '$.ocr.ocr_model') IN ('cct-s-v2-global', 'cct-xs-v2-global');
        UPDATE settings SET value = json_set(value, '$.recognition.min_agreement', 0.7)
        WHERE key = 'app' AND json_extract(value, '$.recognition.min_agreement') = 0.6;
        """,
    ),
    (
        5,
        "test events kept apart",
        # Events from a recorded video or the demo picture are tests. Mark the ones already
        # recorded by such cameras, so they leave the real counts, log and reports; also those of
        # removed cameras the Test tab made ("Use as camera" names them video-...).
        """
        ALTER TABLE events ADD COLUMN test INTEGER NOT NULL DEFAULT 0;
        CREATE INDEX idx_events_test_ts ON events(test, ts);
        UPDATE events SET test = 1 WHERE camera_id IN (
          SELECT id FROM cameras WHERE lower(json_extract(config, '$.source')) = 'demo'
            OR (json_extract(config, '$.source') NOT LIKE '%://%' AND (
              lower(json_extract(config, '$.source')) LIKE '%.mp4'
              OR lower(json_extract(config, '$.source')) LIKE '%.avi'
              OR lower(json_extract(config, '$.source')) LIKE '%.mov'
              OR lower(json_extract(config, '$.source')) LIKE '%.mkv'
              OR lower(json_extract(config, '$.source')) LIKE '%.webm'
              OR lower(json_extract(config, '$.source')) LIKE '%.m4v')))
          OR (camera_id LIKE 'video-%' AND camera_id NOT IN (SELECT id FROM cameras));
        """,
    ),
    (
        6,
        "cloud upload progress",
        # Which events (and which version of each) were sent to the campus cloud. Deleting an
        # event locally removes its row; nothing here is needed for the gate to work offline.
        """
        CREATE TABLE cloud_sync (
            event_id TEXT PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
            sent_version REAL NOT NULL DEFAULT 0,
            state TEXT NOT NULL CHECK (state IN ('sent', 'retry', 'failed')),
            tries INTEGER NOT NULL DEFAULT 0,
            next_try REAL NOT NULL DEFAULT 0,
            error TEXT NOT NULL DEFAULT '',
            updated_at REAL NOT NULL
        );
        """,
    ),
    (
        7,
        "Firebase-authenticated Supabase metadata outbox",
        """
        CREATE TABLE firebase_sync (
            event_id TEXT PRIMARY KEY,
            local_updated_at REAL NOT NULL DEFAULT 0,
            last_attempt_at REAL,
            attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT NOT NULL DEFAULT '',
            remote_exists INTEGER NOT NULL DEFAULT 0,
            deleted INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX idx_firebase_sync_retry ON firebase_sync(last_attempt_at, local_updated_at);
        """,
    ),
    (
        8,
        "Firebase staff account roster",
        """
        ALTER TABLE users ADD COLUMN firebase_uid TEXT;
        ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0;
        CREATE UNIQUE INDEX idx_users_firebase_uid
            ON users(firebase_uid) WHERE firebase_uid IS NOT NULL;
        """,
    ),
    (
        9,
        "front or rear view of each vehicle",
        # "front" (vehicle coming towards the camera), "rear" (driving away) or empty.
        """
        ALTER TABLE events ADD COLUMN view TEXT NOT NULL DEFAULT '';
        """,
    ),
    (
        10,
        "safer defaults for gate accuracy",
        # v0.14.3 defaults: the motion gate and the vehicle detector are more sensitive (fewer
        # missed vehicles), and four reads out of five must agree before a plate auto-accepts.
        # Only values still at the old defaults move; values someone changed are kept.
        """
        UPDATE settings SET value = json_set(value, '$.recognition.min_agreement', 0.75)
        WHERE key = 'app' AND json_extract(value, '$.recognition.min_agreement') = 0.7;
        UPDATE settings SET value = json_set(value, '$.detection.motion_threshold', 0.0015)
        WHERE key = 'app' AND json_extract(value, '$.detection.motion_threshold') = 0.004;
        UPDATE settings SET value = json_set(value, '$.detection.vehicle_conf', 0.3)
        WHERE key = 'app' AND json_extract(value, '$.detection.vehicle_conf') = 0.35;
        UPDATE settings SET value = json_set(value, '$.tracking.high_thresh', 0.45)
        WHERE key = 'app' AND json_extract(value, '$.tracking.high_thresh') = 0.5;
        """,
    ),
]

SCHEMA_VERSION = MIGRATIONS[-1][0]

EVENT_FIELDS = [
    "id",
    "ts",
    "first_seen",
    "last_seen",
    "camera_id",
    "track_id",
    "direction",
    "direction_reason",
    "vehicle_type",
    "view",
    "vehicle_confidence",
    "plate",
    "plate_raw",
    "plate_normalized",
    "plate_candidate",
    "ocr_confidence",
    "min_char_confidence",
    "char_confidences",
    "det_confidence",
    "reads",
    "agreement",
    "format_valid",
    "status",
    "status_reason",
    "candidates",
    "model_version",
    "frame_image",
    "plate_image",
    "vehicle_image",
    "track_boxes",
    "merged_tracks",
    "reviewed_by",
    "reviewed_at",
    "created_at",
    "updated_at",
    "test",
]
_JSON_FIELDS = {"char_confidences", "candidates", "track_boxes"}


@dataclass
class EventQuery:
    plate: str = ""
    start: float | None = None
    end: float | None = None
    direction: str | None = None
    vehicle_type: str | None = None
    status: str | None = None
    camera_id: str | None = None
    limit: int = 100
    offset: int = 0
    # False: real events only; True: test (trial) events only; None: both (testing phase).
    test: bool | None = False


def _row_to_event(row: sqlite3.Row) -> dict:
    out = dict(row)
    for key in _JSON_FIELDS:
        if key in out and isinstance(out[key], str):
            try:
                out[key] = json.loads(out[key])
            except ValueError:
                out[key] = []
    if "format_valid" in out:
        out["format_valid"] = bool(out["format_valid"])
    return out


class Database:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(
            self.path, check_same_thread=False, timeout=10, isolation_level=None
        )
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            if self.path != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA busy_timeout=10000")
        self.migrate()

    # ---- infrastructure ---------------------------------------------------------------------
    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """One atomic transaction: everything inside commits together or not at all."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def query(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, tuple(args)).fetchall()

    def migrate(self) -> list[int]:
        applied: list[int] = []
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at REAL NOT NULL)"
            )
            done = {r[0] for r in self._db.execute("SELECT version FROM schema_migrations")}
            for version, name, sql in MIGRATIONS:
                if version in done:
                    continue
                self._db.execute("BEGIN IMMEDIATE")
                try:
                    for statement in _split_sql(sql):
                        self._db.execute(statement)
                    self._db.execute(
                        "INSERT INTO schema_migrations (version, name, applied_at) "
                        "VALUES (?, ?, ?)",
                        (version, name, time.time()),
                    )
                except BaseException:
                    self._db.execute("ROLLBACK")
                    raise
                self._db.execute("COMMIT")
                applied.append(version)
        return applied

    def schema_version(self) -> int:
        row = self.query("SELECT MAX(version) AS v FROM schema_migrations")
        return int(row[0]["v"] or 0)

    def health(self, *, full_check: bool = False) -> dict:
        with self._lock:
            page_size = self._db.execute("PRAGMA page_size").fetchone()[0]
            pages = self._db.execute("PRAGMA page_count").fetchone()[0]
            mode = self._db.execute("PRAGMA journal_mode").fetchone()[0]
            check = self._db.execute("PRAGMA quick_check").fetchone()[0] if full_check else None
        wal = Path(self.path + "-wal")
        return {
            "path": self.path,
            "schema_version": self.schema_version(),
            "journal_mode": mode,
            "size_bytes": page_size * pages,
            "wal_bytes": wal.stat().st_size if wal.exists() else 0,
            "integrity": check,
        }

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ---- settings ---------------------------------------------------------------------------
    def load_settings(self) -> Settings:
        rows = self.query("SELECT value FROM settings WHERE key = 'app'")
        if not rows:
            return Settings()
        try:
            return Settings.model_validate(json.loads(rows[0]["value"]))
        except ValueError:
            # A setting that no longer validates (e.g. after an upgrade) falls back to defaults
            # rather than stopping the gate.
            return Settings()

    def save_settings(self, settings: Settings, user: str = "") -> None:
        with self.tx() as db:
            db.execute(
                "INSERT INTO settings (key, value, updated_at, updated_by) VALUES ('app', ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, "
                "updated_at=excluded.updated_at,"
                " updated_by=excluded.updated_by",
                (settings.model_dump_json(), time.time(), user),
            )

    # ---- cameras ----------------------------------------------------------------------------
    def list_cameras(self) -> list[CameraConfig]:
        rows = self.query("SELECT config FROM cameras ORDER BY created_at, id")
        return [CameraConfig.model_validate_json(r["config"]) for r in rows]

    def get_camera(self, camera_id: str) -> CameraConfig | None:
        rows = self.query("SELECT config FROM cameras WHERE id = ?", (camera_id,))
        return CameraConfig.model_validate_json(rows[0]["config"]) if rows else None

    def save_camera(self, cam: CameraConfig) -> None:
        now = time.time()
        with self.tx() as db:
            db.execute(
                "INSERT INTO cameras (id, config, created_at, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET config=excluded.config, "
                "updated_at=excluded.updated_at",
                (cam.id, cam.model_dump_json(), now, now),
            )

    def delete_camera(self, camera_id: str) -> bool:
        with self.tx() as db:
            return db.execute("DELETE FROM cameras WHERE id = ?", (camera_id,)).rowcount > 0

    # ---- registered vehicles -----------------------------------------------------------------
    def list_vehicles(
        self, search: str = "", category: str | None = None, limit: int = 500, offset: int = 0
    ) -> tuple[list[dict], int]:
        where, args = [], []
        if search:
            where.append("(plate LIKE ? ESCAPE '\\' OR owner LIKE ? ESCAPE '\\')")
            like = "%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            args += [like, like]
        if category:
            where.append("category = ?")
            args.append(category)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total = int(self.query(f"SELECT COUNT(*) FROM vehicles{clause}", args)[0][0])
        rows = self.query(
            f"SELECT * FROM vehicles{clause} ORDER BY plate LIMIT ? OFFSET ?",
            [*args, limit, offset],
        )
        return [dict(r) for r in rows], total

    def get_vehicle(self, plate: str) -> dict | None:
        rows = self.query("SELECT * FROM vehicles WHERE plate = ?", (plate,))
        return dict(rows[0]) if rows else None

    def lookup_vehicles(self, plates: Iterable[str]) -> dict[str, dict]:
        """Registered vehicles for these (normalised) plates, keyed by plate."""
        wanted = sorted({p for p in plates if p})
        if not wanted:
            return {}
        marks = ",".join("?" * len(wanted))
        rows = self.query(f"SELECT * FROM vehicles WHERE plate IN ({marks})", wanted)
        return {r["plate"]: dict(r) for r in rows}

    def save_vehicles(self, vehicles: list[dict], user: str) -> dict:
        """Add or update vehicles in one transaction; returns {"added": n, "updated": n}."""
        now, added, updated = time.time(), 0, 0
        with self.tx() as db:
            for v in vehicles:
                if v["category"] not in VEHICLE_CATEGORIES:
                    raise ValueError(f"category must be one of {VEHICLE_CATEGORIES}")
                cur = db.execute(
                    "UPDATE vehicles SET owner = ?, category = ?, note = ?, updated_at = ?, "
                    "updated_by = ? WHERE plate = ?",
                    (v["owner"], v["category"], v["note"], now, user, v["plate"]),
                )
                if cur.rowcount:
                    updated += 1
                    continue
                db.execute(
                    "INSERT INTO vehicles (plate, owner, category, note, created_at, updated_at, "
                    "updated_by) VALUES (?,?,?,?,?,?,?)",
                    (v["plate"], v["owner"], v["category"], v["note"], now, now, user),
                )
                added += 1
        return {"added": added, "updated": updated}

    def delete_vehicle(self, plate: str) -> bool:
        with self.tx() as db:
            return db.execute("DELETE FROM vehicles WHERE plate = ?", (plate,)).rowcount > 0

    def vehicle_counts(self) -> dict[str, int]:
        rows = self.query("SELECT category, COUNT(*) AS n FROM vehicles GROUP BY category")
        return {r["category"]: int(r["n"]) for r in rows}

    # ---- users and sessions ------------------------------------------------------------------
    def get_user(self, username: str) -> dict | None:
        rows = self.query("SELECT * FROM users WHERE username = ?", (username,))
        return dict(rows[0]) if rows else None

    def list_users(self) -> list[dict]:
        return [
            dict(r)
            for r in self.query(
                "SELECT username, role, disabled, created_at, last_login, "
                "firebase_uid, email_verified "
                "FROM users "
                "ORDER BY username"
            )
        ]

    def count_users(self, role: str | None = None) -> int:
        args: tuple[str, ...]
        if role:
            sql, args = "SELECT COUNT(*) FROM users WHERE role = ? AND disabled = 0", (role,)
        else:
            sql, args = "SELECT COUNT(*) FROM users", ()
        return int(self.query(sql, args)[0][0])

    def upsert_user(
        self,
        username: str,
        password_hash: str | None,
        role: str,
        disabled: bool = False,
        *,
        firebase_uid: str | None = None,
        email_verified: bool | None = None,
    ) -> None:
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        with self.tx() as db:
            exists = db.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
            if exists:
                if password_hash:
                    db.execute(
                        "UPDATE users SET password_hash = ? WHERE username = ?",
                        (password_hash, username),
                    )
                    db.execute("DELETE FROM sessions WHERE username = ?", (username,))
                db.execute(
                    "UPDATE users SET role = ?, disabled = ?, "
                    "firebase_uid = COALESCE(?, firebase_uid), "
                    "email_verified = COALESCE(?, email_verified) WHERE username = ?",
                    (
                        role,
                        int(disabled),
                        firebase_uid,
                        None if email_verified is None else int(email_verified),
                        username,
                    ),
                )
                if disabled:
                    db.execute("DELETE FROM sessions WHERE username = ?", (username,))
            else:
                if not password_hash:
                    raise ValueError("a new user needs a password")
                db.execute(
                    "INSERT INTO users (username, password_hash, role, disabled, created_at, "
                    "firebase_uid, email_verified) VALUES (?,?,?,?,?,?,?)",
                    (
                        username,
                        password_hash,
                        role,
                        int(disabled),
                        time.time(),
                        firebase_uid,
                        int(bool(email_verified)),
                    ),
                )

    def delete_user(self, username: str) -> bool:
        with self.tx() as db:
            return db.execute("DELETE FROM users WHERE username = ?", (username,)).rowcount > 0

    def create_session(self, token_hash: str, username: str, ttl_s: float, client: str) -> None:
        now = time.time()
        with self.tx() as db:
            db.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
            db.execute(
                "INSERT INTO sessions (token_hash, username, created_at, expires_at, client) "
                "VALUES (?,?,?,?,?)",
                (token_hash, username, now, now + ttl_s, client),
            )
            db.execute("UPDATE users SET last_login = ? WHERE username = ?", (now, username))

    def session_user(self, token_hash: str) -> dict | None:
        rows = self.query(
            "SELECT u.username, u.role FROM sessions s JOIN users u ON u.username = s.username "
            "WHERE s.token_hash = ? AND s.expires_at > ? AND u.disabled = 0",
            (token_hash, time.time()),
        )
        return dict(rows[0]) if rows else None

    def delete_session(self, token_hash: str) -> None:
        with self.tx() as db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    # ---- audit ------------------------------------------------------------------------------
    def audit(
        self, username: str, action: str, detail: dict | None = None, client: str = ""
    ) -> None:
        with self.tx() as db:
            db.execute(
                "INSERT INTO audit_log (ts, username, action, detail, client) VALUES (?,?,?,?,?)",
                (time.time(), username, action, json.dumps(detail or {}, default=str), client),
            )

    def audit_entries(self, limit: int = 200) -> list[dict]:
        rows = self.query(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (max(1, min(limit, 5000)),)
        )
        out = []
        for r in rows:
            item = dict(r)
            with contextlib.suppress(ValueError):
                item["detail"] = json.loads(item["detail"])
            out.append(item)
        return out

    # ---- events -----------------------------------------------------------------------------
    def insert_event(self, event: dict) -> dict:
        now = time.time()
        row: dict[str, Any] = dict.fromkeys(EVENT_FIELDS)
        row.update({"merged_tracks": 1, "created_at": now, "updated_at": now})
        row.update({k: v for k, v in event.items() if k in row})
        row["id"] = row["id"] or uuid.uuid4().hex
        for key in _JSON_FIELDS:
            row[key] = json.dumps(row[key] if row[key] is not None else [])
        row["format_valid"] = int(bool(row["format_valid"]))
        if row["test"] is None:  # the pipeline says; otherwise ask the camera
            cam = self.get_camera(str(row["camera_id"]))
            row["test"] = cam.is_test if cam else False
        row["test"] = int(bool(row["test"]))
        if row["status"] not in STATUSES:
            raise ValueError(f"bad status {row['status']!r}")
        if row["direction"] not in DIRECTIONS:
            raise ValueError(f"bad direction {row['direction']!r}")
        cols = [k for k in EVENT_FIELDS if row[k] is not None]
        with self.tx() as db:
            db.execute(
                f"INSERT INTO events ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [row[c] for c in cols],
            )
        got = self.get_event(row["id"])
        assert got is not None
        return got

    def update_event(self, event_id: str, fields: dict) -> dict | None:
        allowed = {
            k: v for k, v in fields.items() if k in EVENT_FIELDS and k not in ("id", "created_at")
        }
        if not allowed:
            return self.get_event(event_id)
        for key in _JSON_FIELDS & allowed.keys():
            allowed[key] = json.dumps(allowed[key])
        if "format_valid" in allowed:
            allowed["format_valid"] = int(bool(allowed["format_valid"]))
        allowed["updated_at"] = time.time()
        sets = ", ".join(f"{k} = ?" for k in allowed)
        with self.tx() as db:
            db.execute(f"UPDATE events SET {sets} WHERE id = ?", [*allowed.values(), event_id])
        return self.get_event(event_id)

    def get_event(self, event_id: str) -> dict | None:
        rows = self.query("SELECT * FROM events WHERE id = ?", (event_id,))
        return _row_to_event(rows[0]) if rows else None

    def _where(self, q: EventQuery) -> tuple[str, list]:
        clauses: list[str] = []
        args: list[Any] = []
        if q.test is not None:
            clauses.append("test = ?")
            args.append(int(q.test))
        if q.plate:
            plate = "".join(ch for ch in q.plate.upper() if ch.isalnum())
            if plate:
                clauses.append("(plate LIKE ? OR plate_candidate LIKE ?)")
                args += [f"%{plate}%", f"%{plate}%"]
        if q.start is not None:
            clauses.append("ts >= ?")
            args.append(q.start)
        if q.end is not None:
            clauses.append("ts < ?")
            args.append(q.end)
        for col, val in (
            ("direction", q.direction),
            ("vehicle_type", q.vehicle_type),
            ("camera_id", q.camera_id),
        ):
            if val:
                clauses.append(f"{col} = ?")
                args.append(val)
        if q.status:
            statuses = [s for s in q.status.split(",") if s in STATUSES]
            if statuses:
                clauses.append(f"status IN ({','.join('?' * len(statuses))})")
                args += statuses
        return (" WHERE " + " AND ".join(clauses) if clauses else ""), args

    def list_events(self, q: EventQuery) -> list[dict]:
        where, args = self._where(q)
        limit = max(1, min(q.limit, 1000))
        rows = self.query(
            f"SELECT * FROM events{where} ORDER BY ts DESC, id DESC LIMIT ? OFFSET ?",
            [*args, limit, max(0, q.offset)],
        )
        return [_row_to_event(r) for r in rows]

    def count_events(self, q: EventQuery) -> int:
        where, args = self._where(q)
        return int(self.query(f"SELECT COUNT(*) FROM events{where}", args)[0][0])

    def iter_events(self, q: EventQuery, batch: int = 500) -> Iterator[dict]:
        """Every matching event, oldest first, in batches: used by CSV export (no row cap)."""
        where, args = self._where(q)
        last_ts, last_id = float("-inf"), ""
        while True:
            extra = " AND " if where else " WHERE "
            rows = self.query(
                f"SELECT * FROM events{where}{extra}(ts > ? OR (ts = ? AND id > ?)) "
                "ORDER BY ts, id LIMIT ?",
                [*args, last_ts, last_ts, last_id, batch],
            )
            if not rows:
                return
            for r in rows:
                yield _row_to_event(r)
            last_ts, last_id = rows[-1]["ts"], rows[-1]["id"]

    def recent_events(self, camera_ids: str | Sequence[str], since: float) -> list[dict]:
        """Events of these cameras seen since `since`, newest first."""
        ids = [camera_ids] if isinstance(camera_ids, str) else list(camera_ids)
        marks = ",".join("?" * len(ids))
        rows = self.query(
            f"SELECT * FROM events WHERE camera_id IN ({marks}) AND last_seen >= ? "
            "ORDER BY ts DESC",
            (*ids, since),
        )
        return [_row_to_event(r) for r in rows]

    def plate_history(self, plate: str, limit: int = 200) -> list[dict]:
        rows = self.query(
            "SELECT * FROM events WHERE plate = ? AND test = 0 ORDER BY ts DESC LIMIT ?",
            (plate, max(1, min(limit, 1000))),
        )
        return [_row_to_event(r) for r in rows]

    def delete_test_events(
        self, camera_id: str | None = None, older_than: float | None = None
    ) -> list[dict]:
        """Delete test events (all, one camera's, or those older than a time); returns them so
        their photos can be deleted too. Real events are never touched."""
        where = "WHERE test = 1"
        args: list[Any] = []
        if camera_id is not None:
            where += " AND camera_id = ?"
            args.append(camera_id)
        if older_than is not None:
            where += " AND ts < ?"
            args.append(older_than)
        rows = [_row_to_event(r) for r in self.query(f"SELECT * FROM events {where}", args)]
        with self.tx() as db:
            db.execute(f"DELETE FROM events {where}", args)
        return rows

    def delete_events(self, event_ids: Sequence[str]) -> list[dict]:
        """Delete these events; returns them so their photos can be deleted too."""
        removed = []
        for chunk in range(0, len(event_ids), 500):
            ids = list(event_ids[chunk : chunk + 500])
            marks = ",".join("?" * len(ids))
            removed += [
                _row_to_event(r)
                for r in self.query(f"SELECT * FROM events WHERE id IN ({marks})", ids)
            ]
            with self.tx() as db:
                db.execute(
                    "UPDATE firebase_sync SET deleted = 1 WHERE remote_exists = 1 "
                    f"AND event_id IN ({marks})",
                    ids,
                )
                db.execute(f"DELETE FROM events WHERE id IN ({marks})", ids)
        return removed

    def delete_event(self, event_id: str) -> dict | None:
        event = self.get_event(event_id)
        if event:
            with self.tx() as db:
                db.execute(
                    "UPDATE firebase_sync SET deleted = 1 WHERE event_id = ? AND remote_exists = 1",
                    (event_id,),
                )
                db.execute("DELETE FROM events WHERE id = ?", (event_id,))
        return event

    def pending_cloud_events(self, limit: int = 25, retry_after_s: float = 45.0) -> list[dict]:
        """Eligible reviewed events and remote-delete tombstones needing a metadata sync."""
        now = time.time()
        cap = max(1, min(int(limit), 100))
        retry_before = now - max(0.0, float(retry_after_s))
        rows = self.query(
            "SELECT e.id, e.ts, e.camera_id, e.direction, e.vehicle_type, e.plate, e.status, "
            "e.reviewed_at, e.updated_at, COALESCE(s.remote_exists, 0) AS remote_exists, "
            "COALESCE(s.last_attempt_at, 0) AS last_attempt_at "
            "FROM events e LEFT JOIN firebase_sync s ON s.event_id = e.id "
            "WHERE e.test = 0 AND ("
            "(e.status IN ('accepted','confirmed','corrected') AND "
            "e.updated_at > COALESCE(s.local_updated_at, 0)) OR "
            "(e.status = 'rejected' AND COALESCE(s.remote_exists, 0) = 1 AND "
            "e.updated_at > COALESCE(s.local_updated_at, 0))) "
            "AND COALESCE(s.last_attempt_at, 0) <= ? "
            "ORDER BY e.updated_at LIMIT ?",
            (retry_before, cap),
        )
        out = []
        for row in rows:
            item = dict(row)
            item["action"] = "delete" if item["status"] == "rejected" else "upsert"
            out.append(item)
        remaining = cap - len(out)
        if remaining:
            tombstones = self.query(
                "SELECT s.event_id AS id, 0.0 AS ts, '' AS camera_id, '' AS direction, "
                "'' AS vehicle_type, '' AS plate, 'rejected' AS status, NULL AS reviewed_at, "
                "0.0 AS updated_at, s.remote_exists, s.last_attempt_at, 'delete' AS action "
                "FROM firebase_sync s LEFT JOIN events e ON e.id = s.event_id "
                "WHERE e.id IS NULL AND s.deleted = 1 AND s.remote_exists = 1 "
                "AND COALESCE(s.last_attempt_at, 0) <= ? ORDER BY s.last_attempt_at LIMIT ?",
                (retry_before, remaining),
            )
            out.extend(dict(row) for row in tombstones)
        return out

    def count_pending_cloud_events(self) -> int:
        rows = self.query(
            "SELECT COUNT(*) FROM events e LEFT JOIN firebase_sync s ON s.event_id=e.id "
            "WHERE e.test=0 AND ((e.status IN ('accepted','confirmed','corrected') AND "
            "e.updated_at > COALESCE(s.local_updated_at,0)) OR "
            "(e.status='rejected' AND COALESCE(s.remote_exists,0)=1 AND "
            "e.updated_at > COALESCE(s.local_updated_at,0)))"
        )
        tombstones = self.query(
            "SELECT COUNT(*) FROM firebase_sync s LEFT JOIN events e ON e.id=s.event_id "
            "WHERE e.id IS NULL AND s.deleted=1 AND s.remote_exists=1"
        )
        return int(rows[0][0]) + int(tombstones[0][0])

    def note_cloud_attempt(self, event_id: str) -> None:
        with self.tx() as db:
            db.execute(
                "INSERT INTO firebase_sync(event_id,last_attempt_at,attempts) VALUES(?,?,1) "
                "ON CONFLICT(event_id) DO UPDATE SET last_attempt_at=excluded.last_attempt_at, "
                "attempts=firebase_sync.attempts+1,last_error=''",
                (event_id, time.time()),
            )

    def note_cloud_error(self, event_id: str, message: str) -> None:
        # Error text is bounded and Firebase tokens/credentials are never included by the client.
        with self.tx() as db:
            db.execute(
                "UPDATE firebase_sync SET last_error=? WHERE event_id=?",
                (str(message)[:160], event_id),
            )

    def mark_cloud_synced(
        self, event_id: str, local_updated_at: float, *, deleted: bool = False
    ) -> None:
        with self.tx() as db:
            db.execute(
                "INSERT INTO firebase_sync(event_id,local_updated_at,last_attempt_at,last_error,"
                "remote_exists,deleted) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(event_id) DO UPDATE SET local_updated_at=excluded.local_updated_at, "
                "last_attempt_at=excluded.last_attempt_at,last_error='', "
                "remote_exists=excluded.remote_exists,deleted=excluded.deleted",
                (
                    event_id,
                    float(local_updated_at),
                    time.time(),
                    "",
                    int(not deleted),
                    int(deleted),
                ),
            )

    # ---- reviews ----------------------------------------------------------------------------
    def add_review(self, review: dict) -> None:
        with self.tx() as db:
            db.execute(
                "INSERT INTO reviews (event_id, action, old_plate, new_plate, old_status, "
                "new_status,"
                " old_direction, new_direction, old_vehicle_type, new_vehicle_type, note, "
                "username, ts)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    review["event_id"],
                    review["action"],
                    review["old_plate"],
                    review["new_plate"],
                    review["old_status"],
                    review["new_status"],
                    review.get("old_direction", ""),
                    review.get("new_direction", ""),
                    review.get("old_vehicle_type", ""),
                    review.get("new_vehicle_type", ""),
                    review.get("note", ""),
                    review["username"],
                    time.time(),
                ),
            )

    def reviews_for(self, event_id: str) -> list[dict]:
        return [
            dict(r)
            for r in self.query("SELECT * FROM reviews WHERE event_id = ? ORDER BY id", (event_id,))
        ]

    # ---- analytics ----------------------------------------------------------------------------
    def _counted(self, include_test: bool) -> Callable[..., list[sqlite3.Row]]:
        """`query` for the analytics: real events only, or (testing phase) test events too."""
        if not include_test:
            return self.query
        return lambda sql, args=(): self.query(sql.replace("test = 0", "test IN (0, 1)"), args)

    def analytics(self, day_start: float, days: int = 7, include_test: bool = False) -> dict:
        query = self._counted(include_test)
        day_end = day_start + 86400
        today = query(
            "SELECT direction, COUNT(*) AS n FROM events "
            "WHERE test = 0 AND ts >= ? AND ts < ? "
            "AND status != 'rejected' GROUP BY direction",
            (day_start, day_end),
        )
        by_dir = {r["direction"]: r["n"] for r in today}
        unique = query(
            "SELECT COUNT(DISTINCT plate) FROM events "
            "WHERE test = 0 AND ts >= ? AND ts < ? AND plate != '' "
            "AND status IN ('accepted','confirmed','corrected')",
            (day_start, day_end),
        )[0][0]
        types = query(
            "SELECT vehicle_type, COUNT(*) AS n FROM events "
            "WHERE test = 0 AND ts >= ? AND ts < ? "
            "AND status != 'rejected' GROUP BY vehicle_type ORDER BY n DESC",
            (day_start, day_end),
        )
        statuses = query(
            "SELECT status, COUNT(*) AS n FROM events "
            "WHERE test = 0 AND ts >= ? AND ts < ? GROUP BY status",
            (day_start, day_end),
        )
        hourly_rows = query(
            "SELECT ts, direction FROM events "
            "WHERE test = 0 AND ts >= ? AND ts < ? AND status != 'rejected'",
            (day_start, day_end),
        )
        hourly = {"IN": [0] * 24, "OUT": [0] * 24, "UNKNOWN": [0] * 24}
        for r in hourly_rows:
            hourly[r["direction"]][time.localtime(r["ts"]).tm_hour] += 1
        daily = []
        for i in range(days - 1, -1, -1):
            start = _shift_days(day_start, -i)
            end = _shift_days(start, 1)
            rows = query(
                "SELECT direction, COUNT(*) AS n FROM events "
                "WHERE test = 0 AND ts >= ? AND ts < ? "
                "AND status != 'rejected' GROUP BY direction",
                (start, end),
            )
            counts = {r["direction"]: r["n"] for r in rows}
            daily.append(
                {
                    "date": time.strftime("%Y-%m-%d", time.localtime(start)),
                    "IN": counts.get("IN", 0),
                    "OUT": counts.get("OUT", 0),
                    "UNKNOWN": counts.get("UNKNOWN", 0),
                }
            )
        frequent = query(
            "SELECT plate, COUNT(*) AS n, MAX(ts) AS last FROM events "
            "WHERE test = 0 AND ts >= ? AND plate != '' "
            "AND status IN ('accepted','confirmed','corrected') "
            "GROUP BY plate ORDER BY n DESC LIMIT 10",
            (_shift_days(day_start, -(days - 1)),),
        )
        # yesterday up to the same time of day, so "vs yesterday" compares like with like
        now = min(time.time(), day_end)
        before = query(
            "SELECT direction, COUNT(*) AS n FROM events "
            "WHERE test = 0 AND ts >= ? AND ts < ? "
            "AND status != 'rejected' GROUP BY direction",
            (_shift_days(day_start, -1), _shift_days(day_start, -1) + (now - day_start)),
        )
        by_dir_before = {r["direction"]: r["n"] for r in before}
        cams = query(
            "SELECT camera_id, direction, COUNT(*) AS n FROM events "
            "WHERE test = 0 AND ts >= ? AND ts < ? "
            "AND status != 'rejected' GROUP BY camera_id, direction",
            (day_start, day_end),
        )
        by_camera: dict[str, dict[str, int]] = {}
        for r in cams:
            by_camera.setdefault(r["camera_id"], {"IN": 0, "OUT": 0, "UNKNOWN": 0})[
                r["direction"]
            ] = r["n"]
        return {
            "by_camera": by_camera,
            "entries_yesterday_by_now": by_dir_before.get("IN", 0),
            "exits_yesterday_by_now": by_dir_before.get("OUT", 0),
            "entries_today": by_dir.get("IN", 0),
            "exits_today": by_dir.get("OUT", 0),
            "unknown_today": by_dir.get("UNKNOWN", 0),
            "unique_today": unique,
            "on_campus_estimate": self.on_campus_estimate(day_start, include_test),
            "vehicle_types": {r["vehicle_type"]: r["n"] for r in types},
            "statuses": {r["status"]: r["n"] for r in statuses},
            "unverified_today": sum(r["n"] for r in statuses if r["status"] == "pending"),
            "hourly": hourly,
            "daily": daily,
            "frequent": [dict(r) for r in frequent],
        }

    def on_campus_estimate(self, since: float, include_test: bool = False) -> dict:
        """Plates whose latest trusted event since `since` is IN. Approximate by design: a missed
        or misread exit keeps a vehicle "on campus", and unread plates are not counted."""
        rows = self._counted(include_test)(
            "SELECT plate, direction FROM events e WHERE test = 0 AND ts >= ? AND plate != '' "
            "AND direction != 'UNKNOWN' "
            "AND status IN ('accepted','confirmed','corrected') "
            "AND ts = (SELECT MAX(ts) FROM events e2 "
            "WHERE e2.test = 0 AND e2.plate = e.plate AND e2.ts >= ? AND e2.direction != 'UNKNOWN' "
            "AND e2.status IN ('accepted','confirmed','corrected'))",
            (since, since),
        )
        inside = sorted({r["plate"] for r in rows if r["direction"] == "IN"})
        return {"count": len(inside), "plates": inside[:200], "approximate": True}


def _shift_days(ts: float, days: int) -> float:
    """Local-midnight arithmetic that survives DST changes."""
    t = time.localtime(ts)
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday + days, 0, 0, 0, 0, 0, -1))


def start_of_day(ts: float | None = None) -> float:
    t = time.localtime(time.time() if ts is None else ts)
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))


def _split_sql(script: str) -> list[str]:
    """Split a migration script on semicolons at line ends (no semicolons inside literals here)."""
    parts, buf = [], []
    for line in script.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or not stripped:
            continue
        buf.append(line)
        if stripped.endswith(";"):
            parts.append("\n".join(buf))
            buf = []
    if buf:
        parts.append("\n".join(buf))
    return parts
