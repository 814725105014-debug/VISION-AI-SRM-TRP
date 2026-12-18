"""Database: migrations (fresh and from the prototype), WAL, settings, cameras, queries, export,
analytics, evidence storage and retention."""
# pylint: disable=redefined-outer-name,import-outside-toplevel,invalid-name,line-too-long  # pytest fixtures, scene names

from __future__ import annotations

import json
import os
import sqlite3
import time

from vision_ai.config import CameraConfig, Settings
from vision_ai.db import SCHEMA_VERSION, Database, EventQuery, start_of_day
from vision_ai.evaluation import export_verified
from vision_ai.evidence import EvidenceStore, apply_retention, sweep_orphans
from vision_ai.store import EntryStore


def ev(**kw) -> dict:
    base = {
        "ts": time.time(),
        "first_seen": time.time(),
        "last_seen": time.time(),
        "camera_id": "gate",
        "direction": "IN",
        "status": "accepted",
        "plate": "TN45AB1234",
        "plate_candidate": "TN45AB1234",
        "vehicle_type": "car",
        "ocr_confidence": 0.9,
    }
    base.update(kw)
    return base


def test_fresh_database_is_migrated_and_uses_wal(tmp_path):
    db = Database(tmp_path / "v.db")
    h = db.health(full_check=True)
    assert (
        h["schema_version"] == SCHEMA_VERSION
        and h["journal_mode"] == "wal"
        and h["integrity"] == "ok"
    )
    assert not db.migrate()  # idempotent


def test_prototype_database_is_upgraded_without_losing_entries(tmp_path):
    path = tmp_path / "old.db"
    old = EntryStore(path)
    old.add("TN45AB1234", 0.93, valid=True, image="a.jpg", ts=1000.0)
    old.add("ZZ99", 0.5, valid=False, ts=2000.0)
    old.close()
    db = Database(path)
    rows = {e["plate_candidate"]: e for e in db.list_events(EventQuery())}
    assert rows["TN45AB1234"]["status"] == "accepted" and rows["ZZ99"]["status"] == "pending"
    assert rows["TN45AB1234"]["status_reason"] == "imported from prototype log"


def test_failed_migration_rolls_back(tmp_path, monkeypatch):
    import vision_ai.db as dbmod

    monkeypatch.setattr(
        dbmod, "MIGRATIONS", [*dbmod.MIGRATIONS, (99, "broken", "CREATE TABLE x (a);\nNOT SQL;")]
    )
    try:
        Database(tmp_path / "v.db")
    except sqlite3.Error:
        pass
    con = sqlite3.connect(tmp_path / "v.db")
    assert con.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == SCHEMA_VERSION
    assert not con.execute("SELECT name FROM sqlite_master WHERE name='x'").fetchall()


def test_settings_and_cameras_persist(tmp_path):
    db = Database(tmp_path / "v.db")
    s = Settings()
    s.recognition.accept_conf = 0.91
    db.save_settings(s, "admin")
    db.save_camera(
        CameraConfig(
            id="gate",
            name="Gate",
            source="demo",
            mode="line",
            region=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
        )
    )
    db.close()
    db2 = Database(tmp_path / "v.db")
    assert db2.load_settings().recognition.accept_conf == 0.91
    camera = db2.get_camera("gate")
    assert camera.mode == "line"
    assert camera.region == [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]


def test_old_camera_json_without_region_loads_with_empty_region(tmp_path):
    db = Database(tmp_path / "old-camera.db")
    db.save_camera(
        CameraConfig(
            id="old-gate", name="Old gate", source="demo", mode="line"
        )
    )
    config = json.loads(db.query("SELECT config FROM cameras WHERE id = ?", ("old-gate",))[0]["config"])
    config.pop("region")  # simulate a camera row saved before region support existed
    with db.tx() as conn:
        conn.execute(
            "UPDATE cameras SET config = ? WHERE id = ?",
            (json.dumps(config), "old-gate"),
        )
    assert db.get_camera("old-gate").region == []
    db.close()


def test_event_filters():
    db = Database()
    db.insert_event(ev(plate="TN45AB1234", direction="IN", vehicle_type="car", ts=100))
    db.insert_event(
        ev(
            plate="",
            plate_candidate="KA01MN4321",
            direction="OUT",
            status="pending",
            vehicle_type="bus",
            ts=200,
        )
    )
    db.insert_event(ev(plate="TN01G1234", plate_candidate="TN01G1234", direction="UNKNOWN", ts=300))
    assert [e["plate_candidate"] for e in db.list_events(EventQuery(plate="tn 45"))] == [
        "TN45AB1234"
    ]
    assert [e["plate_candidate"] for e in db.list_events(EventQuery(plate="KA01"))] == [
        "KA01MN4321"
    ]
    assert db.count_events(EventQuery(direction="OUT")) == 1
    assert db.count_events(EventQuery(vehicle_type="bus")) == 1
    assert db.count_events(EventQuery(status="pending,rejected")) == 1
    assert db.count_events(EventQuery(start=150, end=350)) == 2


def test_export_iterates_beyond_1000_rows():
    db = Database()
    with db.tx() as con:
        for i in range(2500):
            con.execute(
                "INSERT INTO events (id, ts, first_seen, last_seen, camera_id, status, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, 'gate', 'accepted', 0, 0)",
                (f"e{i:05d}", 1000 + i // 3, 0, 0),
            )
    ids = [e["id"] for e in db.iter_events(EventQuery(), batch=400)]
    assert len(ids) == 2500 and len(set(ids)) == 2500


def test_analytics_and_on_campus_estimate():
    db = Database()
    now = time.time()
    db.insert_event(ev(plate="TN45AB1234", direction="IN", ts=now - 30))
    db.insert_event(ev(plate="KA01MN4321", direction="IN", ts=now - 20, vehicle_type="bus"))
    db.insert_event(ev(plate="KA01MN4321", direction="OUT", ts=now - 10, vehicle_type="bus"))
    db.insert_event(ev(plate="", plate_candidate="X", direction="IN", status="pending", ts=now - 5))
    db.insert_event(
        ev(plate="", plate_candidate="Y", direction="IN", status="rejected", ts=now - 4)
    )
    a = db.analytics(start_of_day(), days=7)
    assert a["entries_today"] == 3 and a["exits_today"] == 1  # rejected not counted
    assert a["on_campus_estimate"] == {"count": 1, "plates": ["TN45AB1234"], "approximate": True}
    assert a["vehicle_types"]["bus"] == 2 and a["unverified_today"] == 1
    assert len(a["daily"]) == 7 and sum(a["hourly"]["IN"]) == 3


def test_evidence_paths_cannot_escape(tmp_path):
    store = EvidenceStore(tmp_path / "evidence")
    rel = store.save("abc123", "plate", b"jpeg", time.time())
    assert store.resolve(rel) is not None
    assert store.resolve("../../../windows/win.ini") is None
    assert store.save("../evil", "plate", b"x", time.time()) is None
    assert store.save("abc", "../../x", b"x", time.time()) is None


def test_retention_removes_old_images_then_old_events(tmp_path):
    db = Database()
    store = EvidenceStore(tmp_path / "evidence")
    old_ts = time.time() - 40 * 86400
    e = db.insert_event(ev(ts=old_ts))
    rel = store.save(e["id"], "frame", b"x" * 100, old_ts)
    db.update_event(e["id"], {"frame_image": rel})
    fresh = db.insert_event(ev())
    r = apply_retention(db, store, image_days=30, event_days=365, max_bytes=1e9)
    assert r["images"] == 1 and db.get_event(e["id"])["frame_image"] is None
    assert not os.path.exists(tmp_path / "evidence" / rel)
    apply_retention(db, store, image_days=30, event_days=30, max_bytes=1e9)
    assert db.get_event(e["id"]) is None and db.get_event(fresh["id"]) is not None


def test_export_verified_only_human_checked(tmp_path):
    db = Database()
    store = EvidenceStore(tmp_path / "evidence")
    for status, plate in (
        ("confirmed", "TN45AB1234"),
        ("corrected", "TN01G1234"),
        ("accepted", "KA01MN4321"),
        ("pending", ""),
    ):
        e = db.insert_event(ev(status=status, plate=plate))
        db.update_event(e["id"], {"plate_image": store.save(e["id"], "plate", b"img", time.time())})
    out = tmp_path / "export"
    assert export_verified(db, tmp_path / "evidence", out) == 2
    text = (out / "labels.csv").read_text()
    assert "TN45AB1234" in text and "TN01G1234" in text and "KA01MN4321" not in text
    assert export_verified(db, tmp_path / "evidence", tmp_path / "e2", include_auto=True) == 3


def test_storage_cap_keeps_deleting_past_one_batch(tmp_path):
    db = Database()
    store = EvidenceStore(tmp_path / "evidence")
    base = time.time() - 3600
    for i in range(1200):  # more than one 500-event batch over the cap
        e = db.insert_event(ev(ts=base + i))
        db.update_event(e["id"], {"frame_image": store.save(e["id"], "frame", b"x" * 100, base)})
    r = apply_retention(db, store, image_days=30, event_days=365, max_bytes=10_000)
    assert r["usage_bytes"] <= 9_000 and r["images"] > 1000
    left = db.query("SELECT COUNT(*) AS n FROM events WHERE frame_image IS NOT NULL")[0]["n"]
    assert left <= 90  # the newest images are the ones kept


def test_orphan_images_without_an_event_are_swept(tmp_path):
    db = Database()
    store = EvidenceStore(tmp_path / "evidence")
    kept = db.insert_event(ev())
    db.update_event(kept["id"], {"frame_image": store.save(kept["id"], "frame", b"k", time.time())})
    orphan = store.root / store.save("deadbeef", "frame", b"o", time.time())  # crash before insert
    fresh = store.root / store.save("cafe", "plate", b"f", time.time())
    old = time.time() - 2 * 3600
    os.utime(orphan, (old, old))
    assert sweep_orphans(db, store) == 1
    assert not orphan.exists() and fresh.exists()  # recent files are left for their event
    assert store.resolve(db.get_event(kept["id"])["frame_image"]) is not None
