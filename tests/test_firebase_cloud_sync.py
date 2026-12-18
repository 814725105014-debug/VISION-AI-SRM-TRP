"""Outbox behavior: only reviewed real metadata is queued; deletions propagate as tombstones."""
# pylint: disable=use-implicit-booleaness-not-comparison  # explicit empty-queue assertion.

from __future__ import annotations

import time

from vision_ai.db import Database


def add_event(db, **changes):
    now = time.time()
    fields = {
        "ts": now,
        "first_seen": now,
        "last_seen": now,
        "camera_id": "main-gate",
        "direction": "IN",
        "vehicle_type": "car",
        "plate": "TN45AB1234",
        "status": "accepted",
        "test": False,
    }
    fields.update(changes)
    return db.insert_event(fields)


def test_only_reviewed_real_events_are_queued_and_updates_requeue():
    db = Database(":memory:")
    accepted = add_event(db)
    add_event(db, status="pending")
    add_event(db, status="rejected")
    add_event(db, test=True)
    rows = db.pending_cloud_events()
    assert [r["id"] for r in rows] == [accepted["id"]]
    assert rows[0]["action"] == "upsert"

    db.note_cloud_attempt(accepted["id"])
    db.mark_cloud_synced(accepted["id"], accepted["updated_at"])
    assert db.pending_cloud_events() == []

    updated = db.update_event(accepted["id"], {"status": "corrected", "plate": "TN45AB1235"})
    rows = db.pending_cloud_events(retry_after_s=0)
    assert len(rows) == 1 and rows[0]["id"] == accepted["id"]
    assert rows[0]["updated_at"] == updated["updated_at"]


def test_rejected_or_deleted_synced_event_creates_remote_delete_work():
    db = Database(":memory:")
    e = add_event(db)
    db.mark_cloud_synced(e["id"], e["updated_at"])
    rejected = db.update_event(e["id"], {"status": "rejected", "plate": ""})
    rows = db.pending_cloud_events(retry_after_s=0)
    assert len(rows) == 1 and rows[0]["action"] == "delete"
    db.mark_cloud_synced(e["id"], rejected["updated_at"], deleted=True)
    assert db.pending_cloud_events(retry_after_s=0) == []

    e2 = add_event(db)
    db.mark_cloud_synced(e2["id"], e2["updated_at"])
    db.delete_event(e2["id"])
    rows = db.pending_cloud_events(retry_after_s=0)
    assert len(rows) == 1 and rows[0]["id"] == e2["id"] and rows[0]["action"] == "delete"
    db.mark_cloud_synced(e2["id"], 0, deleted=True)
    assert db.pending_cloud_events(retry_after_s=0) == []
