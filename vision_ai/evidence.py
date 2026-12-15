"""Evidence images on disk, and the retention job that deletes them.

Files live under `<data>/evidence/YYYY/MM/DD/<event_id>_<kind>.jpg`. The database stores the path
relative to the evidence root; the web server only ever looks images up *by event id and kind*,
and every path is resolved and checked to be inside the root before it is read or deleted.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
import time
from pathlib import Path

from vision_ai import testdata
from vision_ai.db import Database

log = logging.getLogger("vision_ai.evidence")
KINDS = ("frame", "plate", "vehicle")
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class EvidenceStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, event_id: str, kind: str, jpeg: bytes | None, ts: float) -> str | None:
        if not jpeg or kind not in KINDS or not _ID.match(event_id):
            return None
        day = time.strftime("%Y/%m/%d", time.localtime(ts))
        rel = f"{day}/{event_id}_{kind}.jpg"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(jpeg)
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written image
        return rel

    def resolve(self, rel: str | None) -> Path | None:
        """Absolute path for a stored relative path, or None if missing or outside the root."""
        if not rel:
            return None
        path = (self.root / rel).resolve()
        if self.root not in path.parents or not path.is_file():
            return None
        return path

    def delete(self, rel: str | None) -> bool:
        path = self.resolve(rel)
        if path is None:
            return False
        try:
            path.unlink()
            return True
        except OSError:
            return False

    def usage_bytes(self) -> int:
        total = 0
        for dirpath, _, files in os.walk(self.root):
            for f in files:
                with contextlib.suppress(OSError):
                    total += os.path.getsize(os.path.join(dirpath, f))
        return total


TEST_KEEP_S = 24 * 3600.0  # test events (recorded videos, demo picture) are kept one day at most


def delete_test_events(
    db: Database,
    store: EvidenceStore,
    *,
    camera_id: str | None = None,
    older_than: float | None = None,
) -> int:
    """Delete test events and their photos. Real events are never touched."""
    removed = db.delete_test_events(camera_id, older_than)
    for e in removed:
        for col in ("frame_image", "plate_image", "vehicle_image"):
            store.delete(e.get(col))
    return len(removed)


def apply_retention(
    db: Database,
    store: EvidenceStore,
    *,
    image_days: int,
    event_days: int,
    max_bytes: float,
    test_keep_s: float | None = TEST_KEEP_S,
) -> dict:
    """Delete images older than `image_days`, events older than `event_days`, and the oldest
    images while the evidence folder is above `max_bytes`. Returns counts for the log.
    Test events older than `test_keep_s` are deleted too; None leaves them to the test archive
    (`testdata.archive_and_clear`), which saves them to Excel first."""
    now = time.time()
    removed_images = removed_events = 0
    removed_tests = (
        delete_test_events(db, store, older_than=now - test_keep_s) if test_keep_s else 0
    )
    img_cutoff = now - image_days * 86400
    rows = db.query(
        "SELECT id, frame_image, plate_image, vehicle_image FROM events WHERE ts < ? AND "
        "(frame_image IS NOT NULL OR plate_image IS NOT NULL OR vehicle_image IS NOT NULL)",
        (img_cutoff,),
    )
    for r in rows:
        for col in ("frame_image", "plate_image", "vehicle_image"):
            removed_images += store.delete(r[col])
        db.update_event(r["id"], {"frame_image": None, "plate_image": None, "vehicle_image": None})

    ev_cutoff = now - event_days * 86400
    old = db.query(
        "SELECT id, frame_image, plate_image, vehicle_image FROM events WHERE ts < ?", (ev_cutoff,)
    )
    for r in old:
        for col in ("frame_image", "plate_image", "vehicle_image"):
            removed_images += store.delete(r[col])
        db.delete_event(r["id"])
        removed_events += 1

    usage = store.usage_bytes()
    if usage > max_bytes:
        freed, usage = _shrink_to(db, store, usage, max_bytes * 0.9)
        removed_images += freed
    orphans = sweep_orphans(db, store)
    if removed_images or removed_events or orphans or removed_tests:
        log.info(
            "Retention removed %d images, %d events, %d test events and %d orphan files",
            removed_images,
            removed_events,
            removed_tests,
            orphans,
        )
    return {
        "images": removed_images,
        "events": removed_events,
        "test_events": removed_tests,
        "orphans": orphans,
        "usage_bytes": usage,
    }


def _shrink_to(db: Database, store: EvidenceStore, usage: int, target: float) -> tuple[int, int]:
    """Delete the oldest images, batch by batch, until the folder is under `target` bytes."""
    removed = 0
    while usage > target:
        rows = db.query(
            "SELECT id, frame_image, plate_image, vehicle_image FROM events "
            "WHERE frame_image IS NOT NULL "
            "OR plate_image IS NOT NULL OR vehicle_image IS NOT NULL ORDER BY ts LIMIT 500"
        )
        if not rows:
            break
        for r in rows:
            if usage <= target:
                break
            for col in ("frame_image", "vehicle_image", "plate_image"):
                path = store.resolve(r[col])
                if path:
                    size = path.stat().st_size
                    if store.delete(r[col]):
                        usage -= size
                        removed += 1
            db.update_event(
                r["id"], {"frame_image": None, "plate_image": None, "vehicle_image": None}
            )
    return removed, usage


def sweep_orphans(db: Database, store: EvidenceStore, min_age_s: float = 3600.0) -> int:
    """Delete image files that no event refers to (e.g. written just before a crash, before the
    event row was saved). Files younger than `min_age_s` are left alone: their event may still
    be on its way to the database."""
    cutoff = time.time() - min_age_s
    referenced = {
        v
        for r in db.query("SELECT frame_image, plate_image, vehicle_image FROM events")
        for v in (r["frame_image"], r["plate_image"], r["vehicle_image"])
        if v
    }
    removed = 0
    for path in list(store.root.rglob("*")):
        if path.suffix not in (".jpg", ".tmp") or not path.is_file():
            continue
        rel = path.relative_to(store.root).as_posix()
        with contextlib.suppress(OSError):
            if rel not in referenced and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
    return removed


class RetentionWorker:
    """Runs `apply_retention` every `interval_s` on a background thread."""

    def __init__(
        self,
        db: Database,
        store: EvidenceStore,
        settings_getter,
        interval_s: float = 3600.0,
        data_dir: str | Path | None = None,
    ) -> None:
        self.db, self.store, self.get_settings, self.interval_s = (
            db,
            store,
            settings_getter,
            interval_s,
        )
        self.data_dir = data_dir  # with it, trial results are saved to Excel before clearing
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_result: dict = {}
        self.last_run = 0.0

    def run_once(self) -> dict:
        settings = self.get_settings()
        s, t = settings.storage, settings.testing
        archived: dict = {}
        if self.data_dir is not None and t.auto_clear_hours > 0:
            archived = testdata.archive_and_clear(
                self.db,
                self.store,
                self.data_dir,
                older_than=time.time() - t.auto_clear_hours * 3600,
                why=f"Cleared automatically after {t.auto_clear_hours:g} hours",
            )
        self.last_result = apply_retention(
            self.db,
            self.store,
            image_days=s.retention_days_images,
            event_days=s.retention_days_events,
            max_bytes=s.max_storage_gb * 1024**3,
            test_keep_s=None if self.data_dir is not None else TEST_KEEP_S,
        )
        if archived.get("events"):
            self.last_result["test_events"] = archived["events"]
            self.last_result["test_archive"] = archived["archive"]
        self.last_run = time.time()
        return self.last_result

    def _loop(self) -> None:
        while not self._stop.wait(5.0 if not self.last_run else self.interval_s):
            try:
                self.run_once()
            except Exception:  # noqa: PERF203  # pylint: disable=broad-exception-caught  # never stop the gate
                log.exception("retention run failed")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="retention", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
