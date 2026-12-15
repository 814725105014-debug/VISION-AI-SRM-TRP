"""Testing phase: trial results are saved before they are cleared.

Each clear (by an administrator, or automatically after `testing.auto_clear_hours`) writes one
folder under `<data>/test-archive/<date_time>/`:

- `VISION-AI-test-results-<date_time>.xlsx`: Summary, Results (one row per vehicle) and
  Training sheets;
- `plates/<event id>.jpg`: the plate photo of every vehicle (small; vehicle and scene photos are
  not kept, they are what fills the disk);
- `training/labels.csv` + `training/images/`: plates a person confirmed or corrected, from live
  cameras (the phone included). These are the only labels fit for training a reader: unchecked
  machine readings are never training labels, and recorded videos (often downloaded) are left
  out;
- `archive.json`: what was saved, when, why and by whom.

Only then are the results and their photos deleted. Real results are deleted only when an
administrator asks for it explicitly during the testing phase (`include_real`).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

from vision_ai.db import Database, EventQuery
from vision_ai.plates import format_plate
from vision_ai.xlsx import write_xlsx

log = logging.getLogger("vision_ai.testdata")

ARCHIVE_DIR = "test-archive"
PHOTO_COLUMNS = ("frame_image", "plate_image", "vehicle_image")
VERIFIED = ("confirmed", "corrected")
ROLE = {"in": "Entry", "out": "Exit", "line": "Both ways"}
STATUS_TEXT = {
    "accepted": "Read and trusted automatically",
    "confirmed": "Confirmed by a person",
    "corrected": "Corrected by a person",
    "pending": "Waiting for review",
    "rejected": "No usable plate",
}


def archive_root(data_dir: str | Path) -> Path:
    return Path(data_dir) / ARCHIVE_DIR


def is_recorded_video(db: Database, event: dict) -> bool:
    """Result of a recorded video or the demo picture (not of a live camera such as a phone)."""
    cam = db.get_camera(event["camera_id"])
    if cam is not None:
        return cam.is_test
    return event["camera_id"].startswith("video-")


def _local(ts: float | None) -> dt.datetime | None:
    return dt.datetime.fromtimestamp(ts) if ts else None  # the gate's own clock


def _pct(value: Any) -> float | None:
    return round(float(value) * 100, 1) if value is not None else None


def _summary(events: list[dict], cams: dict, info: dict) -> list[list[Any]]:
    status = Counter(e["status"] for e in events)
    direction = Counter(e["direction"] for e in events)
    checked = status["confirmed"] + status["corrected"]
    rows: list[list[Any]] = [
        ["VISION AI: testing results", ""],
        ["Saved", _local(info["created"])],
        ["Why", info["why"]],
        ["First vehicle", _local(min(e["ts"] for e in events))],
        ["Last vehicle", _local(max(e["ts"] for e in events))],
        ["Vehicles", len(events)],
        ["Entries (IN)", direction["IN"]],
        ["Exits (OUT)", direction["OUT"]],
        ["Direction not known", direction["UNKNOWN"]],
    ]
    rows += [[text, status[key]] for key, text in STATUS_TEXT.items()]
    rows.append(
        [
            "Plate readings checked by a person that were right",
            f"{status['confirmed']} of {checked} ({status['confirmed'] / checked:.0%})"
            if checked
            else "none checked yet",
        ]
    )
    rows.append(["Training plates saved (checked by a person)", info["training"]])
    rows.append(
        [
            "Note",
            "Accuracy counts only readings a person reviewed (confirmed or corrected). "
            "Unchecked readings are not used for training.",
        ]
    )
    rows += [[], ["Camera", "Gate", "Role", "Kind", "Vehicles", "IN", "OUT", "Trusted plate"]]
    for cam_id, group in sorted(_by(events, "camera_id").items()):
        cam = cams.get(cam_id)
        rows.append(
            [
                cam.name if cam else cam_id,
                cam.gate if cam else "",
                ROLE.get(cam.mode, "") if cam else "",
                "Recorded video" if (cam.is_test if cam else True) else "Live camera",
                len(group),
                sum(e["direction"] == "IN" for e in group),
                sum(e["direction"] == "OUT" for e in group),
                sum(bool(e["plate"]) for e in group),
            ]
        )
    rows += [[], ["Vehicle type", "Vehicles"]]
    rows += [[t, n] for t, n in Counter(e["vehicle_type"] for e in events).most_common()]
    return rows


def _by(events: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for e in events:
        out.setdefault(e[key], []).append(e)
    return out


def _result_rows(events: list[dict], cams: dict, video: set[str]) -> list[list[Any]]:
    rows: list[list[Any]] = [
        [
            "Time",
            "Gate",
            "Camera",
            "Direction",
            "Plate (trusted)",
            "Plate read",
            "Result",
            "Checked by",
            "OCR confidence %",
            "Agreement %",
            "Readings",
            "Vehicle type",
            "Kind",
            "Plate photo",
            "Event ID",
        ]
    ]
    for e in events:
        cam = cams.get(e["camera_id"])
        rows.append(
            [
                _local(e["ts"]),
                cam.gate if cam else "",
                cam.name if cam else e["camera_id"],
                e["direction"],
                format_plate(e["plate"]),
                format_plate(e["plate_candidate"]),
                STATUS_TEXT.get(e["status"], e["status"]),
                e.get("reviewed_by") or "",
                _pct(e["ocr_confidence"]),
                _pct(e["agreement"]),
                e["reads"],
                e["vehicle_type"],
                "Recorded video" if e["id"] in video else "Live camera",
                f"plates/{e['id']}.jpg" if e.get("plate_image") else "",
                e["id"],
            ]
        )
    return rows


def archive_and_clear(
    db: Database,
    store,
    data_dir: str | Path,
    *,
    older_than: float | None = None,
    camera_id: str | None = None,
    include_real: bool = False,
    why: str = "",
    user: str = "",
) -> dict:
    """Save trial results (older than `older_than`, of one camera, or all) to a new archive
    folder, then delete them and their photos. Returns {events, archive, report, training}."""
    q = EventQuery(test=None if include_real else True, end=older_than, camera_id=camera_id)
    events = list(db.iter_events(q))
    if not events:
        return {"events": 0, "archive": None, "report": None, "training": 0}
    created = time.time()
    stamp = time.strftime("%Y-%m-%d_%H%M%S", time.localtime(created))
    folder = archive_root(data_dir) / stamp
    n = 1
    while folder.exists():
        n += 1
        folder = archive_root(data_dir) / f"{stamp}-{n}"
    (folder / "plates").mkdir(parents=True)
    cams = {c.id: c for c in db.list_cameras()}
    video = {e["id"] for e in events if is_recorded_video(db, e)}

    training: list[dict] = []
    for e in events:
        src = store.resolve(e.get("plate_image"))
        if not src:
            continue
        shutil.copyfile(src, folder / "plates" / f"{e['id']}.jpg")
        if e["status"] in VERIFIED and e["plate"] and e["id"] not in video:
            img_dir = folder / "training" / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, img_dir / f"{e['id']}.jpg")
            training.append(
                {
                    "filename": f"images/{e['id']}.jpg",
                    "plate": e["plate"],
                    "ocr_read": e["plate_raw"],
                    "status": e["status"],
                    "verified_by": e.get("reviewed_by") or "",
                    "camera": e["camera_id"],
                    "ts": e["ts"],
                    "event_id": e["id"],
                }
            )
    if training:
        with (folder / "training" / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(training[0]))
            w.writeheader()
            w.writerows(training)

    reason = why or ("Cleared by " + user if user else "Cleared")
    info = {"created": created, "why": reason, "training": len(training)}
    report = folder / f"VISION-AI-test-results-{folder.name}.xlsx"
    write_xlsx(
        report,
        [
            ("Summary", _summary(events, cams, info)),
            ("Results", _result_rows(events, cams, video)),
            (
                "Training",
                [["Image", "Plate", "Machine read", "Result", "Checked by"]]
                + [
                    [t["filename"], t["plate"], t["ocr_read"], t["status"], t["verified_by"]]
                    for t in training
                ],
            ),
        ],
    )
    manifest = {
        "created": created,
        "why": reason,
        "user": user,
        "events": len(events),
        "include_real": include_real,
        "first_ts": min(e["ts"] for e in events),
        "last_ts": max(e["ts"] for e in events),
        "training": len(training),
        "report": report.name,
    }
    (folder / "archive.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # saved: now clear
    for removed in db.delete_events([e["id"] for e in events]):
        for col in PHOTO_COLUMNS:
            store.delete(removed.get(col))
    log.info("Saved %d trial results to %s and cleared them (%s)", len(events), folder, reason)
    return {
        "events": len(events),
        "archive": folder.name,
        "report": report.name,
        "training": len(training),
    }


def clear(
    db: Database,
    store,
    data_dir: str | Path,
    username: str,
    *,
    camera=None,
    include_real: bool = False,
) -> dict:
    """What the dashboard's clear buttons do: save to Excel, then clear (see archive_and_clear).
    With `camera`, only that camera's results, and only if it is a recorded video."""
    if camera is not None and not camera.is_test:
        return {"events": 0, "archive": None, "report": None, "training": 0}
    if camera is not None:
        why = f"Test camera {camera.name} removed by {username}"
    else:
        why = f"Cleared by {username}" + (" (real results included)" if include_real else "")
    return archive_and_clear(
        db,
        store,
        data_dir,
        camera_id=camera.id if camera is not None else None,
        include_real=include_real,
        why=why,
        user=username,
    )


def list_archives(data_dir: str | Path) -> list[dict]:
    """Saved test archives, newest first."""
    root = archive_root(data_dir)
    out = []
    for folder in sorted(root.glob("*"), reverse=True) if root.is_dir() else []:
        try:
            meta = json.loads((folder / "archive.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        out.append({"name": folder.name, **meta, "bytes": size})
    return out


def report_path(data_dir: str | Path, name: str) -> Path | None:
    """The Excel report of archive `name`, or None (names are checked, never trusted as paths)."""
    for item in list_archives(data_dir):
        if item["name"] == name:
            path = archive_root(data_dir) / name / item["report"]
            return path if path.is_file() else None
    return None
