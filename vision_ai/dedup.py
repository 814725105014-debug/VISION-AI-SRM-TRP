"""One vehicle, one passage: duplicate events are merged instead of recorded twice.

The same vehicle can produce two events in two ways:

- on one camera its track broke in two (occlusion, missed frames) - often the two pieces read the
  plate differently, or only one of them reads it at all;
- two cameras of the same gate saw it (a front and a rear camera on one lane, or two cameras
  covering a wide lane).

Same camera: same direction (or one piece never saw the crossing) and a plate within the edit
distance, inside the window. Other cameras of the same gate are stricter: the direction must be
the same, and two different plates that were each read with confidence are two vehicles.
Test cameras and real cameras are never merged with each other.

Camera threads finish vehicles independently, so the check and the insert are done under one
lock; otherwise two cameras could each miss the other's event and both insert.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from vision_ai.config import CameraConfig, Settings
from vision_ai.db import Database
from vision_ai.direction import ONE_SIDED_REASON
from vision_ai.voting import same_plate

STATUS_RANK = {"rejected": 0, "pending": 1, "accepted": 2, "confirmed": 3, "corrected": 3}
LOCK = threading.Lock()
# Fields taken from the better of two duplicate events.
_READING_FIELDS = (
    "plate",
    "plate_raw",
    "plate_normalized",
    "plate_candidate",
    "ocr_confidence",
    "min_char_confidence",
    "char_confidences",
    "det_confidence",
    "agreement",
    "format_valid",
    "status",
    "status_reason",
    "candidates",
)


def is_one_sided(event: dict) -> bool:
    """Recorded from one side of the line only: the crossing itself was not seen."""
    return event["direction"] == "UNKNOWN" and str(event.get("direction_reason", "")).startswith(
        ONE_SIDED_REASON
    )


def gate_cameras(db: Database, camera: CameraConfig) -> list[str]:
    """This camera and the other cameras of its gate, real or test like this one."""
    return [camera.id] + [
        o.id
        for o in db.list_cameras()
        if o.id != camera.id and o.gate == camera.gate and o.is_test == camera.is_test
    ]


def _touching(other: dict, event: dict, gap: float) -> bool:
    """The two events cover one continuous passage: their track times touch or overlap."""
    return (
        event["first_seen"] - gap <= other["last_seen"]
        and other["first_seen"] - gap <= event["last_seen"]
    )


def _is_duplicate(other: dict, event: dict, same_camera: bool, s: Settings) -> bool:
    if other["status"] in ("confirmed", "corrected"):  # a person already checked that one
        return False
    mine, theirs = event["plate_candidate"], other["plate_candidate"]
    same_direction = other["direction"] == event["direction"]
    if same_camera:
        if not same_direction and not (is_one_sided(other) or is_one_sided(event)):
            return False
        if not (mine and theirs):
            # Only one of the two pieces has a number: one track that broke in two. Merging them
            # is what stops a fast or partly hidden vehicle from being logged twice, once with its
            # plate and once as "no plate" (or twice with nothing).
            return _touching(other, event, s.events.merge_gap_s)
    else:
        if not same_direction or not mine or not theirs:
            return False  # another camera needs both numbers, and the same direction
        if other["status"] == "accepted" and event["status"] == "accepted" and mine != theirs:
            return False
    # One plate, two events: the same number, or numbers that differ only by the look-alike
    # characters the reader mixes up (B/8, O/0, S/5, ...).
    return same_plate(theirs, mine, s.recognition.max_edit_distance)


def merge_duplicate(
    db: Database,
    camera: CameraConfig,
    event: dict,
    s: Settings,
    publish: Callable[[dict], None] | None = None,
    public: Callable[[dict], dict] = dict,
) -> dict | None:
    """Fold `event` into an earlier event of the same vehicle and return the updated one, or
    None when it is a new vehicle. Call it holding LOCK, together with the insert."""
    window = s.events.dedup_window_s
    if window <= 0:
        return None
    others = db.recent_events(gate_cameras(db, camera), event["first_seen"] - window)
    # this camera's own events first: a broken track is the likelier explanation
    others.sort(key=lambda o: o["camera_id"] != camera.id)
    for other in others:
        same_camera = other["camera_id"] == camera.id
        if not _is_duplicate(other, event, same_camera, s):
            continue
        fields: dict = {
            "merged_tracks": other["merged_tracks"] + 1,
            "last_seen": max(other["last_seen"], event["last_seen"]),
        }
        if same_camera and is_one_sided(other) and not is_one_sided(event):
            # The other piece of this vehicle saw the actual crossing: its direction wins.
            fields |= {
                "direction": event["direction"],
                "direction_reason": event["direction_reason"],
                "ts": event["ts"],
            }
        better = (STATUS_RANK[event["status"]], event["ocr_confidence"]) > (
            STATUS_RANK[other["status"]],
            other["ocr_confidence"],
        )
        if better:
            for key in _READING_FIELDS:
                fields[key] = event[key]
            fields["reads"] = other["reads"] + event["reads"]
        updated = db.update_event(other["id"], fields)
        if updated and publish:
            publish({"type": "event_updated", "event": public(updated)})
        return updated
    return None
