"""Measuring accuracy on labelled gate data. Nothing here invents numbers: every metric is computed
from your labels and the system's output, and reports say how many samples they are based on.

Plate-level (`evaluate plates`): labelled still images ->
    detection precision / recall / F1 (IoU >= 0.5), exact plate accuracy, character error rate,
    per-stage latency.
Event-level (`evaluate events`): a list of real passages written down by a person watching the
gate (or a clip) -> missed vehicle rate, duplicate event rate, false event rate, wrong plate rate,
exact plate accuracy, CER, direction accuracy, and how often an *auto-accepted* plate was wrong.

Label formats (CSV, header row required):
    plates: filename,plate[,x1,y1,x2,y2]       one row per plate; box in pixels (optional)
    events: ts,plate,direction                 ts = seconds into the clip (replay) or epoch time;
                                               plate may be empty if unreadable even for a person;
                                               direction IN / OUT / UNKNOWN (or empty)
"""
# pylint: disable=import-outside-toplevel  # heavy/optional modules load only when needed

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from vision_ai.plates import correct_indian, normalize
from vision_ai.tracker import iou
from vision_ai.voting import levenshtein, similar

TRUSTED = ("accepted", "confirmed", "corrected")


def cer(truth: str, pred: str) -> float:
    """Character error rate: edit distance divided by the length of the true plate."""
    truth, pred = normalize(truth), normalize(pred)
    if not truth:
        return 0.0 if not pred else 1.0
    return levenshtein(truth, pred) / len(truth)


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


# ---- plate-level --------------------------------------------------------------------------------
def evaluate_plates(  # noqa: PLR0915
    rows: list[dict], images_dir: Path, plate_detector, reader, *, iou_thresh: float = 0.5
) -> dict:
    by_file: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_file[r["filename"]].append(r)
    tp = fp = fn = 0
    exact = total_text = 0
    cer_sum = 0.0
    det_ms: list[float] = []
    ocr_ms: list[float] = []
    failures: list[dict] = []
    has_boxes = all(r.get("x1") not in (None, "") for r in rows)
    for fname, labels in by_file.items():
        img = cv2.imread(str(images_dir / fname))
        if img is None:
            failures.append({"file": fname, "error": "cannot read image"})
            fn += len(labels)
            continue
        t0 = time.perf_counter()
        dets = plate_detector.predict(img)
        det_ms.append((time.perf_counter() - t0) * 1000)
        reads = []
        for d in dets:
            t0 = time.perf_counter()
            x1, y1, x2, y2 = d.box
            r = reader.read(img[y1:y2, x1:x2], det_conf=d.confidence)
            ocr_ms.append((time.perf_counter() - t0) * 1000)
            reads.append((d, r))
        used: set[int] = set()
        for lab in labels:
            truth = correct_indian(normalize(lab["plate"]))
            match = None
            if has_boxes:
                gt = tuple(float(lab[k]) for k in ("x1", "y1", "x2", "y2"))
                best = max(
                    ((iou(gt, d.box), i) for i, (d, _) in enumerate(reads) if i not in used),
                    default=(0.0, -1),
                )
                if best[0] >= iou_thresh:
                    match = best[1]
            else:
                # No boxes: pair each label with the most similar unused reading.
                cands = [
                    (cer(truth, r.corrected) if r else 1.0, i)
                    for i, (_, r) in enumerate(reads)
                    if i not in used
                ]
                if cands:
                    match = min(cands)[1]
            if match is None:
                fn += 1
                total_text += 1
                cer_sum += 1.0
                failures.append(
                    {"file": fname, "truth": truth, "pred": None, "reason": "plate not detected"}
                )
                continue
            used.add(match)
            tp += 1
            pred = reads[match][1].corrected if reads[match][1] else ""
            total_text += 1
            c = cer(truth, pred)
            cer_sum += c
            if pred == truth:
                exact += 1
            else:
                failures.append({"file": fname, "truth": truth, "pred": pred, "cer": round(c, 3)})
        fp += len(reads) - len(used) if has_boxes else 0
    precision = _ratio(tp, tp + fp) if has_boxes else None
    recall = _ratio(tp, tp + fn)
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    return {
        "images": len(by_file),
        "labelled_plates": len(rows),
        "detection": {
            "true_positives": tp,
            "false_positives": fp if has_boxes else None,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "note": None
            if has_boxes
            else "labels have no boxes: precision/F1 need boxes, recall is approximate",
        },
        "ocr": {
            "plates_scored": total_text,
            "exact_plate_accuracy": _ratio(exact, total_text),
            "character_error_rate": round(cer_sum / total_text, 4) if total_text else None,
        },
        "latency_ms": {
            "plate_detection_mean": round(sum(det_ms) / len(det_ms), 1) if det_ms else None,
            "ocr_per_plate_mean": round(sum(ocr_ms) / len(ocr_ms), 1) if ocr_ms else None,
        },
        "failures": failures[:200],
    }


def _read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [
            {k.strip().lower(): (v or "").strip() for k, v in row.items()}
            for row in csv.DictReader(fh)
        ]


def evaluate_plates_cli(args) -> dict:
    from vision_ai.config import Settings  # noqa: PLC0415
    from vision_ai.detectors import load_models  # noqa: PLC0415

    if not args.labels or not args.images:
        raise SystemExit("evaluate plates needs --labels and --images")
    s = Settings()
    bundle = load_models(s.detection, s.ocr, Path(args.models_dir))
    report = evaluate_plates(_read_csv(args.labels), Path(args.images), bundle.plate, bundle.reader)
    report["model_version"] = bundle.version
    return report


# ---- event-level --------------------------------------------------------------------------------
def evaluate_events(truth: list[dict], events: list[dict], *, tolerance: float = 5.0) -> dict:
    """Match real passages to recorded events by time (within `tolerance` seconds), preferring the
    event whose plate is closest. Every recorded event is either matched, a duplicate (extra event
    for an already-matched passage, same plate or within the window) or a false event."""
    truth = sorted(truth, key=lambda t: t["ts"])
    events = sorted(events, key=lambda e: e["ts"])
    matched: dict[int, int] = {}  # truth index -> event index
    used: set[int] = set()
    for ti, t in enumerate(truth):
        cands = [
            (
                0 if t["plate"] and similar(t["plate"], _guess(e), 2) else 1,
                abs(e["ts"] - t["ts"]),
                ei,
            )
            for ei, e in enumerate(events)
            if ei not in used and abs(e["ts"] - t["ts"]) <= tolerance
        ]
        if cands:
            ei = min(cands)[2]
            matched[ti] = ei
            used.add(ei)
    duplicates = false_events = 0
    for ei, e in enumerate(events):
        if ei in used:
            continue
        near = [ti for ti in matched if abs(truth[ti]["ts"] - e["ts"]) <= tolerance * 3]
        same_plate = any(
            similar(_guess(events[matched[ti]]), _guess(e), 1) for ti in near if _guess(e)
        )
        if near and (same_plate or not _guess(e)):
            duplicates += 1
        else:
            false_events += 1

    plate_scored = exact = wrong = 0
    cer_sum = 0.0
    dir_scored = dir_ok = 0
    accepted = accepted_wrong = 0
    statuses: Counter = Counter()
    details = []
    for ti, ei in matched.items():
        t, e = truth[ti], events[ei]
        statuses[e["status"]] += 1
        pred = _guess(e)
        if t["plate"]:
            plate_scored += 1
            c = cer(t["plate"], pred)
            cer_sum += c
            ok = normalize(pred) == normalize(t["plate"])
            exact += ok
            wrong += not ok
            if e["status"] in TRUSTED:
                accepted += 1
                accepted_wrong += not ok
            if not ok:
                details.append(
                    {"truth": t["plate"], "pred": pred, "status": e["status"], "ts": t["ts"]}
                )
        if t.get("direction") in ("IN", "OUT"):
            dir_scored += 1
            dir_ok += e["direction"] == t["direction"]
    n_truth, n_events = len(truth), len(events)
    return {
        "passages": n_truth,
        "events": n_events,
        "matched": len(matched),
        "missed_vehicle_rate": _ratio(n_truth - len(matched), n_truth),
        "duplicate_event_rate": _ratio(duplicates, n_events),
        "false_event_rate": _ratio(false_events, n_events),
        "plates_scored": plate_scored,
        "exact_plate_accuracy": _ratio(exact, plate_scored),
        "wrong_plate_rate": _ratio(wrong, plate_scored),
        "character_error_rate": round(cer_sum / plate_scored, 4) if plate_scored else None,
        "direction_scored": dir_scored,
        "direction_accuracy": _ratio(dir_ok, dir_scored),
        "trusted_events_scored": accepted,
        "trusted_wrong_rate": _ratio(accepted_wrong, accepted),
        "status_of_matched": dict(statuses),
        "plate_errors": details[:200],
        "tolerance_s": tolerance,
    }


def _guess(e: dict) -> str:
    """The system's best plate for an event: trusted plate, else the uncertain candidate."""
    return e.get("plate") or e.get("plate_candidate") or ""


# ---- per vehicle class ---------------------------------------------------------------------
# Truth labels a person writes in the CSV -> the class names the system reports. Keys are
# normalised (letters and digits only, lower case) so "three-wheeler" and "three wheeler" match.
_RAW_CLASS_ALIASES = {
    "bike": "motorcycle",
    "bikes": "motorcycle",
    "two-wheeler": "motorcycle",
    "two_wheeler": "motorcycle",
    "twowheeler": "motorcycle",
    "scooter": "motorcycle",
    "motorcycle": "motorcycle",
    "auto": "auto_rickshaw",
    "autos": "auto_rickshaw",
    "auto-rickshaw": "auto_rickshaw",
    "auto_rickshaw": "auto_rickshaw",
    "autorickshaw": "auto_rickshaw",
    "three-wheeler": "auto_rickshaw",
    "three_wheeler": "auto_rickshaw",
    "car": "car",
    "jeep": "car",
    "van": "car",
    "bus": "bus",
    "lorry": "truck",
    "truck": "truck",
    "unknown": "unknown",
}
CLASS_ALIASES = {normalize(key).lower(): value for key, value in _RAW_CLASS_ALIASES.items()}
REPORT_CLASSES = ("motorcycle", "auto_rickshaw", "car", "bus", "truck")


def normalise_class(text: str) -> str:
    key = normalize(text).lower()
    return CLASS_ALIASES.get(key, key or "unknown")


def evaluate_by_class(truth: list[dict], events: list[dict], *, tolerance: float = 5.0) -> dict:
    """Per-class detection rate and plate accuracy (bike / auto / car / ...).

    `truth` rows are {ts, vehicle_class, plate, direction}: one row per passage a person watched
    (plate may be empty if even a person could not read it). `events` are the recorded events.

    For every class it reports:
      detection_rate      : how often a real vehicle of that class produced *any* event;
      exact_plate_accuracy: of those events, how often the plate was read exactly right;
      wrong_auto_accepted : events whose plate is wrong *and* was auto-accepted (never acceptable).
    Matching is by time (within `tolerance` seconds), preferring the event whose plate is closest.
    """
    events = sorted(events, key=lambda e: e["ts"])
    truth = sorted(truth, key=lambda t: t["ts"])
    used: set[int] = set()
    matched: list[tuple[dict, dict]] = []
    missed: list[dict] = []
    for t in truth:
        cands = [
            (
                0 if t.get("plate") and similar(t["plate"], _guess(e), 2) else 1,
                abs(e["ts"] - t["ts"]),
                i,
            )
            for i, e in enumerate(events)
            if i not in used and abs(e["ts"] - t["ts"]) <= tolerance
        ]
        if not cands:
            missed.append(t)
            continue
        i = min(cands)[2]
        used.add(i)
        matched.append((t, events[i]))

    classes = list(REPORT_CLASSES)
    for t in truth:
        cls = normalise_class(t.get("vehicle_class", ""))
        if cls not in classes:
            classes.append(cls)
    by_class: dict[str, dict[str, int | float | None]] = {}
    for cls in classes:
        rows = [(t, e) for t, e in matched if normalise_class(t.get("vehicle_class", "")) == cls]
        n_truth = sum(1 for t in truth if normalise_class(t.get("vehicle_class", "")) == cls)
        scored = exact = wrong = wrong_accepted = 0
        for t, e in rows:
            if not t.get("plate"):
                continue
            scored += 1
            ok = normalize(_guess(e)) == normalize(t["plate"])
            exact += ok
            wrong += not ok
            if not ok and e.get("status") in TRUSTED:
                wrong_accepted += 1
        by_class[cls] = {
            "truth": n_truth,
            "detected": len(rows),
            "detection_rate": _ratio(len(rows), n_truth),
            "plates_scored": scored,
            "exact_plate_matches": exact,
            "exact_plate_accuracy": _ratio(exact, scored),
            "wrong_plate": wrong,
            "wrong_auto_accepted": wrong_accepted,
        }

    def total(key: str) -> int:
        return sum(v for c in by_class.values() if isinstance(v := c[key], int))

    all_scored = total("plates_scored")
    all_exact = total("exact_plate_matches")
    return {
        "passages": len(truth),
        "events": len(events),
        "matched": len(matched),
        "by_class": by_class,
        "all": {
            "truth": total("truth"),
            "detected": total("detected"),
            "detection_rate": _ratio(total("detected"), total("truth")),
            "plates_scored": all_scored,
            "exact_plate_matches": all_exact,
            "exact_plate_accuracy": _ratio(all_exact, all_scored),
            "wrong_auto_accepted": total("wrong_auto_accepted"),
        },
        "missed": [
            {
                "ts": t["ts"],
                "vehicle_class": normalise_class(t.get("vehicle_class", "")),
                "plate": t.get("plate", ""),
            }
            for t in missed
        ][:200],
        "tolerance_s": tolerance,
    }


def evaluate_classes_cli(args) -> dict:
    from vision_ai.db import Database, EventQuery  # noqa: PLC0415

    if not args.truth:
        raise SystemExit("evaluate classes needs --truth")
    db = Database(args.db or str(Path(args.data_dir) / "vision_ai.db"))
    rows = _read_csv(args.truth)
    truth = [
        {
            "ts": float(r["ts"]),
            "vehicle_class": r.get("vehicle_class") or r.get("class") or r.get("type") or "",
            "plate": correct_indian(normalize(r.get("plate", ""))),
            "direction": r.get("direction", "").upper(),
        }
        for r in rows
    ]
    if not truth:
        raise SystemExit("truth file is empty")
    lo = min(t["ts"] for t in truth) - args.tolerance * 3
    hi = max(t["ts"] for t in truth) + args.tolerance * 3
    events = list(db.iter_events(EventQuery(start=lo, end=hi, camera_id=args.camera)))
    return evaluate_by_class(truth, events, tolerance=args.tolerance)


def evaluate_events_cli(args) -> dict:
    from vision_ai.db import Database, EventQuery  # noqa: PLC0415

    if not args.truth:
        raise SystemExit("evaluate events needs --truth")
    db = Database(args.db or str(Path(args.data_dir) / "vision_ai.db"))
    rows = _read_csv(args.truth)
    truth = [
        {
            "ts": float(r["ts"]),
            "plate": correct_indian(normalize(r.get("plate", ""))),
            "direction": r.get("direction", "").upper(),
        }
        for r in rows
    ]
    if not truth:
        raise SystemExit("truth file is empty")
    lo, hi = (
        min(t["ts"] for t in truth) - args.tolerance * 3,
        max(t["ts"] for t in truth) + args.tolerance * 3,
    )
    events = list(db.iter_events(EventQuery(start=lo, end=hi, camera_id=args.camera)))
    return evaluate_events(truth, events, tolerance=args.tolerance)


# ---- verified training data --------------------------------------------------------------------
def export_verified(db, evidence_root: Path, out: Path, *, include_auto: bool = False) -> int:
    """Copy plate crops whose text a person confirmed or corrected, with labels and hashes.
    Auto-accepted events are excluded unless `include_auto` (they were never checked by a
    person)."""
    from vision_ai.db import EventQuery  # noqa: PLC0415
    from vision_ai.evidence import EvidenceStore  # noqa: PLC0415
    from vision_ai.testdata import is_recorded_video  # noqa: PLC0415

    store = EvidenceStore(evidence_root)
    statuses = "confirmed,corrected" + (",accepted" if include_auto else "")
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, manifest = [], {}
    # Trial results of live cameras (the phone during the testing phase) count once a person
    # has checked them; recorded videos (often downloaded) never do.
    for e in db.iter_events(EventQuery(status=statuses, test=None)):
        src = store.resolve(e.get("plate_image"))
        if not src or not e["plate"] or (e["test"] and is_recorded_video(db, e)):
            continue
        name = f"{e['id']}.jpg"
        shutil.copyfile(src, img_dir / name)
        digest = hashlib.sha256((img_dir / name).read_bytes()).hexdigest()
        manifest[name] = digest
        rows.append(
            {
                "filename": f"images/{name}",
                "plate": e["plate"],
                "ocr_read": e["plate_raw"],
                "status": e["status"],
                "verified_by": e.get("reviewed_by") or "",
                "event_id": e["id"],
                "model_version": e["model_version"],
                "ts": e["ts"],
            }
        )
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["filename", "plate"])
        w.writeheader()
        w.writerows(rows)
    (out / "manifest.json").write_text(
        json.dumps(
            {"created": time.time(), "include_auto": include_auto, "files": manifest}, indent=2
        ),
        encoding="utf-8",
    )
    return len(rows)
