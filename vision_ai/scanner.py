"""Batch still-image ANPR scan with reviewable crops and machine-readable results."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_ai.detectors import Detection, ModelBundle, refine_vehicle_type
from vision_ai.imaging import Box, box_area, box_center, contains, crop, low_in

log = logging.getLogger("vision_ai.scanner")
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
CSV_FIELDS = (
    "image",
    "vehicle_index",
    "vehicle_type",
    "vehicle_confidence",
    "vehicle_box",
    "vehicle_crop",
    "plate_index",
    "plate_status",
    "plate_confidence",
    "plate_box",
    "plate_crop",
    "raw_text",
    "normalized_text",
    "corrected_text",
    "ocr_confidence",
    "min_character_confidence",
    "character_confidences",
    "ocr_candidates",
    "ocr_mode",
    "valid_indian_format",
    "vehicle_type_probabilities",
    "direction",
)


def _images(source: Path, recursive: bool) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"unsupported image type: {source.suffix}")
        return [source]
    if not source.is_dir():
        raise ValueError(f"input does not exist: {source}")
    paths = source.rglob("*") if recursive else source.iterdir()
    return sorted(p for p in paths if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _assign(
    vehicles: list[Detection], plates: list[Detection]
) -> tuple[dict[int, list[int]], set[int]]:
    """Associate each plate to the best containing vehicle, leaving unmatched plates explicit."""
    assigned: dict[int, list[int]] = {i: [] for i in range(len(vehicles))}
    unmatched: set[int] = set()
    for pi, plate in enumerate(plates):
        center = box_center(plate.box)
        owners = [vi for vi, vehicle in enumerate(vehicles) if contains(vehicle.box, center)]
        if not owners:
            unmatched.add(pi)
            continue

        def rank(vi: int, point: tuple[float, float] = center) -> tuple[bool, float]:
            return not low_in(vehicles[vi].box, point), box_area(vehicles[vi].box)

        owner = min(owners, key=rank)
        assigned[owner].append(pi)
    return assigned, unmatched


def _write_image(path: Path, image: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write image: {path}")
    return str(path)


def _box_text(box: Box | None) -> str:
    return "" if box is None else ",".join(str(v) for v in box)


def _read_plate(frame: np.ndarray, detection: Detection, bundle: ModelBundle, settings: Any):
    """Run the existing multi-view reader on padded and extended plate crops."""
    x1, y1, x2, y2 = detection.box
    plate_img = crop(frame, detection.box, 0.04, 0.08)
    if plate_img is None:
        return None
    height = y2 - y1
    extended = crop(frame, (x1, y1, x2, int(y2 + 1.4 * height)), 0.3, 0.08)
    return bundle.reader.read(
        plate_img,
        det_conf=detection.confidence,
        extended_img=extended,
        **settings.ocr.read_options(),
    )


def _draw(frame: np.ndarray, vehicles: list[Detection], plates: list[Detection], rows: list[dict]):
    """Draw all detections and OCR candidates; retain boxes even when OCR is unreadable."""
    for vehicle in vehicles:
        x1, y1, x2, y2 = vehicle.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            frame,
            f"{vehicle.label} {vehicle.confidence:.2f}",
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 0),
            1,
            cv2.LINE_AA,
        )
    for plate in plates:
        x1, y1, x2, y2 = plate.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        match = next((r for r in rows if r.get("plate_box") == _box_text(plate.box)), None)
        text = (match or {}).get("corrected_text") or "unreadable"
        cv2.putText(
            frame,
            f"{text} {plate.confidence:.2f}",
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    return frame


@dataclass
class _ScanContext:
    image_label: str
    frame: np.ndarray
    bundle: ModelBundle
    settings: Any
    out_dir: Path
    scan_id: str
    run_ocr: bool


def _row_for_plate(
    context: _ScanContext,
    vehicle_index: int | None,
    vehicle: Detection | None,
    vehicle_crop_path: str,
    type_probs: dict[str, float],
    plate_index: int,
    plate: Detection,
) -> dict:
    crop_img = crop(context.frame, plate.box, 0.04, 0.08)
    plate_crop_path = ""
    if crop_img is not None:
        plate_crop_path = _write_image(
            context.out_dir / "plates" / f"{context.scan_id}_p{plate_index + 1:03}.jpg",
            crop_img,
        )
    read = (
        _read_plate(context.frame, plate, context.bundle, context.settings)
        if context.run_ocr
        else None
    )
    text = read.corrected if read else ""
    return {
        "image": context.image_label,
        "vehicle_index": "" if vehicle_index is None else vehicle_index + 1,
        "vehicle_type": "unknown" if vehicle is None else vehicle.label,
        "vehicle_confidence": "" if vehicle is None else round(vehicle.confidence, 4),
        "vehicle_box": "" if vehicle is None else _box_text(vehicle.box),
        "vehicle_crop": vehicle_crop_path,
        "plate_index": plate_index + 1,
        "plate_status": (
            "not_scanned" if not context.run_ocr else ("candidate" if text else "unreadable")
        ),
        "plate_confidence": round(plate.confidence, 4),
        "plate_box": _box_text(plate.box),
        "plate_crop": plate_crop_path,
        "raw_text": read.raw if read else "",
        "normalized_text": read.normalized if read else "",
        "corrected_text": text,
        "ocr_confidence": round(read.confidence, 4) if read else "",
        "min_character_confidence": round(read.min_char_conf, 4) if read else "",
        "character_confidences": json.dumps(read.char_confs) if read else "[]",
        "ocr_candidates": json.dumps(read.extras.get("variant_candidates", [])) if read else "[]",
        "ocr_mode": read.mode if read else "",
        "valid_indian_format": read.valid if read else False,
        "vehicle_type_probabilities": json.dumps(type_probs, sort_keys=True),
        # A still image has no temporal direction evidence.
        "direction": "UNKNOWN",
    }


def _write_manifest(
    out: Path,
    source: Path,
    paths: list[Path],
    rows: list[dict],
    bundle: ModelBundle,
    settings: Any,
    *,
    recursive: bool,
    run_ocr: bool,
) -> None:
    status_counts: dict[str, int] = {}
    for row in rows:
        status = row.get("plate_status", "image_error")
        status_counts[status] = status_counts.get(status, 0) + 1
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_name": source.name,
        "recursive": recursive,
        "ocr_enabled": run_ocr,
        "images_found": len(paths),
        "result_rows": len(rows),
        "status_counts": status_counts,
        "models": {
            "version": getattr(bundle, "version", "unknown"),
            "vehicle": settings.detection.vehicle_model,
            "plate": settings.detection.plate_model,
            "ocr": settings.ocr.ocr_model,
            "plate_tiled_search": settings.detection.plate_tiled_search,
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def scan_images(
    source: str | Path,
    out_dir: str | Path,
    bundle: ModelBundle,
    settings: Any,
    *,
    recursive: bool = False,
    run_ocr: bool = True,
) -> list[dict]:
    """Scan one image or a directory; export detections, OCR candidates, and evidence crops.

    Each detected vehicle is represented by at least one row, even when no plate is detected.
    Plates that do not fall inside a detected vehicle are retained with vehicle type ``unknown``.
    This is a still-image scan: it never invents direction or passage identity.
    """
    src = Path(source)
    out = Path(out_dir)
    paths = _images(src, recursive)
    if not paths:
        raise ValueError(f"no supported images found in {src}")
    out.mkdir(parents=True, exist_ok=True)
    image_root = src if src.is_dir() else src.parent
    rows: list[dict] = []

    for image_number, path in enumerate(paths, start=1):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            log.warning("Skipping unreadable image: %s", path)
            rows.append({"image": str(path), "plate_status": "image_error", "direction": "UNKNOWN"})
            continue
        rel = path.relative_to(image_root).as_posix()
        scan_id = f"{image_number:05}_{path.stem[:40]}"
        vehicles = bundle.vehicle.predict(image)
        plates = bundle.plate.predict(image)
        assignment, unmatched = _assign(vehicles, plates)
        annotated_rows: list[dict] = []
        context = _ScanContext(rel, image, bundle, settings, out, scan_id, run_ocr)

        for vi, vehicle in enumerate(vehicles):
            vehicle_image = crop(image, vehicle.box)
            vehicle_crop_path = ""
            if vehicle_image is not None:
                vehicle_crop_path = _write_image(
                    out / "vehicles" / f"{scan_id}_v{vi + 1:03}.jpg", vehicle_image
                )
            probs = (
                bundle.vehicle_type.predict(vehicle_image)
                if bundle.vehicle_type and vehicle_image is not None
                else {}
            )
            refined_type, not_vehicle = refine_vehicle_type(vehicle.label, probs)
            typed_vehicle = Detection(vehicle.box, vehicle.confidence, refined_type)
            selected = assignment[vi]
            if not selected:
                annotated_rows.append(
                    {
                        "image": rel,
                        "vehicle_index": vi + 1,
                        "vehicle_type": refined_type,
                        "vehicle_confidence": round(vehicle.confidence, 4),
                        "vehicle_box": _box_text(vehicle.box),
                        "vehicle_crop": vehicle_crop_path,
                        "plate_index": "",
                        "plate_status": "not_detected",
                        "plate_confidence": "",
                        "plate_box": "",
                        "plate_crop": "",
                        "raw_text": "",
                        "normalized_text": "",
                        "corrected_text": "",
                        "ocr_confidence": "",
                        "min_character_confidence": "",
                        "character_confidences": "[]",
                        "ocr_candidates": "[]",
                        "ocr_mode": "",
                        "valid_indian_format": False,
                        "vehicle_type_probabilities": json.dumps(probs, sort_keys=True),
                        "looks_like_non_vehicle": not_vehicle,
                        "direction": "UNKNOWN",
                    }
                )
            for pi in selected:
                annotated_rows.append(
                    _row_for_plate(
                        context, vi, typed_vehicle, vehicle_crop_path, probs, pi, plates[pi]
                    )
                )
                annotated_rows[-1]["looks_like_non_vehicle"] = not_vehicle

        for pi in sorted(unmatched):
            annotated_rows.append(_row_for_plate(context, None, None, "", {}, pi, plates[pi]))
            annotated_rows[-1]["vehicle_type"] = "unknown"
            annotated_rows[-1]["looks_like_non_vehicle"] = False

        if not vehicles and not plates:
            annotated_rows.append(
                {
                    "image": rel,
                    "vehicle_index": "",
                    "vehicle_type": "unknown",
                    "vehicle_confidence": "",
                    "vehicle_box": "",
                    "vehicle_crop": "",
                    "plate_index": "",
                    "plate_status": "no_detection",
                    "plate_confidence": "",
                    "plate_box": "",
                    "plate_crop": "",
                    "raw_text": "",
                    "normalized_text": "",
                    "corrected_text": "",
                    "ocr_confidence": "",
                    "min_character_confidence": "",
                    "character_confidences": "[]",
                    "ocr_candidates": "[]",
                    "ocr_mode": "",
                    "valid_indian_format": False,
                    "vehicle_type_probabilities": "{}",
                    "looks_like_non_vehicle": False,
                    "direction": "UNKNOWN",
                }
            )

        annotated = _draw(image.copy(), vehicles, plates, annotated_rows)
        _write_image(out / "annotated" / f"{scan_id}_annotated.jpg", annotated)
        rows.extend(annotated_rows)

    json_path = out / "results.json"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = out / "results.csv"
    fields = (*CSV_FIELDS, "looks_like_non_vehicle")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    _write_manifest(
        out,
        src,
        paths,
        rows,
        bundle,
        settings,
        recursive=recursive,
        run_ocr=run_ocr,
    )
    return rows
