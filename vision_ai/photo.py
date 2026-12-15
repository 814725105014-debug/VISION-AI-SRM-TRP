"""Read the plates in one still photo, for trying the system without a camera.

Nothing is saved: no event, no evidence. The result says how the live system would judge each
reading, except that a photo can only give one reading per plate, while the live system waits for
several matching readings before it auto-accepts a plate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from vision_ai import tilt
from vision_ai.config import Settings
from vision_ai.detectors import Detection, ModelBundle, PlateRead
from vision_ai.engine import _extended_plate_crop
from vision_ai.imaging import Box, box_center, contains, crop, downscale, to_jpeg
from vision_ai.plates import format_plate

MAX_SIDE = 4096  # larger photos are scaled down before detection
MAX_PHOTO_BYTES = 25 * 1024 * 1024

IN_BLUE = (155, 75, 27)  # BGR of the dashboard's plate blue
CLEAR = (76, 121, 23)
UNSURE = (0, 79, 143)


class PhotoError(ValueError):
    """The upload is not a photo that can be read."""


@dataclass
class PhotoPlate:
    plate: str
    shown: str
    raw: str
    confidence: float
    min_char_confidence: float
    valid_format: bool
    clear: bool
    reasons: list[str] = field(default_factory=list)  # why it is not a clear read
    notes: list[str] = field(default_factory=list)  # how it was read
    box: tuple[int, int, int, int] = (0, 0, 0, 0)


def decode_photo(data: bytes) -> np.ndarray:
    if not data:
        raise PhotoError("The file is empty.")
    if len(data) > MAX_PHOTO_BYTES:
        raise PhotoError("The photo is larger than 25 MB.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise PhotoError("This is not a JPEG, PNG, BMP or WebP photo.")
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _judge(read, s: Settings) -> tuple[bool, list[str]]:
    r = s.recognition
    reasons = []
    if r.require_valid_format and not read.valid:
        reasons.append("does not match an Indian registration format")
    if read.confidence < r.accept_conf:
        reasons.append(f"confidence {read.confidence:.2f} < {r.accept_conf:.2f}")
    if read.min_char_conf < r.min_char_conf:
        reasons.append(f"weakest character {read.min_char_conf:.2f} < {r.min_char_conf:.2f}")
    return not reasons, reasons


def _entry(read, box, s: Settings) -> PhotoPlate:
    o = s.ocr
    clear, reasons = _judge(read, s)
    width = box[2] - box[0]
    if width < o.min_plate_width_px and not read.mode.startswith("tilt"):
        reasons.append(
            f"plate is {width} px wide; the live camera skips plates under "
            f"{o.min_plate_width_px} px"
        )
    notes = []
    if read.mode.startswith("tilt"):
        notes.append(f"The plate is tilted: read after turning the picture {read.mode[4:]}°.")
    return PhotoPlate(
        plate=read.corrected,
        shown=format_plate(read.corrected),
        raw=read.raw,
        confidence=round(read.confidence, 3),
        min_char_confidence=round(read.min_char_conf, 3),
        valid_format=read.valid,
        clear=clear,
        reasons=reasons,
        notes=notes,
        box=tuple(int(v) for v in box),  # type: ignore[arg-type]
    )


def read_photo(
    img: np.ndarray, bundle: ModelBundle, s: Settings, *, tilt_search: bool = True
) -> tuple[list[PhotoPlate], dict, list[Detection]]:
    """Detect vehicles and plates in `img` and read every plate once. A vehicle whose plate was
    not found or not read well gets a second look for a tilted plate (vision_ai/tilt.py)."""
    o = s.ocr
    vehicles = bundle.vehicle.predict(img)
    plates: list[Detection] = bundle.plate.predict(img)
    reads: list[tuple[Box, PlateRead]] = []
    for p in plates:
        plate_img = crop(img, p.box, *tilt.PLATE_PAD)
        if plate_img is None:
            continue
        read = bundle.reader.read(
            plate_img,
            det_conf=p.confidence,
            extended_img=(_extended_plate_crop(img, p.box) if o.two_row_extend else None),
            **o.read_options(),
        )
        if read is not None and read.corrected:
            reads.append((p.box, read))
    tilted = 0
    if tilt_search:
        for v in vehicles:
            mine = [i for i, (b, _) in enumerate(reads) if contains(v.box, box_center(b))]
            straight = max((reads[i][1] for i in mine), key=tilt.score, default=None)
            if not tilt.is_weak(straight, s.recognition.accept_conf):
                continue
            found_tilted = tilt.search(img, v.box, bundle.plate)
            r = s.recognition
            hit = tilt.best_read(
                bundle.reader, found_tilted, r.accept_conf, r.min_char_conf, **o.read_options()
            )
            if hit is None or not tilt.better(hit[1], straight):
                continue
            # The tilted plate replaces the weak readings inside this vehicle.
            reads = [r for i, r in enumerate(reads) if i not in mine]
            reads.append((hit[0].det.box, hit[1]))
            tilted += 1
    found = [_entry(read, box, s) for box, read in reads]
    summary = {
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "vehicles": [{"label": v.label, "confidence": round(v.confidence, 3)} for v in vehicles],
        "plates_detected": len(plates) + tilted,
        "tilted_plates": tilted,
        "model_version": bundle.version,
    }
    return found, summary, vehicles


def annotate(img: np.ndarray, vehicles: list[Detection], found: list[PhotoPlate]) -> bytes:
    """A copy of the photo with vehicle and plate boxes, as a JPEG no wider than 1600 px."""
    out = img.copy()
    t = max(2, out.shape[1] // 500)
    for v in vehicles:
        x1, y1, x2, y2 = (int(c) for c in v.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), IN_BLUE, t)
    for f in found:
        x1, y1, x2, y2 = f.box
        color = CLEAR if f.clear else UNSURE
        cv2.rectangle(out, (x1, y1), (x2, y2), color, t + 1)
        scale = max(0.6, out.shape[1] / 1400)
        (tw, th), _ = cv2.getTextSize(f.shown, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
        ty = max(th + 8, y1 - 6)
        cv2.rectangle(out, (x1, ty - th - 8), (x1 + tw + 10, ty + 4), color, -1)
        cv2.putText(
            out, f.shown, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t
        )
    jpeg = to_jpeg(downscale(out, 1600), 85)
    assert jpeg is not None
    return jpeg
