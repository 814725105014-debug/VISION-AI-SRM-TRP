"""Read the plates in one still photo, for trying the system without a camera.

Nothing is saved: no event, no evidence. The result says how the live system would judge each
reading, except that a photo can only give one reading per plate, while the live system waits for
several matching readings before it auto-accepts a plate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from vision_ai.config import Settings
from vision_ai.detectors import Detection, ModelBundle
from vision_ai.engine import _extended_plate_crop
from vision_ai.imaging import crop, downscale, to_jpeg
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
    reasons: list[str] = field(default_factory=list)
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


def read_photo(
    img: np.ndarray, bundle: ModelBundle, s: Settings
) -> tuple[list[PhotoPlate], dict, list[Detection]]:
    """Detect vehicles and plates in `img` and read every plate once."""
    o = s.ocr
    vehicles = bundle.vehicle.predict(img)
    plates: list[Detection] = bundle.plate.predict(img)
    found: list[PhotoPlate] = []
    for p in plates:
        plate_img = crop(img, p.box, 0.04, 0.08)
        if plate_img is None:
            continue
        read = bundle.reader.read(
            plate_img,
            det_conf=p.confidence,
            indian_repair=o.indian_repair,
            low_light_enhance=o.low_light_enhance,
            low_light_brightness=o.low_light_brightness,
            two_row_split=o.two_row_split,
            two_row_max_aspect=o.two_row_max_aspect,
            extended_img=(_extended_plate_crop(img, p.box) if o.two_row_extend else None),
        )
        if read is None or not read.corrected:
            continue
        clear, reasons = _judge(read, s)
        width = p.box[2] - p.box[0]
        if width < o.min_plate_width_px:
            reasons.append(
                f"plate is {width} px wide; the live camera skips plates under "
                f"{o.min_plate_width_px} px"
            )
        found.append(
            PhotoPlate(
                plate=read.corrected,
                shown=format_plate(read.corrected),
                raw=read.raw,
                confidence=round(read.confidence, 3),
                min_char_confidence=round(read.min_char_conf, 3),
                valid_format=read.valid,
                clear=clear,
                reasons=reasons,
                box=tuple(int(v) for v in p.box),  # type: ignore[arg-type]
            )
        )
    summary = {
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "vehicles": [{"label": v.label, "confidence": round(v.confidence, 3)} for v in vehicles],
        "plates_detected": len(plates),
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
