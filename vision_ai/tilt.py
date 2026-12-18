"""A second look for tilted plates.

The plate detector and the reader were trained on roughly level plates. A plate tilted by 15-30
degrees (a motorcycle on its side stand, a fork-mounted plate, a camera that is not level) is
often not found at all, or a wrong patch next to it is boxed and read as nonsense. When a vehicle
has no plate, or only a weak or invalid reading, its picture is turned by a few angles and
searched again; the plate is read from the turned (now level) picture.

Turning every plate crop a little was measured as well and not kept: on 1,394 labelled crops it
gained 9-15 exact reads but added 34-36 wrong reads that look valid
(docs/reports/VISION_AI_v0.10_Update.md). The second look therefore only runs when the normal
reading has failed, and only a reading that matches an Indian registration layout is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vision_ai.detectors import Detection, PlateDetector, PlateRead, PlateReader
from vision_ai.imaging import Box, clip_box, crop

# Turned by these angles, in this order (positive = counter-clockwise in the picture).
TILT_ANGLES = (15.0, -15.0, 30.0, -30.0)
# Vehicles narrower than this in the picture have plates too small to read once turned.
MIN_VEHICLE_WIDTH_PX = 120
PLATE_PAD = (0.04, 0.08)  # the same padding the normal reading uses


@dataclass
class TiltedPlate:
    det: Detection  # box in the original picture (bounds of the turned box)
    image: np.ndarray  # the plate, level
    extended: np.ndarray | None  # the plate with room below it (two-row plates)
    angle: float


def turn(img: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """`img` turned by `angle` degrees about its centre, on a canvas of the same size, and the
    affine matrix that maps original coordinates into the turned picture. (A canvas grown to
    keep the corners makes the plate smaller in the detector's 384 px input: on the test photo
    the tilted plate's score fell from 0.56 to 0.17.)"""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    turned = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return turned, m


def back_to_frame(box: Box, m: np.ndarray, offset: tuple[int, int], shape: tuple[int, ...]) -> Box:
    """The axis-aligned bounds, in the original picture, of `box` drawn in the turned picture."""
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
    inv = cv2.invertAffineTransform(m)
    pts = corners @ inv[:, :2].T + inv[:, 2]
    pts += np.asarray(offset, dtype=np.float64)
    h, w = shape[:2]
    return clip_box((pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()), w, h)


def search(
    frame: np.ndarray,
    vehicle_box: Box,
    detector: PlateDetector,
    angles: tuple[float, ...] | None = None,
    min_width: int = MIN_VEHICLE_WIDTH_PX,
) -> list[TiltedPlate]:
    """Plates found in the vehicle's picture turned by each of `angles` (default TILT_ANGLES).

    `angles=(0.0,)` is the zoomed look: the vehicle's crop without turning. The plate detector
    always resizes its input to 384 px, so a crop of a two-wheeler gives its plate several times
    more pixels than the whole frame does.

    `min_width` is the narrowest vehicle worth a second look (lower for the zoomed look)."""
    x1, y1, x2, y2 = (int(v) for v in vehicle_box)
    if x2 - x1 < min_width:
        return []
    h, w = frame.shape[:2]
    pad_x, pad_y = int((x2 - x1) * 0.05), int((y2 - y1) * 0.05)
    ox, oy = max(0, x1 - pad_x), max(0, y1 - pad_y)
    region = frame[oy : min(h, y2 + pad_y), ox : min(w, x2 + pad_x)]
    if region.size == 0:
        return []
    found: list[TiltedPlate] = []
    for angle in angles or TILT_ANGLES:
        turned, m = turn(region, angle)
        for d in detector.predict(turned):
            image = crop(turned, d.box, *PLATE_PAD)
            if image is None:
                continue
            bx1, by1, bx2, by2 = d.box
            extended = crop(turned, (bx1, by1, bx2, int(by2 + 1.4 * (by2 - by1))), 0.3, 0.08)
            box = back_to_frame(d.box, m, (ox, oy), frame.shape)
            found.append(TiltedPlate(Detection(box, d.confidence, "plate"), image, extended, angle))
    return found


def score(r: PlateRead) -> tuple[bool, float]:
    return (r.valid, r.confidence * (0.5 + 0.5 * r.min_char_conf))


def best_read(
    reader: PlateReader,
    found: list[TiltedPlate],
    min_conf: float,
    min_char_conf: float,
    **read_kwargs,
) -> tuple[TiltedPlate, PlateRead] | None:
    """The best reading of the turned plates that matches an Indian layout and is confident
    (mean >= `min_conf`, every character >= `min_char_conf`), or None. Weaker turned readings
    are dropped: on test footage they mostly disagreed with each other and kept vehicles from
    being accepted."""
    best_tp: TiltedPlate | None = None
    best_read_: PlateRead | None = None
    for tp in found:
        r = reader.read(
            tp.image, det_conf=tp.det.confidence, extended_img=tp.extended, **read_kwargs
        )
        if r is None or not r.valid or r.confidence < min_conf or r.min_char_conf < min_char_conf:
            continue
        r.mode = f"tilt{tp.angle:+.0f}"
        r.extras["tilt_deg"] = tp.angle
        if best_read_ is None or score(r) > score(best_read_):
            best_tp, best_read_ = tp, r
    return None if best_tp is None or best_read_ is None else (best_tp, best_read_)


def is_weak(r: PlateRead | None, accept_conf: float) -> bool:
    """Whether a normal reading is poor enough to try the second look."""
    return r is None or not r.valid or r.confidence < accept_conf


def better(tilted: PlateRead, straight: PlateRead | None) -> bool:
    return straight is None or score(tilted) > score(straight)
