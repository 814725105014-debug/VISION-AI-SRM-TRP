"""Small image helpers: plate quality, low-light enhancement, safe crops, JPEG encoding."""

from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]


# A box this close to the edge of the picture is cut off by it: a plate there is missing
# characters (it was read as a shorter, wrong number), and a vehicle there is only partly in view.
EDGE_PX = 3


def box_center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def contains(box: Box, pt: tuple[float, float]) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def box_area(box: Box) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def at_edge(box: Box, shape: tuple[int, ...]) -> bool:
    """True if the box touches the edge of the picture (cut off by it)."""
    h, w = shape[:2]
    return box[0] <= EDGE_PX or box[1] <= EDGE_PX or box[2] >= w - EDGE_PX or box[3] >= h - EDGE_PX


def low_in(box: Box, pt: tuple[float, float]) -> bool:
    """True if the point is in the lower 55 % of the box (where a vehicle's plate is)."""
    return pt[1] >= box[1] + 0.45 * (box[3] - box[1])


def clip_box(box: Box | tuple[float, ...], width: int, height: int) -> Box:
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])  # noqa: RUF046 (numpy floats)
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def crop(frame: np.ndarray, box: Box, pad_x: float = 0.0, pad_y: float = 0.0) -> np.ndarray | None:
    """Crop with optional padding (as a share of box size). Returns None for empty crops."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    x1, y1, x2, y2 = clip_box(
        (x1 - bw * pad_x, y1 - bh * pad_y, x2 + bw * pad_x, y2 + bh * pad_y), w, h
    )
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian: low values mean blur."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(gray.mean())


def enhance_low_light(img: np.ndarray) -> np.ndarray:
    """CLAHE on the luminance channel: lifts dark plates without blowing out bright ones."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_chan = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


GLARE_LEVEL = 245
GLARE_SHARE = 0.10


def has_glare(img: np.ndarray, share: float = GLARE_SHARE) -> bool:
    """True when more than `share` of the crop is blown out (headlight or sun glare)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return bool((gray >= GLARE_LEVEL).mean() > share)


def boost_contrast(img: np.ndarray) -> np.ndarray:
    """Gentle CLAHE on the luminance of a plate crop, worked at twice the size. Used only on
    crops with glare: there it gave more exact reads and fewer confident wrong ones, while on
    every crop it caused wrong auto-accepts in the video checks
    (docs/reports/VISION_AI_v0.11_Update.md)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    h, w = l_chan.shape
    big = cv2.resize(l_chan, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    big = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(big)
    lab[:, :, 0] = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def upscale_for_ocr(
    img: np.ndarray, min_height: int = 64, max_scale: float = 4.0
) -> np.ndarray | None:
    """Enlarge a small plate crop, then sharpen it slightly.

    A two-wheeler's plate reaches the reader 15-25 px high. Enlarging it with a cubic filter and
    a mild unsharp mask (before the reader's own resize) keeps more character edges than the
    reader's plain interpolation. Returns None when the crop is already tall enough.
    """
    if img is None or img.size == 0 or min_height <= 0:
        return None
    h = img.shape[0]
    scale = min(max_scale, min_height / max(1, h))
    if scale <= 1.05:
        return None
    big = cv2.resize(
        img,
        (max(1, round(img.shape[1] * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    blur = cv2.GaussianBlur(big, (0, 0), 1.2)
    return cv2.addWeighted(big, 1.55, blur, -0.55, 0)


def plate_tilt_deg(img: np.ndarray, max_deg: float = 25.0) -> float:
    """Tilt of the plate text in a crop, in degrees, or 0.0 when it cannot be measured.

    The plate's characters are merged into one blob (a horizontal close) and the angle of the
    blob's minimum-area rectangle is used. Only a clearly tilted, plate-shaped blob between 2 and
    `max_deg` degrees is reported; everything else gives 0.0, so a level plate is never turned.
    """
    if img is None or img.size == 0 or min(img.shape[:2]) < 12:
        return 0.0
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Characters are the minority colour on a plate; take whichever class is the text.
    if binary.mean() > 127:
        binary = cv2.bitwise_not(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, gray.shape[1] // 6), 3))
    merged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    blob = max(contours, key=cv2.contourArea)
    (_, _), (w, h), angle = cv2.minAreaRect(blob)
    if w <= 0 or h <= 0 or max(w, h) / max(1.0, min(w, h)) < 1.8:
        return 0.0  # not plate shaped
    if w < h:  # make the angle describe the long axis (OpenCV's convention)
        angle += 90.0
    angle = (angle + 45.0) % 90.0 - 45.0
    return angle if 2.0 <= abs(angle) <= max_deg else 0.0


def deskew(img: np.ndarray, max_deg: float = 18.0) -> tuple[np.ndarray, float]:
    """Straighten a visibly tilted plate crop. Returns (image, angle applied)."""
    angle = plate_tilt_deg(img, max_deg)
    if angle == 0.0:
        return img, 0.0
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return (
        cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
        angle,
    )


def split_rows(img: np.ndarray, overlap: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Top and bottom halves of a two-row plate, with a little overlap so characters on the
    boundary are not cut in half."""
    h = img.shape[0]
    mid = h // 2
    extra = int(h * overlap)
    return img[: min(h, mid + extra)], img[max(0, mid - extra) :]


def to_jpeg(img: np.ndarray | None, quality: int = 85) -> bytes | None:
    if img is None or img.size == 0:
        return None
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return buf.tobytes() if ok else None


def downscale(img: np.ndarray, max_width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    return cv2.resize(img, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)


class MotionGate:
    """Cheap frame-difference check so the detectors can sleep while the gate is empty."""

    def __init__(self, threshold: float = 0.004, size: int = 160) -> None:
        self.threshold = threshold
        self.size = size
        # Gate zone in pixels (x1, y1, x2, y2); None checks the whole picture. Motion outside the
        # zone (a tree, a flag, people on the pavement) then never wakes the detectors.
        self.roi: tuple[int, int, int, int] | None = None
        self._prev: np.ndarray | None = None

    def moved(self, frame: np.ndarray) -> bool:
        if self.roi is not None:
            x1, y1, x2, y2 = self.roi
            frame = frame[y1:y2, x1:x2]
        h, w = frame.shape[:2]
        small = cv2.resize(
            frame, (self.size, max(1, int(h * self.size / w))), interpolation=cv2.INTER_AREA
        )
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        prev, self._prev = self._prev, gray
        if prev is None or prev.shape != gray.shape:
            return True
        changed = np.count_nonzero(cv2.absdiff(gray, prev) > 18)
        return bool(changed / gray.size >= self.threshold)
