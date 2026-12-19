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


def restore_blur_for_ocr(img: np.ndarray) -> np.ndarray:
    """Make a second OCR view of mildly soft crops; this cannot reconstruct missing detail."""
    h, w = img.shape[:2]
    enlarged = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
    smooth = cv2.GaussianBlur(enlarged, (0, 0), sigmaX=1.0, sigmaY=1.0)
    return cv2.addWeighted(enlarged, 1.45, smooth, -0.45, 0)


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


def deblur_crop(img: np.ndarray, amount: float = 0.6) -> np.ndarray:
    """Sharpen a blurred (fast-moving) plate crop: an unsharp mask, worked at twice the size
    for small crops so the characters have enough pixels for the OCR model."""
    h, w = img.shape[:2]
    if min(h, w) < 80:
        img = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(img, (0, 0), sigmaX=1.4, sigmaY=1.4)
    return cv2.addWeighted(img, 1.0 + amount, soft, -amount, 0)


def suppress_glare(img: np.ndarray, knee: float = 0.72, ceiling: float = 0.88) -> np.ndarray:
    """Night / IR headlight glare: squeeze the bright end of the range into a lower ceiling so
    the bloom around the lamp keeps its shading instead of being a flat white patch, then lift
    the local contrast with CLAHE and sharpen."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    u = gray.astype(np.float32) / 255.0
    u = np.where(u > knee, knee + (u - knee) * (ceiling - knee) / (1.0 - knee), u)
    comp: np.ndarray = np.clip(u * 255.0, 0, 255).astype(np.uint8)
    h, w = comp.shape[:2]
    if min(h, w) < 100:
        comp = cv2.resize(comp, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    comp = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(comp)
    soft = cv2.GaussianBlur(comp, (0, 0), sigmaX=1.2, sigmaY=1.2)
    out = cv2.addWeighted(comp, 1.5, soft, -0.5, 0)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if img.ndim == 3 else out


def clear_photo(img: np.ndarray, min_width: int = 0) -> np.ndarray:
    """Make a saved evidence photo easier to look at: upscale a small crop, lift a dark scene,
    compress blown-out headlight glare and sharpen a soft picture."""
    out = img
    h, w = out.shape[:2]
    if min_width and 0 < w < min_width:
        scale = min(4.0, min_width / w)
        out = cv2.resize(out, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
    if float(gray.mean()) < 90.0:  # dark scene: lift the shadows without blowing the bright part
        if out.ndim == 3:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_chan = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_chan)
            out = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        else:
            out = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(out)
    if has_glare(out, 0.03):
        if out.ndim == 3:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            u = l_chan.astype(np.float32) / 255.0
            u = np.where(u > 0.72, 0.72 + (u - 0.72) * (0.9 - 0.72) / 0.28, u)
            l_chan = np.clip(u * 255.0, 0, 255).astype(np.uint8)
            out = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
        else:
            out = suppress_glare(out)
    if sharpness(out) < 80.0:  # soft photo: gentle unsharp mask, not a fake detail
        soft = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2, sigmaY=1.2)
        out = cv2.addWeighted(out, 1.45, soft, -0.45, 0)
    return out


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
        self._prev: np.ndarray | None = None

    def moved(self, frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        small = cv2.resize(
            frame, (self.size, max(1, int(h * self.size / w))), interpolation=cv2.INTER_AREA
        )
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        prev, self._prev = self._prev, gray
        if prev is None or prev.shape != gray.shape:
            return True
        changed = np.count_nonzero(cv2.absdiff(gray, prev) > 12)
        return bool(changed / gray.size >= self.threshold)
