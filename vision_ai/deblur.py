"""Second chances for the plate crop of a fast-moving vehicle.

A vehicle that crosses the gate quickly is seen in only two or three processed frames, and in
each of them its plate is both *small* (a few dozen pixels wide) and *soft*: the CCTV shutter is
open while the car moves, so every character is smeared sideways across several pixels (motion
blur). The plate reader was trained on plates that are sharp and reasonably large, so on such a
crop it answers with a short or wrong number - often confidently, which is the "rough data" a
reviewer sees.

The missing pixels cannot be brought back exactly. What does help is giving the reader several
views of the same crop and keeping its best answer:

- `wiener_deblur` undoes a *known* horizontal smear, assuming a straight-line blur kernel. It is
  the classic inverse filter with a noise floor (Wiener), because a plain inverse filter turns
  sensor noise into white speckle that the reader reads as extra characters.
- `unsharp_mask` only raises local contrast (the technique the reference ANPR projects use for
  motion-blurred frames); it cannot move pixels, but it stops a soft character edge from looking
  like two characters.
- `upscale` enlarges a small crop to the size the reader was trained on. The reader resizes its
  input anyway, so this mainly avoids throwing away detail when the crop is much smaller than its
  64 px input height: enlarging first keeps the interpolation under our control.
- `binarize` (local threshold) rescues crops whose characters and background have almost the same
  brightness, e.g. under headlight glare or in a tunnel.
- `stack` averages several frames of the same plate after aligning them to sub-pixel accuracy. It
  is the only one that adds information: camera noise and JPEG artefacts are averaged out, and the
  averaged picture is enlarged 2x, so a plate seen for three frames reads better than any single
  frame of it.

Every kernel tried here is cheap on a plate crop (a few thousand pixels), and the reader decides
which variant was right (it votes with character confidences), so a variant that makes the crop
worse is simply not picked. Measured effect on rendered, motion-blurred plates:
docs/reports/VISION_AI_v0.13_Update.md.
"""

from __future__ import annotations

import cv2
import numpy as np

# A crop this many pixels wide (or wider) is big enough for the reader without enlarging.
DEFAULT_UPSCALE_WIDTH = 160
# The longest smear worth undoing: a plate is ~10 characters wide, so a kernel longer than a
# fifth of the crop destroys more than it restores.
MAX_DEBLUR_PX = 15


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def streak(img: np.ndarray) -> float:
    """Horizontal gradient energy over vertical: how much of the plate survived sideways motion.

    Characters are mostly vertical strokes, so a level, sharp plate has a ratio near 1; a
    horizontal smear (a vehicle moving across the view) knocks the horizontal gradients down and
    lowers it. Measured on rendered plates 70-160 px wide (docs/reports/VISION_AI_v0.13_Update.md):
    sharp 0.89-0.99, 3 px smear 0.54-0.72, 5 px 0.29-0.57, 7 px and more 0.18-0.40.
    """
    gray = _gray(img).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).mean()
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).mean()
    return float(gx) / max(float(gy), 1e-6)


# Below this the crop is probably smeared rather than merely soft. A sharp plate with a heavy dark
# border can dip to about 0.65, which only means a rescue view is allowed to compete with a plain
# reading that is not strong - never to overrule a confident one.
STREAK_BELOW = 0.75


def looks_smeared(img: np.ndarray) -> bool:
    """True if the characters look smeared sideways, so the plain reading may be confidently
    wrong and a rescue view is allowed to compete with it."""
    return streak(img) < STREAK_BELOW


def unsharp_mask(img: np.ndarray, amount: float = 1.5, radius: int = 5) -> np.ndarray:
    """Local contrast boost: `original + amount * (original - blurred)` (the reference ANPR
    projects' remedy for motion-blurred frames)."""
    radius = max(3, int(radius) | 1)  # odd kernel size, as OpenCV requires
    blurred = cv2.GaussianBlur(img, (radius, radius), 0)
    mask = cv2.subtract(cv2.addWeighted(img, 1.0, blurred, 0.0, 0), blurred)
    return cv2.addWeighted(img, 1.0, mask, float(amount), 0)


def motion_kernel(length: int, angle: float = 0.0, thickness: int = 1) -> np.ndarray:
    """A straight-line blur kernel of `length` pixels, turned by `angle` degrees, summing to 1."""
    length = max(1, int(length))
    size = length if thickness <= 1 else length + 2
    kernel: np.ndarray = np.zeros((size, size), np.float32)
    mid = size // 2
    cv2.line(kernel, (mid - length // 2, mid), (mid + length // 2, mid), 1.0, thickness)
    if abs(angle) > 1e-6:
        m = cv2.getRotationMatrix2D((mid, mid), angle, 1.0)
        turned = cv2.warpAffine(kernel, m, (size, size), flags=cv2.INTER_LINEAR)
        kernel = np.asarray(turned, dtype=np.float32)
    total = float(kernel.sum())
    return kernel if total <= 0 else kernel / total


def wiener_deblur(
    img: np.ndarray, length: int, *, angle: float = 0.0, noise: float = 0.03
) -> np.ndarray:
    """Undo a straight-line smear of `length` pixels with a Wiener filter.

    `noise` is the assumed noise-to-signal ratio (a larger value restores less and rings less).
    Only the brightness channel is filtered: deblurring the colour channels separately produces
    red/green fringes that the reader mistakes for characters.
    """
    length = int(length)
    if length < 2 or min(img.shape[:2]) < 8:
        return img.copy()
    kernel = motion_kernel(length, angle)
    kh, kw = kernel.shape
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    channel = ycc[:, :, 0].astype(np.float32)
    h, w = channel.shape
    if kh > h or kw > w:  # kernel larger than the crop: nothing sensible to do
        return img.copy()
    spectrum: np.ndarray = np.zeros((h, w), np.float32)
    spectrum[:kh, :kw] = kernel
    # Centre the kernel, otherwise the restored picture is shifted by half its length.
    spectrum = np.roll(spectrum, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    blur = np.fft.fft2(spectrum)
    restored = np.fft.ifft2(np.conj(blur) * np.fft.fft2(channel) / (np.abs(blur) ** 2 + noise))
    ycc[:, :, 0] = np.clip(np.real(restored), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


# Straight-line smears worth trying, in pixels. The length has to be close to the real smear -
# deblurring a 5 px smear with a 7 px kernel reads worse than the blurred crop itself - and it
# cannot be measured reliably from a plate crop, so the reader tries this ladder and keeps the
# reading it trusts. 3-9 px covers a gate camera up to a plate about 45-160 px wide; a very fast
# vehicle on a wide plate needs the longer kernels, which `deblur_max_px` allows.
LADDER = (3, 5, 7, 9, 11, 13, 15)
LADDER_TOP_PX = 9


def deblur_lengths(
    width: int, max_px: int = MAX_DEBLUR_PX, top_px: int = LADDER_TOP_PX
) -> tuple[int, ...]:
    """Smear lengths to try for a crop `width` pixels wide, longest last.

    A plate is about ten characters wide, so a smear longer than a fifth of the crop would eat
    characters instead of sharpening them; and below ~24 px there is no room to undo anything.
    """
    if int(width) < 24:
        return ()
    limit = min(int(max_px), max(3, int(width) // 5), max(int(top_px), 3))
    return tuple(length for length in LADDER if length <= limit)


def deblur_variants(
    img: np.ndarray,
    *,
    max_px: int = MAX_DEBLUR_PX,
    top_px: int = LADDER_TOP_PX,
    angle: float = 0.0,
) -> list[tuple[int, np.ndarray]]:
    """Deblurred copies of `img`, one per smear length tried (longest last)."""
    if img is None or img.size == 0:
        return []
    return [
        (length, wiener_deblur(img, length, angle=angle))
        for length in deblur_lengths(img.shape[1], max_px, top_px)
    ]


def upscale(
    img: np.ndarray, min_width: int = DEFAULT_UPSCALE_WIDTH, max_scale: float = 4.0
) -> tuple[np.ndarray, float]:
    """`img` enlarged until it is at least `min_width` wide (never more than `max_scale`).

    Cubic interpolation keeps the character edges straighter than bilinear, and a very slight
    unsharp pass after enlarging compensates for the softening that any interpolation adds.
    """
    if img is None or img.size == 0:
        return img, 1.0
    h, w = img.shape[:2]
    if w <= 0 or h <= 0:
        return img, 1.0
    scale = min(max_scale, max(1.0, min_width / float(w)))
    if scale <= 1.001:
        return img, 1.0
    bigger = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)
    return unsharp_mask(bigger, amount=0.8, radius=3), scale


def binarize(img: np.ndarray) -> np.ndarray:
    """Local (adaptive) threshold of the crop, returned as 3 channels for the reader.

    Used when characters and background are almost equally bright: the threshold is computed per
    neighbourhood, so glare in one corner does not wash out the rest of the plate.
    """
    gray = _gray(img)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    block = max(3, (min(gray.shape[:2]) // 2) | 1)  # odd, about half the crop
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 8
    )
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def stack(
    crops: list[np.ndarray], *, upscale_factor: int = 2, max_shift_frac: float = 0.25
) -> np.ndarray | None:
    """Average several frames of one plate after aligning them; None if fewer than two match.

    Alignment is a plain translation found by phase correlation, which is all a plate needs
    between two frames a fraction of a second apart (turning and scale change are handled by the
    plate detector's box, not here). Frames that would need a shift larger than a quarter of the
    crop are not the same plate and are skipped - a wrong frame would blur the average.
    """
    images = [c for c in crops if c is not None and c.size and min(c.shape[:2]) >= 8]
    if len(images) < 2:
        return None
    h, w = images[0].shape[:2]
    level = max(1, int(upscale_factor))
    reference = images[0]
    ref_gray = _gray(reference).astype(np.float32)
    total = cv2.resize(reference, (w * level, h * level), interpolation=cv2.INTER_CUBIC).astype(
        np.float32
    )
    used = 1
    limit = max(h, w) * max_shift_frac
    for other in images[1:]:
        frame = (
            other
            if other.shape[:2] == (h, w)
            else cv2.resize(other, (w, h), interpolation=cv2.INTER_AREA)
        )
        (dx, dy), response = cv2.phaseCorrelate(ref_gray, _gray(frame).astype(np.float32))
        if response < 0.05 or abs(dx) > limit or abs(dy) > limit:
            continue
        enlarged = cv2.resize(frame, (w * level, h * level), interpolation=cv2.INTER_CUBIC)
        shifted = cv2.warpAffine(
            enlarged,
            np.array([[1, 0, -dx * level], [0, 1, -dy * level]], dtype=np.float32),
            (w * level, h * level),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        total += shifted.astype(np.float32)
        used += 1
    if used < 2:
        return None
    return np.clip(total / used, 0, 255).astype(np.uint8)


__all__ = [
    "DEFAULT_UPSCALE_WIDTH",
    "LADDER",
    "MAX_DEBLUR_PX",
    "binarize",
    "deblur_lengths",
    "deblur_variants",
    "looks_smeared",
    "motion_kernel",
    "stack",
    "streak",
    "unsharp_mask",
    "upscale",
    "wiener_deblur",
]
