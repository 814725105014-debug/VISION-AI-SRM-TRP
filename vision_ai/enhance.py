"""Plate-crop enhancement: motion deblurring and night/glare handling.

Only plate crops are ever touched here, never a whole frame, and only when the crop's own
statistics say it needs it (a blur score, a brightness/saturation/glare reading). Two steps:

- **Deblur** (motion blur from a vehicle crossing at speed). A line point-spread function is
  estimated from the dominant gradient direction and a small set of candidate lengths; each
  candidate is deconvolved and the sharpest result is kept (Richardson-Lucy by default, Wiener or
  a plain unsharp mask are the cheap alternatives). A small ONNX deblurring model (NAFNet,
  DeblurGAN-v2, …) can be dropped in instead; it is used only when the file is configured and
  present, and the classical path stays the fallback.
- **Night**: gamma correction plus CLAHE on the L channel, a light denoise (bilateral for small
  crops, fastNlMeans otherwise) and headlight-glare handling (saturated regions are clipped and
  the highlights are compressed before the gamma lift, so the plate does not turn into one white
  blob). The steps that run are chosen from the crop's brightness, saturation and glare share.

Everything here is plain OpenCV + NumPy on CPU (no new dependency) and works on crops of
50-300 px, which is where the time is negligible next to the OCR model itself.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger("vision_ai.enhance")

# Saturation level that counts as blown out (headlights, direct sun).
GLARE_PIXEL = 245
# Candidate point-spread-function lengths, in pixels, tried for a blurred crop.
PSF_LENGTHS = (5, 11)  # two candidates keep RL under ~40 ms on a gate PC
PSF_ANGLES = 12  # orientation histogram bins (0..180 degrees)
DEBLUR_METHODS = ("richardson_lucy", "wiener", "unsharp")


@dataclass(frozen=True)
class CropStats:
    """What the enhancement step needs to know about one plate crop."""

    sharpness: float  # variance of the Laplacian; low = blurred
    brightness: float  # mean grey level, 0..255
    contrast: float  # standard deviation of the grey level
    saturation: float  # mean HSV saturation, 0..255
    glare_share: float  # share of pixels at or above GLARE_PIXEL

    @property
    def dark(self) -> bool:
        return self.brightness < 70.0

    @property
    def noisy(self) -> bool:
        return self.saturation < 20.0 and self.brightness < 110.0

    @property
    def glaring(self) -> bool:
        return self.glare_share > 0.10


@dataclass
class EnhanceInfo:
    """Which steps actually ran on a crop (kept on the reading for the review screen)."""

    night: bool = False
    deblur: bool = False
    method: str = ""
    psf_length: int = 0
    psf_angle: float = 0.0
    sharpness_before: float = 0.0
    sharpness_after: float = 0.0
    brightness_before: float = 0.0
    onnx: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        out: dict[str, Any] = {
            "night": self.night,
            "deblur": self.deblur,
            "sharpness_before": round(self.sharpness_before, 2),
            "sharpness_after": round(self.sharpness_after, 2),
            "brightness_before": round(self.brightness_before, 2),
        }
        if self.deblur:
            out.update(method=self.method, psf_length=self.psf_length, psf_angle=self.psf_angle)
        if self.onnx:
            out["onnx"] = True
        if self.notes:
            out["notes"] = list(self.notes)
        return out


# ---- crop statistics ------------------------------------------------------------------------
def _grey(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def stats(img: np.ndarray) -> CropStats:
    """Blur, brightness, contrast, saturation and glare share of one crop."""
    if img is None or img.size == 0:
        return CropStats(0.0, 0.0, 0.0, 0.0, 0.0)
    grey = _grey(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if img.ndim == 3 else None
    return CropStats(
        sharpness=float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        brightness=float(grey.mean()),
        contrast=float(grey.std()),
        saturation=float(hsv[:, :, 1].mean()) if hsv is not None else 0.0,
        glare_share=float((grey >= GLARE_PIXEL).mean()),
    )


# ---- point-spread function ------------------------------------------------------------------
def estimate_psf_angle(grey: np.ndarray) -> float:
    """Dominant gradient direction in degrees (0 = horizontal), i.e. the blur direction.

    A motion-blurred plate keeps its edges perpendicular to the direction it moved, so the
    direction with the most gradient energy is the motion direction. Falls back to 0 when there
    is no clear winner (an unblurred crop).
    """
    gx = cv2.Sobel(grey.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    bins = np.linspace(0.0, 180.0, PSF_ANGLES + 1)
    hist, _ = np.histogram(ang, bins=bins, weights=mag)
    if hist.sum() <= 0:
        return 0.0
    best = int(np.argmax(hist))
    return float((bins[best] + bins[best + 1]) / 2.0)


def line_psf(length: int, angle_deg: float) -> np.ndarray:
    """A line of `length` pixels at `angle_deg`, normalised to sum 1 (a motion-blur kernel)."""
    length = max(3, int(length) | 1)  # odd, so the line has a centre
    size = max(3, length + 2)
    kernel = np.zeros((size, size), np.float32)
    centre = size // 2
    rad = np.radians(angle_deg)
    dx, dy = np.cos(rad), np.sin(rad)
    half = (length - 1) / 2.0
    for step in np.linspace(-half, half, length * 3):
        x = round(centre + dx * step)
        y = round(centre + dy * step)
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] += 1.0
    total = kernel.sum()
    return kernel / total if total else kernel


# ---- deconvolution ---------------------------------------------------------------------------
def _convolve(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """`same`-size convolution through the FFT.

    A motion kernel is large (11-13 px along one direction), and OpenCV's direct filter costs
    ~2.5 ms per call on a plate crop — six Richardson-Lucy iterations then take 100+ ms. The FFT
    path is ~10x faster for these kernels and keeps the deblurring inside the OCR budget. The
    image is edge-padded first so the wrap-around does not paint the far side of the plate into
    the near side.
    """
    h, w = img.shape
    ph, pw = kernel.shape
    top, left = ph // 2, pw // 2
    padded = np.pad(img, ((top, ph - 1 - top), (left, pw - 1 - left)), mode="edge")
    size = (padded.shape[0] + ph - 1, padded.shape[1] + pw - 1)
    f = np.fft.rfft2(padded, size)
    k = np.fft.rfft2(kernel.astype(np.float64), size)
    full = np.fft.irfft2(f * k, size)
    start_y, start_x = ph - 1, pw - 1
    out = full[start_y : start_y + h, start_x : start_x + w]
    return out.astype(np.float32)


def richardson_lucy(
    grey: np.ndarray, psf: np.ndarray, iterations: int = 4, *, eps: float = 1e-3
) -> np.ndarray:
    """Richardson-Lucy deconvolution of a single-channel image (the standard, non-blind form)."""
    obs = grey.astype(np.float32) / 255.0
    obs = np.clip(obs, eps, 1.0)
    est = obs.copy()
    flipped = psf[::-1, ::-1]
    for _ in range(max(1, iterations)):
        conv = _convolve(est, psf)
        ratio = obs / np.clip(conv, eps, None)
        est = est * _convolve(ratio, flipped)
        est = np.clip(est, 0.0, 1.0)
    return (est * 255.0).astype(np.uint8)


def wiener(grey: np.ndarray, psf: np.ndarray, *, snr: float = 0.02) -> np.ndarray:
    """Wiener deconvolution (frequency domain). Faster than RL, a little noisier on text."""
    img = grey.astype(np.float32)
    pad = np.zeros_like(img)
    ph, pw = psf.shape
    pad[:ph, :pw] = psf
    pad = np.roll(pad, (-(ph // 2), -(pw // 2)), axis=(0, 1))
    h = np.fft.fft2(pad)
    g = np.fft.fft2(img)
    out = np.conj(h) / (np.abs(h) ** 2 + snr) * g
    return np.clip(np.real(np.fft.ifft2(out)), 0, 255).astype(np.uint8)


def unsharp(grey: np.ndarray, *, amount: float = 1.5, radius: float = 1.2) -> np.ndarray:
    """Cheap unsharp mask: the fallback when deconvolution is off or the crop is tiny."""
    blur = cv2.GaussianBlur(grey, (0, 0), radius)
    return cv2.addWeighted(grey, 1.0 + amount, blur, -amount, 0)


def _sharpness(grey: np.ndarray) -> float:
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def deblur(
    img: np.ndarray,
    *,
    method: str = "richardson_lucy",
    iterations: int = 6,
    angle: float | None = None,
) -> tuple[np.ndarray, EnhanceInfo]:
    """Deblur one plate crop and report what was done.

    The direction comes from the crop's gradient histogram; the length is picked from
    `PSF_LENGTHS` by keeping the candidate whose result measures sharpest. Working on the L
    channel only keeps the plate's colour (some plates are yellow/white) and the cost low.
    """
    info = EnhanceInfo(sharpness_before=_sharpness(_grey(img)))
    if img is None or img.size == 0 or min(img.shape[:2]) < 6:
        return img, info
    grey = _grey(img)
    estimated = estimate_psf_angle(grey) if angle is None else angle
    # The gradient histogram can pick up the plate's character edges instead of the direction the
    # vehicle moved, so the perpendicular direction is tried as well and the sharper result wins.
    angles = [estimated] if angle is not None else [estimated, (estimated + 90.0) % 180.0]
    best_img, best_score, best_len = img, info.sharpness_before, 0
    best_angle = estimated
    # Stop as soon as a candidate has doubled the blur score: more candidates only add time.
    target = info.sharpness_before * 2.0
    for candidate in angles:
        for length in PSF_LENGTHS:
            psf = line_psf(length, candidate)
            if method == "wiener":
                out = wiener(grey, psf)
            elif method == "unsharp":
                out = unsharp(grey)
            else:
                out = richardson_lucy(grey, psf, iterations)
            score = _sharpness(out)
            if score > best_score:
                best_img, best_score, best_len, best_angle = out, score, length, candidate
        if best_score >= target:
            break
    if best_len == 0:  # nothing improved: keep the crop, say so
        info.method = method
        info.notes.append("no candidate improved the blur score")
        return img, info
    out = best_img
    if img.ndim == 3:  # put the sharpened L back, keep colour
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = out
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    info.deblur = True
    info.method = method
    info.psf_length = best_len
    info.psf_angle = round(best_angle, 1)
    info.sharpness_after = best_score
    return out, info


# ---- night / glare ---------------------------------------------------------------------------
def night_enhance(
    img: np.ndarray,
    *,
    denoise: bool = True,
    glare_clip: bool = True,
    max_gain: float = 2.6,
) -> tuple[np.ndarray, EnhanceInfo]:
    """Low-light plate handling: clip glare, gamma-lift, CLAHE on L, light denoise."""
    info = EnhanceInfo(brightness_before=stats(img).brightness if img is not None else 0.0)
    if img is None or img.size == 0:
        return img, info
    out = img
    if glare_clip:
        # Compress the top of the range instead of clipping it flat: a headlight blob keeps some
        # structure, so the deconvolution and the OCR still see an edge.
        out = np.clip(out, 0, 250).astype(np.uint8)
        over = out >= 245
        if over.any():
            out = out.astype(np.float32)
            out[over] *= 0.75
            out = np.clip(out, 0, 255).astype(np.uint8)
    mean = float(_grey(out).mean())
    if mean < 110.0:  # only lift what is actually dark
        gain = float(np.clip(140.0 / max(mean, 1.0), 1.0, max_gain))
        gamma = 1.0 / gain
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], np.uint8)
        out = cv2.LUT(out, lut)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if denoise:
        h, w = out.shape[:2]
        if h * w <= 40000:  # plate crops: bilateral is quick and keeps character edges
            out = cv2.bilateralFilter(out, 5, 40, 40)
        else:  # pragma: no cover - only for very large crops
            out = cv2.fastNlMeansDenoisingColored(out, None, 3, 3, 7, 21)
    info.night = True
    return out, info


# ---- optional ONNX deblurring model ----------------------------------------------------------
class OnnxDeblur:
    """A small deblurring network (NAFNet / DeblurGAN-v2 export) as an optional switch.

    The model is expected to take one 0..1 NCHW float image and return the same size. It is only
    loaded when `ocr.deblur_onnx_model` points at a real file; any failure is logged once and the
    classical deblurrer is used instead, so an install without the model behaves exactly as before.
    """

    def __init__(self, path: str | Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

        self.path = Path(path)
        self.session = ort.InferenceSession(
            str(self.path), providers=providers or ["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self._warned = False

    def __call__(self, img: np.ndarray) -> np.ndarray:
        shape = self.session.get_inputs()[0].shape
        h = int(shape[2]) if isinstance(shape[2], int) else img.shape[0]
        w = int(shape[3]) if isinstance(shape[3], int) else img.shape[1]
        work = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
        grey = _grey(work).astype(np.float32)[None, None] / 255.0
        out = self.session.run(None, {self.input_name: grey})[0]
        out = np.clip(np.squeeze(out), 0, 1) * 255.0
        out = out.astype(np.uint8)
        if out.shape[:2] != img.shape[:2]:  # put it back at the crop's own size
            out = cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        return out if img.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


_ONNX_CACHE: dict[str, OnnxDeblur | str] = {}


def onnx_deblur(path: str | Path, providers: list[str] | None = None) -> OnnxDeblur | None:
    """Load (once) the optional deblur model; None when it is not configured or cannot load."""
    key = str(path)
    cached = _ONNX_CACHE.get(key)
    if isinstance(cached, OnnxDeblur):
        return cached
    if isinstance(cached, str):  # already failed once; do not retry on every crop
        return None
    if not key:
        return None
    try:
        model = OnnxDeblur(key, providers)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # A broken optional model must never stop the gate.
        log.warning("Deblur model %s not usable (%s); using classical deblurring", key, exc)
        _ONNX_CACHE[key] = str(exc)
        return None
    _ONNX_CACHE[key] = model
    return model


# ---- one entry point for the reader ----------------------------------------------------------
def enhance_plate(  # noqa: PLR0913 - one keyword per enhancement switch
    img: np.ndarray,
    *,
    night: bool = True,
    deblur_enabled: bool = True,
    deblur_min_sharpness: float = 60.0,
    deblur_method: str = "richardson_lucy",
    deblur_iterations: int = 4,
    onnx_model: str = "",
    denoise: bool = True,
    glare_clip: bool = True,
) -> tuple[np.ndarray, EnhanceInfo]:
    """Night handling first, then deblurring, each only when the crop's stats ask for it."""
    out = img
    info = EnhanceInfo()
    if img is None or img.size == 0:
        return out, info
    before = stats(img)
    if night and (before.dark or before.glaring or before.noisy):
        out, night_info = night_enhance(out, denoise=denoise, glare_clip=glare_clip)
        info.night = True
        info.brightness_before = night_info.brightness_before
    after_night = stats(out)
    # A very large crop (a close-up plate filling the screen) is not where deblurring pays: the
    # cost grows with the area while a big plate is readable anyway.
    if deblur_enabled and after_night.sharpness < deblur_min_sharpness and img.size <= 60000:
        model = onnx_deblur(onnx_model) if onnx_model else None
        if model is not None:
            try:
                sharp_before = after_night.sharpness
                out = model(out)
                info.deblur = True
                info.onnx = True
                info.method = "onnx"
                info.sharpness_before = sharp_before
                info.sharpness_after = stats(out).sharpness
            except Exception as exc:  # pylint: disable=broad-exception-caught
                # Fall back to the classical deconvolution.
                log.warning("Deblur model failed on a crop (%s); using classical", exc)
                model = None
        if model is None:
            out, deblur_info = deblur(out, method=deblur_method, iterations=deblur_iterations)
            info.deblur = deblur_info.deblur
            info.method = deblur_info.method
            info.psf_length = deblur_info.psf_length
            info.psf_angle = deblur_info.psf_angle
            info.sharpness_before = deblur_info.sharpness_before
            info.sharpness_after = deblur_info.sharpness_after
            info.notes.extend(deblur_info.notes)
    return out, info
