"""PaddleOCR (PP-OCR) as the main plate reader, with fast-plate-ocr kept as fallback.

The gate ships fast-plate-ocr today (bundled ONNX, offline, 2 ms per crop). PP-OCR rec is usually
better on hard crops (motion blur, night, low resolution), so this module adds it as an *option*:

- `ocr.engine = "fast"`            fast-plate-ocr only (default: offline, always available);
- `ocr.engine = "paddle"`          PaddleOCR only (falls back to fast-plate-ocr if it cannot load);
- `ocr.engine = "paddle_then_fast"` both, and the better of the two readings wins.

Nothing here is imported at start-up unless the engine setting asks for it, so an install without
paddleocr/paddlepaddle keeps working exactly as before (run with `--engine paddle` only after
`pip install -e .[paddle]`).

What this module adds on top of a raw `paddleocr.PaddleOCR` call:

- recognition only (detection is done by our own plate detector), single line, `lang="en"`;
- the text is restricted to A-Z and 0-9 before voting, so PP-OCR's punctuation and upper/lower
  confusion never reaches the Indian-format check;
- two-line plates (bikes, autos) are split into two lines, read separately and joined top to
  bottom — the same rule the fast reader uses;
- the same variant set (plain, night-enhanced, deblurred, enlarged, straightened) and the same
  `PlateRead` structure, so voting, the review queue and the dashboard do not care which engine
  produced a reading.
"""

# pylint: disable=import-outside-toplevel  # paddleocr / PlateRead load only when needed

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from vision_ai.enhance import enhance_plate
from vision_ai.imaging import (
    brightness,
    deskew,
    has_glare,
    sharpness,
    split_rows,
    upscale_for_ocr,
)
from vision_ai.plates import correct_indian, is_valid_indian

if TYPE_CHECKING:  # detectors imports this module lazily; keep the import one-way at run time
    from vision_ai.detectors import PlateRead

log = logging.getLogger("vision_ai.ocr_paddle")

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
# Modes whose crop was not manufactured by image processing, so they may auto-accept a plate
# (same rule as the fast reader: deblurred/enlarged/straightened crops may only support a number).
PLAIN_MODES = frozenset({"single", "enhanced", "two_row", "two_row_ext"})

Recognizer = Callable[[np.ndarray], "str | Sequence[tuple[str, float]]"]


def clean_text(text: str) -> str:
    """Upper-case, A-Z/0-9 only (what the Indian format check and voting expect)."""
    return "".join(ch for ch in (text or "").upper() if ch in ALPHABET)


class PaddlePlateReader:
    """PP-OCR recogniser wrapped in the `PlateReader` interface.

    `recognizer` may be given directly (a callable taking a BGR crop and returning either the
    text or `[(text, score), ...]`). That is how the tests run without paddleocr installed, and
    how a different PP-OCR export can be plugged in without touching the pipeline.
    """

    name = "paddle-ppocr"

    def __init__(
        self,
        *,
        recognizer: Recognizer | None = None,
        lang: str = "en",
        use_gpu: bool = False,
        model_dir: str = "",
    ) -> None:
        self._custom = recognizer
        self.lang = lang
        self.use_gpu = use_gpu
        self.model_dir = model_dir
        self._ocr = None
        if recognizer is None:
            self._ocr = self._load(lang, use_gpu, model_dir)

    # ---- loading ----------------------------------------------------------------------------
    @staticmethod
    def _load(lang: str, use_gpu: bool, model_dir: str):
        """Import PaddleOCR lazily; raise ImportError with a readable message when missing."""
        try:
            from importlib import import_module  # noqa: PLC0415

            paddle_ocr_cls = import_module("paddleocr").PaddleOCR
        except Exception as exc:  # any import problem means "not installed"
            raise ImportError(
                "PaddleOCR is not installed. Install the optional extra "
                "(`pip install -e .[paddle]`) or set ocr.engine back to 'fast'."
            ) from exc
        kwargs = {"lang": lang, "use_angle_cls": False, "show_log": False}
        if use_gpu:
            kwargs["use_gpu"] = True
        if model_dir:
            kwargs["rec_model_dir"] = model_dir
        try:
            return paddle_ocr_cls(**kwargs)
        except TypeError:  # PaddleOCR 3.x renamed the flags
            kwargs.pop("show_log", None)
            kwargs.pop("use_angle_cls", None)
            return paddle_ocr_cls(**kwargs)

    @property
    def available(self) -> bool:
        return self._custom is not None or self._ocr is not None

    # ---- one crop ---------------------------------------------------------------------------
    def _recognise(self, img: np.ndarray) -> tuple[str, list[float]]:
        if self._custom is not None:
            out = self._custom(img)
            if isinstance(out, str):
                text, score = out, 0.9
                return clean_text(text), [score] * len(clean_text(text))
            parts = list(out)
            text = "".join(clean_text(t) for t, _ in parts)
            confs = [float(s) for t, s in parts for _ in clean_text(t)]
            return text, confs
        # detection off, classification off: recognition of the crop we already have.
        result = self._ocr.ocr(img, det=False, rec=True, cls=False)  # type: ignore[union-attr]
        best_text, best_score = "", 0.0
        for line in result or []:
            if not line:
                continue
            for item in line:
                if not item:
                    continue
                text, score = item[0], float(item[1]) if len(item) > 1 else 0.0
                text = clean_text(text)
                if score > best_score and text:
                    best_text, best_score = text, score
        # PP-OCR reports one score per line, not per character: every character of a line gets
        # the line's score. (Documented limitation; per-character scores would need the raw
        # logits, which the Python API does not expose.)
        return best_text, [best_score] * len(best_text)

    def _batch(self, images: list[np.ndarray]) -> list[tuple[str, list[float]]]:
        return [self._recognise(img) for img in images]

    # ---- variants + reading -----------------------------------------------------------------
    def _variants(  # noqa: PLR0913 - one keyword per variant switch
        self,
        img: np.ndarray,
        *,
        night: bool,
        deblur: bool,
        deblur_min_sharpness: float,
        deblur_method: str,
        deblur_iterations: int,
        deblur_onnx_model: str,
        night_denoise: bool,
        night_glare_clip: bool,
        two_row_split: bool,
        two_row_max_aspect: float,
        upscale_small_plates: bool,
        upscale_to_px: int,
        deskew_plates: bool,
        deskew_max_deg: float,
        contrast_boost: bool,
        low_light_brightness: float,
    ) -> list[tuple[str, list[np.ndarray]]]:
        variants: list[tuple[str, list[np.ndarray]]] = [("single", [img])]
        work = img
        if (night or deblur) and (brightness(img) < low_light_brightness or has_glare(img)):
            enhanced, info = enhance_plate(
                img,
                night=night,
                deblur_enabled=deblur,
                deblur_min_sharpness=deblur_min_sharpness,
                denoise=night_denoise,
                glare_clip=night_glare_clip,
            )
            if info.night:
                variants.append(("enhanced", [enhanced]))
            if info.deblur:
                variants.append(("deblur", [enhanced]))
        elif deblur and sharpness(img) < deblur_min_sharpness:
            enhanced, info = enhance_plate(
                img,
                night=False,
                deblur_enabled=True,
                deblur_min_sharpness=deblur_min_sharpness,
                onnx_model=deblur_onnx_model,
                deblur_method=deblur_method,
                deblur_iterations=deblur_iterations,
            )
            if info.deblur:
                variants.append(("deblur", [enhanced]))
        if contrast_boost and has_glare(img):
            variants.append(("enhanced", [img]))  # glare-only crop: read it as-is as well
        h, w = img.shape[:2]
        if two_row_split and h > 0 and w / h <= two_row_max_aspect:
            variants.append(("two_row", list(split_rows(img))))
        if upscale_small_plates:
            big = upscale_for_ocr(img, upscale_to_px)
            if big is not None:
                work = big
                variants.append(("upscaled", [big]))
        if deskew_plates:
            straight, angle = deskew(work, deskew_max_deg)
            if angle:
                variants.append(("deskewed", [straight]))
        return variants

    def read(  # noqa: PLR0913 - the same keyword options the fast reader takes
        self,
        plate_img: np.ndarray,
        *,
        det_conf: float = 0.0,
        indian_repair: bool = True,
        low_light_enhance: bool = True,  # noqa: ARG002  # pylint: disable=unused-argument
        contrast_boost: bool = False,
        low_light_brightness: float = 70.0,
        two_row_split: bool = True,
        two_row_max_aspect: float = 2.2,
        upscale_small_plates: bool = False,
        upscale_to_px: int = 64,
        deskew_plates: bool = False,
        deskew_max_deg: float = 18.0,
        extended_img: np.ndarray | None = None,
        deblur: bool = True,
        deblur_min_sharpness: float = 60.0,
        deblur_method: str = "richardson_lucy",
        deblur_iterations: int = 4,
        deblur_onnx_model: str = "",
        night_enhance: bool = True,
        night_denoise: bool = True,
        night_glare_clip: bool = True,
    ) -> PlateRead | None:
        if plate_img is None or plate_img.size == 0 or min(plate_img.shape[:2]) < 4:
            return None
        sharp = sharpness(plate_img)
        variants = self._variants(
            plate_img,
            night=night_enhance,
            deblur=deblur,
            deblur_min_sharpness=deblur_min_sharpness,
            deblur_method=deblur_method,
            deblur_iterations=deblur_iterations,
            deblur_onnx_model=deblur_onnx_model,
            night_denoise=night_denoise,
            night_glare_clip=night_glare_clip,
            two_row_split=two_row_split,
            two_row_max_aspect=two_row_max_aspect,
            upscale_small_plates=upscale_small_plates,
            upscale_to_px=upscale_to_px,
            deskew_plates=deskew_plates,
            deskew_max_deg=deskew_max_deg,
            contrast_boost=contrast_boost,
            low_light_brightness=low_light_brightness,
        )
        candidates = self._candidates(variants, det_conf, sharp, indian_repair)
        if extended_img is not None and extended_img.size and not any(c.valid for c in candidates):
            candidates += self._candidates(
                [("two_row_ext", list(split_rows(extended_img)))], det_conf, sharp, indian_repair
            )
        if not candidates:
            return None
        plain_valid = [c for c in candidates if c.valid and c.mode in PLAIN_MODES]
        pool = plain_valid or [c for c in candidates if c.valid] or candidates
        return max(pool, key=lambda r: (r.valid, r.confidence * (0.5 + 0.5 * r.min_char_conf)))

    def _candidates(
        self,
        variants: list[tuple[str, list[np.ndarray]]],
        det_conf: float,
        sharp: float,
        indian_repair: bool,
    ) -> list[PlateRead]:
        # Imported here: detectors imports this module lazily, a module-level import would cycle.
        from vision_ai.detectors import PlateRead  # noqa: PLC0415

        flat = [img for _, imgs in variants for img in imgs]
        results = self._batch(flat)
        out: list[PlateRead] = []
        idx = 0
        for mode, imgs in variants:
            parts = results[idx : idx + len(imgs)]
            idx += len(imgs)
            raw = "".join(t for t, _ in parts)
            confs = [c for _, cs in parts for c in cs]
            if not raw or not confs:
                continue
            norm = clean_text(raw)
            char_confs = confs[: len(norm)]
            if not norm:
                continue
            corrected = correct_indian(norm) if indian_repair else norm
            out.append(
                PlateRead(
                    raw=raw,
                    normalized=norm,
                    corrected=corrected,
                    char_confs=[round(float(c), 4) for c in char_confs],
                    confidence=float(np.mean(char_confs)),
                    min_char_conf=float(min(char_confs)),
                    det_conf=det_conf,
                    sharpness=sharp,
                    mode=mode,
                    valid=is_valid_indian(corrected),
                )
            )
        return out


class ChainReader:
    """Two readers, one answer: the better reading wins; the other is the fallback.

    `read()` returns the reading with the higher `(valid, confidence x weakest character)` — the
    same ranking the single readers use — so a PP-OCR read that is worse than the fast one never
    makes the result worse. Errors from either reader are logged and ignored.
    """

    def __init__(self, readers: Sequence[object], *, names: Sequence[str] | None = None) -> None:
        self.readers = list(readers)
        self.names = list(
            names or [getattr(r, "name", f"reader{i}") for i, r in enumerate(readers)]
        )
        self.name = "+".join(self.names)

    def read(self, plate_img: np.ndarray, **kwargs) -> PlateRead | None:
        best: PlateRead | None = None
        for name, reader in zip(self.names, self.readers, strict=False):
            try:
                read = reader.read(plate_img, **kwargs)  # type: ignore[attr-defined]
            except Exception as exc:  # pylint: disable=broad-exception-caught
                # One engine failing must not stop the gate.
                log.warning("%s read failed: %s", name, exc)
                continue
            if read is None:
                continue
            read.extras["engine"] = name
            if best is None or (read.valid, read.confidence * (0.5 + 0.5 * read.min_char_conf)) > (
                best.valid,
                best.confidence * (0.5 + 0.5 * best.min_char_conf),
            ):
                best = read
        return best


def build_paddle_reader(
    *,
    recognizer: Recognizer | None = None,
    lang: str = "en",
    use_gpu: bool = False,
    model_dir: str = "",
) -> PaddlePlateReader | None:
    """The PP-OCR reader, or None when paddleocr is not installed (the caller then falls back)."""
    try:
        reader = PaddlePlateReader(
            recognizer=recognizer, lang=lang, use_gpu=use_gpu, model_dir=model_dir
        )
    except ImportError as exc:
        log.warning("PaddleOCR unavailable: %s", exc)
        return None
    return reader
