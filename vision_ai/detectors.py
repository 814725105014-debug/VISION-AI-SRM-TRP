"""Model wrappers: vehicle detector (YOLOX ONNX), plate detector and plate reader (OCR).

All three load from local files only (see `vision_ai.models`). Each is a small class with a
`predict`/`read` method, so a different model can be dropped in later without touching the engine.
"""
# pylint: disable=import-outside-toplevel  # heavy/optional modules load only when needed

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from vision_ai import models
from vision_ai.enhance import enhance_plate
from vision_ai.enhance import stats as crop_stats
from vision_ai.imaging import (
    Box,
    boost_contrast,
    brightness,
    crop,
    deskew,
    enhance_low_light,
    has_glare,
    sharpness,
    split_rows,
    upscale_for_ocr,
)
from vision_ai.plates import correct_indian, is_valid_indian

log = logging.getLogger("vision_ai.detectors")

# Vehicle categories the system knows about. The bundled COCO models can only produce car,
# motorcycle, bus, truck and bicycle; scooter, van and auto-rickshaw need a custom-trained model
# (they currently arrive as motorcycle / car / truck or car respectively).
VEHICLE_TYPES = (
    "motorcycle",
    "scooter",
    "car",
    "bus",
    "van",
    "truck",
    "auto_rickshaw",
    "bicycle",
    "unknown",
)
COCO_VEHICLES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
# Reading modes that may auto-accept a plate. They come either from the plain plate crop or from a
# crop the plate *detector* found again (the turned second look "tilt+15" / the zoomed two-wheeler
# look "tilt+0"): there the plate was detected, not manufactured by image processing. Only the
# enlarged ("upscaled") and straightened ("deskewed") variants are excluded: they may support a
# number but never auto-accept one on their own, because a processed wrong crop can easily turn
# into a valid-looking number (docs/reports/VISION_AI_v0.10_Update.md, v0.11).
PLAIN_READ_MODES = frozenset({"single", "enhanced", "night", "two_row", "two_row_ext"})
TWO_WHEELER_LABELS = frozenset({"motorcycle", "scooter", "bicycle", "auto_rickshaw"})
# Below this grey-level standard deviation a crop carries no character structure (a flat patch),
# so night enhancement and deblurring are skipped: they can only add artefacts.
MIN_ENHANCE_CONTRAST = 8.0


def is_plain_read(mode: str) -> bool:
    """True for a reading that may auto-accept (see PLAIN_READ_MODES)."""
    return mode in PLAIN_READ_MODES or mode.startswith(("tilt", "zoom"))


@dataclass
class Detection:
    box: Box
    confidence: float
    label: str


def onnx_providers(preference: str = "auto") -> list[str]:
    """Execution providers in priority order, limited to what this machine actually has."""
    import onnxruntime as ort  # noqa: PLC0415

    available = ort.get_available_providers()
    wanted = {
        "cuda": ["CUDAExecutionProvider"],
        "directml": ["DmlExecutionProvider"],
        "openvino": ["OpenVINOExecutionProvider"],
        "cpu": [],
        "auto": ["CUDAExecutionProvider", "DmlExecutionProvider", "OpenVINOExecutionProvider"],
    }[preference]
    chosen = [p for p in wanted if p in available]
    if preference not in ("auto", "cpu") and not chosen:
        log.warning(
            "Execution provider '%s' is not available here; using CPU. Available: %s",
            preference,
            available,
        )
    return [*chosen, "CPUExecutionProvider"]


def session_options():
    """ONNX Runtime options shared by every model.

    Each camera runs recognition on its own thread. Left at the defaults, every model would use
    all CPU cores and spin while waiting, so several cameras (plus the video decoding) fight over
    the same cores and the live picture stutters. Half the cores per model, without spinning,
    keeps decoding and playback smooth while the models still run in parallel."""
    import onnxruntime as ort  # noqa: PLC0415

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return opts


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Plain IoU non-maximum suppression over xyxy boxes."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        overlap = np.where(union > 0, inter / np.maximum(union, 1e-9), 0)
        order = order[1:][overlap <= iou]
    return keep


class VehicleDetector(Protocol):
    name: str

    def predict(self, frame: np.ndarray) -> list[Detection]: ...


class YoloxVehicleDetector:
    """YOLOX (Apache-2.0) exported to ONNX, COCO classes. Pre/post-processing follows the
    official YOLOX ONNX demo: top-left letterbox padded with 114, raw grid decoding, NMS."""

    def __init__(  # noqa: PLR0913 - one keyword option per detection setting
        self,
        model_path: str | Path,
        *,
        name: str = "yolox",
        conf: float = 0.35,
        iou: float = 0.45,
        classes: list[str] | None = None,
        class_conf: dict[str, float] | None = None,
        tiling: str = "off",
        tile_grid: int = 2,
        tile_overlap: float = 0.12,
        tile_min_frame_width: int = 960,
        tile_min_interval_s: float = 0.0,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort  # noqa: PLC0415

        self.name = name
        self.conf = conf
        self.iou = iou
        self.classes = set(classes or ["car", "motorcycle", "bus", "truck"])
        # One threshold per class id. Motorcycles score far lower than cars at the same
        # distance, so a single 0.35 threshold lost them; the per-class values are settings.
        self.thresholds = {cid: conf for cid in COCO_VEHICLES}
        for label, value in (class_conf or {}).items():
            for cid, lname in COCO_VEHICLES.items():
                if lname == label:
                    self.thresholds[cid] = float(value)
        self.tiling = tiling
        self.tile_grid = tile_grid
        self.tile_overlap = tile_overlap
        self.tile_min_frame_width = tile_min_frame_width
        # The tiled pass costs tile_grid^2 extra inferences. A fast vehicle entering an empty
        # gate looks "empty" to the full pass on every frame, so without this cap the slowest
        # frames would land exactly when the vehicle crosses.
        self.tile_min_interval_s = tile_min_interval_s
        self._last_tile = 0.0
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options(),
            providers=providers or ["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = (int(inp.shape[2]), int(inp.shape[3]))
        self._grids, self._strides = self._make_grids(self.size)

    @staticmethod
    def _make_grids(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        grids, strides = [], []
        for stride in (8, 16, 32):
            hs, ws = size[0] // stride, size[1] // stride
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grid = np.stack((xv, yv), 2).reshape(-1, 2)
            grids.append(grid)
            strides.append(np.full((grid.shape[0], 1), stride))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def _predict_one(
        self,
        frame: np.ndarray,
        offset: tuple[int, int] = (0, 0),
        tile: tuple[int, int] | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> list[Detection]:
        """Detections in one image (the frame, or one tile of it), mapped back into frame
        coordinates. `tile` is the tile's (width, height) when this is a tile pass."""
        h, w = frame.shape[:2]
        ih, iw = self.size
        ratio = min(ih / h, iw / w)
        resized = cv2.resize(
            frame, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR
        )
        padded = np.full((ih, iw, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        blob = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        out = self.session.run(None, {self.input_name: blob})[0][0]

        xy = (out[:, :2] + self._grids) * self._strides
        wh = np.exp(np.clip(out[:, 2:4], -10, 10)) * self._strides
        scores_all = out[:, 4:5] * out[:, 5:]
        cls_ids = scores_all.argmax(1)
        scores = scores_all[np.arange(len(cls_ids)), cls_ids]
        wanted_ids = [cid for cid, label in COCO_VEHICLES.items() if label in self.classes]
        class_thr = np.full(80, self.conf, dtype=np.float32)
        for cid, value in self.thresholds.items():
            class_thr[cid] = value
        thresholds = class_thr[cls_ids]
        mask = (scores >= thresholds) & np.isin(cls_ids, wanted_ids)
        if not mask.any():
            return []
        xy, wh, scores, cls_ids = xy[mask], wh[mask], scores[mask], cls_ids[mask]
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1) / ratio
        # Class-agnostic NMS: one vehicle should not be both a "car" and a "truck".
        keep = _nms(boxes, scores, self.iou)
        ox, oy = offset
        dets = []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            if (
                tile is not None
                and frame_size is not None
                and self._cut_by_tile((x1, y1, x2, y2), tile, offset, frame_size)
            ):
                continue  # it continues into a neighbouring tile: that tile or the frame has it
            box = (
                max(0, int(x1) + ox),
                max(0, int(y1) + oy),
                min(w + ox, int(x2) + ox),
                min(h + oy, int(y2) + oy),
            )
            if box[2] > box[0] and box[3] > box[1]:
                dets.append(Detection(box, float(scores[i]), COCO_VEHICLES[int(cls_ids[i])]))
        return dets

    @staticmethod
    def _cut_by_tile(
        box: tuple[float, float, float, float],
        tile: tuple[int, int],
        offset: tuple[int, int],
        frame_size: tuple[int, int],
    ) -> bool:
        """True when a detection touches an *inner* tile border, i.e. the vehicle continues in
        the next tile and would otherwise be detected twice or as half a vehicle. A border that
        is also the border of the picture does not count: a vehicle half in view is still kept."""
        tw, th = tile
        fw, fh = frame_size
        ox, oy = offset
        edge = 2.0
        cut_x = (box[0] <= edge and ox > 0) or (box[2] >= tw - edge and ox + tw < fw)
        cut_y = (box[1] <= edge and oy > 0) or (box[3] >= th - edge and oy + th < fh)
        return bool(cut_x or cut_y)

    def _tiles(
        self, frame: np.ndarray
    ) -> list[tuple[np.ndarray, tuple[int, int], tuple[int, int]]]:
        """(tile image, (x, y) offset, (width, height)) for a grid with overlap."""
        h, w = frame.shape[:2]
        n = max(1, self.tile_grid)
        if n == 1:
            return []
        tw, th = w // n, h // n
        pad_x, pad_y = int(tw * self.tile_overlap), int(th * self.tile_overlap)
        out = []
        for row in range(n):
            for col in range(n):
                x1, y1 = col * tw, row * th
                x2, y2 = min(w, x1 + tw + pad_x), min(h, y1 + th + pad_y)
                x1, y1 = max(0, x2 - tw - 2 * pad_x), max(0, y2 - th - 2 * pad_y)
                tile = frame[y1:y2, x1:x2]
                if tile.size:
                    out.append((tile, (x1, y1), (x2 - x1, y2 - y1)))
        return out

    def predict(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        dets = self._predict_one(frame)
        if not self._tiling_due(frame, dets):
            return dets
        self._last_tile = time.monotonic()
        extra: list[Detection] = []
        for tile, offset, size in self._tiles(frame):
            extra += self._predict_one(tile, offset, tile=size, frame_size=(w, h))
        if not extra:
            return dets
        # Merge the passes. A duplicate (same vehicle found by both) overlaps heavily, so the
        # merge IoU is higher than the in-pass NMS: two genuinely overlapping vehicles stay.
        boxes = np.array([[*d.box] for d in dets + extra], dtype=np.float32)
        scores = np.array([d.confidence for d in dets + extra], dtype=np.float32)
        keep = _nms(boxes, scores, max(0.55, self.iou))
        merged = [dets[i] if i < len(dets) else extra[i - len(dets)] for i in keep]
        return [
            Detection(
                (
                    max(0, d.box[0]),
                    max(0, d.box[1]),
                    min(w, d.box[2]),
                    min(h, d.box[3]),
                ),
                d.confidence,
                d.label,
            )
            for d in merged
        ]

    def _tiling_due(self, frame: np.ndarray, dets: list[Detection]) -> bool:
        """Whether the second, zoomed pass should run for this frame."""
        if self.tiling == "off" or self.tile_grid <= 1:
            return False
        if self.tile_min_frame_width and frame.shape[1] < self.tile_min_frame_width:
            return False
        if (
            self.tile_min_interval_s
            and time.monotonic() - self._last_tile < self.tile_min_interval_s
        ):
            return False
        if self.tiling == "always":
            return True
        return not dets  # "when_empty": nothing found at full size, so look closer


class PlateDetector:
    """YOLOv9-t licence-plate detector (open-image-models, MIT), loaded from a local file."""

    def __init__(
        self, model_path: str | Path, *, conf: float = 0.4, providers: list[str] | None = None
    ) -> None:
        from open_image_models import create_detector  # noqa: PLC0415

        self.name = "yolo-v9-t-384-plate"
        self.conf = conf
        self._det = create_detector(
            Path(model_path),
            backend="yolo_v9",
            class_labels=("License Plate",),
            conf_thresh=conf,
            providers=providers,
            sess_options=session_options(),
        )

    def predict(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        out = []
        dets: list[Any] = self._det.predict(frame)  # one image in, one flat list out
        for d in dets:
            b = d.bounding_box
            box = (max(0, int(b.x1)), max(0, int(b.y1)), min(w, int(b.x2)), min(h, int(b.y2)))
            if box[2] > box[0] and box[3] > box[1] and d.confidence >= self.conf:
                out.append(Detection(box, float(d.confidence), "plate"))
        return out


@dataclass
class PlateRead:
    """One OCR reading of one plate crop, with everything needed for voting and auditing."""

    raw: str  # exactly what the OCR model returned
    normalized: str  # upper-case alphanumerics
    corrected: str  # after Indian look-alike repair (equals normalized when repair is off)
    char_confs: list[float]  # one per character of `raw` (padding slots removed)
    confidence: float  # mean of char_confs
    min_char_conf: float
    det_conf: float = 0.0
    sharpness: float = 0.0
    mode: str = (
        "single"  # single | enhanced | two_row | two_row_ext | upscaled | deskewed | zoom | tilt..
    )
    valid: bool = False
    ts: float = 0.0
    extras: dict = field(default_factory=dict)

    @property
    def plain(self) -> bool:
        """True for a reading that may auto-accept (see `is_plain_read`)."""
        return is_plain_read(self.mode)


class PlateReader:
    """fast-plate-ocr (MIT) recognizer plus plate-image handling: low-light enhancement,
    blur measurement and a two-row reading for squarish (motorcycle) plates."""

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path,
        *,
        name: str = "cct-xs-v2-global",
        providers: list[str] | None = None,
    ) -> None:
        from fast_plate_ocr import LicensePlateRecognizer  # noqa: PLC0415

        self.name = name
        self._ocr = LicensePlateRecognizer(
            onnx_model_path=model_path,
            plate_config_path=config_path,
            providers=providers,
            sess_options=session_options(),
        )
        self._rgb = self._ocr.config.image_color_mode == "rgb"
        self.max_slots = int(self._ocr.config.max_plate_slots)

    def _prep(self, img: np.ndarray) -> np.ndarray:
        if self._rgb:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def _run(self, images: list[np.ndarray]) -> list[tuple[str, list[float]]]:
        preds = self._ocr.run([self._prep(i) for i in images], return_confidence=True)
        out = []
        for p in preds:
            text = p.plate or ""
            probs = (
                [] if p.char_probs is None else [float(x) for x in np.asarray(p.char_probs).ravel()]
            )
            # char_probs covers every slot, padding included; keep only the characters returned.
            out.append((text, probs[: len(text)]))
        return out

    def read(  # noqa: PLR0912, PLR0913 - one keyword option per reading setting
        self,
        plate_img: np.ndarray,
        *,
        det_conf: float = 0.0,
        indian_repair: bool = True,
        low_light_enhance: bool = True,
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
        deblur_min_sharpness: float = 80.0,
        deblur_method: str = "richardson_lucy",
        deblur_iterations: int = 4,
        deblur_onnx_model: str = "",
        night_enhance: bool = True,
        night_denoise: bool = True,
        night_glare_clip: bool = True,
    ) -> PlateRead | None:
        """Read one plate crop. Tries the variants that make sense for this crop and returns the
        best-scoring reading (Indian-format matches first, then confidence).

        `extended_img` is the same plate with more room below it. The plate detector often boxes
        only the top row of a two-row (motorcycle) plate; when no variant gives a valid Indian
        number, the extended crop is also read as two rows.

        Enlarged (`upscaled`) and straightened (`deskewed`) crops are variants: a valid plain
        reading is always preferred, and those variants never auto-accept a plate on their own
        (see `PLAIN_READ_MODES` and `RecognitionSettings.require_plain_read`)."""
        if plate_img is None or plate_img.size == 0 or min(plate_img.shape[:2]) < 4:
            return None
        sharp = sharpness(plate_img)
        if contrast_boost and has_glare(plate_img):
            plate_img = boost_contrast(plate_img)
            if extended_img is not None and extended_img.size:
                extended_img = boost_contrast(extended_img)
        variants: list[tuple[str, list[np.ndarray]]] = [("single", [plate_img])]
        if low_light_enhance and brightness(plate_img) < low_light_brightness:
            variants.append(("enhanced", [enhance_low_light(plate_img)]))
        # A crop with no contrast at all is not a plate (a flat patch, a painted bumper): lifting
        # or deconvolving it cannot produce characters, so the extra passes are skipped.
        stats = crop_stats(plate_img)
        textured = stats.contrast >= MIN_ENHANCE_CONTRAST
        # Night: gamma lift + CLAHE + light denoise + glare compression on the crop only.
        if night_enhance and textured and (stats.dark or stats.glaring or stats.noisy):
            night_img, _ = enhance_plate(
                plate_img,
                night=True,
                deblur_enabled=False,
                denoise=night_denoise,
                glare_clip=night_glare_clip,
            )
            variants.append(("night", [night_img]))
        # Motion deblurring, only for crops the blur score says are blurred. A deblurred crop is a
        # variant: it can support a number but never auto-accept one on its own.
        if deblur and textured and sharp < deblur_min_sharpness:
            sharp_img, info = enhance_plate(
                plate_img,
                night=False,
                deblur_enabled=True,
                deblur_min_sharpness=deblur_min_sharpness,
                deblur_method=deblur_method,
                deblur_iterations=deblur_iterations,
                onnx_model=deblur_onnx_model,
            )
            if info.deblur:
                variants.append(("deblur", [sharp_img]))
        h, w = plate_img.shape[:2]
        if two_row_split and h > 0 and w / h <= two_row_max_aspect:
            top, bottom = split_rows(plate_img)
            variants.append(("two_row", [top, bottom]))
        work = plate_img
        if upscale_small_plates:
            big = upscale_for_ocr(plate_img, upscale_to_px)
            if big is not None:
                work = big
                variants.append(("upscaled", [big]))
        if deskew_plates:
            straight, angle = deskew(work, deskew_max_deg)
            if angle:
                variants.append(("deskewed", [straight]))

        candidates = self._candidates(variants, det_conf, sharp, indian_repair)
        if extended_img is not None and extended_img.size and not any(c.valid for c in candidates):
            top, bottom = split_rows(extended_img)
            candidates += self._candidates(
                [("two_row_ext", [top, bottom])], det_conf, sharp, indian_repair
            )
        if not candidates:
            return None
        plain_valid = [c for c in candidates if c.valid and c.plain]
        pool = plain_valid or [c for c in candidates if c.valid] or candidates
        return max(pool, key=lambda r: (r.valid, r.confidence * (0.5 + 0.5 * r.min_char_conf)))

    def _candidates(
        self,
        variants: list[tuple[str, list[np.ndarray]]],
        det_conf: float,
        sharp: float,
        indian_repair: bool,
    ) -> list[PlateRead]:
        """Run OCR on every image of every variant (one batch) and build one reading per variant;
        a multi-image variant (two rows) is joined top to bottom."""
        flat = [img for _, imgs in variants for img in imgs]
        results = self._run(flat)
        candidates: list[PlateRead] = []
        idx = 0
        for mode, imgs in variants:
            parts = results[idx : idx + len(imgs)]
            idx += len(imgs)
            raw = "".join(t for t, _ in parts)
            confs = [c for _, cs in parts for c in cs]
            if not raw or not confs:
                continue
            # Keep one confidence per alphanumeric character, so position i of `char_confs` is
            # position i of `normalized`/`corrected`. (The reader's alphabet has padding and
            # separator characters; carrying their confidences would shift every position and
            # make the per-character check meaningless.)
            pairs = [(ch, c) for ch, c in zip(raw, confs, strict=False) if ch.isalnum()]
            norm = "".join(ch.upper() for ch, _ in pairs)
            char_confs = [c for _, c in pairs]
            if not norm or not char_confs:
                continue
            corrected = correct_indian(norm) if indian_repair else norm
            candidates.append(
                PlateRead(
                    raw=raw,
                    normalized=norm,
                    corrected=corrected,
                    char_confs=[round(c, 4) for c in char_confs],
                    confidence=float(np.mean(char_confs)),
                    min_char_conf=float(min(char_confs)),
                    det_conf=det_conf,
                    sharpness=sharp,
                    mode=mode,
                    valid=is_valid_indian(corrected),
                )
            )
        return candidates


class VehicleTypeClassifier:
    """Second look at a vehicle photo (MobileNetV3-Small + own head, trained for VISION AI).

    The COCO vehicle detector has no auto-rickshaw class and sometimes boxes things that are not
    vehicles (a roadside planter as a "truck"). This model only adds those two answers; every
    other type keeps the detector's label (see `refine_vehicle_type`)."""

    def __init__(
        self, model_path: str | Path, config_path: str | Path, providers: list[str] | None = None
    ) -> None:
        import onnxruntime as ort  # noqa: PLC0415

        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.classes: list[str] = list(cfg["classes"])
        self.size = int(cfg["size"])
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options(),
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, img: np.ndarray) -> dict[str, float]:
        """Class probabilities for one BGR vehicle photo."""
        h, w = img.shape[:2]
        s = self.size / max(h, w, 1)
        r = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        y0, x0 = (self.size - r.shape[0]) // 2, (self.size - r.shape[1]) // 2
        canvas[y0 : y0 + r.shape[0], x0 : x0 + r.shape[1]] = r
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)[None].astype(np.float32)
        probs = self.session.run(None, {self.input_name: blob})[0][0]
        return {c: float(p) for c, p in zip(self.classes, probs, strict=True)}


# A vehicle photo is called an auto-rickshaw from this probability; "not a vehicle" needs more.
AUTO_RICKSHAW_MIN_P = 0.5
NOT_VEHICLE_MIN_P = 0.8


def refine_vehicle_type(detector_label: str, probs: dict[str, float] | None) -> tuple[str, bool]:
    """(vehicle type, looks like no vehicle at all) from the detector label and the classifier."""
    if not probs:
        return detector_label, False
    if probs.get("auto", 0.0) >= AUTO_RICKSHAW_MIN_P:
        return "auto_rickshaw", False
    return detector_label, probs.get("none", 0.0) >= NOT_VEHICLE_MIN_P


@dataclass
class ModelBundle:
    vehicle: VehicleDetector
    plate: PlateDetector
    # fast-plate-ocr, PP-OCR (PaddlePlateReader) or the ChainReader of both: all expose
    # `read(plate_img, **options) -> PlateRead | None` (see ocr_paddle.py).
    reader: Any
    version: str
    vehicle_type: VehicleTypeClassifier | None = None


def load_models(
    settings_detection, settings_ocr, model_dir: str | Path = models.DEFAULT_MODEL_DIR
) -> ModelBundle:
    """Load all three models from `model_dir`. Raises models.ModelMissingError if any is absent."""
    model_dir = Path(model_dir)
    providers = onnx_providers(settings_detection.provider)
    v_name, p_name, o_name = (
        settings_detection.vehicle_model,
        settings_detection.plate_model,
        settings_ocr.ocr_model,
    )
    v_paths, p_paths, o_paths = (
        models.resolve(v_name, model_dir),
        models.resolve(p_name, model_dir),
        models.resolve(o_name, model_dir),
    )
    vehicle = YoloxVehicleDetector(
        v_paths["onnx"],
        name=v_name,
        conf=settings_detection.vehicle_conf,
        iou=settings_detection.vehicle_iou,
        classes=settings_detection.vehicle_classes,
        class_conf=settings_detection.class_conf(),
        tiling=getattr(settings_detection, "vehicle_tiling", "off"),
        tile_grid=getattr(settings_detection, "tile_grid", 2),
        tile_overlap=getattr(settings_detection, "tile_overlap", 0.12),
        tile_min_frame_width=getattr(settings_detection, "tile_min_frame_width", 960),
        tile_min_interval_s=getattr(settings_detection, "tile_min_interval_s", 0.25),
        providers=providers,
    )
    plate = PlateDetector(p_paths["onnx"], conf=settings_detection.plate_conf, providers=providers)
    reader: Any = PlateReader(o_paths["onnx"], o_paths["config"], name=o_name, providers=providers)
    # Which recogniser reads the crops (ocr.engine). PP-OCR is optional: when it is missing the
    # gate logs one line and keeps the bundled fast-plate-ocr reader, so nothing breaks.
    engine = getattr(settings_ocr, "engine", "fast")
    ocr_tag = ""
    if engine in ("paddle", "paddle_then_fast"):
        from vision_ai.ocr_paddle import ChainReader, build_paddle_reader  # noqa: PLC0415

        paddle = build_paddle_reader()
        if paddle is None:
            log.warning(
                "ocr.engine=%s but PaddleOCR is not installed: using fast-plate-ocr", engine
            )
        elif engine == "paddle":
            reader = paddle
            ocr_tag = "paddle"
        else:
            reader = ChainReader([paddle, reader], names=["paddle", "fast"])
            ocr_tag = "paddle+fast"
        if ocr_tag:
            log.info("OCR engine: %s", ocr_tag)
    tags = [
        models.version_tag(v_name, model_dir),
        models.version_tag(p_name, model_dir),
        models.version_tag(o_name, model_dir),
    ]
    vtype = None
    t_name = getattr(settings_detection, "vehicle_type_model", "none")
    if t_name != "none":
        try:
            t_paths = models.resolve(t_name, model_dir)
            vtype = VehicleTypeClassifier(t_paths["onnx"], t_paths["config"], providers=providers)
            tags.append(models.version_tag(t_name, model_dir))
        except (models.ModelMissingError, OSError, ValueError, KeyError) as exc:
            # The gate keeps working with the detector's labels only.
            log.warning("Vehicle-type model not loaded: %s", exc)
    version = ";".join(tags)
    log.info("Models loaded (%s) with providers %s", version, providers)
    bundle = ModelBundle(
        vehicle=vehicle,
        plate=plate,
        reader=reader,
        version=f"{version};rules=in-v4",
        vehicle_type=vtype,
    )
    if getattr(settings_detection, "warm_up", True):
        warm_up(bundle)
    return bundle


def warm_up(bundle: ModelBundle) -> None:
    """Run every model once on a blank picture.

    onnxruntime sets a session up (memory planning, kernel selection) on the first run, which takes
    several times longer than a normal frame. Without this the first vehicle after start-up was
    processed at a fraction of the normal rate, which is exactly when it is hardest to track. A
    failure here is never fatal: the gate works without it."""
    blank = np.full((240, 320, 3), 90, dtype=np.uint8)
    plate_crop = np.full((32, 96, 3), 90, dtype=np.uint8)
    try:
        bundle.vehicle.predict(blank)
        bundle.plate.predict(blank)
        bundle.reader.read(plate_crop)
        if bundle.vehicle_type is not None:
            bundle.vehicle_type.predict(blank)
    except Exception as exc:  # pylint: disable=broad-exception-caught  # warm-up is optional
        log.warning("Model warm-up skipped: %s", exc)


__all__ = [
    "PLAIN_READ_MODES",
    "TWO_WHEELER_LABELS",
    "VEHICLE_TYPES",
    "Detection",
    "ModelBundle",
    "PlateDetector",
    "PlateRead",
    "PlateReader",
    "VehicleDetector",
    "VehicleTypeClassifier",
    "YoloxVehicleDetector",
    "crop",
    "is_plain_read",
    "load_models",
    "onnx_providers",
    "refine_vehicle_type",
    "warm_up",
]
