"""Model wrappers: vehicle detector (YOLOX ONNX), plate detector and plate reader (OCR).

All three load from local files only (see `vision_ai.models`). Each is a small class with a
`predict`/`read` method, so a different model can be dropped in later without touching the engine.
"""
# pylint: disable=import-outside-toplevel  # heavy/optional modules load only when needed

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from vision_ai import models
from vision_ai.imaging import (
    Box,
    boost_contrast,
    brightness,
    crop,
    enhance_low_light,
    has_glare,
    restore_blur_for_ocr,
    sharpness,
    split_rows,
)
from vision_ai.plates import correct_indian, is_valid_indian, normalize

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

    def __init__(
        self,
        model_path: str | Path,
        *,
        name: str = "yolox",
        conf: float = 0.35,
        iou: float = 0.45,
        classes: list[str] | None = None,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort  # noqa: PLC0415

        self.name = name
        self.conf = conf
        self.iou = iou
        self.classes = set(classes or ["car", "motorcycle", "bus", "truck"])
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

    def predict(self, frame: np.ndarray) -> list[Detection]:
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
        mask = (scores >= self.conf) & np.isin(cls_ids, wanted_ids)
        if not mask.any():
            return []
        xy, wh, scores, cls_ids = xy[mask], wh[mask], scores[mask], cls_ids[mask]
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1) / ratio
        # Class-agnostic NMS: one vehicle should not be both a "car" and a "truck".
        keep = _nms(boxes, scores, self.iou)
        dets = []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            box = (max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2)))
            if box[2] > box[0] and box[3] > box[1]:
                dets.append(Detection(box, float(scores[i]), COCO_VEHICLES[int(cls_ids[i])]))
        return dets


class PlateDetector:
    """YOLOv9-t licence-plate detector (open-image-models, MIT), loaded from a local file."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        conf: float = 0.4,
        providers: list[str] | None = None,
        tiled_search: bool = False,
    ) -> None:
        from open_image_models import create_detector  # noqa: PLC0415

        self.name = "yolo-v9-t-384-plate"
        self.conf = conf
        self.tiled_search = tiled_search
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
        out = self._predict_region(frame, 0, 0, w, h)
        # A 384px detector sees a tiny plate poorly when the entire 1080p scene is squeezed into
        # its input. Overlapping 60%-sized tiles enlarge plate pixels without changing the model.
        # Keep the full-frame pass for context and use NMS to merge tile duplicates.
        if self.tiled_search and (w >= 512 or h >= 384):
            tile_w, tile_h = min(w, int(w * 0.6)), min(h, int(h * 0.6))
            xs = sorted({0, w - tile_w})
            ys = sorted({0, h - tile_h})
            for y0 in ys:
                for x0 in xs:
                    out.extend(
                        self._predict_region(
                            frame[y0 : y0 + tile_h, x0 : x0 + tile_w],
                            x0,
                            y0,
                            w,
                            h,
                        )
                    )
        if len(out) < 2:
            return out
        boxes = np.asarray([d.box for d in out], dtype=np.float32)
        scores = np.asarray([d.confidence for d in out], dtype=np.float32)
        return [out[i] for i in _nms(boxes, scores, 0.5)]

    def _predict_region(
        self, image: np.ndarray, x_offset: int, y_offset: int, frame_w: int, frame_h: int
    ) -> list[Detection]:
        out = []
        dets: list[Any] = self._det.predict(image)  # one image in, one flat list out
        for d in dets:
            b = d.bounding_box
            box = (
                max(0, int(b.x1) + x_offset),
                max(0, int(b.y1) + y_offset),
                min(frame_w, int(b.x2) + x_offset),
                min(frame_h, int(b.y2) + y_offset),
            )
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
    mode: str = "single"  # single | two_row | two_row_ext | enhanced
    valid: bool = False
    ts: float = 0.0
    extras: dict = field(default_factory=dict)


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

    def read(  # noqa: PLR0913 - one keyword option per reading setting
        self,
        plate_img: np.ndarray,
        *,
        det_conf: float = 0.0,
        indian_repair: bool = True,
        blur_restore: bool = True,
        low_light_enhance: bool = True,
        contrast_boost: bool = False,
        low_light_brightness: float = 70.0,
        two_row_split: bool = True,
        two_row_max_aspect: float = 2.2,
        extended_img: np.ndarray | None = None,
    ) -> PlateRead | None:
        """Read one plate crop. Tries the variants that make sense for this crop and returns the
        best-scoring reading (Indian-format matches first, then confidence).

        `extended_img` is the same plate with more room below it. The plate detector often boxes
        only the top row of a two-row (motorcycle) plate; when no variant gives a valid Indian
        number, the extended crop is also read as two rows."""
        if plate_img is None or plate_img.size == 0 or min(plate_img.shape[:2]) < 4:
            return None
        sharp = sharpness(plate_img)
        if contrast_boost and has_glare(plate_img):
            plate_img = boost_contrast(plate_img)
            if extended_img is not None and extended_img.size:
                extended_img = boost_contrast(extended_img)
        variants: list[tuple[str, list[np.ndarray]]] = [("single", [plate_img])]
        if blur_restore and 0.5 < sharp < 100.0:
            variants.append(("blur_restored", [restore_blur_for_ocr(plate_img)]))
        if low_light_enhance and brightness(plate_img) < low_light_brightness:
            variants.append(("enhanced", [enhance_low_light(plate_img)]))
        h, w = plate_img.shape[:2]
        if two_row_split and h > 0 and w / h <= two_row_max_aspect:
            top, bottom = split_rows(plate_img)
            variants.append(("two_row", [top, bottom]))

        candidates = self._candidates(variants, det_conf, sharp, indian_repair)
        if extended_img is not None and extended_img.size and not any(c.valid for c in candidates):
            top, bottom = split_rows(extended_img)
            candidates += self._candidates(
                [("two_row_ext", [top, bottom])], det_conf, sharp, indian_repair
            )
        if not candidates:
            return None

        def score(reading: PlateRead) -> tuple[bool, float]:
            return reading.valid, reading.confidence * (0.5 + 0.5 * reading.min_char_conf)

        ranked = sorted(candidates, key=score, reverse=True)
        best = ranked[0]
        best.extras["variant_candidates"] = [
            {
                "mode": candidate.mode,
                "raw_text": candidate.raw,
                "normalized_text": candidate.normalized,
                "corrected_text": candidate.corrected,
                "confidence": round(candidate.confidence, 4),
                "min_character_confidence": round(candidate.min_char_conf, 4),
                "valid_indian_format": candidate.valid,
            }
            for candidate in ranked
        ]
        return best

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
            norm = normalize(raw)
            corrected = correct_indian(norm) if indian_repair else norm
            candidates.append(
                PlateRead(
                    raw=raw,
                    normalized=norm,
                    corrected=corrected,
                    char_confs=[round(c, 4) for c in confs],
                    confidence=float(np.mean(confs)),
                    min_char_conf=float(min(confs)),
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
    reader: PlateReader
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
        providers=providers,
    )
    plate = PlateDetector(
        p_paths["onnx"],
        conf=settings_detection.plate_conf,
        providers=providers,
        tiled_search=getattr(settings_detection, "plate_tiled_search", False),
    )
    reader = PlateReader(o_paths["onnx"], o_paths["config"], name=o_name, providers=providers)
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
    return ModelBundle(
        vehicle=vehicle,
        plate=plate,
        reader=reader,
        version=f"{version};rules=in-v3",
        vehicle_type=vtype,
    )


__all__ = [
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
    "load_models",
    "onnx_providers",
    "refine_vehicle_type",
]
