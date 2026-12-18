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

from vision_ai import deblur, models
from vision_ai.imaging import (
    Box,
    boost_contrast,
    brightness,
    crop,
    enhance_low_light,
    has_glare,
    sharpness,
    split_rows,
)
from vision_ai.plates import correct_indian, find_indian, is_valid_indian, normalize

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
    mode: str = "single"  # see PLAIN_MODES and the rescue modes below
    valid: bool = False
    ts: float = 0.0
    extras: dict = field(default_factory=dict)

    @property
    def rescue(self) -> bool:
        """True when the reading came from a fast-vehicle rescue view (enlarged, deblurred,
        thresholded or a stack of frames) rather than the crop as the camera saw it."""
        return "rescue" in self.extras


# Readings taken from the crop as detected (possibly enhanced for low light or split in rows).
PLAIN_MODES = frozenset({"single", "enhanced", "two_row", "two_row_ext"})
# A reading below this chance-averaged confidence is worth a second, stronger look. It is
# deliberately above the auto-accept level (0.80 by default): the second look is for the vehicles
# a reviewer would otherwise have to check by hand, which includes every fast one.
WEAK_READ_CONF = 0.75
# A plain reading at or above this confidence is never overruled by a rescue view, even on a crop
# that looks smeared.
STRONG_READ_CONF = 0.90


def _reading_score(r: PlateRead) -> tuple[bool, float]:
    """Order readings: an Indian-format match first, then confidence weighted by the weakest
    character (one unsure character makes the whole number doubtful)."""
    return (r.valid, r.confidence * (0.5 + 0.5 * r.min_char_conf))


def _weak(r: PlateRead) -> bool:
    return not r.valid or r.confidence < WEAK_READ_CONF


def _best_of(candidates: list[PlateRead], *, smeared: bool = False) -> PlateRead:
    """The reading to return: the plain crop decides, a rescue view may only replace it.

    A rescue view (enlarged, deblurred, thresholded, stacked) is allowed to *rescue* a weak
    reading, never to overrule a strong one. Letting every view compete on confidence alone raised
    the number of confident wrong numbers on rendered plates from 20 to 29 out of 320 crops, by
    replacing correct readings of the camera's own view with plausible reconstructions
    (docs/reports/VISION_AI_v0.13_Update.md).

    The one exception is a crop that *looks* smeared (`smeared`): there the plain model can be
    confidently wrong about a blurred number, so a rescue view that scores better may win - but
    only against a plain reading that is not strong (`STRONG_READ_CONF`).
    """
    plain = [c for c in candidates if not c.rescue]
    best_plain = max(plain, key=_reading_score) if plain else None
    rescue = [c for c in candidates if c.rescue]
    if best_plain is not None:
        trusted = not _weak(best_plain) and not (
            smeared and best_plain.confidence < STRONG_READ_CONF
        )
        if trusted:
            return best_plain
    if not rescue:
        return best_plain if best_plain is not None else max(candidates, key=_reading_score)
    best_rescue = max(rescue, key=_reading_score)
    if best_plain is None or _reading_score(best_rescue) > _reading_score(best_plain):
        return best_rescue
    return best_plain


class PlateReader:
    """fast-plate-ocr (MIT) recognizer plus plate-image handling: low-light enhancement,
    blur measurement, a two-row reading for squarish (motorcycle) plates, and the fast-vehicle
    rescue views in `vision_ai.deblur` (deblurred, enlarged and thresholded crops, plus a stack of
    several frames).

    Every variant of one crop is read in a single batch call, and a reading is only kept when it
    beats the plain one on Indian-format match and confidence, so a rescue view can help a fast,
    blurred plate without ever making a good reading worse.
    """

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
        low_light_enhance: bool = True,
        contrast_boost: bool = False,
        low_light_brightness: float = 70.0,
        two_row_split: bool = True,
        two_row_max_aspect: float = 2.2,
        extended_img: np.ndarray | None = None,
        rescue_variants: bool = True,
        deblur_max_px: int = deblur.MAX_DEBLUR_PX,
        upscale_min_width: int = deblur.DEFAULT_UPSCALE_WIDTH,
        retry_when_weak: bool = True,
    ) -> PlateRead | None:
        """Read one plate crop. Tries the variants that make sense for this crop and returns the
        best-scoring reading (Indian-format matches first, then confidence).

        `extended_img` is the same plate with more room below it. The plate detector often boxes
        only the top row of a two-row (motorcycle) plate; when no variant gives a valid Indian
        number, the extended crop is also read as two rows.

        `rescue_variants` adds the views a fast-moving vehicle needs (see `vision_ai.deblur`): an
        enlarged copy of a small crop, a deblurred copy when the characters are smeared sideways,
        and - only when the plain reading came out weak - a second, stronger set (2x enlarged,
        deblurred, thresholded). `retry_when_weak` switches that second set on; it is the only
        part that costs two or three extra OCR images per attempt.
        """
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
        h, w = plate_img.shape[:2]
        smeared = rescue_variants and deblur.looks_smeared(plate_img)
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
        best = _best_of(candidates, smeared=smeared)
        if rescue_variants and retry_when_weak and _weak(best):
            stronger = self._rescue_second_pass(plate_img, deblur_max_px, upscale_min_width)
            if stronger:
                candidates += self._candidates(stronger, det_conf, sharp, indian_repair)
                best = _best_of(candidates, smeared=smeared)
        return best

    def read_stacked(
        self,
        crops: list[np.ndarray],
        *,
        det_conf: float = 0.0,
        **options,
    ) -> PlateRead | None:
        """Read several frames of one plate together (a fast vehicle's last look).

        `crops` are the same plate from consecutive frames, in time order. They are aligned to
        sub-pixel accuracy and averaged at twice the size (`vision_ai.deblur.stack`), which is the
        only rescue view that adds information: noise and JPEG artefacts average out, and the
        characters of a small plate become big enough to read. The stack is then read exactly like
        any other crop, so the reader still judges it on confidence.
        """
        stacked = deblur.stack(crops)
        if stacked is None:
            return None
        read = self.read(stacked, det_conf=det_conf, **options)
        if read is not None:
            # A stack is a reconstruction like any other rescue view: it may support a plate the
            # camera read clearly, but it is never a "clear view" by itself (recognition.decide).
            read.mode = "stack"
            read.extras["rescue"] = "stack"
            read.extras["stacked"] = len(crops)
        return read

    @staticmethod
    def _rescue_second_pass(
        img: np.ndarray, deblur_max_px: int, upscale_min_width: int
    ) -> list[tuple[str, list[np.ndarray]]]:
        """Stronger rescue views, only when the plain attempts gave a weak or invalid reading.

        The deblur ladder: the crop is restored with each smear length in turn (3, 5, 7, 9 px by
        default) and the reader keeps whichever reading it trusts. Trying the lengths is the only
        reliable way to find the right one, and on rendered blurred plates it is what turns a
        plate nobody can read into a number (90 px plate, 7 px smear: 0 -> 10 of 24 exact; see
        docs/reports/VISION_AI_v0.13_Update.md). A thresholded copy of the crop comes last, for
        plates whose characters and background are almost equally bright.
        """
        out: list[tuple[str, list[np.ndarray]]] = []
        width = img.shape[1]
        if width < upscale_min_width:
            bigger, _ = deblur.upscale(img, upscale_min_width)
            if bigger is not img:
                out.append(("upscaled2x", [bigger]))
        for length, restored in deblur.deblur_variants(img, max_px=deblur_max_px):
            out.append((f"deblur{length}", [restored]))
        out.append(("threshold", [deblur.binarize(img)]))
        return out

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
            corrected = norm
            extras: dict = {}
            if mode not in PLAIN_MODES:
                extras["rescue"] = mode
            if indian_repair:
                found = find_indian(norm)
                if found is not None:
                    corrected, start, end = found
                    # The registration was cut out of a longer, noisy reading: keep the per
                    # character confidences of the same characters.
                    if len(norm) == len(raw) and len(confs) == len(raw):
                        confs = confs[start:end]
                    extras["extracted"] = norm
                else:
                    corrected = correct_indian(norm)
            candidates.append(
                PlateRead(
                    raw=raw,
                    normalized=norm,
                    corrected=corrected,
                    char_confs=[round(c, 4) for c in confs],
                    confidence=float(np.mean(confs)) if confs else 0.0,
                    min_char_conf=float(min(confs)) if confs else 0.0,
                    det_conf=det_conf,
                    sharpness=sharp,
                    mode=mode,
                    valid=is_valid_indian(corrected),
                    extras=extras,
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
    plate = PlateDetector(p_paths["onnx"], conf=settings_detection.plate_conf, providers=providers)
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
        version=f"{version};rules=in-v4",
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
