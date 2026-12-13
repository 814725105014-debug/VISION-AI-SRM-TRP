"""Local model registry: download once, verify by SHA-256, then load only from disk.

The gate PC must start without internet access, so nothing here is called at start-up except
`resolve()`, which only looks at local files. `download()` is run once by an administrator
(`python -m vision_ai models download`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("vision_ai.models")

DEFAULT_MODEL_DIR = Path("models")
# Models trained for this project ship inside the program (vision_ai/bundled_models), so an
# update brings them along and nothing has to be downloaded.
BUNDLED_DIR = Path(__file__).resolve().parent / "bundled_models"

_OIM = "https://github.com/ankandrew/open-image-models/releases/download/assets"
_OCR = "https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates"
_YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"


@dataclass(frozen=True)
class ModelFile:
    url: str
    sha256: str | None  # pinned hash; None means "record on first download"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str  # "vehicle" | "plate" | "ocr"
    licence: str
    source: str
    files: dict[str, ModelFile]  # role -> file ("onnx", "config")
    input_size: int = 0
    note: str = ""
    bundled: bool = False  # files are in BUNDLED_DIR/<name>/, `url` is just the file name


REGISTRY: dict[str, ModelSpec] = {
    "yolox-nano": ModelSpec(
        name="yolox-nano",
        kind="vehicle",
        licence="Apache-2.0",
        source="Megvii-BaseDetection/YOLOX (COCO-trained)",
        files={
            "onnx": ModelFile(
                f"{_YOLOX}/yolox_nano.onnx",
                "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
            )
        },
        input_size=416,
        note="Fastest. COCO classes: car, motorcycle, bus, truck, bicycle.",
    ),
    "yolox-tiny": ModelSpec(
        name="yolox-tiny",
        kind="vehicle",
        licence="Apache-2.0",
        source="Megvii-BaseDetection/YOLOX (COCO-trained)",
        files={
            "onnx": ModelFile(
                f"{_YOLOX}/yolox_tiny.onnx",
                "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
            )
        },
        input_size=416,
        note="More accurate than nano, about 5x the compute.",
    ),
    "yolo-v9-t-384-plate": ModelSpec(
        name="yolo-v9-t-384-plate",
        kind="plate",
        licence="MIT",
        source="ankandrew/open-image-models",
        files={
            "onnx": ModelFile(
                f"{_OIM}/yolo-v9-t-384-license-plates-end2end.onnx",
                "888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8",
            )
        },
        input_size=384,
    ),
    "cct-xs-v2-global": ModelSpec(
        name="cct-xs-v2-global",
        kind="ocr",
        licence="MIT",
        source="ankandrew/fast-plate-ocr",
        files={
            "onnx": ModelFile(
                f"{_OCR}/cct_xs_v2_global.onnx",
                "8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44",
            ),
            "config": ModelFile(
                f"{_OCR}/cct_xs_v2_global_plate_config.yaml",
                "0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6",
            ),
        },
    ),
    "cct-xs-in": ModelSpec(
        name="cct-xs-in",
        kind="ocr",
        licence="MIT (fine-tuned from fast-plate-ocr cct-xs-v2-global)",
        source="VISION AI: fine-tuned on synthetic Indian plates (mostly Tamil Nadu) and "
        "hand-labelled real plates",
        files={
            "onnx": ModelFile("cct_xs_in.onnx", None),
            "config": ModelFile("cct_xs_in_plate_config.yaml", None),
        },
        bundled=True,
        note="Default. Reads Indian plates (two-row ones too) better than the global models.",
    ),
    "vehicle-type-in": ModelSpec(
        name="vehicle-type-in",
        kind="vehicle_type",
        licence="Apache-2.0 (MobileNetV3-Small backbone, ImageNet weights) + own head",
        source="VISION AI: trained on hand-labelled Indian traffic",
        files={
            "onnx": ModelFile("vehicle_type_in.onnx", None),
            "config": ModelFile("vehicle_type_in.json", None),
        },
        bundled=True,
        note="Recognises auto-rickshaws (not a COCO class) and things that are not vehicles.",
    ),
    "cct-s-v2-global": ModelSpec(
        name="cct-s-v2-global",
        kind="ocr",
        licence="MIT",
        source="ankandrew/fast-plate-ocr",
        files={
            "onnx": ModelFile(
                f"{_OCR}/cct_s_v2_global.onnx",
                "384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b",
            ),
            "config": ModelFile(
                f"{_OCR}/cct_s_v2_global_plate_config.yaml",
                "0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6",
            ),
        },
    ),
}

DEFAULT_SET = (
    "yolox-nano",
    "yolox-tiny",
    "yolo-v9-t-384-plate",
    "cct-xs-v2-global",
    "cct-s-v2-global",
    "cct-xs-in",
    "vehicle-type-in",
)


def _bundled_hashes() -> dict:
    """SHA-256 of the bundled model files, recorded next to them when they were built."""
    path = BUNDLED_DIR / "SHA256SUMS.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class ModelMissingError(RuntimeError):
    """A model file is not on disk. The message says how to fetch it."""


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_path(model_dir: Path) -> Path:
    return model_dir / "manifest.json"


def read_manifest(model_dir: Path = DEFAULT_MODEL_DIR) -> dict:
    path = _manifest_path(model_dir)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_manifest(model_dir: Path, manifest: dict) -> None:
    path = _manifest_path(model_dir)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def local_path(name: str, role: str, model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    spec = REGISTRY[name]
    filename = spec.files[role].url.rsplit("/", 1)[-1]
    return (BUNDLED_DIR if spec.bundled else model_dir) / name / filename


def resolve(name: str, model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, Path]:
    """Return the local file paths of a model, or raise ModelMissingError. Never downloads."""
    if name not in REGISTRY:
        raise ModelMissingError(f"Unknown model '{name}'. Known: {', '.join(REGISTRY)}")
    paths = {role: local_path(name, role, model_dir) for role in REGISTRY[name].files}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise ModelMissingError(
            f"Model '{name}' is not installed ({', '.join(missing)} missing). "
            f"Run once with internet access: python -m vision_ai models download {name}"
        )
    return paths


def version_tag(name: str, model_dir: Path = DEFAULT_MODEL_DIR) -> str:
    """Short, stable identifier stored with every event, e.g. 'yolox-nano@1a2b3c4d'."""
    entry = read_manifest(model_dir).get(name, {})
    digest = entry.get("onnx", {}).get("sha256", "")
    if not digest and REGISTRY.get(name) and REGISTRY[name].bundled:
        digest = (_bundled_hashes().get(name) or {}).get("onnx", "")
    return f"{name}@{digest[:8]}" if digest else name


def verify(name: str, model_dir: Path = DEFAULT_MODEL_DIR) -> list[str]:
    """Compare files on disk with the manifest (and pinned hashes). Returns a list of problems."""
    problems: list[str] = []
    try:
        paths = resolve(name, model_dir)
    except ModelMissingError as exc:
        return [str(exc)]
    recorded = read_manifest(model_dir).get(name, {})
    for role, path in paths.items():
        actual = sha256_of(path)
        pinned = REGISTRY[name].files[role].sha256 or (_bundled_hashes().get(name) or {}).get(role)
        expected = pinned or recorded.get(role, {}).get("sha256")
        if REGISTRY[name].bundled and not expected:
            problems.append(
                f"{path.name}: no SHA-256 recorded in {BUNDLED_DIR.name}/SHA256SUMS.json"
            )
            continue
        if expected and actual != expected:
            problems.append(
                f"{path.name}: SHA-256 {actual[:12]}… does not match expected {expected[:12]}…"
            )
    return problems


def download(
    name: str, model_dir: Path = DEFAULT_MODEL_DIR, *, force: bool = False
) -> dict[str, Path]:
    """Fetch a model from its official release URL into model_dir/<name>/ and record its hash."""
    spec = REGISTRY[name]
    if spec.bundled:  # part of the program: nothing to fetch, only check it is intact
        problems = verify(name, model_dir)
        if problems:
            raise RuntimeError("; ".join(problems))
        return resolve(name, model_dir)
    target = model_dir / name
    target.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(model_dir)
    entry = manifest.setdefault(name, {"licence": spec.licence, "source": spec.source})
    out: dict[str, Path] = {}
    for role, mf in spec.files.items():
        dest = local_path(name, role, model_dir)
        if dest.is_file() and not force:
            out[role] = dest
            entry.setdefault(role, {"sha256": sha256_of(dest), "url": mf.url})
            continue
        log.info("Downloading %s", mf.url)
        with tempfile.NamedTemporaryFile(delete=False, dir=target, suffix=".part") as tmp:
            tmp_path = Path(tmp.name)
            with urllib.request.urlopen(mf.url, timeout=60) as resp:
                shutil.copyfileobj(resp, tmp)
        digest = sha256_of(tmp_path)
        if mf.sha256 and digest != mf.sha256:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"{mf.url}: SHA-256 mismatch (got {digest}, expected {mf.sha256})")
        tmp_path.replace(dest)
        entry[role] = {"sha256": digest, "url": mf.url}
        out[role] = dest
    _write_manifest(model_dir, manifest)
    return out
