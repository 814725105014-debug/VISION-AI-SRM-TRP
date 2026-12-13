"""Export a fine-tuned plate reader (.keras from train_ocr.py) to ONNX + plate config, in the
form vision_ai's PlateReader loads (uint8 NHWC input named "input", output "plate").

usage: export_ocr.py BEST.keras OUT_DIR NAME     e.g. ... runs/xs1/best.keras out cct_xs_in
"""

import os
import pathlib
import sys

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import keras  # noqa: E402

import fast_plate_ocr.train.model.layers  # noqa: E402,F401
from fast_plate_ocr.cli.export import export_onnx  # noqa: E402
from fast_plate_ocr.train.model.config import PlateConfig  # noqa: E402

CONFIG = """# Plate reader fine-tuned for Indian number plates (VISION AI).
max_plate_slots: 10
alphabet: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'
pad_char: '_'
img_height: 64
img_width: 128
keep_aspect_ratio: false
interpolation: linear
image_color_mode: rgb
"""

src, out, name = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
model = keras.models.load_model(src, compile=False)
(out / f"{name}_plate_config.yaml").write_text(CONFIG, encoding="utf-8")
cfg = PlateConfig(max_plate_slots=10, alphabet="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_", pad_char="_",
                  img_height=64, img_width=128, keep_aspect_ratio=False, interpolation="linear",
                  image_color_mode="rgb")
export_onnx(model, cfg, out / f"{name}.onnx", simplify=True, dynamic_batch=True)
print("wrote", out / f"{name}.onnx")
