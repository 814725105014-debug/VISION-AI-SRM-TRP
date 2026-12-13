# Training the bundled models

These scripts made the two models that ship inside VISION AI (`vision_ai/bundled_models/`):

- `cct-xs-in`: the plate reader, fine-tuned from `cct-xs-v2-global` (fast-plate-ocr, MIT).
- `vehicle-type-in`: a small vehicle-type check (auto-rickshaw / not a vehicle) on MobileNetV3-Small.

The video, crops and labels used are **not** in the repository: the video is third-party, and the
crops show real people's number plates. Keep your own data in `data/training/` (git-ignored) or elsewhere.

## Rules

- Labels are typed by a person who looked at the crop. OCR output is never used as a label.
- Split by time (or by day for gate footage) **before** labelling. The test part is never used for
  training or for choosing a checkpoint.
- Report results on the test part only, and label synthetic results as synthetic.

## Environment

Training needs TensorFlow and is kept out of the app's dependencies:

```
python3.12 -m venv trainenv
trainenv/bin/pip install "fast-plate-ocr[train,onnx]==1.1.0"
```

The extraction and evaluation scripts use the app itself (`uv run python ...`).

## Plate reader

1. Crops: `uv run python tools/training/extract_plate_crops.py VIDEO OUT_DIR 2` writes plate crops
   grouped into tracks plus `crops.json`. Set `VAI_MODELS` to the models folder.
2. Label: write `OUT_DIR/labels.json` as `{"track id": "TN45AB1234", ...}` by looking at the crops.
   Leave out tracks you cannot read with certainty.
3. Train (synthetic plates from `synth_plates.py` + 35 % real crops):

   ```
   VAI_PLATE_DATASET=OUT_DIR VAI_VAL_TRACKS=44,46,48 VAI_FONT_DIR=fonts \
     trainenv/bin/python tools/training/train_ocr.py cct_xs_v2_global.keras runs/xs 3000 3e-4 0.35
   ```

   `VAI_VAL_TRACKS` are training-half tracks used to pick the best checkpoint. `VAI_FONT_DIR` is a folder
   of narrow fonts (for example Oswald, Roboto Condensed, Barlow Condensed, Archivo Narrow,
   PT Sans Narrow, Fjalla One from Google Fonts, OFL). They matter: Indian plate letters are tall and
   thin, and without them the reader confuses M/H and Q/O/D.
4. Export: `trainenv/bin/python tools/training/export_ocr.py runs/xs/best.keras OUT cct_xs_in`.
5. Measure on the test half: `ocr_eval.py` (per crop, by plate width) and `event_eval.py` (the whole
   pipeline, per vehicle; counts wrong auto-accepts, which must stay at zero).
6. Ship: copy the `.onnx` and `_plate_config.yaml` to `vision_ai/bundled_models/cct-xs-in/`, then
   `uv run python tools/training/bundle_hashes.py` to update `SHA256SUMS.json`.

## Vehicle type

1. `uv run python tools/training/extract_vehicle_crops.py VIDEO OUT_DIR 15`.
2. Label `OUT_DIR/vlabels.json` as `{"crop index": "c|m|a|b|t|x"}` (car, motorcycle, auto, bus, truck,
   not a vehicle).
3. `VAI_VEHICLE_DATASET=OUT_DIR trainenv/bin/python tools/training/train_vehicle_type.py runs/vt`
   prints cross-validated accuracy (folds by time) and exports `vehicle_type_in.onnx` + `.json`.
4. Copy both to `vision_ai/bundled_models/vehicle-type-in/` and run `bundle_hashes.py`.

The app uses this model only to mark auto-rickshaws and drop "vehicles" that are not vehicles. Car,
motorcycle, bus and truck stay with the COCO detector, which saw far more examples of them.
