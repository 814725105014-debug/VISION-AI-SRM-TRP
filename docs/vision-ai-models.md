# VISION AI: models and licences

All inference runs locally with ONNX Runtime. Two small models trained for VISION AI ship inside the
program (`vision_ai/bundled_models/`, hashes in `SHA256SUMS.json`); the others are downloaded once with
`python -m vision_ai models download` from the official release pages below, checked against the SHA-256
hashes pinned in `vision_ai/models.py`, and recorded in `models/manifest.json`. At run time they are only
loaded from disk.

| Model | Task | Licence | Source | Input |
|---|---|---|---|---|
| `yolox-nano` (default) | Vehicle detection | Apache-2.0 | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) release 0.1.1rc0, COCO-trained | 416×416 |
| `yolox-tiny` | Vehicle detection, more accurate, about 5× the compute | Apache-2.0 | same | 416×416 |
| `yolo-v9-t-384-plate` | Licence plate detection | MIT | [ankandrew/open-image-models](https://github.com/ankandrew/open-image-models) | 384×384 |
| `cct-xs-in` (default, bundled) | Plate OCR fine-tuned for Indian plates from `cct-xs-v2-global` | MIT (base model) | `tools/training/` in this repository | plate crop |
| `cct-xs-v2-global` | Plate OCR, the stock global model | MIT | [ankandrew/fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) | plate crop |
| `cct-s-v2-global` | Plate OCR, larger stock model; drops the last character of many 10-character Indian plates | MIT | same | plate crop |
| `vehicle-type-in` (default, bundled) | Vehicle type check: auto-rickshaw and "not a vehicle" | Apache-2.0 (MobileNetV3 base) | `tools/training/` in this repository | vehicle photo, 160×160 |

`fast_alpr` (this repository's base, MIT) is kept unchanged.

Every event stores the exact model set used, for example
`yolox-nano@c789161e;yolo-v9-t-384-plate@888397b9;cct-xs-in@<hash>;rules=in-v3`, so results can be
compared after a model change.

## What the models can and cannot do

- **Vehicle classes.** YOLOX is trained on COCO, which has *car, motorcycle, bus, truck, bicycle*. It has no
  *scooter, van* or *auto-rickshaw* class: scooters are reported as motorcycle and vans as car or truck.
  Since v0.8 the bundled `vehicle-type-in` model looks at each vehicle photo once, when the event is
  logged: it marks auto-rickshaws, and drops "vehicles" with no plate that are not vehicles at all (a
  roadside planter was logged as a truck before). Car, motorcycle, bus and truck still come from YOLOX.
  Reviewers can still set `scooter`, `van` and `auto_rickshaw` by hand. Turn it off with
  **Settings** → *Vehicle-type model (autos, not-a-vehicle)*: `none`.
- **Indian plates.** The stock OCR models' published training regions do not list India. `cct-xs-in` was
  fine-tuned on synthetic Indian plates (Tamil Nadu weighted) plus hand-labelled crops from one public
  Indian traffic video; measured results are in
  [the v0.8 model update report](reports/VISION_AI_v0.8_Model_Update.md). No Tamil Nadu gate footage has
  been measured yet. VISION AI adds Indian rules on top (state codes, BH series, look-alike repair such as
  O↔0 in positions where only a digit is allowed) and never auto-accepts a plate that does not match an
  Indian format (configurable).
- **Two-row plates** (common on two-wheelers) are tried both as one image and split into two rows; the
  better-scoring reading is used. **Dark plates** are also tried with contrast enhancement. Neither path has
  been verified on real gate footage yet.
- **Two-wheelers and autos** (since 0.13): motorcycles/scooters/bicycles have their own lower detection
  thresholds (0.22 / 0.25 vs 0.35 for cars). When the full-size pass finds nothing on a picture at least
  960 px wide, a second pass runs over 2x2 zoomed tiles. When a two-wheeler/auto still has no plate, the
  plate detector is run again on a crop of the vehicle (up to 3 times) and on the picture turned by
  +-15/+-30 degrees. Small plate crops are enlarged to 64 px high and visibly tilted crops are
  straightened before reading; such a variant may support a number but never auto-accept it alone.
- No perspective correction is applied; steep camera angles reduce accuracy.

## Improving accuracy later (without training on unverified data)

Only readings a person confirmed or corrected are safe training labels. Export them with

```powershell
python -m vision_ai export-verified --out data\training-export
```

which writes the plate crops, `labels.csv` and a `manifest.json` with SHA-256 hashes. Auto-accepted
readings are excluded unless you pass `--include-auto`, because nobody checked them. The training scripts
used for `cct-xs-in` and `vehicle-type-in` are in `tools/training/` (see its README); retrain with the
verified gate crops once there are a few hundred of them.

## Measuring accuracy

See [testing and evaluation](vision-ai-testing.md#measuring-accuracy-on-gate-footage).
