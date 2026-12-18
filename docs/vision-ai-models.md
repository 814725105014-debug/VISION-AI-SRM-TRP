# VISION AI: models and licences

All inference runs locally with ONNX Runtime. Two small models trained for VISION AI ship inside the
program (`vision_ai/bundled_models/`, hashes in `SHA256SUMS.json`); the others are downloaded once with
`python -m vision_ai models download` from the official release pages below, checked against the SHA-256
hashes pinned in `vision_ai/models.py`, and recorded in `models/manifest.json`. At run time they are only
loaded from disk.

| Model | Task | Licence | Source | Input |
|---|---|---|---|---|
| `yolox-tiny` (default) | Vehicle detection | Apache-2.0 | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) release 0.1.1rc0, COCO-trained | 416×416 |
| `yolox-nano` | Vehicle detection, faster but lower capacity | Apache-2.0 | same | 416×416 |
| `yolo-v9-t-384-plate` | Licence plate detection | MIT | [ankandrew/open-image-models](https://github.com/ankandrew/open-image-models) | 384×384 |
| `cct-xs-in` (default, bundled) | Plate OCR fine-tuned for Indian plates from `cct-xs-v2-global` | MIT (base model) | `tools/training/` in this repository | plate crop |
| `cct-xs-v2-global` | Plate OCR, the stock global model | MIT | [ankandrew/fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) | plate crop |
| `cct-s-v2-global` | Plate OCR, larger stock model; drops the last character of many 10-character Indian plates | MIT | same | plate crop |
| `vehicle-type-in` (default, bundled) | Vehicle type check: auto-rickshaw and "not a vehicle" | Apache-2.0 (MobileNetV3 base) | `tools/training/` in this repository | vehicle photo, 160×160 |

`fast_alpr` (this repository's base, MIT) is kept unchanged.

Every event stores the exact model set used, for example
`yolox-tiny@<hash>;yolo-v9-t-384-plate@888397b9;cct-xs-in@<hash>;rules=in-v3`, so results can be
compared after a model change.

## What the models can and cannot do

- **Vehicle classes.** YOLOX is trained on COCO, which has *car, motorcycle, bus, truck, bicycle*. It has no
  *scooter, van* or *auto-rickshaw* class: scooters are reported as motorcycle and vans as car or truck.
  Since v0.8 the bundled `vehicle-type-in` model looks at each vehicle photo once, when the event is
  logged: it marks auto-rickshaws, and drops "vehicles" with no plate that are not vehicles at all (a
  roadside planter was logged as a truck before). Car, motorcycle, bus and truck still come from YOLOX.
  Reviewers can still set `scooter`, `van` and `auto_rickshaw` by hand. Turn it off with
  **Settings** → *Vehicle-type model (autos, not-a-vehicle)*: `none`.
- **Indian plates.** The default OCR is already the project fine-tuned `cct-xs-in`; it was not replaced
  by the batch scan feature. It was trained on synthetic Indian plates (Tamil Nadu weighted) plus
  hand-labelled crops from one public Indian traffic video; measured results are in
  [the v0.8 model update report](reports/VISION_AI_v0.8_Model_Update.md). No Tamil Nadu gate footage has
  been measured yet. VISION AI adds Indian rules on top (state codes, BH series, look-alike repair such as
  O↔0 in positions where only a digit is allowed) and never auto-accepts a plate that does not match an
  Indian format (configurable).
- **Two-row plates** (common on two-wheelers) are tried both as one image and split into two rows; the
  better-scoring reading is used. **Dark plates** are also tried with contrast enhancement. Soft crops get a
  second OCR view enlarged 2× and mildly sharpened; this is not generative deblurring and cannot recover detail
  missing from the source. It is configurable under Settings → Blur recovery for OCR. Not yet verified on gate footage.
- **Small-plate search:** accuracy-first settings run the plate detector on the full frame and four
  overlapping 60%-sized tiles, then merge duplicate boxes with NMS. This gives distant plates more
  pixels at detector input; it can add up to four plate-model calls per frame. Disable *Extra overlapping
  plate search* in Settings if the gate PC cannot sustain the processing rate.
- The default vehicle model is `yolox-tiny` rather than `yolox-nano` (roughly 5× the compute). Older
  installations on the unchanged nano defaults migrate to tiny; customized detection thresholds are
  preserved. Select nano in Settings to restore the faster profile.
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
