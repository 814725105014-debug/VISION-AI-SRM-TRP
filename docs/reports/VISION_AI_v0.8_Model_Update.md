# VISION AI v0.8: live video, plate reader and vehicle type update

Date: December 2026. Development PC measurements; no gate footage was available.

## 1. What was asked

After installing v0.7.0 on the gate PC the owner reported: boxes on the live video look bad; the live video
should play smoothly at normal speed; recognition may run slower but must never lose a vehicle; plate
reading and vehicle classification have errors. A public Indian traffic video (Delhi / Uttar Pradesh,
1280×720, 30 fps, 2 min, downloaded from YouTube) was supplied for training and testing, and Tamil Nadu
footage was requested if it could be found. The fix had to install as an update, not a reinstall.

## 2. Data, and what could not be obtained

- **Video used:** the supplied clip only. Plates in it are Delhi, UP and Haryana; **no Tamil Nadu plates**.
- **Tamil Nadu footage:** not obtained. From this development environment YouTube, Kaggle, Zenodo and
  Hugging Face are blocked, and the Indian plate datasets found by search either need those sites or are
  not public (for example Indian_LPR). Synthetic plates are therefore Tamil Nadu weighted (55 % `TN`) to
  make up for it, but **no accuracy on Tamil Nadu plates has been measured**.
- **Labels:** typed by a person looking at each crop (56 plate tracks, 277 vehicle crops). OCR output was
  never used as a label. Unreadable tracks were left out.
- **Split:** by time, fixed before training. Plate tracks first seen before 70 s are the training half,
  from 70 s the test half (22 distinct plates). Six training-half tracks (`44, 46, 48, 52, 53, 54`) are
  the validation set that chose the checkpoint. The test half was not used for training.
- The video, crops and labels are not committed (third-party video; real people's plates).

## 3. Changes

| Area | Change |
|---|---|
| Live video | `/video/{id}` sends every camera frame (up to 25 fps, 960 px default, 1280 px on the dashboard) with **no boxes**. Boxes only with `overlay=1`, which an admin turns on per browser tab in *System health → Detection check*. Video files play at their real speed. |
| Processing rate | Recognition runs at *max fps* while vehicles, plates or tracks are present and at *idle fps* (new, default 3) when the picture is empty, so a new vehicle is seen within about 0.33 s and then followed at full rate. |
| Plates at the picture edge | A plate cut off by the picture edge is not read (misreads such as a missing last character came from these) and is not kept as the evidence photo. |
| Plate to vehicle | A plate is given to the vehicle whose lower part it sits in (an auto in front of a car no longer gets the car's plate). |
| Tracking | A third, near-match pass keeps a fast, close vehicle as one track (fewer duplicate events). |
| Plate reader | New default `cct-xs-in`, fine-tuned from `cct-xs-v2-global` on synthetic Indian plates plus the training-half crops. Ships inside the program. |
| Acceptance | `min_agreement` 0.60 → **0.70** (see 5). Existing installations on the old default move with migration 4; changed values are kept. |
| Vehicle type | New bundled `vehicle-type-in` model (MobileNetV3-Small) marks auto-rickshaws and drops "vehicles" that are not vehicles (no plate). Car / motorcycle / bus / truck stay with YOLOX. |
| Dashboard check | A new test parses the dashboard's script with Node.js: a syntax error found during this work would have left the page blank. |
| Update | `installer/build_update.sh` builds `VISION-AI-Update-0.8.0.exe`, which replaces only the program files of the existing installation. Data and settings stay. |

## 4. Root causes found on the video (old code, v0.7.0)

1. Plates cut off at the bottom of the picture were read (wrong or short) and kept as evidence.
2. A vehicle that moves fast close to the camera split into several tracks: duplicate events.
3. `cct-s-v2-global` (the v0.7 default) drops the last character of many 10-character Indian plates.
4. Overlapping vehicles: plate given to the wrong vehicle.
5. Auto-rickshaws were never classified as such (COCO has no class); a roadside planter was a "truck".

## 5. Measurements

### Plate reader, per crop (plates ≥ 60 px wide, not at the edge)

Validation tracks (training half, not trained on, 112 crops):

| Reader | 60–89 px | 90–129 px | ≥ 130 px | All |
|---|---|---|---|---|
| `cct-xs-v2-global` (stock) | 6.8 % | 61.1 % | 82.4 % | 35.7 % |
| `cct-xs-in` (fine-tuned) | 39.0 % | 75.0 % | 100 % | **59.8 %** |

Test half (439 crops):

| Reader | 60–89 px | 90–129 px | ≥ 130 px | All |
|---|---|---|---|---|
| `cct-s-v2-global` (v0.7 default) | 4 % | 50 % | 76 % | 26.4 % |
| `cct-xs-v2-global` (stock) | 12 % | 82 % | 90.5 % | 43.7 % |
| `cct-xs-in` (fine-tuned) | 35.8 % | 71.5 % | 69.0 % | **51.3 %** |

On the test half the fine-tuned reader is much better on small (distant) plates and worse on large ones;
the large-plate errors are mostly letter confusions (M→H, Q→O/D, V→Y, K→X) on a few tracks, so this
bucket (42 crops) is noisy. A second training run with narrow fonts and extra M/H/Q/D/V/Y/K/X/W did not
improve the validation score and was not used.

### Whole pipeline, per vehicle (7.5 fps, from the real `CameraPipeline`)

Test half (70 s to the end, 22 labelled plates):

| Setup | Events | Read exactly | Within 1 character | Auto-accepted | of which wrong |
|---|---|---|---|---|---|
| v0.7 code + `cct-s-v2-global`, agreement 0.60 | 73 | 11 | 15 | 4 | 0 |
| v0.8 code + `cct-xs-v2-global`, agreement 0.60 | 67 | 17 | 17 | 10 | 0 |
| v0.8 code + `cct-xs-in`, agreement 0.60 | 68 | 15 | 21 | 14 | **2** |
| v0.8 code + `cct-xs-v2-global`, agreement 0.70 | 67 | 17 | 17 | 7 | 0 |
| **v0.8 code + `cct-xs-in`, agreement 0.70 (shipped)** | 68 | 15 | 21 | **12** | **0** |

Training half (0–70 s, 30 labelled plates), agreement 0.70:

| Reader | Read exactly | Auto-accepted | of which wrong |
|---|---|---|---|
| `cct-xs-v2-global` (stock) | 18 | 9 | **2** (`DL2CB8479`, `DL7CM6292`) |
| `cct-xs-in` | 29 | 20 | 0 (but it was trained on these plates, so this flatters it) |

**Honest caveat on the 0.70 threshold.** The two wrong auto-accepts of the fine-tuned reader
(`UP14HT1042` for UP14MT1042, and `UP32DD2742`) had agreement 0.66 and 0.65; every correct accept on the
test half had 0.72 or more. The threshold was raised **after** seeing this, so the "0 wrong" on the test
half is optimistic. On the training half the stock reader made wrong accepts at 0.75 and 0.80, so
agreement alone does not separate right from wrong. Uncertain readings are not lost: they go to **Review**
with the best guess shown dashed.

### Vehicle type (274 crops, 4-fold cross-validation by 30 s blocks of time)

| | COCO label only (v0.7) | COCO + `vehicle-type-in` (v0.8) |
|---|---|---|
| Overall correct | 89.4 % | 96.0 % |
| Auto-rickshaws | 0 / 17 | 15 / 17 |
| Not a vehicle | 0 / 5 | 5 / 5 |
| False "auto" | 0 | 2 |

Buses 7/8 and trucks 7/9 are unchanged (COCO label). Only 8 buses, 9 trucks and 5 non-vehicles were in the
video: treat these as indications, not field accuracy.

### Live video

Demo server on the development PC with the video as a camera: `/video/delhi` delivered 23.2 frames/s
without boxes and 23.0 with boxes (v0.7: about 10), while the camera ran at 29.9 fps (real time).

## 6. Limits and next steps

- No Tamil Nadu and no gate footage was measured. TN plates differ in fonts, IND strips and two-row
  layouts on two-wheelers. **Record gate footage** (see `docs/vision-ai-dataset.md`), label it, and
  retrain with `tools/training/` using verified crops (`export-verified`).
- One video, 22 test plates: the numbers above have wide error bars.
- The fine-tuned reader still confuses some letters (M/H, Q/O/D). Keep an eye on the Review queue during
  the first weeks; a corrected plate is a training label.
- The synthetic plates are 55 % `TN`, and on an unreadable auto-rickshaw plate the reader guessed
  `TN11D4223`; it was rejected (low confidence), but watch for "TN" guesses on unreadable plates.
- To go back to the stock reader: in **Settings**, set *OCR model* to `cct-xs-v2-global` and save.
