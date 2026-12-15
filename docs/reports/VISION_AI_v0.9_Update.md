# VISION AI 0.9: testing phase, camera grids, smooth multi-camera live video

What changed in 0.9, why, and what was measured. Every figure below was measured on the development
container (4 CPU cores, no GPU) with the files named; nothing is estimated. The plate figures come
from one public Delhi/UP video (the same one as in 0.8). **No Tamil Nadu gate footage has been
measured yet**: the phone-camera trial results collected during the testing phase are the way to
get it.

## 1. Testing phase: trial results, Excel report, training plates

| Before (0.8.1) | Now (0.9) |
|---|---|
| Recorded-video results were hidden from the dashboard (only under *Test*). | During the **testing phase** (on by default) every camera's vehicles, the phone's included, are *trial results*: shown on the dashboard, log, review queue and reports with a **TEST** mark. |
| *Clear test results* deleted them. | **Save to Excel and clear** writes `data\test-archive\<date_time>\` with an Excel report and the plate photos, downloads the report, *then* clears. The automatic 24-hour clear and removing a test camera do the same. |
| Phone results were real data and could not be cleared. | An administrator can also clear results recorded as real before the testing phase, only by ticking that option, only while testing, and only after a second confirmation. After go-live (testing phase off) results are real and kept. |

The Excel report has three sheets: **Summary** (vehicles, IN/OUT, results by outcome, how many
checked readings were right, per camera, per vehicle type), **Results** (one row per vehicle: time,
gate, camera, direction, trusted plate, plate read, outcome, who checked it, OCR confidence,
agreement, vehicle type, plate photo) and **Training**. It is written by a small built-in writer
(`vision_ai/xlsx.py`, no new package); the files were opened with openpyxl and LibreOffice to check
them.

**Training data from the phone.** Plates a person *confirmed* or *corrected* on a live camera are
copied to `training\images` with `training\labels.csv`. Unchecked machine readings are never used as
training labels (they would teach the reader its own mistakes), and recorded videos are left out
(they are often downloaded, third-party footage). `python -m vision_ai export-verified` uses the same
rule.

## 2. Live video at the camera's own speed, and camera grids

- Each camera stream now sends **every frame the camera delivers** (cap raised from 25 to 60 fps).
  Viewers of the same camera share one encoded picture.
- New layouts **1, 2×2, 2×3, 3×3, 3×4, 4×4** on the dashboard (with a camera chooser) and on the
  Cameras page. A grid is drawn by the gate PC as **one** stream (`/video-grid`), because a browser
  keeps only about six connections open to one server. Earlier, 3×3 showed rotating still pictures
  for that reason. Each tile shows gate, camera name, **ENTRY / EXIT / BOTH WAYS** and **TEST**.
- Recognition keeps running on its own thread per camera; the video never waits for it.

Measured with 7 cameras running at once (three test videos, demo picture), 4 cores:

| Stream | Source | Streamed |
|---|---|---|
| `delhi.mp4` camera | 30 fps | **30.1 fps** |
| `gate-clip-1.mp4` camera | 10 fps | **10.3 fps** |
| Demo picture | 15 fps | 15.0 fps |
| 2×3 grid, 1920 px | mixed | 25.4 fps |
| Recognition, each of 7 cameras | target 8 | 7.75 – 7.91 frames/s |

## 3. Many cameras without starving each other

ONNX Runtime used every core for every model and spun while waiting, so several camera threads (and
the video decoding) fought over the same cores. Each model session now uses half the cores, without
spinning (`detectors.session_options`). Measured with the user's video (40 frames per camera: vehicle
detection, plate detection, up to two plate reads):

| | 1 camera | 3 cameras at once |
|---|---|---|
| Before: time per frame, median / 95th percentile | 86 / 120 ms | 186 / 257 ms |
| After | **72 / 83 ms** | **72 / 86 ms** |
| Before: frames processed per second, all cameras | 10.4 | 15.8 |
| After | **14.1** | **40.6** |

The event check on the video (below) was run with this change in place: results unchanged.

## 4. One vehicle, one passage across the cameras of a gate

Two cameras of one gate (front and rear, or two on a wide lane) used to record the same vehicle
twice. Duplicate merging (`vision_ai/dedup.py`, moved out of the engine) now looks at every camera of
the same gate: same direction, plate within the edit distance, within 30 s. Two different plates that
were each read with confidence stay two vehicles, entry and exit cameras never merge, and test and
real cameras never merge. The check and the insert happen under one lock, so two cameras finishing
the same vehicle at the same moment still give one event (tested with two threads).

## 5. Look-alike characters (8/B, 0/O, 1/I, 5/S, 2/Z, 6/G)

Measured first. Shipped reader `cct-xs-in`, 1,394 hand-labelled plate crops from the video:

- **Most errors are within one kind of character**: M↔H 27, 9→0 23, 2→3 19, 8→0 15, N→M 13,
  V→Y 12. No position rule can fix those; only more training data can.
- Letters read in a digit's place, or the other way round, were mostly **Q read as 0 or D**
  (49): the 0 in a letter's place could be D, O or Q, so no fixed table can tell.

What was tried, and kept or dropped on the numbers:

| Change | Exact crops | Wrong but valid-looking | Event check (22 plates, test half) | Decision |
|---|---|---|---|---|
| 0.8.1 rules | 1,051 | 296 (61 with all characters ≥ 0.7) | 12 accepted, 0 wrong | |
| **Series letters never I or O** (Indian rule) | 1,051 | **272 (56)** | **12 accepted, 0 wrong** | **kept** |
| Decode with the reader's second choices per position | 1,056 | 336 | 13 accepted, **1 wrong** (UP16ED1212 for UP16EQ1212) | dropped |
| Extra 4↔A, 7↔T repairs | 1,051 | 274 | | dropped |

The I/O rule follows the registration rules: series letters skip I and O because they look like 1
and 0 ([Vehicle registration plates of India](https://en.wikipedia.org/wiki/Vehicle_registration_plates_of_India));
none of the 52 labelled plates uses them. A reading such as `UP14EO7862` is now *not* a valid plate,
so it goes to review instead of looking trustworthy. The repair table also covers more layouts now:
8-character Delhi plates (`DL1C1234`), 1-digit districts with 3 series letters (`DL1CAB1234`) and BH
series (`22BH1234AA`).

The decoder that uses the reader's second choices was measured to accept one wrong plate on the video,
so it was not shipped: a wrong trusted plate is worse than a plate sent to review.

## 6. Unblurring plates: research and measurement

Repositories found:

| Repository | What it does | Fit for the gate PC |
|---|---|---|
| [LPDGAN](https://github.com/haoyGONG/LPDGAN) (IJCAI 2024) | GAN that deblurs plates; LPBlur dataset (10,288 real sharp/blurred pairs) | Trained on Chinese plates; a GAN per plate read is too slow for a CPU at 8 frames/s; licence not checked |
| [LPSR-LACD](https://github.com/valfride/lpsr-lacd) | Plate super-resolution with an OCR model as the judge | GPU training; research code |
| [MLPSR](https://github.com/dpgan/mlpsr) | Plate super-resolution benchmark dataset (2017) | Data only |

Light enhancement was measured as an extra read on the same 1,394 crops:

| Extra read | Exact crops | Wrong but valid-looking |
|---|---|---|
| none (0.9) | 1,051 (75.4 %) | 272 |
| sharpened (unsharp mask) | 1,050 | 286 |
| local contrast (CLAHE) | 1,053 | 288 |
| both | 1,049 | 295 |

None helps: each adds wrong valid-looking readings. Not shipped. Blur is best fought at the camera
(shutter speed 1/500 s or faster, camera aimed so plates cross the picture slowly) and with more
training data from the gate itself.

## 7. One setup file that installs or updates

`VISION-AI-Setup-0.9.0.exe` checks the PC. If VISION AI is installed, it shows **Update VISION AI**
(installed version → 0.9.0), skips the licence, components and folder pages, keeps the folder and
the shortcut choices, stops the running copy and replaces only the program; data stays in
`%LOCALAPPDATA%\VISION AI\data`. Otherwise it installs as before. Database changes are applied by the
app on its first start (no database change in 0.9; the new settings have defaults).

sympy and mpmath (32 MB, needed only by ONNX Runtime's model-conversion tools) are no longer
bundled: the models were loaded and run with both blocked. This keeps the setup file under GitHub's
100 MB limit so it can be downloaded straight from the repository (link in the README).

## Checks

- 220 tests pass (4 skipped: platform or optional models), ruff, pylint 10/10, mypy clean.
- Browser check of the dashboard grid, camera wall (2×3, 4×4), the Testing phase page and
  automatic clear on the demo data (6 old trial results saved to Excel, then cleared).
