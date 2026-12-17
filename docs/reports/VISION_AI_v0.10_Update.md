# VISION AI 0.10: tilted plates, unblur models measured, camera picture advice

What changed in 0.10, why, and what was measured. Every figure below was measured on the development
container (4 CPU cores, no GPU); nothing is estimated. Results on video turned by ±20° are
**synthetic** (a real video, turned by a program) and are marked as such. **No Tamil Nadu gate
footage has been measured yet.**

## 1. The problem that was reported

A photo of a parked motorcycle (plate **TN 46 AD 9007**, leaning on its side stand, plate tilted by
about 25–30°) was read on *Test → Read a photo* as **UP 77 TA 7776**, *Uncertain* (OCR 31 %, weakest
character 11 %). The reading was not accepted, which is the intended safety behaviour, but the
plate was not read.

What actually went wrong: the plate detector did **not find the tilted plate at all**. It boxed a
patch of the front mudguard next to it (score 0.58) and the reader turned that patch into a number.
The plate was not blurred; it was tilted.

## 2. Second look for tilted plates (`vision_ai/tilt.py`)

When a vehicle has no plate, or only a weak or invalid reading, its picture is turned by +15, −15,
+30 and −30 degrees and searched again. A plate found in the turned (now level) picture is read
there. Only a reading that matches an Indian registration layout **and** is confident (mean ≥ the
auto-accept confidence, every character ≥ the weakest-character limit) is used; it replaces the weak
reading of that vehicle.

| The reported photo | Plate | OCR | Weakest character | Result |
|---|---|---|---|---|
| 0.9 | UP77TA7776 (wrong patch) | 0.31 | 0.11 | Uncertain |
| 0.10 | **TN46AD9007** (turned +30°) | 0.97 | 0.96 | Clear read, note "the plate is tilted" |

The picture is turned on a canvas of the same size. A canvas grown to keep the corners makes the
plate smaller in the detector's 384 px input: the tilted plate's score fell from 0.56 to 0.17.

**Live cameras: off by default, can be switched on** (*Settings → Recognition → Live cameras: also
look for tilted plates*). Measured on the labelled test half of the 0.8 video (22 labelled plates):

| Setup (test half) | Accepted | Correct | Wrong accepted | Vehicles without a plate | Time |
|---|---|---|---|---|---|
| Normal video, no second look | 12 | 12 | 0 | 33 | 36 s |
| First version (also after weak readings, 6 tries) | 8 | 8 | 0 | 18 | ~2× |
| **Final version** (no plate found, confident only, 3 tries) | 12 | 12 | 0 | 33 | 68 s |
| *Synthetic: turned +20°*, no second look | 13 | 9 | 4 | 32 | |
| *Synthetic: turned +20°*, final version | 13 | 9 | 4 | 31 | |
| *Synthetic: turned −20°*, no second look | 15 | 11 | 4 | 24 | |
| *Synthetic: turned −20°*, final version | 13 | 10 | 3 | 23 | |

The first version gave plates to many more vehicles, but its extra turned readings disagreed with
each other, so fewer vehicles reached the agreement needed to be accepted. The final version
changes no result on normal footage and nearly doubles the recognition time, so it is off for live
cameras. Moving riders at a gate sit upright and their plates are close to level. The tilted-plate
case (a parked bike) is what the photo check is for.

**Turning every plate crop a little was measured and not kept** (1,394 labelled crops):

| Reading | Exact | Wrong but valid-looking |
|---|---|---|
| Crop as found (shipped) | 1,051 (75.4 %) | 272 |
| Also ±6° | 1,060 (76.0 %) | 306 |
| Also ±6°, ±12° | 1,066 (76.5 %) | 308 |
| Turned by the angle of the plate's edges | 1,048 (75.2 %) | 287 |
| Crop as found + edge angle | 1,053 (75.5 %) | 287 |

A few more exact reads, but many more confident wrong ones: the wrong ones are what could be
auto-accepted, so this is not used.

The synthetic turned video shows a weakness that remains: on plates turned by 20°, 3–4 wrong
plates were auto-accepted (0 on the level video), mostly Q read as D (`UP16EQ1212` → `UP16ED1212`).
Cameras should be mounted level; the *Cameras* page now says what to change (section 4).

## 3. Unblurring: repositories tried, measured, not shipped

The repositories found for plate unblurring and super-resolution were cloned and checked:

| Repository | Licence | Usable here? |
|---|---|---|
| [LPSR-LACD](https://github.com/valfride/lpsr-lacd) (plate super-resolution) | none in the repo | No: code cannot be copied without a licence; no pretrained weights; dataset on request |
| [LPDGAN](https://github.com/haoyGONG/LPDGAN) (plate motion deblurring) | none in the repo | No: same; must be trained on their dataset (Google Drive) |
| [MLPSR](https://github.com/dpgan/mlpsr) | Apache-2.0 | Dataset only, no code or model |
| [FSRCNN](https://github.com/Saafke/FSRCNN_Tensorflow) | Apache-2.0 | Yes, x2/x4 models in the repo |
| [ESPCN](https://github.com/fannymonori/TF-ESPCN) | Apache-2.0 | Yes, x2 model in the repo |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) `realesr-general-x4v3` | BSD-3-Clause | Yes, converted to ONNX for the test |

Each model enlarged every crop before it was read with the shipped reader (1,394 labelled crops,
the same as above). "Extra" means: read both and keep the better reading.

| Crops | Reading | Exact | Wrong but valid-looking |
|---|---|---|---|
| All 1,394 | crop as found | **1,051** | **272** |
| | FSRCNN x2 / x4 | 1,034 / 1,039 | 283 / 277 |
| | ESPCN x2 | 1,042 | 283 |
| | Real-ESRGAN x4 | 677 | 515 |
| | extra FSRCNN x2 / ESPCN x2 / Real-ESRGAN | 1,048 / 1,048 / 1,031 | 282 / 282 / 309 |
| Small (narrower than 90 px), 700 | crop as found | **465** | **209** |
| | Real-ESRGAN x4 | 176 | 385 |
| Blurred (sharpest 75 % excluded), 349 | crop as found | 231 | 86 |
| | extra FSRCNN x2 | 233 | 87 |
| Weak or invalid first reading, 133 | crop as found | 0 | 62 |
| | Real-ESRGAN x4 | 1 | 58 |

Real-ESRGAN makes plates *look* much sharper but invents characters (it was trained on general
photos, not plates): exact reads fell from 75 % to 49 %. FSRCNN and ESPCN change almost nothing.
None of them is shipped. What does help with blurred plates is at the camera: resolution, focus,
shutter and light (section 4). A plate-specific deblurring model would have to be trained on our
own pairs of sharp and blurred gate plates; the phone trial photos the testing phase saves are the
start of that data.

## 4. The camera picture: advice on the Cameras page

Under each camera's figures the *Cameras* page now says what to change when plates are hard to read,
from the live counters:

- the picture is below 720 lines: raise the resolution in the camera or phone app;
- more than 30 % of the readings were blurred: hold the camera still, focus on the plate area,
  raise the JPEG quality, more light or a faster shutter at night;
- more than half the plates were too small to read: move the camera closer or zoom in.

`START_HERE.md` has the IP Webcam settings for a phone used as a camera (1280×720 or 1920×1080,
quality 80–90, continuous-video focus, on a stand 2–5 m from where vehicles stop).

## 5. The dashboard in its own window

The *VISION AI* shortcut now opens the dashboard as an app window instead of a browser tab: no
address bar or tabs, its own taskbar icon, sized 1440×900. It uses Microsoft Edge, which Windows
10/11 include (or Chrome), with its own profile folder (`data\window`), so the sign-in is kept and
the window is separate from everyday browsing. Nothing new is installed and no cloud service is
involved: it shows the same local dashboard at `http://127.0.0.1:8000`. Closing the window leaves
the gate system running; the tray icon's *Open dashboard* opens it again. Without Edge or Chrome,
or with `--browser`, it opens in the default browser as before.

## Checks

- `make check_format`, `make lint` (ruff, yamllint, pylint, mypy): pass.
- `uv run pytest`: all pass, with 5 new tests for the window in `tests/test_desktop.py` and 6 in `tests/test_tilt.py` (turning and mapping boxes
  back, a plate found only at the right angle, small vehicles skipped, only confident readings
  used, the photo check replacing the wrong patch, live cameras only when switched on).
