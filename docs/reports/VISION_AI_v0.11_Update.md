# VISION AI 0.11: headlight glare, night and weather measured, campus cloud connected

What changed in 0.11, why, and what was measured. Every figure below was measured on the development
container (4 CPU cores, no GPU). Nothing is estimated.

The night, glare and weather test material is **synthetic**: real labelled plate crops and a real
video, changed by a program to look like night infrared, headlight glare, rain and so on. It is
marked as such everywhere. **No real night footage from a Tamil Nadu gate has been measured yet.**

## 1. The problem that was reported

At night the gate CCTV cameras switch to infrared and send a grey picture. Headlights shine
straight into the camera and wash out the plate. Rain, mist, low sun and glare make it worse, and
plates use many different fonts. This affects bikes, cars, autos, lorries, ambulances and every
other vehicle.

## 2. Open repositories searched and tried

| Repository | What it does | Licence | Result |
|---|---|---|---|
| [Zero-DCE (TensorFlow port)](https://github.com/Thehunk1206/Zero-DCE) | learned low-light brightening | MIT | tried: **fewer** plates read (table below) |
| [Zero-DCE++](https://github.com/Li-Chongyi/Zero-DCE_extension) | same, faster | CC BY-NC (no commercial use) | not usable |
| [SCI](https://github.com/vis-opt-group/SCI) | self-calibrated low-light brightening | none stated | not usable without a licence |
| [robust-lpr-restoration](https://github.com/Girish-Krishnan/robust-lpr-restoration) | plate restoration before reading | none stated | not usable without a licence; its idea (restore, then read) was tried with the filters below |
| [Low-Light-Image-Enhancement-and-Detection](https://github.com/Auggen21/Low-Light-Image-Enhancement-and-Detection) | classic low-light filters (CLAHE, gamma, retinex) | none stated | the same classic filters were written here from the published methods and measured |
| [albumentations](https://github.com/albumentations-team/albumentations) ([weather examples](https://albumentations.ai/docs/examples/example_weather_transforms)) | rain, fog, sun glare, shadow and motion-blur effects | MIT | used **for testing and training only**, never on the gate PC |

A recent paper on the same problem (low light together with headlight glare) is
[arXiv 2412.16478](https://arxiv.org/pdf/2412.16478). Its finding matches ours: glare has to be
handled locally, because whole-image brightening makes the blown-out part worse.

## 3. Test sets (synthetic)

- **Crops:** the 464 plate crops of the labelled test half (25 vehicles, never used for training).
- **Conditions:** each crop in 9 versions, made by `tools/training/conditions.py`: clean, night
  infrared (grey, noisy, dark), headlight (a bright blob over part of the plate), infrared bloom,
  fog, rain, sun glare, shadow and motion blur.
- **Video:** the labelled test half of the 0.8 video. The night version was turned into grey,
  dark, noisy "infrared" frames with a vignette (synthetic).

## 4. Filters measured on every crop (synthetic conditions)

Each cell gives **exact reads / wrong but valid-looking reads**, out of 464 crops per condition.
Higher exact is better. Lower wrong is better, because a valid-looking wrong reading is the one
that could be auto-accepted.

| Condition | No filter | CLAHE | Gamma | Retinex | Dehaze | Zero-DCE |
|---|---|---|---|---|---|---|
| **All 9 together** | 1,451 / 2,132 | **1,481 / 1,947** | 1,478 / 2,046 | 1,132 / 2,359 | 1,330 / 2,019 | 939 / 2,523 |

CLAHE (contrast-limited adaptive histogram equalisation on the luminance, worked at twice the
size) did best on crops. Zero-DCE and retinex lost many plates.

## 5. Crop gains did not survive the video check, until limited to glare

On the videos, CLAHE on **every** plate caused wrong auto-accepts, which are never acceptable:

| Test half (22 labelled plates) | Accepted | Correct | **Wrong accepted** | Read exactly |
|---|---|---|---|---|
| Day, no boost | 12 | 12 | 0 | 15 |
| Day, CLAHE on every plate | 14 | 13 | **1** (UP14ED7864, a Q read as D) | 17 |
| *Synthetic night*, no boost | 7 | 7 | 0 | 16 |
| *Synthetic night*, CLAHE on every plate | 5 | 4 | **1** | 14 |
| Day, **CLAHE only on glare** (shipped) | 12 | 12 | 0 | 15 |
| *Synthetic night*, **CLAHE only on glare** (shipped) | 7 | 7 | 0 | 16 |

Where it helped most on crops was headlight glare. So 0.11 boosts a plate crop **only when more
than 10 % of it is blown out** (`has_glare`, pixel level 245 or above). On the crops this rule
touched 224 of 464 headlight crops, 7–8 sun-glare and clean ones, and no night or rain crops:

| Condition (synthetic) | No filter | CLAHE on glare only (shipped) |
|---|---|---|
| Headlight | 134 / 260 | **147 / 234** |
| Infrared bloom | 182 / 222 | 181 / 200 |
| Clean | 232 / 191 | 232 / 190 |
| Night infrared | 215 / 213 | 215 / 213 (untouched) |
| **All 9 together** | 1,451 / 2,132 | **1,463 / 2,078** |

Thresholds of 5 % and 20 % were also measured (1,462 / 2,081 and 1,458 / 2,097); 10 % was best. The
setting is *Settings → Recognition → Boost plate contrast (headlight and sun glare)*, on by
default. Plates that are merely dark keep the existing *Enhance dark plates* step.

## 6. A reader trained on night, glare and weather: measured, not shipped

The shipped Indian-plate reader was fine-tuned further with the training crops (never the test
half). Half of them were given one of the synthetic conditions at random
(`VAI_CONDITION_AUG=0.5 python tools/training/train_ocr.py ...`).

| | Shipped reader | Weather-trained reader |
|---|---|---|
| Validation accuracy (held-out training split) | 0.465 | 0.458 (best epoch) |
| Synthetic condition crops, all 9: exact / wrong-valid | 1,451 / 2,132 | 1,604 / 2,226 |
| Clean crops: exact / wrong-valid | 232 / 191 | 233 / 204 |
| Day video: accepted / correct / **wrong** | 12 / 12 / **0** | 17 / 12 / **5** |
| *Synthetic night video*: accepted / correct / wrong | 7 / 7 / 0 | 7 / 7 / 0 |

It reads more synthetic-weather crops exactly, but those crops are made by the same program it was
trained with. It is also more confident when it is wrong, and on the real day video it
**auto-accepted 5 wrong plates**. It is **not shipped**. The training option stays in
`tools/training/train_ocr.py`, because the right next step needs it: train on **real** night
crops from the gate cameras, confirmed by a person, and accept the model only with zero wrong
auto-accepts on held-out real footage.

## 7. What helps most at night: the camera itself

These are standard settings on ANPR and CCTV cameras. They were **not** measured here, but they
attack the cause instead of the symptom:

| Camera setting | Why |
|---|---|
| **HLC** (headlight compensation) or **BLC** (back-light compensation) on | Masks the headlight blob before it floods the picture. |
| **WDR** (wide dynamic range) on | Keeps the plate readable next to bright headlights. |
| Shutter **1/500 s or faster** at night (often "LPR mode" or "traffic mode") | Removes motion blur, the worst synthetic condition (97 exact of 464). |
| Camera angle **within about 30°** of straight on, and zoom so plates are well above 60 px wide | Plates narrower than *Minimum plate width* (60 px by default) are skipped; the Cameras page shows how many. |
| IR illuminator aimed at the plate height, not at windscreens | Retro-reflective plates then stand out clearly in the grey infrared picture. |

The Cameras page advice from 0.10 (resolution, blur, plate size) still applies.

## 8. Campus cloud: Supabase sign-in and Cloudflare R2 photos (optional)

The cloud services built on `feature/cloud-connected-version` are now part of the main line and
connected to the gate application. Both parts are **off by default**.

- **Campus e-mail sign-in.**
  - A username with "@" is checked against Supabase Auth.
  - The account's `app_metadata` must carry `campus_id: srm-trp` and a role (`head_admin`/`admin`,
    `operator` or `security`); everything else is refused.
  - Local accounts keep working, including when the internet is down; then campus sign-in says so
    (503).
- **Photo upload.**
  - A background thread reports each finished event to the Worker (`POST /v1/events`, new) and
    uploads its plate and vehicle crops to the private R2 bucket through 15-minute presigned
    links.
  - The Worker accepts a photo only after it has checked the stored file's size and SHA-256.
  - The status of pending and rejected readings is kept as it is.
  - Trial results and full scene frames stay on the PC unless switched on.
  - Failed sends retry with growing pauses; the System health page shows what was sent, what is
    waiting and any problem.
- **No secret in the repository or in settings.**
  - The Supabase secret key and R2 keys are Worker secrets.
  - The gate PC holds only its own device key, in an owner-only file.
- **Set-up with every key and command:** [`docs/CLOUD_SETUP.md`](../CLOUD_SETUP.md).

| Tests | Count |
|---|---|
| Worker (Node, in-memory Supabase/R2 mock) | 49 (3 new: event registration, validation, one device cannot change another's event) |
| Gate upload client against the real Worker code | 22 (21 + 1 Windows-only, skipped on Linux) |
| App: sign-in role mapping, refused and offline sign-in, upload queue, retries, end-to-end against the real Worker code | 18 new in `tests/test_cloud.py` |

**Not tested here:** the live Supabase project and a deployed Worker. This container's network
does not reach them, and no keys were used in development. Follow `docs/CLOUD_SETUP.md` steps 1–5
on the gate PC.

## 9. Versions

- The README now has a **Versions** table, newest at the top, with the setup file and report of
  each version.
- *Settings → System health → VISION AI* shows the version the PC runs.

## Checks

| Check | Result |
|---|---|
| `make check_format`, `make lint` (ruff, yamllint, pylint 10.00/10, mypy) | pass |
| `pytest` | 254 passed, 4 skipped |
| Worker `node --test` | 49 passed |
| `python cloud/gate_client/test_gate_uploader.py` | 22 run, OK (1 Windows-only skip) |
