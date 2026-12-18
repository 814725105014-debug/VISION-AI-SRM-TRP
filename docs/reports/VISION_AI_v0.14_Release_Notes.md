# VISION AI 0.14.0 — release notes

Released 2026-12-18. This release folds the 0.12.2 work in progress and two rounds of fixes into one
version: **two/three-wheelers, the first vehicle after start-up, wrong plates, and fast vehicles**.

Installer: `VISION-AI-Setup-0.14.0.exe` is built by the *Windows installer* workflow on the tag and
attached to the [GitHub release](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/releases/tag/v0.14.0).
Source and wheel are attached by the *Release* workflow. On a PC that already runs VISION AI the same
setup **updates in place**: same folder, same shortcuts, and the database, photos, cameras, users and
settings in `%LOCALAPPDATA%\VISION AI\data` stay as they are.

## What is new

**Two- and three-wheelers (0.13)** — the tracker could not start a track from a bike's own detection
(`high_thresh` 0.50 against a 0.22–0.35 bike score); that is fixed, with per-class thresholds
(motorcycle 0.22, bicycle 0.25), a 2×2 zoomed second detector pass on pictures ≥ 960 px, a zoomed
plate search inside the vehicle, enlarged/straightened plate crops, and a lower minimum plate width
(60 → 50 px). Auto-rickshaws have no COCO class: they are recovered by the lower car threshold, the
zoomed pass and the existing `vehicle-type-in` model. Full report:
`docs/reports/VISION_AI_v0.13_Two_Wheelers_First_Vehicle_Plate_Safety.md`.

**The first vehicle after start-up (0.13)** — models are now loaded *and warmed up* before the camera
workers start (frames used to be skipped while a model loaded), the first track is confirmed on its
first hit, an idle probe detects once a second while the gate looks empty, and a vehicle entering at
the frame edge keeps its track instead of starting a new one every frame.

**Wrong plates are never auto-registered (0.13)** — per-character confidences are aligned with the
text again (separators used to shift them), the Indian format check is real (state/UT codes incl. TG,
RTO 01–99, BH year ≥ 2021, no I/O in the series), the look-alike repair is deterministic and counted
(`max_repairs` 1), close-call characters are counted (`max_weak_positions` 0), auto-accept needs a
reading of the *plain* plate crop (`require_plain_read`), and the invalid-consensus fallback can no
longer be trusted. Anything failing goes to the review queue with `plate_candidate` and a reason.

**Fast vehicles (0.14)** — the gate used to *sample* 3 frames/s when it was empty (8 with a vehicle
in view), always take only the newest frame and sleep after each frame, so a bike crossing in 0.7 s
was often seen once or not at all. Now the camera thread hands frames over in capture order from a
short ring buffer, the motion check runs on every captured frame, only the detectors are rate-capped
(`max_fps` 10), the capture timestamp is the pipeline clock, `min_hits` is 2, `min_track_s` 0.2 s,
`match_iou` 0.15, and a **Frames dropped** counter with a 30 s log line makes a slow PC visible.
Reports: `docs/reports/VISION_AI_v0.14_Fast_Vehicles.md`.

**New in 0.14** — the **gate zone** (`detection.vehicle_roi`), which limits the motion gate and both
detectors to the lane; `tile_min_interval_s` so the zoomed second pass cannot stall the frames around
a fast vehicle; `processing.max_backlog`, `drop_log_s`; the speed test
`tools/validation/speed_eval.py`; camera guidance for fast vehicles (shutter, fps, angle, speed
breaker) on the Cameras page and in `docs/vision-ai-cameras.md`.

**Carried over from 0.12.2** — Firebase Authentication for the fixed verified administrator and
reviewed-event metadata sync to Supabase (no media uploads). See
`docs/reports/VISION_AI_v0.12.2_Update.md` and `docs/firebase-cloud-sync.md`.

## Upgrading

- **Your data is untouched.** The setup updates the program in place; the database, evidence, cameras,
  users and settings stay.
- **Stored settings are kept as they are.** A PC that already ran an older version keeps its saved
  values, so the new defaults only apply to a fresh configuration. Two of them matter most:
  `tracking.high_thresh` (0.50 on old installs; the tracker now clamps it to the lowest class
  threshold, so bikes are no longer filtered out) and `processing.idle_fps`. To adopt every new
  default, *Settings → Recognition →* set the values from the table in
  `docs/reports/VISION_AI_v0.14_Fast_Vehicles.md` (section H), or reset the settings.
- **No model re-download** is needed if the models are already installed.

## Verification

- 330 Python tests pass, 4 skipped, on this repository (`python -m pytest -q tests`); the upstream
  `test/test_alpr.py` cases that download models need internet.
- The suite also passes against a **clean wheel install** (sdist + wheel built with `python -m build`,
  installed into an empty virtual environment with `[dashboard,onnx]`): 328 passed, 2 path-only
  failures caused by running the tests outside the repository.
- ruff (check + format), mypy and pylint (10.00/10) are clean on `fast_alpr vision_ai test tests`
  with the versions pinned in `uv.lock`.
- **CI on the tag:** the *Release* workflow built the wheel and sdist and attached them to this
  release (tests green on Python 3.10–3.13) and deployed the docs site; the *Windows installer*
  workflow built `VISION-AI-Setup-0.14.0.exe`, installed it silently on a Windows runner, checked
  the start-menu shortcut and that onnxruntime/OpenCV/pystray import, and attached it with its
  `.sha256`.
- **Not measured:** detection and plate accuracy on real gate footage (no footage here). Run
  `python tools/validation/speed_eval.py --video <clip> --truth <csv> --compare` and
  `python -m vision_ai evaluate classes --truth <csv> --db <db>` on the gate PC.

## Known limitations

- The camera remains the limit for fast vehicles: 15 fps or a 1/60 s shutter cannot be fixed in
  software. Use 30+ fps, a 1/500 s shutter, 1280×720 at the plate, an along-the-lane angle and a speed
  breaker (see `docs/vision-ai-cameras.md`).
- Auto-rickshaws have no dedicated detector class yet; a fine-tuned vehicle detector is the proper
  fix (`docs/vision-ai-dataset.md`).
- Hardware video decode is a build-level property of the OpenCV/FFmpeg install, not a setting; the
  gate reports which backend it opened and prefers MSMF/V4L2 for USB cameras. Inference speed-up is
  `detection.provider` (DirectML/OpenVINO/CUDA).
- The stricter accept rules trade review work for safety: expect more items in the review queue than
  before, and no wrong plate in the trusted field.
