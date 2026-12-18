# VISION AI 0.15.0 — hard conditions: moving-vehicle-only registration, deblurring, night handling

Unreleased work on top of 0.14.0. Everything here is additive: the 0.14 pipeline, dashboard,
cameras, IN/OUT direction, review queue, offline sync and the Windows installer are unchanged in
their contracts, and the whole suite passes (342 passed, 4 skipped).

## What the audit found (before this change)

| area | what existed | what was missing |
|---|---|---|
| vehicles | YOLOX-nano/tiny ONNX (COCO: car, motorcycle, bus, truck, bicycle) + a 2x2 tiled pass for small/far vehicles, gate-zone ROI | YOLOv8 was not used; auto-rickshaw has no COCO class (recovered by `vehicle-type-in` + lower car threshold) |
| tracking | own tracker with ByteTrack-style two-stage association (high-confidence start, low-confidence keep-alive), nearness re-association for fast/growing boxes, configurable `match_iou`/`min_hits`/`min_hits_first`/`max_lost_s` | no per-track movement record, so a parked vehicle or a detector lock-on produced tracks that could be registered |
| plate detection | `yolo-v9-t-384-plate` ONNX, per-track ROI search, zoomed second look inside two-wheelers/autos, tilt second look | plate crops were never deblurred |
| OCR | fast-plate-ocr (bundled ONNX, offline), two-row split/extension, upscale, deskew, CLAHE, glare boost, Indian look-alike repair, confidence per character | **no PaddleOCR** (the README never mentioned it — it is not in the code base); no motion deblurring; night handling limited to CLAHE |
| voting | confidence-weighted whole-string grouping, then per-position vote on equal-length strings, plain-crop support, weak-position and repair counts, review fallback | no explicit "best K crops" selection: every collected read was voted |
| registration | accepted only when format + confidence + weakest character + agreement + agreeing reads + plain-crop support + repairs/weak positions all pass, else `pending`/`rejected`; duplicate merge per gate/camera with a cooldown window and one registration per track | movement was not part of the rule |
| performance | camera thread with latest-frame buffer, motion gate, detection-rate cap, OCR budget per track, frame-drop counters, per-stage timers, System health page | no deblur/night stage, no parked counter |

## What this change adds

1. **`vision_ai/motion.py` — moving vehicles only.** Every track keeps a motion record: centroid
   travel over a window divided by the box diagonal, plus the share of changed pixels inside its
   box (frame differencing). Either one above its threshold means *moving*; neither above it for
   `motion.parked_after_s` means *parked*. A parked track is dropped before any plate work, counted
   in `tracks_parked` and logged once (`PARKED …`). A track that already crossed the line is kept
   (queuing behind the barrier after crossing is still a passage).
2. **`vision_ai/enhance.py` — deblur + night, plate crops only.**
   - Deblur: motion PSF direction from the gradient histogram, both that direction and its
     perpendicular tried, two lengths (5, 11 px), Richardson-Lucy (Wiener and unsharp are the
     alternatives). The FFT convolution makes a deblur cost ~25 ms on a 144x48 crop instead of
     ~250 ms with OpenCV's direct filter; the loop stops as soon as the blur score doubles.
   - Optional ONNX deblur model (NAFNet / DeblurGAN-v2 export) via `ocr.deblur_onnx_model`; used
     only if the file loads, otherwise the classical path runs (one warning line).
   - Night: glare compression, gamma lift, CLAHE on L, bilateral denoise (fastNlMeans for large
     crops) — chosen from the crop's brightness, saturation and glare share.
   - A crop with no contrast (standard deviation < 8) is skipped: it is not a plate.
3. **`vision_ai/ocr_paddle.py` — PP-OCR as the main OCR, fast-plate-ocr kept.**
   `ocr.engine` = `fast` (default, offline), `paddle`, or `paddle_then_fast` (both, better reading
   wins — cross-check). Text is restricted to A-Z/0-9, two-line plates are split and joined, and
   the same `PlateRead` structure feeds voting so nothing downstream changes. Without the optional
   `[paddle]` extra the gate logs one line and stays on fast-plate-ocr.
4. **Best-K crops in voting** (`ocr.best_crops`, default 8): the K highest-weight crops are voted,
   so twelve blurred reads cannot outvote one sharp one. `0` keeps the old "vote everything".
5. **`vision_ai/registration.py` — one place for the registration rules.** Movement is now part of
   "may this be registered automatically"; everything else is still `pending`/`rejected` for the
   review queue. A crossing recorded by the line judge counts as movement evidence.
6. **`tools/validation/engine_eval.py` — before/after evaluation over a folder of clips**: per-class
   detection rate, plate exact match, character accuracy (1 - CER), FPS and latency, with
   `before (0.14 settings)` vs `after (0.15 defaults)`.
7. **Tests**: `tests/test_hard_conditions.py` (12 tests) — parked ignored, moving registered,
   duplicate suppressed, blurred crop improved, night crop improved, wrong format → review, plus
   the motion record, the registration rules and the PaddleOCR adapter (stub recogniser, no model).
8. **Version 0.15.0** in `pyproject.toml`/`uv.lock`, and a new optional extra:
   `paddle = ["paddleocr>=2.7", "paddlepaddle>=2.6"]`.

## Settings: old value → new value

| setting | 0.14 | 0.15 | why |
|---|---|---|---|
| `motion.enabled` | – (new) | `true` | moving vehicles only |
| `motion.window_s` | – | `1.0` | window of the centroid-travel measurement |
| `motion.min_travel` | – | `0.25` | 25 % of the box diagonal per window counts as movement |
| `motion.min_diff_share` | – | `0.02` | 2 % changed pixels inside the box |
| `motion.parked_after_s` | – | `3.0` | still this long ⇒ parked, never registered (0 disables) |
| `ocr.engine` | – | `fast` | PP-OCR is opt-in (keeps the offline install) |
| `ocr.deblur` | – | `true` | motion deblurring of blurred crops |
| `ocr.deblur_min_sharpness` | – | `80.0` | only crops blurrier than this are deblurred |
| `ocr.deblur_method` | – | `richardson_lucy` | `wiener`/`unsharp` are the cheap alternatives |
| `ocr.deblur_iterations` | – | `4` | 6 was slower with no better read in the checks |
| `ocr.deblur_onnx_model` | – | `""` | optional NAFNet/DeblurGAN-v2 ONNX |
| `ocr.night_enhance` | – | `true` | gamma + CLAHE + denoise + glare clipping |
| `ocr.night_denoise` | – | `true` | bilateral on plate crops |
| `ocr.night_glare_clip` | – | `true` | compress headlight highlights |
| `ocr.best_crops` | – | `8` | K best crops are voted |
| `recognition.require_movement` | – | `true` | movement is part of auto-registration |
| `tracks_parked` counter | – | new | shown with the other counters on System health |

Nothing that existed changed its value: the 0.14 defaults (`max_fps` 10, `idle_fps` 5,
`match_iou` 0.15, `min_hits` 2, `max_lost_s` 1.5, `min_sharpness` 8, …) are untouched.

## Requirement map

| # | requirement | where |
|---|---|---|
| 1 | moving vehicles only | `motion.py`, engine parked drop, `motion.*` settings, `tests/test_hard_conditions.py::test_parked_vehicle_is_never_registered` |
| 2 | tracker tuned for fast objects, one ID per passage | existing two-stage tracker (high/low confidence + nearness re-association) kept and documented; `tracking.*` settings unchanged |
| 3 | better plate crops (bigger input, ROI, padding, upscale, deskew) | existing detector ROI/tiling + `imaging.upscale_for_ocr`/`deskew`/`crop` padding, unchanged and reused by both readers |
| 4 | motion deblurring before OCR | `enhance.deblur`/`enhance_plate`, `ocr.deblur*` settings, optional ONNX model |
| 5 | night enhancement | `enhance.night_enhance`, `ocr.night_*` settings |
| 6 | PaddleOCR as main OCR, fast as fallback, charset, regex, look-alike repair, two-line | `ocr_paddle.py`, `plates.py` (unchanged rules), `ocr.engine` |
| 7 | best-K crops + confidence-weighted voting | `voting.vote(top_k=…)`, `ocr.best_crops`; per-character vote already existed |
| 8 | register only when all rules pass, else review | `registration.decide_registration`, engine `_finalize` |
| 9 | one registration per track, plate cooldown, re-link after an ID switch, logged | existing `dedup.merge_duplicate` (kept) + `stats.merged`; per-track `finalized` flag |
| 10 | real-time, camera thread, OCR only on selected crops, metrics | existing `source.py`/`engine.CameraWorker`/stage timers/drop counters (+ new `tracks_parked`); deblur capped at 60 000 px crops and ~25 ms |

## Commands

```bash
# tests and linters (from the repository root; uv provides the pinned toolchain)
make format && make check_format && make ruff && make mypy && make pylint
uv run pytest tests -q                 # 342 passed, 4 skipped

# run the gate locally (needs the models once: python -m vision_ai models download)
python -m vision_ai run --data-dir data

# hard-condition evaluation over a folder of clips
python tools/validation/engine_eval.py --videos clips/ --truth labels/ --json eval.json
#   labels/: one CSV per clip, e.g. clips/fast.mp4 -> labels/fast.csv
#   rows: ts,plate[,class]        e.g.  12.4,TN45AB1234,motorcycle

# single clip speed/quality check (0.14 script, unchanged)
python tools/validation/speed_eval.py --video fast.mp4 --truth fast.csv --compare
```

`engine_eval.py` prints two blocks (`before (0.14 settings)`, `after (0.15 defaults)`) with, per
class, detection rate and exact-plate rate, plus overall detection, plate exact, character
accuracy, wrong auto-accepted count, mean/p95 latency and processed FPS. Expected on the synthetic
test scenes: 100 % detection and no wrong auto-accept both before and after (nothing is blurry or
dark enough to trigger the new stages); on real night/fast footage the "after" run is the one to
compare.

## Installer / offline note

- The offline installer is unaffected: no new mandatory dependency and no model download at
  start-up. `fast-plate-ocr`, the vehicle/plate detectors and the vehicle-type model are still the
  bundled ones, so a gate that installs 0.15.0 behaves exactly like 0.14.0 until a setting is
  changed.
- PP-OCR is optional (`pip install -e .[paddle]`, not part of `installer/build_windows.sh`). If it
  is installed later on a gate PC it downloads its recogniser models on first use — that PC needs
  internet once. Keeping `ocr.engine = "fast"` avoids that entirely.
- The optional deblur ONNX model is a plain file: drop it anywhere and point
  `ocr.deblur_onnx_model` at it. If it fails to load, the gate logs one line and deblurs classically.

## Measured here (this sandbox, CPU only)

| item | number |
|---|---|
| test suite | 342 passed, 4 skipped |
| deblur, 144x48 blurred crop, Richardson-Lucy, 4 iterations | ~25 ms worst case (was ~250 ms with the direct filter) |
| night enhancement, same crop | ~0.5 ms |
| FFT convolution vs OpenCV direct filter | max abs difference 1.5e-5 (same result, ~10x faster) |
| Python tests for the new modules | 12 |

## Remaining limitations

- **No real gate footage here**: the deblur/night stages are verified on synthetic crops and unit
  tests. Their effect on the campus gate has to be measured with `engine_eval.py` on recorded
  night/fast clips (that is what the script is for).
- **PaddleOCR is not installed in this sandbox** (paddlepaddle is ~100 MB and its models download
  from hosts this sandbox cannot reach). The adapter, the chaining, the charset rules, the two-line
  join and the fallback are tested with a stub recogniser; the PP-OCR call itself is untested here.
  Set `ocr.engine = "paddle"` on a machine with the extra installed and check the first reads
  before switching a gate.
- **Jetson/hardware acceleration on PP-OCR** depends on the paddlepaddle build (the ONNX path keeps
  the existing ONNXRuntime providers).
- **The tracker is not Ultralytics ByteTrack**: the repository's own tracker already implements the
  two-stage (high/low confidence) association plus nearness re-association that ByteTrack is used
  for, with no torch dependency. Swapping in `ultralytics` would add ~1 GB of dependencies to a
  gate PC for no measured gain on this pipeline; the config knobs (`match_iou`, `min_hits`,
  `min_hits_first`, `max_lost_s`) are the tuning surface.
- **YOLOv8 is not adopted**: the shipped detector is YOLOX (same COCO classes, ONNX, ~2 ms). A
  YOLOv8 export can replace it by adding a registry entry in `vision_ai/models.py`, but no v8 ONNX
  model is bundled, so the download/offline story would change.
- The camera is still the limit for fast vehicles (shutter and frame rate), not the software.
