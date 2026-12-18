# VISION AI 0.13: plates of fast vehicles (motion blur)

> **Superseded by [v0.13.1](VISION_AI_v0.13.1_Update.md)**, which keeps these readings and stops
the duplicates and invented numbers that came with them.

A vehicle that crosses the gate quickly was often not read, or was read as a rough number that a
reviewer had to correct. This release attacks exactly that: the reader now gets several views of
the crop a fast vehicle leaves behind, and the gate looks at more frames of it.

Everything else is unchanged: the vehicle detector, the plate detector, the plate reader model,
the entry/exit log and the dashboard work as in 0.12.

## 1. What was reported

> "The ANPR detects the number plate, but when a vehicle moves fast it cannot notice the plate; it
> gives rough data of it."

## 2. Why those plates were lost

Three causes, all visible in the pipeline:

1. **Few frames.** A vehicle moving its own width in under a second is in view for 2-4 processed
   frames at the default `processing.max_fps = 8`, and each frame gives one reading. Voting needs
   2-5 agreeing readings (`recognition.min_reads`, `ocr.settle_reads`), so a fast vehicle usually
   ends before there is enough evidence.
2. **A small crop.** `ocr.min_plate_width_px = 60` throws away the plate while the vehicle is still
   far away — which for a fast vehicle may be *every* frame it appears in. The frames were not used
   at all.
3. **Motion blur.** The shutter is open while the car moves, so every character is smeared
   sideways across several pixels. Measured on rendered plates, a single reading of a 90 px plate
   with a 7 px smear was exact **0 times out of 24** and returned a *different, format-valid*
   number 22 times — exactly the "rough data" reported.

## 3. What the three reference repositories contributed

The three projects given ([samay-jain/Advanced-ANPR](https://github.com/samay-jain/Advanced-Automatic-Number-Plate-Recognition-System-ANPR-),
[Rogit-28/ANPR](https://github.com/Rogit-28/ANPR), and the second link, which is the same
samay-jain project) were read for their methods. Their *models* were not taken, on purpose:

| Their approach | Why it is not used directly here | What was taken |
| --- | --- | --- |
| YOLOv8 / YOLOv11 plate detectors in PyTorch (`.pt`, `ultralytics`) | Needs PyTorch + CUDA (several GB) on a gate PC that runs offline on CPU; the bundled ONNX YOLOv9-t detector already finds the plates — the reported problem is *reading* them | Nothing (detection is not the failure) |
| EasyOCR (samay-jain) | Pulls in PyTorch; three stages (detector + recogniser + torch) per crop on a CPU gate PC | The idea of reading the crop through **several views and keeping the most confident**, which here is done with the bundled ONNX reader only |
| RapidOCR (Rogit-28) | Another heavy runtime; and its recognition model is for scene text, not plate fonts | Its **preprocessing**: CLAHE, denoising, and enlarging a crop to a minimum width before reading (`upscale`) |
| Unsharp masking / Laplacian-variance blur detection (`night_vision_processor.py`) | — | `deblur.unsharp_mask` and `deblur.streak` |
| Position-based Indian character repair and "find the plate inside a longer string" (`ocr_extractor.py`) | Their version assumes one fixed layout and rewrites characters without checking the result | `plates.extract_indian` / `find_indian`: scan windows, repair only wrong position types, **only keep a result that is a valid Indian registration** |

## 4. What changed

| # | Change | File |
| --- | --- | --- |
| 1 | **Motion deblur ladder.** When the plain reading of a crop is weak or invalid, the crop is restored with each straight-line smear length in turn (3, 5, 7, 9 px) with a Wiener filter, plus one thresholded copy; the reader keeps whichever reading it trusts. | `vision_ai/deblur.py`, `PlateReader.read` |
| 2 | **Smear and sharpness measures** (`streak`, `unsharp_mask`, `upscale`, `binarize`) to decide when a crop is worth a second look and how to prepare it. | `vision_ai/deblur.py` |
| 3 | **A plate inside a noisy reading.** `extract_indian` finds the registration in a longer OCR string ("IND TN45AB1234 2024") and repairs look-alikes only inside a valid window. | `vision_ai/plates.py` |
| 4 | **Small plates are kept, then stacked.** A plate too small to read while the vehicle is far away is kept (up to `ocr.frame_stack_reads` = 4 crops, only for fast tracks) and, when the passage ends without a plate, the frames are aligned and averaged at 2x (`deblur.stack`) into one last look. | `vision_ai/engine.py`, `deblur.stack` |
| 5 | **Fast tracks are recognised as such** (`tracking.fast_motion_widths_per_s`): speed measured against the vehicle's own width in the picture. While such a vehicle is in view without a settled plate, the live loop stops throttling to `max_fps` and processes at `processing.fast_motion_fps` (15/s by default). | `engine._is_fast`, `CameraPipeline.needs_more_frames`, `CameraWorker` |
| 6 | **A rule for reconstructed views.** A reading of an enlarged, deblurred, thresholded or stacked crop is a guess at pixels the camera never recorded. It can support a plate the camera read clearly; on its own it is accepted only when **three frames** of reconstructions agree. | `voting.vote`, `recognition.decide`, `recognition.RECONSTRUCTED_FRAMES` |

Why the ladder rather than a blur-length estimate: estimating the smear from a plate crop was
tried and is unreliable (frequency zeros, autocorrelation and a deconvolution-kurtosis search were
each off by 3-10 px on rendered plates), while the length has to be close — deblurring a 5 px
smear with a 7 px kernel reads worse than the blurred crop. Trying four lengths and letting the
reader judge is the reliable option, and it only runs when the plain reading was poor.

## 5. Measurements

Rendered Tamil Nadu plates, read by the bundled `cct-xs-in` model, no plate detector involved
(read it as "how well is a plate read", not "how well is it found"). 24 plates per condition,
20 conditions: widths 160/120/90/70 px × smears 0/3/5/7/9 px, JPEG q60 and camera noise added.
Reproduce with `python tools/validation/motion_eval.py 24` (about one minute on CPU); the raw
figures are in [motion_eval_v0.13.json](motion_eval_v0.13.json).

Reading quality of one crop (480 crops):

| Reader | exact | other number (wrong) | nothing readable | ms per read |
| --- | --- | --- | --- | --- |
| before (0.12 defaults) | 320 | 138 | 22 | 3.6 |
| **now (0.13 defaults)** | **355** (+11 %) | **125** (−13) | **0** | 7.6 |

The extra time is only paid on a crop whose plain reading was weak: a clear plate still costs
3.6 ms and makes exactly one OCR call.

A few conditions show what that means in practice:

| Condition | before | now |
| --- | --- | --- |
| 160 px, no smear | 24/24 exact | 24/24 exact |
| 90 px, 7 px smear | 0/24 exact, 22 wrong | 10/24 exact, 14 wrong |
| 120 px, 9 px smear | 2/24 exact, 20 wrong | 8/24 exact, 16 wrong |
| 70 px, 7 px smear | 0/24 exact, 24 wrong | 1/24 exact, 23 wrong |

The ladder cannot invent what the sensor never recorded: at 70 px with a 7 px smear the plate is
gone, and the honest result is "nothing better than a guess", which the gate keeps for review.

What the gate would have accepted, over 288 simulated passages of 3 frames each (accept =
valid Indian format, confidence ≥ 0.80, weakest character ≥ 0.50, and the rule in §4.6):

| | accepted, right | accepted, wrong | precision |
| --- | --- | --- | --- |
| before (0.12, 3 frames) | 79 | 30 | 0.72 |
| **now (0.13, 3 frames)** | **91** (+15 %) | 32 | **0.74** |

In words: **12 more vehicles per 288 are registered automatically, and two more wrong numbers get
through** — the wrong share of accepted plates falls slightly (27.5 % → 26.0 %), because the extra
readings usually agree with the camera rather than with the error. On the hopeless crops (60-70 px
with a 7-9 px smear, where no information is left) the extra views produce plausible but wrong
numbers more often; those are kept for the reviewer, not accepted (see §4.6), and this is the
main reason the rule exists.

Stacking frames: over 12 conditions of 3 frames, averaging them turned 50 unreadable crops into
6 while exact reads went 77 → 82. It is a *review* improvement (the reviewer sees a candidate
number instead of an empty field) and a confirmation vote; a single stacked reading can never be
accepted on its own.

## 6. Costs and limits

- CPU: 3.6 ms per clear plate (unchanged). A weak reading costs 7-22 ms because of the ladder
  (4-5 extra OCR images on the same crop). `ocr.retry_when_weak = false` restores the old cost and
  the old misses.
- `fast_motion_fps` raises the recognition rate only while a fast vehicle is in view and unread;
  the live picture is never slowed down by it.
- **Not measured yet:** real gate footage, and plates wider than those rendered here. The numbers
  above are synthetic plates with a rendered font; they show the direction and the size of the
  effect, not the campus accuracy. Record a fast vehicle at the gate (Test video), run it through
  *Settings → System health → test a video*, and compare `ocr_reads`, `ocr_skipped_small`,
  `stack_reads` and the review queue before/after.
- A camera that can freeze the motion (short shutter, e.g. 1/500 s, or a camera with a "plate
  mode") still beats any deblurring: soft pixels cannot be restored as well as they can be
  avoided. If the gate camera has a shutter setting, shorten it.

## 7. New settings (Settings → Recognition)

| Setting | Default | Meaning |
| --- | --- | --- |
| `ocr.rescue_variants` | on | Read enlarged/deblurred/thresholded views when the plain reading is weak |
| `ocr.retry_when_weak` | on | The deblur ladder (3, 5, 7, 9 px) and a thresholded copy |
| `ocr.deblur_max_px` | 15 | Longest smear whose kernel may be built |
| `ocr.upscale_min_width` | 160 | Width a small crop is enlarged to before reading |
| `ocr.frame_stack_reads` | 4 | Frames kept for the stacked last look (0 = off) |
| `recognition.require_clear_view` | on | A reconstructed view needs 3 agreeing frames to be accepted alone |
| `tracking.fast_motion_widths_per_s` | 1.0 | Above this the vehicle is "fast" (own widths per second) |
| `processing.fast_motion_boost` / `fast_motion_fps` | on / 15 | Process frames faster while a fast vehicle is unread |

## 8. Checks

- Format and lint (ruff, `ruff format`): pass on `vision_ai/`, `tests/`, `test/`.
- Python tests: 301 pass, 1 skipped (`test/test_real_models.py` needs the models downloaded; the
  six failures in `test/test_alpr.py` are the upstream library's tests that download models from
  the internet and fail in this container for both the old and the new code).
- New tests: `tests/test_rescue.py` (deblur, upscaling, stacking, plate extraction, the rescue
  rule, the acceptance rule, fast-track bookkeeping) and a fast-vehicle passage in
  `tests/test_pipeline.py`, plus the two-row reader tests adapted to the new options.
- Model behaviour on blurred plates: `tools/validation/motion_eval.py`, results above and in
  `motion_eval_v0.13.json`.
- The event `model_version` now ends in `rules=in-v4` (the plate rules changed), so a report can
  tell which rules produced it.
