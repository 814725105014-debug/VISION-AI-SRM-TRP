# VISION AI 0.13: two/three-wheelers, the first vehicle, and wrong plates

What was wrong, what was changed, and what was (and was not) measured. The package version metadata
is still 0.12.2: this report describes unreleased work for the next version. Nothing here is estimated:
the tests listed at the end were run; no field accuracy is claimed, because **no Tamil Nadu gate
footage and no real bike/auto photos were available in this environment**.

---

## A. Root causes, in the code as it stood at 0.12.2

### 1. Two-wheelers and auto-rickshaws were missed

| # | Cause | Where |
|---|---|---|
| 1a | **The tracker start threshold was above the motorcycle detector threshold.** `tracking.high_thresh` was **0.50** while `detection.vehicle_conf` was 0.35 and the bicycle 0.25. `Tracker.update` only *started* tracks from `high` detections (`confidence >= high_thresh`); a detection between 0.25 and 0.50 could only keep an **existing** track alive. A bike first seen at 0.30-0.45 therefore never started a track, so it was not tracked, not read, and not logged. | `tracker.py: update`, `config.py` |
| 1b | **One confidence threshold for every class.** A distant bike scores 0.2-0.35 where a car scores 0.6. A single 0.35 cut bikes off first. | `detectors.YoloxVehicleDetector.predict` |
| 1c | **No auto-rickshaw class.** COCO has car / motorcycle / bus / truck / bicycle only. An auto arrives as a low-scoring `car`/`truck`, or not at all. The bundled `vehicle-type-in` model could only *relabel* an existing detection **after** the passage; it cannot create a detection that does not exist. | `models.py` (COCO), `detectors.refine_vehicle_type` |
| 1d | **416 px input for the vehicle detector.** `yolox-nano/tiny` are exported at 416x416; a bike 20 m away is about 15x25 px in that input. Nothing was done to recover the resolution. | `models.REGISTRY`, `detectors` |
| 1e | **Plates of bikes were skipped.** `ocr.min_plate_width_px = 60` (36 for two-row boxes). Bike plates at 1080p often arrive 40-55 px wide, so the reader was never called (`stats.ocr_skipped_small`). | `config.py`, `engine._read_plates` |
| 1f | **No second look for a small plate.** The tilted-plate search (`tilt.py`) is off by default for live cameras, and it only turns the picture; it never *zooms* into the vehicle, which is what makes a 40 px plate big enough for the plate detector. | `config.py: tilt_search_live`, `engine._tilt_read` |
| 1g | **Small/tilted crops were read as-is.** No enlargement, no straightening, no extra sharpening for bike rear plates. | `detectors.PlateReader.read` |

### 2. The first vehicle was sometimes not detected at all

| # | Cause | Where |
|---|---|---|
| 2a | **Models loaded after the cameras started.** `Engine.start()` started the camera workers first and loaded the models on a background thread. `CameraWorker._loop` skipped every frame until `bundle` existed and then took only the newest frame, so every vehicle that passed during model load (typically the first seconds after switching the gate on) was never processed. | `engine.Engine.start`, `CameraWorker._loop` |
| 2b | **No warm-up.** onnxruntime sets a session up on its first run, which takes several times longer than a normal frame. The first vehicle was therefore processed at a fraction of the normal rate — exactly when it is hardest to track. | `detectors.load_models` |
| 2c | **The first track needed 3 hits.** `tracking.min_hits = 3`. At the idle rate (3 frames/s) a bike crossing in half a second produced 1-2 hits and was dropped as noise by `_finalize` (`not t.confirmed`). | `tracker.py`, `engine._finalize` |
| 2d | **The motion gate could stay closed.** It compares processed frames; a slow vehicle far from the camera changes fewer than `motion_threshold` (0.4 %) of the pixels, so detection did not run until the vehicle was at the barrier — where it is partially out of the frame. | `imaging.MotionGate`, `engine.process_frame` |
| 2e | **A vehicle entering the frame partially lost its track.** Matching used IoU >= `match_iou` (0.25). A vehicle half outside the frame changes shape by more than that between two processed frames, so a new track started on every frame; hits never reached 3 and no event was written. The "near match" third pass only helps boxes that barely overlap *and* are close by (and requires IoU >= 0.1). | `tracker.Tracker._match` |
| 2f | Same 1a/1c causes: a first vehicle at 0.3-0.45 confidence never started a track at all. | `tracker.py` |

### 3. Plates were registered wrong

| # | Cause | Where |
|---|---|---|
| 3a | **Character confidences could be misaligned.** `PlateRead.char_confs` was built from the reader's raw text, but `voting` indexed it with the *normalised* text position. Any separator/padding character the model emitted shifted every position, so the per-character check compared the wrong numbers. | `detectors.PlateReader._candidates`, `voting.vote` |
| 3b | **The invalid-consensus fallback borrowed the group's confidence.** When the per-position vote formed a text that is not a valid Indian plate, `vote()` adopted the best *single* valid reading but kept the **group's** confidence, agreement and support. A plate one reading happened to get right could then look as well-supported as the consensus, and auto-accepted. | `voting.vote` |
| 3c | **No limit on look-alike repairs.** `correct_indian` may rewrite 0/O, 1/I, 8/B, 5/S, 2/Z. A reading that only became a valid Indian plate after changing 2-3 characters was treated exactly like a clean read. | `plates.correct_indian`, `recognition.decide` |
| 3d | **Per-character confidence was low and not really per-character.** `min_char_conf` was 0.50; the score was the char confidence multiplied by that position's vote share, but a 51/49 split between two characters still passed. | `config.py`, `voting.vote`, `recognition.decide` |
| 3e | **Format check was loose.** Any `LL DD L* DDDD` shape with a state code passed: district `00` was accepted ("TN00AB1234"), BH year `19` was accepted, and Telangana's new `TG` code was rejected. | `plates.is_valid_indian` |
| 3f | **A reading that only came from a processed crop counted normally.** Enlarged/straightened crops (new in this version) can turn a wrong patch into a valid-looking number (measured in v0.10/v0.11); nothing distinguished them from a plain read. | `detectors.PlateReader`, `voting.vote` |
| 3g | **Thresholds were tuned before these checks existed**: `accept_conf` 0.80, `min_agreement` 0.70, `min_reads` 2, with no repair or close-call rule. | `config.RecognitionSettings` |

---

## B. Two/three-wheelers: what changed

1. **Per-class confidence thresholds** (`detection.vehicle_conf_motorcycle = 0.22`,
   `vehicle_conf_bicycle = 0.25`; car/bus/truck keep `vehicle_conf`). The YOLOX post-processing
   now builds a per-class threshold array instead of one number.
2. **Tiling (a second, zoomed pass).** With `detection.vehicle_tiling = "when_empty"` (default),
   when the full-size pass finds **nothing** on a picture at least `tile_min_frame_width` (960) px
   wide, the detector runs again over a 2x2 grid with 12 % overlap. Each tile is resized to the
   model's 416 px, so a vehicle in a tile has ~4x the pixels it had in the whole frame. Detections
   touching an *inner* tile border are dropped (the neighbouring tile or the full pass has the whole
   vehicle); the two passes are merged with a high-IoU NMS so one vehicle is one box.
   `"always"` runs it every frame, `"off"` disables it. It never runs on a 640 px test picture.
3. **Auto-rickshaws.** There is no COCO auto class, so the only honest options are a new detector
   (not available offline) or a second look at the vehicle photo. What this version fixes is the
   path that made autos *invisible*: the tracker now starts a track from any detection the detector
   reports (1a), autos arrive at the lower `car` threshold, tiling recovers small ones, and the
   existing `vehicle-type-in` model then labels them `auto_rickshaw` at finalise time. In the
   dashboard models are now described as *detector label or vehicle-type model*, not as a COCO class.
4. **Plate zoom.** When a motorcycle/scooter/auto (or a plate-only track), or any vehicle whose
   box is narrower than 35 % of the picture (a distant car, an auto), has no plate, the plate
   detector is run again on a **crop of the vehicle**, where its plate is several times larger in
   the detector's 384 px input. Up to 3 zoomed looks per vehicle (`ZOOM_MAX_TRIES`, one extra
   plate-detector call each), plus the existing turned looks (`tilt_search_two_wheelers = True`;
   the global `tilt_search_live` stays opt-in).
5. **Bike plate crops.** `min_plate_width_px` 60 -> 50 (two-row boxes 0.6x that = 30 px). Small
   crops are enlarged to `upscale_to_px` (64 px high, 4x max, cubic + mild unsharp) and a visibly
   tilted crop is straightened (`deskew_plates`, 2-18 degrees, measured from the plate text's
   minimum-area rectangle). Both are extra *variants* of the same read.

Safety rule for variants: a plate read **only** from an enlarged or straightened crop can support a
number but **never auto-accept** it (`require_plain_read`); it goes to the review queue. A plate the
*detector* found again in a zoomed or turned crop is a real detection and may auto-accept, exactly
as the v0.10 tilted-plate feature already did.

---

## C. First vehicle: what changed

1. **Models first, cameras second.** `Engine.start()` loads and warms up the models, then starts
   the camera workers (`_load_models_then_cameras`). No camera frame is ever skipped waiting for a
   model; the dashboard still opens immediately and the camera tiles appear when the models are
   ready.
2. **Warm-up** (`detection.warm_up`): every model runs once on a blank picture after loading.
3. **The first track is confirmed on its first hit** (`tracking.min_hits_first = 1`; later tracks
   keep `min_hits = 3`).
4. **Idle probe** (`detection.idle_probe_s = 1.0`): while the gate is empty, detection runs at
   least once a second even when the motion gate sees nothing.
5. **Track start is guaranteed for every detected vehicle** (`tracker.start_thresh =
   min(high_thresh, detection.min_vehicle_conf)`). This also fixes an existing installation whose
   stored settings still say `high_thresh = 0.50`: bikes are no longer filtered out (test
   `test_legacy_high_thresh_setting_still_lets_a_bike_start_a_track`).
6. **Generous matching while a track is young** (`tracking.entry_relax_hits = 3`): for the first
   frames, a detection whose size is comparable and whose centre is close (or inside) the predicted
   box matches the track even if IoU is below `match_iou`. `match_iou` itself went 0.25 -> 0.20.
   A genuine overlap always wins the assignment over an entry match.

---

## D. Plate accuracy: what changed

1. **Alignment fixed**: one confidence per alphanumeric character, so position *i* of
   `char_confs` is position *i* of `normalized`/`corrected`.
2. **Format rules** (`plates.py`): known state/UT code (added `TG`), RTO number 01-99 (`00`
   rejected), BH series year >= 20, no I/O in series letters, BH/standard layouts 8-11 characters.
   `invalid_reason()` gives the reviewer one sentence.
3. **Deterministic repair**: repairs are ranked by the number of characters changed, layout order
   breaks a tie; `repair_options()` exposes alternatives, and the vote counts how many characters
   the observations needed (`VoteResult.repairs`). More than `max_repairs` (1) -> review.
4. **Position-aware voting** now also reports:
   - `weak_positions`: positions whose weighted vote share is below `min_char_agreement` (0.60);
   - `plain_support`: winning reads that came from the plain crop;
   - `fallback_used`: the vote itself was invalid and a single observed valid reading was used.
5. **The fallback no longer inherits the group's numbers**: it uses that reading's own confidence
   and character confidences, and `decide()` always sends it to review.
6. **`decide()` (recognition.py)** now also requires: no fallback, weak positions <= 0, repairs
   <= 1, plain-crop support >= `min_reads`, on top of format, confidence, weakest character,
   agreement and read count.
7. **Stricter defaults**: `accept_conf` 0.80 -> 0.85, `min_char_conf` 0.50 -> 0.60,
   `min_agreement` 0.70 -> 0.75, `min_reads` 2 (unchanged), `reject_conf` 0.35 (unchanged).

Every threshold lives in `vision_ai/config.py` and is editable in the dashboard
(*Settings -> Recognition*), with labels added for the new fields.

---

## E. Files changed

| File | Why |
|---|---|
| `vision_ai/plates.py` | State/RTO/BH format rules, deterministic repair, `repair_options`, `repair_count`, `invalid_reason`. |
| `vision_ai/voting.py` | Per-character votes with weak-position and repair counts, plain-crop support, fallback no longer borrows group confidence. |
| `vision_ai/recognition.py` | New accept/review rules (repairs, close calls, plain read, fallback). |
| `vision_ai/detectors.py` | Per-class thresholds, tiled second pass, zoomed/turned second look entry point, plate-crop upscale + deskew variants, aligned char confidences, model warm-up. |
| `vision_ai/imaging.py` | `upscale_for_ocr`, `plate_tilt_deg`, `deskew`. |
| `vision_ai/tracker.py` | `start_thresh`, `min_hits_first`, `entry_relax_hits`, entry matching by centre/size. |
| `vision_ai/engine.py` | Models-before-cameras start, warm-up, idle probe, zoomed second look for two-wheelers/autos, settle rule, diagnostics counters, model key. |
| `vision_ai/config.py` | All new settings and new defaults (see table). |
| `vision_ai/evaluation.py` | `evaluate_by_class()` + `evaluate classes` CLI: per-class detection rate and plate accuracy. |
| `vision_ai/__main__.py` | `evaluate classes` subcommand. |
| `vision_ai/static/index.html` | Labels/choices for the new settings. |
| `tests/conftest.py` | Fake OCR can carry per-character confidences and a reading mode. |
| `tests/test_two_and_three_wheelers.py` | Bike, auto, first-vehicle, partial-entry, zoom tests. |
| `tests/test_plate_safety.py` | Format, repair, voting, decision, pipeline-to-review, plate-crop enlarge/straighten tests. |
| `tests/test_eval_classes.py` | Per-class evaluation tests. |
| `tests/test_tilt.py` | "Off means off" now also switches off the two-wheeler look; new default two-wheeler test. |
| `tests/test_units.py` | Updated OCR default (60 -> 50 px). |
| `tools/validation/class_eval.py` | The evaluation script. |
| `tools/validation/README.md` | Documents it. |

## F. Settings changed (old -> new)

| Setting | Old | New |
|---|---|---|
| `detection.vehicle_conf_motorcycle` | (did not exist; 0.35 for all) | **0.22** |
| `detection.vehicle_conf_bicycle` | (did not exist) | **0.25** |
| `detection.vehicle_tiling` | (none) | **when_empty** |
| `detection.tile_grid` / `tile_overlap` | - | **2 / 0.12** |
| `detection.tile_min_frame_width` | - | **960 px** |
| `detection.idle_probe_s` | (none) | **1.0 s** |
| `detection.plate_zoom` | (none) | **on** |
| `detection.warm_up` | (none) | **on** |
| `ocr.min_plate_width_px` | 60 | **50** |
| `ocr.upscale_small_plates` / `upscale_to_px` | (none) | **on / 64 px** |
| `ocr.deskew_plates` / `deskew_max_deg` | (none) | **on / 18°** |
| `ocr.tilt_search_two_wheelers` | (none) | **on** |
| `ocr.tilt_search_live` | off | off (unchanged) |
| `recognition.accept_conf` | 0.80 | **0.85** |
| `recognition.min_char_conf` | 0.50 | **0.60** |
| `recognition.min_agreement` | 0.70 | **0.75** |
| `recognition.min_char_agreement` | (none) | **0.60** |
| `recognition.max_repairs` | (none) | **1** |
| `recognition.max_weak_positions` | (none) | **0** |
| `recognition.require_plain_read` | (none) | **on** |
| `recognition.min_reads` | 2 | 2 (unchanged) |
| `recognition.reject_conf` | 0.35 | 0.35 (unchanged) |
| `tracking.high_thresh` | 0.50 | **0.20** |
| `tracking.low_thresh` | 0.20 | **0.10** |
| `tracking.match_iou` | 0.25 | **0.20** |
| `tracking.min_hits` | 3 | 3 (unchanged) |
| `tracking.min_hits_first` | (none) | **1** |
| `tracking.entry_relax_hits` | (none) | **3** |
| `tracking.max_lost_s` / `min_track_s` / `max_track_age_s` | 1.5 / 0.4 / 120 | unchanged |
| `processing.max_fps` / `idle_fps` | 8 / 3 | unchanged |

An existing installation keeps its stored settings; the tracker's `start_thresh` makes even an old
`high_thresh = 0.50` safe. To get the new defaults, reset Settings or set them in the dashboard.

---

## G. How to test

```bash
# everything except the upstream fast_alpr tests that download models
python -m pytest -q tests
# expected: 314 passed, 4 skipped (Linux, no gate camera; the fast_alpr tests under test/ need
# model downloads and were already failing in this environment)

# the new cases only
python -m pytest -q tests/test_two_and_three_wheelers.py tests/test_plate_safety.py tests/test_eval_classes.py
# expected: 42 passed

# the linters CI runs (`make lint` runs the same through uv)
ruff check fast_alpr vision_ai test tests
ruff format --check fast_alpr vision_ai test tests
mypy fast_alpr vision_ai test tests
pylint fast_alpr vision_ai test tests

# per-class accuracy on labelled footage (needs real models: python -m vision_ai models download)
python -m vision_ai replay --source clip.mp4 --out data/replay
python -m vision_ai evaluate classes --truth labels.csv --db data/replay/vision_ai.db
# or: python tools/validation/class_eval.py --truth labels.csv --db data/replay/vision_ai.db
```

`labels.csv` for the last command: `ts,class,plate` (class = bike / auto / car / bus / truck, aliases
accepted; plate empty if even a person could not read it). The table prints, per class, the number
of real passages, how many produced an event (detection rate), and the plate exact-match accuracy,
plus **wrong auto-accepted**, which must be 0.

## H. What was and was not measured

Measured here:

- 314 Python tests (including 42 new ones) pass on Linux; ruff (check + format), mypy and pylint
  (10.00/10) are clean on `fast_alpr vision_ai test tests`.
- The real bundled `cct-xs-in` reader was run on rendered crops with and without the new
  enlarge/straighten variants: the code path works with the ONNX model, and a valid plain reading is
  always preferred over a variant (the synthetic font is not the model's training font, so those
  readings are not an accuracy measurement).
- Synthetic deskew check: for a rendered plate rotated by -18 to +18 degrees, the measured tilt is
  within ~1-4 degrees of the truth and straightening clearly reduces it (residual under 8 degrees;
  two cases reach 0). The 2-18 degree gate leaves level plates untouched.

**Not measured:** detection and plate accuracy on real Tamil Nadu gate footage, and real bikes and
autos. The vehicle detector and plate detector ONNX files are not bundled and cannot be downloaded
in this environment. `evaluate classes` is the tool for that measurement on the gate PC.

## I. Remaining limitations and risks

1. **No auto-rickshaw detector class.** Tiling + lower car threshold + the type model recover many
   autos, but a fine-tuned vehicle detector (with `auto_rickshaw`/`scooter` classes) is still the
   real fix. The dataset instructions for that are in `docs/vision-ai-dataset.md`.
2. **Tiling costs CPU.** Each tile is a full 416x416 inference. `when_empty` limits it to the case
   where the full pass found nothing, but on a 2-core gate PC at 8 fps this can matter; measure with
   `tools/validation/live_perf.py` before turning on `always`.
3. **The zoomed/turned second look costs up to 3 + 3 extra plate-detector calls per two-wheeler
   without a plate.** Bounded per vehicle, but it is the price of finding bike plates.
4. **Stricter accept thresholds mean more review-queue items** (fewer auto-accepts). That is the
   intended trade-off, but the review workload should be watched in the first weeks.
5. **Bike plates are still the hardest case**: a plate hidden behind a leg, or under 30 px wide,
   will go to review with a candidate rather than being registered. The camera position (a rear or
   side-rear view of the two-wheeler lane) matters more than any setting.
6. **No real-model regression measurement** was possible here; the model files are not in the repo
   and the download host was unreachable. Re-run `evaluate plates`/`evaluate classes` on the gate
   PC before trusting the new defaults in production.
7. A plate is only auto-accepted when the plain crop itself supports it; a bike whose plate is
   readable **only** through the enlarged crop will be queued for review. This is deliberate.
