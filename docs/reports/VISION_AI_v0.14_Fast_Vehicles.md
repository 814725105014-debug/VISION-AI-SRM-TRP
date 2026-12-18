# VISION AI 0.14: fast vehicles at the gate

Why bikes, autos and cars at speed were missed or registered late, what changed, and how to measure
it on the gate PC. The package version metadata is still 0.12.2: this is unreleased work on top of
0.13 (`docs/reports/VISION_AI_v0.13_Two_Wheelers_First_Vehicle_Plate_Safety.md`).

Numbers in this report that describe *behaviour* come from the code and the test suite. Numbers that
would describe *accuracy on a real clip* are not claimed here: the vehicle and plate ONNX files are
not in this environment and cannot be downloaded, so `tools/validation/speed_eval.py` is the tool
that measures them on your gate PC.

---

## A. Root causes, in the order a bike hits them

A bike at 30 km/h crosses a 6 m wide gate view in about 0.7 s. At 25 fps that is ~18 captured
frames. Here is what happened to those 18 frames at 0.13.

| # | Cause | Evidence in the code |
|---|---|---|
| A1 | **The pipeline looked at 3 frames per second, not 25.** `CameraWorker._loop` slept to hold `processing.idle_fps` = **3** while the gate was empty (and **8** with a vehicle in view). The camera delivered 25 fps; the pipeline *sampled* 3 of them. The rest were overwritten in `CameraSource._frame`. | `engine.CameraWorker._loop` (`rate = proc.max_fps if pipeline.busy else min(proc.idle_fps, proc.max_fps)`), `config.ProcessingSettings` |
| A2 | **Only the newest frame was ever offered.** `latest_with_meta()` returns `self._frame` — the last one the camera thread read. Between two pipeline passes (125-333 ms) the frames in between were gone, so the tracker saw a vehicle jump by most of its own width, and sometimes saw it once. | `source.CameraSource.latest_with_meta`, `CameraWorker._loop` |
| A3 | **The wake-up latency came on top.** The worker slept *after* processing, so after motion appeared it could be up to `1/idle_fps` = **333 ms** before the gate even looked at a frame. A 0.7 s passage had already covered half the view. | `CameraWorker._loop` (sleep at the end of the iteration) |
| A4 | **A track needed 3 hits, and 0.4 s of life.** `tracking.min_hits` = 3 and `tracking.min_track_s` = 0.4 s; `_finalize` dropped everything else as `tracks_noise`. A vehicle first detected halfway across the view produced 2-3 processed frames; at 3-8 fps that is 0.25-1.0 s, so a late start was dropped. | `tracker.Tracker.update`/`_update_track`, `engine._finalize` |
| A5 | **The detector used the whole picture, not the gate zone.** Every inference letterboxed the full 1280x720 (or 4K) frame into 416x416; a vehicle in a narrow lane therefore got a fraction of the pixels, and motion anywhere in the picture (trees, pavement) woke the detectors. | `detectors.YoloxVehicleDetector._predict_one`, `imaging.MotionGate` |
| A6 | **The tiled second pass could land on the worst frames.** With `vehicle_tiling = "when_empty"` (0.13) every "empty" frame during a fast vehicle's approach ran 4 extra inferences, so the frames around the passage were the slowest of the second: fewer processed frames exactly when they were needed. | `detectors.YoloxVehicleDetector.predict` |
| A7 | **Nothing measured the loss.** There was no frame-drop counter and no log line, so "the gate misses bikes" could not be separated from "this PC cannot keep up". | `CameraWorker` |
| A8 | **Camera-side causes** (not fixable in software): 15 fps streams, a slow shutter (motion blur at 1/60 s is worse than any resolution), steep downward angles, night glare, and vehicles crossing at 40-50 km/h. | — |
| A9 | **Transport latency on RTSP.** FFmpeg's demuxer could queue frames (`max_delay` was unset), so a frame read "now" could be 200-500 ms old. | `source._DEFAULT_CAPTURE_OPTIONS` |

What was **not** the cause: capture FPS (the camera thread always read as fast as the device
delivered), the tracker's motion model (constant-velocity prediction with smoothing already existed),
and plate voting (a passage with only one frame *should* end up in review).

---

## B. Capture pipeline: what changed

1. **Frames are handed over in capture order, not "the newest one".** `CameraSource` keeps a short
   ring buffer (`BUFFER_FRAMES = 4`) of `(frame, id, capture time)`. `CameraWorker` asks for the
   next frames after the last one it handled (`new_frames(after_id)`), up to
   `processing.max_backlog` (2) per pass. Frames that the buffer had to evict are counted and
   reported.
2. **No frame-rate sleep at all.** The worker no longer throttles itself; it waits 4 ms only when no
   new frame has arrived. The motion check now runs on **every** frame the camera delivers, and
   `processing.max_fps` (10) caps only how often the detectors run. A vehicle entering the view is
   noticed within one frame (~40 ms at 25 fps) instead of up to 333 ms later.
3. **Capture timestamps are used as the pipeline clock.** `process_frame(frame, frame_ts)` — the
   tracker, the line judge, evidence and dedup now use when the frame was *captured*, so a busy PC
   cannot distort velocity, direction or "when exactly did it cross".
4. **Frame-drop counter and log.** `CameraWorker` counts frames read, processed and dropped; the
   status API and dashboard show *Frames read / processed*, *Frames dropped (%)* and the capture
   backend, and the log prints every `processing.drop_log_s` (30 s):
   `camera gate: 24.9 fps in, 9.8 fps processed, 61 of 250 frames dropped (24%)`.
5. **Lower-latency transport.** The FFmpeg open options now include `max_delay;500000` (500 ms
   demux queue cap) next to the existing TCP transport and timeouts. `VISION_AI_CAPTURE_OPTIONS`
   overrides them per installation (e.g. `rtsp_transport;udp` for a camera whose TCP stream adds
   latency). Every camera logs which VideoCapture backend it opened (`FFMPEG`, `V4L2`, `MSMF`) and
   shows it in the dashboard.
6. **USB cameras prefer a platform backend** (`MSMF` on Windows, `V4L2` on Linux) before the
   generic one; that is where a driver can hand over frames with the least copying and, where the
   driver supports it, hardware-assisted decode.

## C. Detection speed and the gate zone

1. **Motion is checked on every frame; the detectors run when it matters.** A frame is fully
   processed when motion is present, when a vehicle is being tracked, or when the idle probe
   (`idle_probe_s`, 1 s) is due — and then at most `max_fps` times per second. Frames skipped only
   by that cap are counted (`skipped_rate`) and are *not* lost silently: the frames around them were
   still motion-checked.
2. **Gate zone (`detection.vehicle_roi`).** Four fractions `[x1, y1, x2, y2]`, empty = the whole
   picture. When set, the motion gate watches only that region (a tree or pavement outside the zone
   no longer wakes the detectors) and both the vehicle and plate detectors run on the crop, with
   boxes mapped back. More pixels per vehicle, less unrelated motion. Set it in
   *Settings → Detection*; an invalid value (wrong count, outside 0-1, x2 ≤ x1) is refused with a
   clear message.
3. **Tiling cannot slow down a passage any more.** The zoomed second pass now runs at most every
   `detection.tile_min_interval_s` (0.25 s), so a fast vehicle entering an empty gate still gets
   full-rate detection on most of its frames.
4. **Inference device.** Unchanged (the models are YOLOX-nano/tiny on CPU by default); the existing
   `detection.provider` (`directml`, `cuda`, `openvino`) is the supported speed-up, and the model's
   input size is fixed by the ONNX file (416 for the bundled YOLOX exports), so "smaller input" is a
   model-export change, not a setting. See *Limitations*.

## D. Tracker for fast objects

1. **A track starts from its second detection** (`tracking.min_hits` 3 → **2**); the very first
   track of a camera start still needs only one (`min_hits_first` 1).
2. **A passage may be 0.2 s long** (`min_track_s` 0.4 → **0.2**), with an epsilon so a track that is
   exactly 0.2 s long is not lost to floating-point rounding. What still filters noise: two
   consecutive detections, a direction decision, and (for automatic registration) a plate vote.
3. **Looser matching** (`match_iou` 0.20 → **0.15**), with generous matching for the first
   `entry_relax_hits` = **4** hits (centre/size based, entry_score) and the existing near-match pass
   (centre distance within half the vehicle size) for a vehicle that jumps between frames. A real
   overlap always wins over these fallbacks, which is what keeps two different vehicles apart.
4. **Velocity prediction** already extrapolates the box (`Track.predicted`, constant velocity with
   exponential smoothing, capped at 2 s); the looser IoU and the near match now give it something to
   work with. `max_lost_s` stays 1.5 s — that is ~15 detection intervals, far more than the 2-5
   frames a fast vehicle can be missed for; a longer value bridged genuine stop-then-go passages
   into one track and broke the "one event per vehicle, duplicates merged" behaviour, so it was
   deliberately not raised.
5. **No duplicate events**: the dedup window, the entry/near matching and the one-event-per-track
   rule are unchanged; `test_fast_vehicle_in_a_few_frames_is_one_passage` asserts exactly one track
   and one event for a 3-7 frame passage.

## E. Plate reading for few-frame passages

1. **Blur threshold lowered** (`ocr.min_sharpness` 10 → **8**): a vehicle crossing at speed adds
   motion blur, and 8 keeps the sharper frames of a fast bike while still refusing the worst ones.
   Reads below the threshold are skipped, never voted.
2. **More reads per passage** (`max_reads_per_track` 12 → **16**) and an earlier stop once the vote
   has settled (`settle_reads` 5 → **4**), so the CPU is free again for the next vehicle.
3. **Sharpness already weighs a vote**: `voting.read_weight` multiplies OCR confidence, weakest
   character, plate-detector confidence *and* sharpness (`0.4 + sharpness/250`), so among several
   frames the sharper reading counts for more. The sharpest crop is also the one stored as plate
   evidence.
4. **Too few good frames → review, never auto-registration**: unchanged and enforced by
   `recognition.min_reads` (2), `min_char_agreement`, `max_repairs`, `max_weak_positions` and
   `require_plain_read`. A passage seen in two frames with weak reads is logged with its candidate
   and a reason (`test_a_fast_passage_with_too_few_good_reads_is_reviewed_not_registered`).
5. The zoomed plate search inside the vehicle (0.13) runs on **every** such frame now, because
   frames are no longer thrown away before they reach the pipeline.

## F. Camera guidance (also in `docs/vision-ai-cameras.md` and on the Cameras page)

- **30 fps or more** (25 minimum), and **1/500 s shutter** or lower exposure — motion blur is the
  usual reason a plate is never read, not resolution.
- **1280×720 at the plate**, 1080p if the PC allows; 4K buys nothing if the plate stays small.
- **Along the lane, plate height, under 30°**; even light on the plate, no headlights into the lens.
- **A speed breaker or a 10-15 km/h limit at the barrier** is the cheapest improvement available.
- Watch *Frames dropped* in the dashboard; a high percentage means lower the stream resolution, one
  camera per PC, or turn the zoomed second pass off.

## G. Speed test: what to run

```bash
# one clip, optional truth list (ts in seconds, plate may be empty)
python tools/validation/speed_eval.py --video fast.mp4 --truth fast.csv

# before vs after on the same clip, with the 0.13 settings and 0.13 sampling emulated
python tools/validation/speed_eval.py --video fast.mp4 --truth fast.csv --compare --emulate-rate \
    --json before_after.json
```

It reports, per run: frames processed / total, frames dropped, processed frames per second (this PC),
mean / p95 / max latency per frame, vehicles found vs truth (detection rate), plate exact match,
right-but-untrusted candidates, wrong auto-accepted plates (must be 0), and the missed passages with
their timestamps. `--compare` runs the same clip with today's settings and with the 0.13 settings;
`--emulate-rate` strides the clip to each profile's `max_fps`, which is how the old live gate
sampled.

Truth CSV:

```csv
ts,plate
3.2,TN45AB1234
18.7,
41.0,TN09C4567
```

## H. Settings changed (old → new)

| Setting | Old | New | Why |
|---|---|---|---|
| `processing.max_fps` | 8 | **10** | more detections per passage (cap on the detectors, not on intake) |
| `processing.idle_fps` | 3 | **5** | only binds when the idle probe is off; kept so stored settings load |
| `processing.max_backlog` | — | **2 frames** | how far behind the pipeline may fall before frames are dropped (and counted) |
| `processing.drop_log_s` | — | **30 s** | periodic "frames in / processed / dropped" log line |
| `detection.vehicle_roi` | — | **[]** (whole picture) | gate zone for the motion gate and both detectors |
| `detection.tile_min_interval_s` | — | **0.25 s** | the tiled pass can no longer stall the frames around a fast vehicle |
| `tracking.min_hits` | 3 | **2** | a fast vehicle is often visible for only 2-3 processed frames |
| `tracking.match_iou` | 0.20 | **0.15** | the box moves most of its width between frames |
| `tracking.entry_relax_hits` | 3 | **4** | generous matching for longer while entering |
| `tracking.min_track_s` | 0.4 | **0.2** | a 0.4 s passage is 3-5 frames; 0.4 s dropped it |
| `tracking.max_lost_s` | 1.5 | 1.5 (unchanged) | already ~15 detection intervals; raising it merged real stop-and-go passages |
| `ocr.min_sharpness` | 10 | **8** | fast vehicles are blurrier; worse crops are still skipped |
| `ocr.max_reads_per_track` | 12 | **16** | more frames now reach the reader |
| `ocr.settle_reads` | 5 | **4** | stop reading earlier once the vote is settled |
| `tracking.min_hits_first`, `idle_probe_s`, `plate_zoom`, `tile_*`, `min_plate_width_px` | 0.13 values | unchanged | they already addressed the first vehicle and small plates |

An existing installation keeps its stored settings. To adopt the new values, reset Settings to
defaults or edit the two settings sections.

## I. Files changed

| File | Why |
|---|---|
| `vision_ai/source.py` | Short ring buffer with `new_frames()` (in-order hand-over), dropped-frame counter, capture backend report, `max_delay` FFmpeg option, USB backend preference. |
| `vision_ai/engine.py` | Worker consumes buffered frames in order with no frame-rate sleep, uses capture timestamps, counts/logs drops, exposes `frames_read/processed/dropped/drop_pct/capture_backend`; detection-rate cap for live only; gate zone (`vehicle_roi`) for motion, vehicles and plates; `skipped_rate`/`processed` counters; `min_track_s` epsilon. |
| `vision_ai/imaging.py` | `MotionGate.roi`: the motion check can be limited to the gate zone. |
| `vision_ai/detectors.py` | `tile_min_interval_s` (rate-limited tiled pass), wired from settings. |
| `vision_ai/config.py` | All new settings and the new defaults (table H), `vehicle_roi` validation. |
| `vision_ai/static/index.html` | Labels for the new settings, *Frames dropped* in the HUD and the camera status card, capture backend, and the fast-vehicle tip on the Cameras page. |
| `docs/vision-ai-cameras.md` | "Fast vehicles" section: shutter, fps, resolution, angle, light, speed breaker, drop readings, gate zone. |
| `docs/vision-ai-architecture.md` | Pipeline note (motion on every frame, detectors capped) and the fast-vehicle decision row. |
| `tools/validation/speed_eval.py` | Speed test: detection rate, missed passages, latency per frame, dropped frames, before/after profiles. |
| `tools/validation/README.md` | Documents it. |
| `tests/test_fast_vehicles.py` | 16 new tests (see below). |

## J. How to test (exact commands and expected results)

```bash
# everything except the upstream fast_alpr tests that download models
python -m pytest -q tests
# expected: 330 passed, 4 skipped

# the new cases only
python -m pytest -q tests/test_fast_vehicles.py
# expected: 16 passed

# the linters CI runs (`make lint` runs the same through uv)
ruff check fast_alpr vision_ai test tests
ruff format --check fast_alpr vision_ai test tests
mypy fast_alpr vision_ai test tests
pylint fast_alpr vision_ai test tests
```

What the new tests cover:

- `test_camera_source_hands_frames_over_in_order` — frames in capture order, never twice.
- `test_camera_source_counts_frames_it_had_to_drop` — the buffer overflows and the drops are counted.
- `test_camera_worker_runs_the_gate_from_a_live_stream` — end to end over a real MJPEG stream:
  frames processed without a frame-rate sleep, status counters consistent, backend reported.
- `test_detection_rate_cap_applies_to_live_cameras_only` — live caps the detectors, a replay does
  not (the evaluation tools keep their own stride).
- `test_fast_vehicle_in_a_few_frames_is_one_passage` — 7-frame and 4-frame passages: exactly one
  event, one track, plate accepted.
- `test_a_single_frame_box_is_not_a_passage` — a one-frame false box stays noise.
- `test_a_fast_passage_with_too_few_good_reads_is_reviewed_not_registered` — logged, plate not
  trusted.
- `test_motion_outside_the_gate_zone_is_ignored`, `test_vehicle_roi_is_mapped_back_to_frame_coordinates`.
- `test_tiled_second_pass_is_rate_limited`.
- speed-script tests: truth parsing, matched/missed/extra, plate exact match, right candidate,
  wrong auto-accepted, legacy profile + stride, `run_frames` latency and events.

Measured in this environment (fake models, 40-frame replay): 40/40 frames processed, one event,
latency mean ~5 ms/frame. That number says nothing about the real models; run the command in
section G on the gate PC for that.

## K. Remaining limitations and risks

1. **The camera is the limit.** 15 fps and a 1/60 s shutter cannot be fixed in software: at 15 fps a
   0.7 s passage is 10 frames, and motion blur can make the plate unreadable in all of them. If the
   gate PC's *AI FPS* is close to *Camera FPS* and *Frames dropped* is high, the PC is the limit
   instead — lower the resolution or the number of cameras.
2. **No hardware decode was switched on.** It is a build-level property of the OpenCV/FFmpeg
   install (and of the driver), not a runtime setting; the code now *reports* the backend in use and
   prefers the platform backend for USB cameras. For inference, `detection.provider` (DirectML/
   OpenVINO/CUDA) is the real speed-up, and that is where to look first on a 2-core PC.
3. **The detector input size is fixed by the ONNX export** (416 for the bundled YOLOX files), so
   "smaller input for lower latency" needs a 320-exported model added to `vision_ai/models.py`, not a
   settings change. The gate zone gives the same benefit in practice (more pixels per vehicle) at no
   cost.
4. **The gate zone is a rectangle**, set with four numbers in *Settings → Detection*; there is no
   drawing tool on the snapshot yet.
5. **No real-clip measurement was possible here** (no model files, no gate footage). The defaults
   were chosen to be safe with the existing safety rules; the honest next step is
   `speed_eval.py --compare` on a fast-vehicle clip from your gate before/after this change.
6. **More detection work per second** than before (10 vs 8 fps with a vehicle in view, motion checks
   at capture rate). On a 2-core PC that can be the difference between "keeps up" and "drops
   frames": watch *Frames dropped*, and reduce `max_fps` to 6-8 if it is high — the drop counter now
   tells you instead of hiding it.
7. **`min_track_s` 0.2** admits shorter false tracks than 0.4 did. They still cannot produce a
   trusted plate (no reads), so the cost is review-queue rows, not wrong registrations.
