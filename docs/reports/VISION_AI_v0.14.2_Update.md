# VISION AI 0.14.2: fast gate, deblur, night glare, front/rear view

Date: 2026-12-18

This update builds on 0.14.1 (Firebase staff accounts, blur-aware OCR) and is built from the real gate footage in the shared Drive folder (GATE FOOTAGES:
day gate clips, a 148 s gate montage, 4K clips, and night grayscale IR phone recordings), plus
the existing test suite (287 passed, 1 skipped).

## What changed

### 1. Faster gate, no missed short tracks

- Live processing rates: `processing.max_fps` 8 -> 12 and `processing.idle_fps` 3 -> 8. A vehicle
  that appears is picked up within 125 ms instead of 333 ms, and it is processed at 12 fps while
  it is at the gate. The live video stream is not changed.
- Tracking: `tracking.min_hits` 3 -> 2 and `tracking.min_track_s` 0.4 -> 0.2 s. A fast vehicle
  seen for only 2-3 frames is no longer thrown away as noise. A one-frame flicker is still noise
  (`tests/test_pipeline.py::test_short_flicker_is_noise`).
- Measured on this machine: 1920x1080 frame mean 54 ms (vehicle 22 ms, plate 38 ms), about
  18 frames/s, so 12 fps fits with room.

### 2. Deblur for fast-moving vehicles

- New `imaging.deblur_crop()`: unsharp mask, worked at 2x size for small crops.
- The plate reader adds a `sharpened` variant when the crop's Laplacian variance is below
  `ocr.deblur_sharpness` (default 60). Sharp crops are not touched (no extra OCR cost).
- Settings: `ocr.deblur` (default on), `ocr.deblur_sharpness`.

### 3. Night / grayscale IR headlight glare

- New `imaging.suppress_glare()`: squeezes the bright end into a lower ceiling (the bloom keeps
  its shading instead of being flat white), then CLAHE and sharpening. The plate reader adds a
  `glare` variant when a crop has glare (>10 % of pixels above 245) and `ocr.contrast_boost` is
  on, next to the existing CLAHE boost.

### 4. Front/rear view of each vehicle

- Each event now stores `view`: `front` when the vehicle box grows over the track (coming
  towards the camera, front plate), `rear` when it shrinks (driving away, rear plate), empty when
  the size is steady. New database migration 8 adds the `events.view` column.
- The dashboard shows the view in the latest-vehicle card and in the event details.

### 5. Better duplicate merge (front + back plate verification)

- `events.dedup_window_s` 30 -> 60 s, so a front reading and a later rear reading of one passage
  merge in the same gate.
- A reading that lost its state code (e.g. `48AD4766` for `TN48AD4766`, seen on the gate
  montage) is now treated as the same plate when the shorter text is at least 8 characters.

### 6. Photo for every vehicle without a plate

- The fallback photo is now saved on the first frame even when the vehicle is cut off by the
  picture edge. Every no-plate event has a vehicle photo (checked in the replay output below).

### 7. Console look

- Neutral charcoal palette (was blue navy), smaller corner radius. No functional change.

## Replay results on real gate footage

Replay uses the real models and the same pipeline as the live gate (`replay_video`).

| Clip | Frames / rate | Events | Accepted | Pending | Rejected | Merged duplicates |
|---|---|---|---|---|---|---|
| `video_20261216_100601.mp4` (22 s, 1080p, every 2nd frame) | 333 | 6 | 2 | 2 | 2 | 0 |
| `HnVideoEditor_2026_12_16_110042830.mp4` (148 s gate montage, every 2nd frame) | 2216 | 119 | 17 | 95 | 7 | 2 |
| `VID_1797430946233.mp4` (night grayscale IR phone recording of the gate monitor) | 2153 | 11 | 0 | 2 | 9 | 0 |

Accepted plates on the gate montage: `TN45CK0097` is pending; the 17 accepted are `TN02BC8305`,
`TN10AH8778`, `TN37FZ7564`, `TN45CH3406`, `TN45CJ5874`, `TN48AE0600`, `TN48BF0056`, `TN48BF3268`,
`TN48BF5773`, `TN48BH3082`, `TN48BJ9133`, `TN49BJ1382`, `TN49BL1933`, `TN55BH6162`, `TN81C6773`,
`TN81J1366`, `TN91AY4009`.

No-plate events keep a vehicle photo: 70 of 70 on the montage and 2 of 2 on the night clip have a
vehicle photo. Views on the montage: 80 rear, 12 front, 27 empty (mostly parked or non-moving
objects). Uncertain reads stay in `pending` with their candidate and photo; they are never written
into the trusted `plate` field.

The night clip is a phone recording of a CCTV monitor: the picture is sideways, tilted and low
resolution, so no plate was accepted (2 pending with candidates, 9 rejected). It shows the glare
variant runs without errors; it is not a good measure of the night OCR quality. A real IR camera
stream is still needed for that.

## Not done in this update

- No model was retrained: the footage has no ground-truth plate labels, and project rules forbid
  training on unverified OCR output. A labelled set (from the review queue corrections or
  `python -m vision_ai export-verified`) is needed first.
- The 0.14.2 Windows installer is built by the GitHub release workflow on the `v0.14.2` tag.
- The dashboard change (palette, view text) was syntax-checked, not viewed in a browser.
