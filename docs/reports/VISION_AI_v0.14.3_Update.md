# VISION AI 0.14.3: better small-plate recall, clearer photos, stricter agreement

Date: 2026-12-19

This update answers the accuracy feedback on 0.14.2: missed vehicles, plates not read, wrong
characters, and blurred or dark photos, tested with video files.

## What changed

### 1. Second plate search inside each vehicle box

The plate detector works on the full frame at 384 px. A plate on a vehicle that is still far
away can be only a few pixels wide there and is missed. When the full-frame search finds no
plate on a tracked vehicle, `engine.CameraPipeline._crop_plate()` now runs the plate detector
again on the vehicle box alone (with a small margin), so the plate fills the detector's input.
It runs at most `ocr.max_reads_per_track` times per vehicle and stops once the plate settles.
Plates found this way are counted in `pipeline.stats.crop_plates`.

### 2. Clearer evidence photos

New `imaging.clear_photo()` is used for the saved frame, vehicle and plate photos:
- small crops are enlarged (vehicle crop to at least 320 px wide, plate crop to 160 px),
- dark scenes (mean below 90) get CLAHE on the luminance,
- blown-out headlights / glare get their bright end compressed,
- soft photos (Laplacian variance below 80) get a gentle unsharp mask.

### 3. Fewer missed vehicles

- `detection.motion_threshold` default 0.004 -> 0.0015, and the change test in `MotionGate`
  from 18 to 12 grey levels: a small or distant vehicle no longer leaves the gate asleep.
- `detection.vehicle_conf` default 0.35 -> 0.30 and `tracking.high_thresh` 0.50 -> 0.45: the
  track still needs 2 hits and 0.2 s, so one-frame noise is still dropped.

### 4. Stricter agreement before auto-accept

`recognition.min_agreement` default 0.70 -> 0.75. With the second plate search, a two-row
motorcycle plate that lost a character (OCR read `TN46Y4987` for `TN46CY4987`) auto-accepted at
0.73 agreement on the gate montage. At 0.75 it stays in `pending`. Uncertain reads are still
never auto-accepted.

### 5. Existing installations get the new defaults

Database migration 10 moves settings still at the old defaults (agreement 0.70, motion threshold
0.004, vehicle confidence 0.35, track high threshold 0.50) to the new values. Values changed by
a user are kept.

## Replay results on the gate montage

`HnVideoEditor_2026_12_16_110042830.mp4` (148 s, every 2nd frame, 2216 frames), same command on
the old and new code (`replay ... --every 2 --mode line`):

| Code | Events | Accepted | Pending | Rejected | Plates read | OCR reads |
|---|---|---|---|---|---|---|
| 0.14.2 (`512f78f`) | 64 | 18 | 40 | 6 | full frame only | 279 |
| 0.14.3 | 70 | 21 | 44 | 5 | full frame + vehicle box | 499 |

The 21 accepted count is the same 0.14.3 run with the 0.75 agreement rule applied to its stored
reads (`decide()` on the same vote values); the whole replay was not run a second time.

New auto-accepted plates checked against their photos: `TN48X4784` (was `TN68X4784` pending),
`TN55BA8745` (was `TN65BA8745` pending), `TN63AD0473` (was no plate pending). `TN46Y4987` was
moved back to pending by the 0.75 agreement rule (true plate `TN46CY4987`; the OCR model drops
the second `C` on small two-row crops). All 18 previously accepted plates are still accepted.

On the short clip `video_20261216_100601.mp4` (22 s, every 2nd frame): 5 events in both runs,
2 accepted in both (`TN45CK0120`, `TN96C6501`), the unreadable plates stay pending or rejected.
Saved vehicle photos are brighter (mean 74-86 -> 100-105) and small crops are upscaled.

## Not done in this update

- No model was retrained (no verified labels). The two-row OCR misreads and missing characters
  on small plates need labelled data (`python -m vision_ai export-verified`).
- The 0.14.3 installer and wheel are built by the release workflow on the `v0.14.3` tag.
- The user's own test video was not available here; these numbers come from the shared gate
  footage in `.footage/`, and checking on the user's clip is still needed.
