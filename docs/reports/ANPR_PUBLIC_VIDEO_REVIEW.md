# ANPR public-video review and replay verification

**Status:** replay-output improvements implemented and unit-tested; ANPR accuracy on this clip is
**not evaluated**.

## Public sample selected

- Repository: [Recognize-License-Plates-Using-OCR](https://github.com/lightyagami2109/Recognize-License-Plates-Using-OCR)
- Clip: [`traffic_06.mp4`](https://github.com/lightyagami2109/Recognize-License-Plates-Using-OCR/blob/main/samples/footage/traffic_06.mp4)
- Original footage: [Nikon D300s Test Video 01](https://commons.wikimedia.org/wiki/File:Nikon_D300s_Test_Video_01.ogv)
- Requested credit: **Jon 'ShakataGaNai' Davis**
- License: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0)
- The repository describes this as a five-second, 15 FPS excerpt. The local copy decoded as 75 frames at 640 × 360.
- Local smoke input (git-ignored): `data/public-smoke/traffic_06.mp4`
- SHA-256: `597a7dc477133bd93f54dbd4536b1fc5ceecd4e709fda820603476190ffaa32c`

Keep the source credit and share-alike license with any redistribution of the adapted clip or
annotated derivative. The repository states the sample has no manual labels or accuracy benchmark.
It is street traffic from outside India, so it is not evidence of performance on SRM gate conditions
or Indian plates.

## Changes made for reproducible visual review

- `vision_ai replay VIDEO --annotated OUTPUT.mp4` can save the replay overlay as an MP4.
- Replay now rejects invalid frame strides and frame limits before opening the clip, falls back to a
  safe 25 FPS if the input reports an invalid FPS, and creates output directories automatically.
- A replay test verifies sampled-frame timestamps, output FPS, overlay frames, resource cleanup, and
  invalid-argument handling without requiring downloaded models.

## Verification and blocker

- The public clip is present locally and OpenCV successfully decoded all 75 frames. Selected frames
  were inspected; at least one view has no clearly readable plate, and the footage is not Indian.
- Full project suite (`.venv/bin/python -m pytest -q tests`): **275 passed, 4 skipped**.
- Ruff checks and formatting passed for the modified replay code and its new tests.
- The separate upstream package integration suite under `test/` was not fully runnable because it
  also attempts to download detector and OCR model assets from the blocked release host.
- The app's vehicle and plate detector weights are not present in the repository. Downloading their
  pinned GitHub Release assets was attempted, but the download redirects to a host not reachable in
  this execution environment. Therefore the actual ANPR replay, annotated detections, and OCR were
  **not run** on this public clip.
- No model was trained and no accuracy claim is made. A labeled, representative gate sample and a
  held-out test split are required before claiming detection or OCR improvements.

When the weights are available in the environment, rerun:

```bash
python -m vision_ai replay data/public-smoke/traffic_06.mp4 \
  --annotated data/public-smoke/traffic_06_annotated.mp4
```
