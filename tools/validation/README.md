# Validation harness (Phase 1.5)

Scripts that measured the numbers in `docs/reports/VISION_AI_Phase1.5_Validation_Report.md`, using the
real models (`python -m vision_ai models download`) and the real pipeline code. They use **synthetic**
data: Tamil Nadu plates rendered with a generic font onto `assets/test_image.png`. Results show relative
strengths and weaknesses; they are **not** field accuracy (that needs real gate footage, see
`docs/vision-ai-dataset.md`).

Run from this folder with the project's virtual environment, one at a time (timings are distorted if
two run together on a small PC):

| Script | What it measures | Example |
|---|---|---|
| `plates_eval.py [N]` | Plate detection + OCR (cct-xs and cct-s) under 17 conditions | `python plates_eval.py 30` |
| `tworow_recheck.py` | Default reader incl. the extended two-row read, selected conditions | `python tworow_recheck.py` |
| `tracking_eval.py` | 15 scripted scenes: direction, stops, reversing, close vehicles, dropouts, long waits | `python tracking_eval.py` |
| `live_perf.py` | Live engine on a looping 1280x720 video camera: fps, latency, CPU, RAM | `python live_perf.py 120 yolox-nano cct-s-v2-global 8 1 default` |
| `reconnect_eval.py` | Camera drop and recovery against a fake IP Webcam stream | `python reconnect_eval.py` |
| `crash_eval.py` | Hard kill while logging; database and evidence integrity (run after `live_perf ... default`) | `python crash_eval.py` |
| `class_eval.py` | Per-class detection rate (bike / auto / car / bus / truck) and plate exact-match accuracy on labelled footage | `python class_eval.py --truth labels.csv --db data/replay/vision_ai.db` |
| `speed_eval.py` | Fast-vehicle clip: passages found vs a truth list, plate exact match, latency per frame, dropped frames; `--compare` runs the same clip with the previous settings | `python speed_eval.py --video fast.mp4 --truth fast.csv --compare` |

`common.py` holds the scene builder (plate rendering, degradations). Outputs (`*.json`, `live_runs/`,
`tracking_runs/`) are git-ignored.
