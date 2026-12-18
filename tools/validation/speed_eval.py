"""Speed test: what a fast-vehicle clip costs, and how many passages are caught.

Processes a recorded clip the way the live gate does (the same `CameraPipeline`, the same
settings) and reports, per run:

    frames / processed     how much of the clip the pipeline looked at (a stride is a dropped frame)
    mean / p95 / max ms    wall time of one frame through the pipeline on this PC
    throughput             processed frames per second (what the gate can sustain here)
    vehicles               events written
    matched / truth        passages found, i.e. the detection rate against a person's list
    plate exact            of those, how many plates are exactly right
    wrong auto-accepted    wrong plate the system trusted (must be 0)
    missed                 truth rows with no event (printed with their time and plate)

`--compare` runs the clip twice: once with today's settings and once with the previous (0.13)
settings, so "before vs after" is a measurement on your own PC, not a claim. The old gate also
looked at fewer frames (3 fps idle / 8 fps busy, newest frame only); `--emulate-rate` reproduces
that by striding the clip, and reports those frames as dropped.

Inputs:

    --video clip.mp4            a fast-vehicle clip (30+ fps recording is the useful case)
    --truth labels.csv          one row per passage a person watched:  ts,plate
                                (ts in seconds into the clip; plate may be empty)

Examples:

    python tools/validation/speed_eval.py --video fast.mp4 --truth fast.csv
    python tools/validation/speed_eval.py --video fast.mp4 --truth fast.csv --compare

The gate PC needs the model files (`python -m vision_ai models download`); this script does not
download anything by itself.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vision_ai.config import CameraConfig, LineConfig, Settings
from vision_ai.db import Database
from vision_ai.engine import CameraPipeline
from vision_ai.evidence import EvidenceStore
from vision_ai.plates import normalize

# The settings the 0.13 gate shipped with, for the "before" run.
LEGACY = {
    "processing": {"max_fps": 8.0, "idle_fps": 3.0},
    "tracking": {"min_hits": 3, "match_iou": 0.20, "entry_relax_hits": 3, "min_track_s": 0.4},
    "ocr": {"min_sharpness": 10.0, "settle_reads": 5, "max_reads_per_track": 12},
    "detection": {"tile_min_interval_s": 0.0},
}


@dataclass
class TruthRow:
    ts: float
    plate: str = ""


@dataclass
class RunResult:
    frames_total: int = 0
    frames_processed: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    wall_s: float = 0.0

    @property
    def frames_skipped(self) -> int:
        return max(0, self.frames_total - self.frames_processed)


# ---- inputs -----------------------------------------------------------------------------------
def load_truth(path: str | Path) -> list[TruthRow]:
    """Read `ts,plate` (or `ts,class,plate`) CSV rows; a header row is optional."""
    rows: list[TruthRow] = []
    text = Path(path).read_text(encoding="utf-8-sig").splitlines()
    plate_col = -1
    for n, raw in enumerate(text):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split(",")]
        if n == 0 and not _is_number(cells[0]):
            low = [c.lower() for c in cells]
            if "plate" in low:
                plate_col = low.index("plate")
            continue  # header
        if plate_col < 0:
            plate_col = len(cells) - 1
        rows.append(
            TruthRow(float(cells[0]), normalize(cells[plate_col]) if len(cells) > 1 else "")
        )
    return rows


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def iter_video(path: str | Path, every_nth: int = 1) -> Iterator[tuple[np.ndarray, float, bool]]:
    """(frame, timestamp, processed?) for a clip. Timestamps are frame_index / fps, so a replay is
    independent of how fast this PC is; `every_nth` emulates a gate that looked at fewer frames."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not 1.0 <= fps <= 240.0:
        fps = 25.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame, idx / fps, idx % max(1, every_nth) == 0
            idx += 1
    finally:
        cap.release()


# ---- measuring --------------------------------------------------------------------------------
def run_frames(
    frames: Iterable[tuple[np.ndarray, float, bool]],
    bundle,
    settings: Settings,
    camera: CameraConfig,
    *,
    evidence_dir: str | Path | None = None,
) -> RunResult:
    """Push (frame, ts, processed?) through the real pipeline, timing every processed frame."""
    result = RunResult()
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = CameraPipeline(
            camera,
            bundle,
            Database(),
            EvidenceStore(Path(evidence_dir or tmp)),
            lambda: settings,
            live=False,  # replays use the clip's own time base, not the wall clock
        )
        started = time.perf_counter()
        for frame, ts, take in frames:
            result.frames_total += 1
            if not take:
                continue
            a = time.perf_counter()
            result.events += pipeline.process_frame(frame, ts)
            result.latencies_ms.append((time.perf_counter() - a) * 1000.0)
            result.frames_processed += 1
        result.events += pipeline.flush()
        result.wall_s = time.perf_counter() - started
    return result


def run_video(
    path: str | Path,
    bundle,
    settings: Settings,
    camera: CameraConfig,
    *,
    every_nth: int = 1,
) -> RunResult:
    return run_frames(iter_video(path, every_nth), bundle, settings, camera)


# ---- judging ----------------------------------------------------------------------------------
def match_events(
    events: list[dict], truth: list[TruthRow], tolerance: float = 3.0
) -> tuple[list[tuple[TruthRow, dict]], list[TruthRow], list[dict]]:
    """Pair each truth row with the closest event within `tolerance` seconds (1:1)."""
    used: set[int] = set()
    matched: list[tuple[TruthRow, dict]] = []
    missed: list[TruthRow] = []
    for row in truth:
        best: int | None = None
        for i, e in enumerate(events):
            if i in used:
                continue
            gap = abs(float(e.get("ts", 0.0)) - row.ts)
            if gap <= tolerance and (best is None or gap < abs(float(events[best]["ts"]) - row.ts)):
                best = i
        if best is None:
            missed.append(row)
        else:
            used.add(best)
            matched.append((row, events[best]))
    extra = [e for i, e in enumerate(events) if i not in used]
    return matched, missed, extra


def summarise(result: RunResult, truth: list[TruthRow], tolerance: float = 3.0) -> dict:
    matched, missed, extra = match_events(result.events, truth, tolerance)
    with_plate = [(row, e) for row, e in matched if row.plate]
    exact = sum(1 for row, e in with_plate if normalize(e.get("plate", "")) == row.plate)
    candidate = sum(
        1
        for row, e in with_plate
        if normalize(e.get("plate", "")) != row.plate
        and normalize(e.get("plate_candidate", "")) == row.plate
    )
    wrong_auto = sum(
        1
        for row, e in with_plate
        if e.get("status") == "accepted" and normalize(e.get("plate", "")) != row.plate
    )
    lat = sorted(result.latencies_ms)
    p95 = lat[min(len(lat) - 1, round(0.95 * (len(lat) - 1)))] if lat else 0.0
    return {
        "frames": result.frames_total,
        "processed": result.frames_processed,
        "dropped": result.frames_skipped,
        "processed_fps": round(result.frames_processed / max(result.wall_s, 1e-9), 1),
        "mean_ms": round(statistics.fmean(lat), 1) if lat else 0.0,
        "p95_ms": round(p95, 1),
        "max_ms": round(max(lat), 1) if lat else 0.0,
        "events": len(result.events),
        "truth": len(truth),
        "matched": len(matched),
        "detection_rate": round(len(matched) / len(truth), 3) if truth else None,
        "extra_events": len(extra),
        "plates_scored": len(with_plate),
        "exact": exact,
        "exact_rate": round(exact / len(with_plate), 3) if with_plate else None,
        "candidate_right": candidate,
        "wrong_auto_accepted": wrong_auto,
        "missed": [{"ts": round(row.ts, 2), "plate": row.plate} for row in missed],
    }


def format_table(name: str, summary: dict) -> str:
    """Three-line report for one run (kept plain text so it can be pasted into a report)."""
    rate = summary["detection_rate"]
    exact = summary["exact_rate"]
    lines = [
        f"{name}",
        f"  frames {summary['processed']}/{summary['frames']} processed, "
        f"{summary['dropped']} dropped, {summary['processed_fps']} processed/s",
        f"  latency mean {summary['mean_ms']} ms, p95 {summary['p95_ms']} ms, "
        f"max {summary['max_ms']} ms",
        f"  vehicles {summary['matched']}/{summary['truth']} found"
        + (f" ({rate:.0%})" if rate is not None else "")
        + f", {summary['extra_events']} without a truth row",
        f"  plates exact {summary['exact']}/{summary['plates_scored']}"
        + (f" ({exact:.0%})" if exact is not None else "")
        + f", right candidate {summary['candidate_right']}, "
        f"wrong auto-accepted {summary['wrong_auto_accepted']}",
    ]
    lines += [
        f"  missed  t={miss['ts']}s  {miss['plate'] or '(plate unknown)'}"
        for miss in summary["missed"][:10]
    ]
    return "\n".join(lines)


def legacy_settings(base: Settings) -> Settings:
    """A copy of the settings with the 0.13 values, for the 'before' run."""
    old = base.model_copy(deep=True)
    for section, values in LEGACY.items():
        target = getattr(old, section)
        for key, value in values.items():
            setattr(target, key, value)
    return old


def stride_for(settings: Settings, clip_fps: float) -> int:
    """How many clip frames the old gate effectively skipped between two processed frames."""
    return max(1, round(clip_fps / max(settings.processing.max_fps, 0.5)))


# ---- command line -----------------------------------------------------------------------------
def _camera(video: str, camera_id: str, mode: str, line_y: float) -> CameraConfig:
    return CameraConfig(
        id=camera_id,
        name="Speed test",
        gate="Speed test",
        source=str(video),
        mode=mode,  # type: ignore[arg-type]
        line=LineConfig(x1=0.0, y1=line_y, x2=1.0, y2=line_y, in_side="left"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True, help="clip to process")
    parser.add_argument("--truth", help="CSV of passages: ts,plate")
    parser.add_argument("--camera-id", default="gate")
    parser.add_argument("--mode", default="line", choices=["line", "in", "out"])
    parser.add_argument(
        "--line-y", type=float, default=0.55, help="line position (0-1) for line mode"
    )
    parser.add_argument("--every", type=int, default=0, help="process every Nth frame (0 = all)")
    parser.add_argument(
        "--tolerance", type=float, default=3.0, help="seconds to match truth to events"
    )
    parser.add_argument("--compare", action="store_true", help="also run with the 0.13 settings")
    parser.add_argument(
        "--emulate-rate",
        action="store_true",
        help="stride the clip to the profile's max_fps (how the old live gate sampled)",
    )
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--json", default=None, help="write the numbers to this JSON file")
    args = parser.parse_args(argv)

    # Only needed for a real run (tests import this module without model libraries).
    from vision_ai.detectors import load_models  # noqa: PLC0415  # pylint: disable=import-outside-toplevel

    settings = Settings()
    bundle = load_models(settings.detection, settings.ocr, args.models_dir)
    truth = load_truth(args.truth) if args.truth else []
    cap = cv2.VideoCapture(str(args.video))
    clip_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()

    runs: dict[str, dict] = {}
    every = args.every or 1
    camera = _camera(args.video, args.camera_id, args.mode, args.line_y)
    result = run_video(args.video, bundle, settings, camera, every_nth=every)
    runs["after (0.14 defaults)"] = summarise(result, truth, args.tolerance)

    if args.compare:
        old = legacy_settings(settings)
        stride = stride_for(old, clip_fps) if args.emulate_rate else every
        old_camera = _camera(args.video, args.camera_id, args.mode, args.line_y)
        result_old = run_video(args.video, bundle, old, old_camera, every_nth=stride)
        runs["before (0.13 settings)"] = summarise(result_old, truth, args.tolerance)

    for name, summary in runs.items():
        print(format_table(name, summary))
        print()
    if len(runs) == 2:
        before, after = runs["before (0.13 settings)"], runs["after (0.14 defaults)"]
        print(
            "found {b}/{t} -> {a}/{t} passages, plates exact {be}/{bp} -> {ae}/{ap}, "
            "mean {bm} ms -> {am} ms, dropped {bd} -> {ad}".format(
                b=before["matched"],
                t=before["truth"],
                a=after["matched"],
                be=before["exact"],
                bp=before["plates_scored"],
                ae=after["exact"],
                ap=after["plates_scored"],
                bm=before["mean_ms"],
                am=after["mean_ms"],
                bd=before["dropped"],
                ad=after["dropped"],
            )
        )
    if args.json:
        Path(args.json).write_text(json.dumps(runs, indent=2), encoding="utf-8")
        print(f"written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
