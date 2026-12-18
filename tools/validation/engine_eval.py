"""Before/after evaluation over a folder of test videos, for the whole recognition engine.

For every clip it runs the real `CameraPipeline` twice — once with the previous behaviour
(0.14: no deblurring, no night handling, no movement gate, no best-K voting) and once with the
0.15 defaults — and reports per class:

    detection rate        passages found / passages a person labelled
    plate exact match     of those, plates that are exactly right
    character accuracy    1 - CER over the matched plates (per-character, so "TN45AB123X" for
                          "TN45AB1234" scores 0.9, not 0)
    FPS / latency         processed frames per second and mean/p95 pipeline time

Inputs:

    --videos DIR          a folder of clips (*.mp4, *.avi, *.mkv, *.mov)
    --truth DIR           per-clip CSVs named like the clip: `fast.mp4` -> `fast.csv`, with
                          one row per passage:  ts,plate[,class]
                          `ts` is seconds into the clip, `plate` may be empty (unreadable),
                          `class` is car | motorcycle | scooter | bus | truck | auto_rickshaw |
                          bicycle (optional; without it everything counts as "all").
    --models-dir DIR      model files (default `models`; the gate PC needs
                          `python -m vision_ai models download` once)

Examples:

    python tools/validation/engine_eval.py --videos clips/ --truth labels/
    python tools/validation/engine_eval.py --videos clips/ --truth labels/ --json eval.json

The numbers depend on the clips: use recorded gate footage (day, night, fast vehicles), not the
synthetic test scenes, or the report says nothing about the gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from vision_ai.config import Settings
from vision_ai.evaluation import cer
from vision_ai.plates import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import speed_eval as se  # noqa: E402  # the clip runner, judging and tables live there

VIDEO_SUFFIXES = {".mp4", ".avi", ".mkv", ".mov", ".m4v"}


def previous_settings(base: Settings) -> Settings:
    """The 0.14 behaviour: no deblur, no night handling, no movement gate, no best-K voting."""
    old = base.model_copy(deep=True)
    old.ocr.deblur = False
    old.ocr.night_enhance = False
    old.ocr.best_crops = 0
    old.motion.enabled = False
    old.recognition.require_movement = False
    return old


def load_truth_rows(path: Path) -> list[dict]:
    """Read `ts,plate[,class]`, skipping the header and blank lines."""
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if not parts or not parts[0] or parts[0].lower().startswith(("ts", "#")):
            continue
        try:
            ts = float(parts[0])
        except ValueError:
            continue
        rows.append(
            {
                "ts": ts,
                "plate": normalize(parts[1]) if len(parts) > 1 else "",
                "cls": (parts[2].lower() if len(parts) > 2 and parts[2] else "all"),
            }
        )
    return rows


def _truth_objects(rows: list[dict]) -> list[se.TruthRow]:
    return [se.TruthRow(ts=r["ts"], plate=r["plate"]) for r in rows]


def character_accuracy(matched: list[tuple[se.TruthRow, dict]]) -> tuple[int, float]:
    """(plates scored, mean 1-CER) over the matched passages whose truth plate is known."""
    scores = []
    for row, event in matched:
        if not row.plate:
            continue
        pred = normalize(event.get("plate") or event.get("plate_candidate") or "")
        if not pred:
            scores.append(0.0)
            continue
        scores.append(max(0.0, 1.0 - cer(row.plate, pred)))
    return len(scores), (sum(scores) / len(scores) if scores else 0.0)


def evaluate_clip(result: se.RunResult, rows: list[dict], tolerance: float) -> dict:
    """Per-class numbers for one clip and one settings set."""
    truth = _truth_objects(rows)
    matched, missed, extra = se.match_events(result.events, truth, tolerance)
    by_class: dict[str, dict] = defaultdict(lambda: {"truth": 0, "matched": 0, "exact": 0})
    class_of = {id(row): r["cls"] for row, r in zip(truth, rows, strict=False)}
    for row in truth:
        by_class[class_of[id(row)]]["truth"] += 1
    exact_all = 0
    for row, event in matched:
        cls = class_of[id(row)]
        by_class[cls]["matched"] += 1
        if row.plate and normalize(event.get("plate", "")) == row.plate:
            by_class[cls]["exact"] += 1
            exact_all += 1
    for stats in by_class.values():
        stats["detection_rate"] = (
            round(stats["matched"] / stats["truth"], 3) if stats["truth"] else None
        )
        stats["exact_rate"] = round(stats["exact"] / stats["matched"], 3) if stats["matched"] else None
    scored, char_acc = character_accuracy(matched)
    lat = sorted(result.latencies_ms)
    p95 = lat[min(len(lat) - 1, round(0.95 * (len(lat) - 1)))] if lat else 0.0
    return {
        "frames": result.frames_total,
        "processed": result.frames_processed,
        "dropped": result.frames_skipped,
        "processed_fps": round(result.frames_processed / max(result.wall_s, 1e-9), 1),
        "mean_ms": round(sum(lat) / len(lat), 1) if lat else 0.0,
        "p95_ms": round(p95, 1),
        "events": len(result.events),
        "truth": len(truth),
        "matched": len(matched),
        "missed": len(missed),
        "extra": len(extra),
        "detection_rate": round(len(matched) / len(truth), 3) if truth else None,
        "exact": exact_all,
        "plates_scored": scored,
        "exact_rate": round(exact_all / scored, 3) if scored else None,
        "char_accuracy": round(char_acc, 3) if scored else None,
        "wrong_auto_accepted": sum(
            1
            for row, event in matched
            if row.plate and event.get("status") == "accepted" and normalize(event["plate"]) != row.plate
        ),
        "by_class": dict(by_class),
    }


def merge(totals: dict, one: dict) -> None:
    """Add one clip's numbers into the folder totals (rates are recomputed from the counts)."""
    for key in ("frames", "processed", "dropped", "events", "truth", "matched", "missed"):
        totals[key] = totals.get(key, 0) + one[key]
    totals["exact"] = totals.get("exact", 0) + one["exact"]
    totals["plates_scored"] = totals.get("plates_scored", 0) + one["plates_scored"]
    totals["wrong_auto_accepted"] = totals.get("wrong_auto_accepted", 0) + one[
        "wrong_auto_accepted"
    ]
    totals.setdefault("_char", []).append((one["plates_scored"], one.get("char_accuracy") or 0.0))
    totals.setdefault("_ms", []).append((one["processed"], one["mean_ms"], one["p95_ms"]))
    for cls, stats in one["by_class"].items():
        target = totals.setdefault("by_class", {}).setdefault(cls, {"truth": 0, "matched": 0, "exact": 0})
        for key in ("truth", "matched", "exact"):
            target[key] += stats[key]


def finish(totals: dict) -> dict:
    scored = totals.get("plates_scored", 0)
    char = totals.pop("_char", [])
    weight = sum(n for n, _ in char)
    totals["char_accuracy"] = (
        round(sum(n * acc for n, acc in char) / weight, 3) if weight else None
    )
    ms = totals.pop("_ms", [])
    frames = sum(n for n, _, _ in ms)
    totals["mean_ms"] = round(sum(n * m for n, m, _ in ms) / frames, 1) if frames else 0.0
    totals["p95_ms"] = round(max((p for _, _, p in ms), default=0.0), 1)
    totals["detection_rate"] = (
        round(totals["matched"] / totals["truth"], 3) if totals["truth"] else None
    )
    totals["exact_rate"] = round(totals["exact"] / scored, 3) if scored else None
    for cls, stats in totals.get("by_class", {}).items():
        stats["detection_rate"] = (
            round(stats["matched"] / stats["truth"], 3) if stats["truth"] else None
        )
        stats["exact_rate"] = round(stats["exact"] / stats["matched"], 3) if stats["matched"] else None
    return totals


def table(name: str, totals: dict) -> str:
    def pct(value):
        return f"{value:.0%}" if isinstance(value, float) else "n/a"

    lines = [
        f"{name}",
        f"  clips' frames {totals['processed']}/{totals['frames']} processed, "
        f"{totals['dropped']} dropped",
        f"  detection {totals['matched']}/{totals['truth']} ({pct(totals['detection_rate'])}), "
        f"{totals['extra']} without a truth row, {totals['missed']} missed",
        f"  plate exact {totals['exact']}/{totals['plates_scored']} "
        f"({pct(totals['exact_rate'])}), character accuracy {pct(totals['char_accuracy'])}, "
        f"wrong auto-accepted {totals['wrong_auto_accepted']}",
        f"  latency mean {totals['mean_ms']} ms, p95 {totals['p95_ms']} ms, "
        f"{totals['processed_fps'] if 'processed_fps' in totals else 0} processed/s",
    ]
    for cls, stats in sorted(totals.get("by_class", {}).items()):
        lines.append(
            f"  {cls:<14} detection {stats['matched']}/{stats['truth']} "
            f"({pct(stats['detection_rate'])}), exact {pct(stats['exact_rate'])}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--videos", required=True, help="folder of clips to evaluate")
    parser.add_argument("--truth", help="folder of per-clip CSVs (ts,plate[,class])")
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--mode", default="line", choices=["line", "in", "out"])
    parser.add_argument("--line-y", type=float, default=0.55)
    parser.add_argument("--tolerance", type=float, default=3.0, help="seconds to match truth")
    parser.add_argument("--every", type=int, default=1, help="process every Nth frame")
    parser.add_argument("--json", default=None, help="write the numbers to this JSON file")
    parser.add_argument(
        "--only",
        choices=["both", "before", "after"],
        default="both",
        help="which settings set to run (default both)",
    )
    args = parser.parse_args(argv)

    from vision_ai.detectors import load_models  # noqa: PLC0415  # needs the model libraries

    videos = sorted(
        p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_SUFFIXES
    )
    if not videos:
        print(f"No clips in {args.videos} ({', '.join(sorted(VIDEO_SUFFIXES))}).")
        return 2

    base = Settings()
    after = base
    before = previous_settings(base)
    bundle = load_models(base.detection, base.ocr, args.models_dir)
    truth_dir = Path(args.truth) if args.truth else None

    totals = {"before (0.14 settings)": {}, "after (0.15 defaults)": {}}
    per_clip: dict[str, dict] = {}
    for video in videos:
        camera = se._camera(str(video), video.stem, args.mode, args.line_y)  # noqa: SLF001
        rows = (
            load_truth_rows(truth_dir / f"{video.stem}.csv")
            if truth_dir and (truth_dir / f"{video.stem}.csv").is_file()
            else []
        )
        per_clip[video.name] = {}
        for label, settings in (
            ("before (0.14 settings)", before),
            ("after (0.15 defaults)", after),
        ):
            if args.only != "both" and args.only not in label:
                continue
            result = se.run_video(video, bundle, settings, camera, every_nth=args.every)
            one = evaluate_clip(result, rows, args.tolerance)
            one["processed_fps"] = round(result.frames_processed / max(result.wall_s, 1e-9), 1)
            per_clip[video.name][label] = one
            merge(totals[label], one)

    report = {}
    for label, numbers in totals.items():
        if not numbers:
            continue
        finished = finish(numbers)
        finished.setdefault("processed_fps", 0.0)
        report[label] = finished
        print(table(label, finished))
        print()

    if "before (0.14 settings)" in report and "after (0.15 defaults)" in report:
        b, a = report["before (0.14 settings)"], report["after (0.15 defaults)"]
        print(
            "detection {bd}/{bt} -> {ad}/{at}, plate exact {be}/{bp} -> {ae}/{ap}, "
            "character accuracy {bc} -> {ac}, mean {bm} ms -> {am} ms".format(
                bd=b["matched"],
                bt=b["truth"],
                ad=a["matched"],
                at=a["truth"],
                be=b["exact"],
                bp=b["plates_scored"],
                ae=a["exact"],
                ap=a["plates_scored"],
                bc=b["char_accuracy"],
                ac=a["char_accuracy"],
                bm=b["mean_ms"],
                am=a["mean_ms"],
            )
        )

    if args.json:
        Path(args.json).write_text(
            json.dumps({"totals": report, "clips": per_clip}, indent=2), encoding="utf-8"
        )
        print(f"numbers written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
