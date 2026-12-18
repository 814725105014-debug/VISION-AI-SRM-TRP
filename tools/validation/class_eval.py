"""Per-class detection rate (bike / auto / car / bus / truck) and plate exact-match accuracy.

Writes nothing over your data: it only reads a truth CSV and the events database (or a JSON dump
of events) and prints a table.

Truth CSV (header row required; one row per vehicle passage a person watched):

    ts,class,plate
    12.4,bike,TN45AB1234
    31.0,auto,TN09C4567
    48.8,car,
    ...

    ts      seconds into the recorded clip (or epoch time, if the events use epoch time)
    class   bike / motorcycle / scooter, auto / auto-rickshaw, car / van, bus, lorry / truck
            (aliases in vision_ai/evaluation.py:CLASS_ALIASES)
    plate   the true registration, or empty when even a person could not read it
    direction  optional: IN / OUT

Events come from a database written by `python -m vision_ai replay` (or the live gate):

    python tools/validation/class_eval.py --truth labels.csv --db data/replay/vision_ai.db
    python tools/validation/class_eval.py --truth labels.csv --db gate.db --json report.json

What the columns mean:

    truth              passages of that class a person recorded
    detected           of those, how many produced an event at all  -> detection rate
    plates scored      detected passages whose true plate was known
    exact              events whose plate was read exactly right   -> exact-match accuracy
    wrong auto-accepted  wrong plate that the system *trusted* (never acceptable; should be 0)

Reported as percentages; numbers over 0 samples are printed as "-", never guessed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vision_ai.evaluation import evaluate_classes_cli  # noqa: E402


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def format_table(report: dict) -> str:
    rows = [(name, stats) for name, stats in report["by_class"].items() if stats["truth"]]
    rows.append(("all", report["all"]))
    width = max(len(name) for name, _ in rows) + 2
    head = f"{'class':<{width}}{'truth':>7}{'detected':>10}{'det. rate':>11}{'plates':>8}{'exact':>8}{'wrong':>8}"
    lines = [head, "-" * len(head)]
    for name, s in rows:
        lines.append(
            f"{name:<{width}}{s['truth']:>7}{s['detected']:>10}"
            f"{_pct(s['detection_rate']):>11}{s['plates_scored']:>8}"
            f"{_pct(s['exact_plate_accuracy']):>8}{s['wrong_auto_accepted']:>8}"
        )
    lines.append("")
    lines.append(
        f"vehicles {report['passages']}, events {report['events']}, matched {report['matched']} "
        f"(+/- {report['tolerance_s']:.0f} s)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--truth", required=True, help="CSV: ts,class,plate[,direction]")
    parser.add_argument("--db", help="events database (default: data/vision_ai.db)")
    parser.add_argument("--data-dir", default="data", help="where data/vision_ai.db lives")
    parser.add_argument("--camera", help="only events of this camera id")
    parser.add_argument("--tolerance", type=float, default=5.0, help="matching window (s)")
    parser.add_argument("--json", help="also write the full report here")
    args = parser.parse_args(argv)

    report = evaluate_classes_cli(args)
    text = format_table(report)
    print(text)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nfull report -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
