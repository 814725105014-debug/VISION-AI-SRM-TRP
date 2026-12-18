"""Fast vehicles: how well is a small, motion-blurred plate read? (real model, no detector)

A vehicle crossing the gate quickly leaves two or three frames behind, and in each of them its
plate is small and smeared sideways by the shutter. This harness isolates exactly that: it renders
Indian plates, shrinks them to a known width and blurs them with a straight-line motion kernel of a
known length, then asks the plate reader to read the crop. The plate detector is not involved, so
the numbers are about reading, not about finding.

Three reader configurations are compared on the same crops:

    plain      - the reader as it was before v0.13 (one view of the crop)
    first_pass - with the cheap rescue views (enlarged, deblurred; vision_ai/deblur.py)
    full       - with the second, stronger set of views for weak readings

The second table is the stacked last look: three frames of the same plate are averaged
(`PlateReader.read_stacked`) and compared with reading the first frame alone.

"trusted wrong" counts readings that match an Indian layout, are wrong, and are confident enough
that the pipeline would accept them without a reviewer - the only kind of error that reaches the
vehicle log as a registration.

Run from the repository root (needs the bundled model; no download):

    python tools/validation/motion_eval.py [N] [--out docs/reports/motion_eval.json]

`N` is the number of plates per condition (default 24). Each crop is read three times, so a full
run takes a couple of minutes on a gate PC's CPU.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import motion_blur, random_tn_plate, render_plate  # noqa: E402

from vision_ai.detectors import PlateReader  # noqa: E402

BUNDLED = ROOT / "vision_ai" / "bundled_models" / "cct-xs-in"

# Plate widths as the detector sees them on a fast vehicle: close (160 px) to far (70 px). The
# smallest one is below the default minimum readable width (60 px) only when it is also blurred.
WIDTHS = (160, 120, 90, 70)
# Straight-line smear of the shutter, in pixels, at those sizes.
BLURS = (0, 3, 5, 7, 9)

CONFIGS = {
    "plain": dict(rescue_variants=False, retry_when_weak=False),
    "first_pass": dict(rescue_variants=True, retry_when_weak=False),
    "full": dict(rescue_variants=True, retry_when_weak=True),
}
# The recognition thresholds a reading must clear to be accepted without a reviewer
# (config.RecognitionSettings defaults).
ACCEPT_CONF, MIN_CHAR_CONF = 0.80, 0.50
STACK_WIDTHS = (90, 70, 60)
STACK_BLURS = (3, 5, 7, 9)


def crop(plate: str, width: int, blur: int, seed: int) -> np.ndarray:
    """One plate as the gate camera would see it: right width, smeared, compressed, noisy."""
    big = render_plate(plate, scale=2)
    h = max(8, round(big.shape[0] * width / big.shape[1]))
    img = cv2.resize(big, (width, h), interpolation=cv2.INTER_AREA)
    if blur:
        img = motion_blur(img, blur)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 2.0, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def frames(plate: str, width: int, blur: int, seed: int, count: int = 3) -> list[np.ndarray]:
    """Consecutive frames of one plate: same smear, a fraction of a pixel apart, own noise."""
    out = []
    for k in range(count):
        img = crop(plate, width, blur, seed + k)
        m = np.float32([[1, 0, 0.5 * k], [0, 1, -0.35 * k]])
        h, w = img.shape[:2]
        if k:  # a fraction of a pixel of shift, as between two camera frames
            img = cv2.warpAffine(
                img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        out.append(img)
    return out


def main() -> int:
    n = 24
    out_path: Path | None = None
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--out" and i + 1 < len(args):
            out_path = Path(args[i + 1])
        elif arg.isdigit():
            n = int(arg)
    reader = PlateReader(
        BUNDLED / "cct_xs_in.onnx",
        BUNDLED / "cct_xs_in_plate_config.yaml",
        name="cct-xs-in",
        providers=["CPUExecutionProvider"],
    )
    rng = random.Random(2026)
    plates = [random_tn_plate(rng) for _ in range(n)]

    results: dict = {}
    for width in WIDTHS:
        for blur in BLURS:
            name = f"{width}px_blur{blur}"
            row = {}
            for cfg_name, options in CONFIGS.items():
                exact = wrong = trusted = invalid = 0
                times = []
                examples = []
                for i, truth in enumerate(plates):
                    img = crop(truth, width, blur, seed=i)
                    t0 = time.perf_counter()
                    read = reader.read(img, det_conf=0.9, **options)
                    times.append((time.perf_counter() - t0) * 1000)
                    if read is None or not read.corrected:
                        invalid += 1
                        continue
                    if read.corrected == truth:
                        exact += 1
                    elif read.valid:
                        wrong += 1
                        if len(examples) < 3:
                            examples.append(
                                {
                                    "truth": truth,
                                    "read": read.corrected,
                                    "conf": round(read.confidence, 3),
                                }
                            )
                    else:
                        invalid += 1
                    if read.valid and read.corrected != truth:
                        if read.confidence >= ACCEPT_CONF and read.min_char_conf >= MIN_CHAR_CONF:
                            trusted += 1
                row[cfg_name] = {
                    "exact": exact,
                    "exact_rate": round(exact / n, 3),
                    "wrong_valid": wrong,
                    "wrong_trusted": trusted,
                    "unreadable": invalid,
                    "ms": round(statistics.mean(times), 2),
                    "examples": examples,
                }
            results[name] = row
            print(
                f"{name:>16} | "
                + " | ".join(
                    f"{c}: {row[c]['exact']:>2}/{n} exact, {row[c]['wrong_valid']:>2} wrong"
                    f" ({row[c]['wrong_trusted']} trusted), {row[c]['ms']:>5.1f} ms"
                    for c in CONFIGS
                )
            )

    # ---- stacked last look ------------------------------------------------------------------
    stack_results: dict = {}
    for width in STACK_WIDTHS:
        for blur in STACK_BLURS:
            name = f"{width}px_blur{blur}"
            row = {}
            for cfg_name, options in (
                ("single_frame", {"rescue_variants": False, "retry_when_weak": False}),
                ("stack_3", None),
            ):
                exact = wrong = trusted = invalid = 0
                times = []
                for i, truth in enumerate(plates):
                    shots = frames(truth, width, blur, seed=i * 7)
                    t0 = time.perf_counter()
                    if cfg_name == "stack_3":
                        read = reader.read_stacked(shots[:3], det_conf=0.9)
                    else:
                        read = reader.read(shots[0], det_conf=0.9, **options)
                    times.append((time.perf_counter() - t0) * 1000)
                    if read is None or not read.corrected:
                        invalid += 1
                        continue
                    if read.corrected == truth:
                        exact += 1
                    elif read.valid:
                        wrong += 1
                        if read.confidence >= ACCEPT_CONF and read.min_char_conf >= MIN_CHAR_CONF:
                            trusted += 1
                    else:
                        invalid += 1
                row[cfg_name] = {
                    "exact": exact,
                    "wrong_valid": wrong,
                    "wrong_trusted": trusted,
                    "unreadable": invalid,
                    "ms": round(statistics.mean(times), 2),
                }
            stack_results[name] = row
            print(
                f"stack {name:>14} | "
                + " | ".join(
                    f"{c}: {row[c]['exact']:>2}/{n} exact, {row[c]['wrong_valid']:>2} wrong"
                    f" ({row[c]['wrong_trusted']} trusted), {row[c]['ms']:>5.1f} ms"
                    for c in row
                )
            )

    totals = {
        c: {
            "exact": sum(results[k][c]["exact"] for k in results),
            "wrong_valid": sum(results[k][c]["wrong_valid"] for k in results),
            "wrong_trusted": sum(results[k][c]["wrong_trusted"] for k in results),
            "unreadable": sum(results[k][c]["unreadable"] for k in results),
            "ms": round(statistics.mean(results[k][c]["ms"] for k in results), 2),
        }
        for c in CONFIGS
    }
    stack_totals = {
        c: {
            "exact": sum(stack_results[k][c]["exact"] for k in stack_results),
            "wrong_valid": sum(stack_results[k][c]["wrong_valid"] for k in stack_results),
            "wrong_trusted": sum(stack_results[k][c]["wrong_trusted"] for k in stack_results),
            "unreadable": sum(stack_results[k][c]["unreadable"] for k in stack_results),
            "ms": round(statistics.mean(stack_results[k][c]["ms"] for k in stack_results), 2),
        }
        for c in ("single_frame", "stack_3")
    }
    # ---- what the pipeline would accept ------------------------------------------------------
    # The rule from recognition.py: a plate is accepted when at least two frames of a reconstructed
    # view agree, or when one clear (non-rescue) reading is confident enough. `plain` here is what
    # the gate did before v0.13: one frame, no rescue view.
    accept_results: dict = {}
    for width in STACK_WIDTHS:
        for blur in STACK_BLURS:
            name = f"{width}px_blur{blur}"
            row = {}
            modes = (
                "plain_1_frame",
                "plain_2_frames",
                "plain_3_frames",
                "pipeline_2_frames",
                "pipeline_3_frames",
                "pipeline_2f_strict",
                "pipeline_vote",
            )
            for mode in modes:
                right = wrong = 0
                for i, truth in enumerate(plates):
                    shots = frames(truth, width, blur, seed=i * 7)
                    if mode == "plain_1_frame":
                        read = reader.read(
                            shots[0], det_conf=0.9, rescue_variants=False, retry_when_weak=False
                        )
                        ok = read is not None and read.valid and read.confidence >= ACCEPT_CONF
                        ok = ok and read.min_char_conf >= MIN_CHAR_CONF
                        text = read.corrected if ok else ""
                    elif mode.startswith("plain_"):
                        n_frames = 3 if mode == "plain_3_frames" else 2
                        reads = [
                            reader.read(
                                s_, det_conf=0.9, rescue_variants=False, retry_when_weak=False
                            )
                            for s_ in shots[:n_frames]
                        ]
                        text = next(
                            (
                                r.corrected
                                for r in reads
                                if r is not None
                                and r.valid
                                and r.confidence >= ACCEPT_CONF
                                and r.min_char_conf >= MIN_CHAR_CONF
                            ),
                            "",
                        )
                    elif mode == "pipeline_vote":
                        # The real decision path: vote() over three frames, then decide() with
                        # the recognition thresholds (distinct frames, per-character agreement,
                        # look-alike folding).
                        from vision_ai.config import Settings
                        from vision_ai.recognition import decide
                        from vision_ai.voting import vote

                        reads = []
                        for k, shot in enumerate(shots[:3]):
                            read = reader.read(shot, det_conf=0.9)
                            if read is not None:
                                read.ts = float(k)
                                reads.append(read)
                        result = vote(reads, Settings().recognition.max_edit_distance)
                        verdict = decide(result, Settings().recognition)
                        text = result.plate if verdict.status == "accepted" else ""
                    else:
                        # The v0.13 rule: a clear reading decides; frames of reconstructed views
                        # must agree (recognition.decide). `frames_needed` and the confidence floor
                        # for rescue-only acceptance are what the variants below change.
                        frames_needed = 3 if mode == "pipeline_3_frames" else 2
                        strict = mode == "pipeline_2f_strict"
                        reads = [reader.read(s_, det_conf=0.9) for s_ in shots[:frames_needed]]
                        good = [
                            r
                            for r in reads
                            if r is not None
                            and r.valid
                            and r.confidence >= ACCEPT_CONF
                            and r.min_char_conf >= MIN_CHAR_CONF
                        ]
                        clear = [r for r in good if not r.rescue]
                        built = [r for r in good if r.rescue]
                        if strict:
                            built = [
                                r for r in built if r.confidence >= 0.88 and r.min_char_conf >= 0.6
                            ]
                        if clear:
                            text = clear[0].corrected
                        elif len(built) == frames_needed and len({r.corrected for r in built}) == 1:
                            text = built[0].corrected
                        else:
                            text = ""
                    if not text:
                        continue
                    if text == truth:
                        right += 1
                    else:
                        wrong += 1
                row[mode] = {"accepted_right": right, "accepted_wrong": wrong}
            accept_results[name] = row
            print(
                f"accept {name:>13} | "
                + " | ".join(
                    f"{m.replace('_frames', 'f').replace('_frame', 'f')}:"
                    f" {row[m]['accepted_right']:>2} right/{row[m]['accepted_wrong']:>2} wrong"
                    for m in modes
                )
            )

    print("\nstack totals over", len(stack_results), "conditions:")
    for c, t in stack_totals.items():
        print(
            f"  {c:>12}: {t['exact']:>4} exact, {t['wrong_valid']:>3} wrong"
            f" ({t['wrong_trusted']} trusted), {t['unreadable']:>4} unreadable,"
            f" {t['ms']:>5.1f} ms/read"
        )
    print("\ntotals over", len(results), "conditions,", n, "plates each:")
    for c, t in totals.items():
        print(
            f"  {c:>10}: {t['exact']:>4} exact, {t['wrong_valid']:>3} wrong"
            f" ({t['wrong_trusted']} trusted), {t['unreadable']:>4} unreadable,"
            f" {t['ms']:>5.1f} ms/read"
        )
    accept_totals = {
        mode: {
            "accepted_right": sum(
                accept_results[k][mode]["accepted_right"] for k in accept_results
            ),
            "accepted_wrong": sum(
                accept_results[k][mode]["accepted_wrong"] for k in accept_results
            ),
        }
        for mode in (
            "plain_1_frame",
            "plain_2_frames",
            "plain_3_frames",
            "pipeline_2_frames",
            "pipeline_3_frames",
            "pipeline_2f_strict",
            "pipeline_vote",
        )
    }
    print("\nacceptance over", len(accept_results), "conditions:")
    for mode, t in accept_totals.items():
        total = t["accepted_right"] + t["accepted_wrong"]
        precision = t["accepted_right"] / total if total else 0.0
        print(
            f"  {mode:>18}: {t['accepted_right']:>3} accepted right,"
            f" {t['accepted_wrong']:>3} accepted wrong (precision {precision:.2f})"
        )
    payload = {
        "plates_per_condition": n,
        "totals": totals,
        "stack_totals": stack_totals,
        "accept_totals": accept_totals,
        "conditions": results,
        "stack_conditions": stack_results,
        "acceptance": accept_results,
    }
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("written to", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
