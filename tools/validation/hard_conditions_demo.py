"""Local demo of the 0.15 hard-condition rules — no models, no camera, no network.

Runs the *real* `CameraPipeline` on scripted gate scenes with a fake detector/OCR, so the
registration rules can be watched end to end on any laptop, including a machine that has not
downloaded the model files:

    1. a moving vehicle crossing the line       -> one accepted passage
    2. a vehicle that never moves (parked)      -> no passage at all
    3. the same plate twice (track broke in two)-> one passage, the second merged
    4. an unreadable/foreign plate              -> stored for the review queue, never accepted
    5. a blurred plate crop                     -> deblurred, blur score up
    6. a night crop with a headlight blob       -> lifted and its glare compressed

    python tools/validation/hard_conditions_demo.py

The numbers are from this PC and from synthetic pictures; for the gate itself use
`tools/validation/engine_eval.py` on recorded clips.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vision_ai.config import CameraConfig, LineConfig, Settings
from vision_ai.db import Database
from vision_ai.detectors import Detection, ModelBundle, PlateRead
from vision_ai.engine import CameraPipeline
from vision_ai.enhance import deblur, line_psf, night_enhance
from vision_ai.enhance import stats as crop_stats
from vision_ai.evidence import EvidenceStore
from vision_ai.plates import correct_indian, is_valid_indian, normalize

W, H = 640, 480
FPS = 10.0
LINE = LineConfig(x1=0.0, y1=0.5, x2=1.0, y2=0.5, in_side="right", margin=0.02)
DOWN = ((260, 40, 380, 160), (260, 330, 380, 450))  # top -> bottom


# ---- a scripted gate scene (the same shape the tests use) -------------------------------------
@dataclass
class Vehicle:
    start: int
    end: int
    box_from: tuple[int, int, int, int]
    box_to: tuple[int, int, int, int]
    reads: list[str]
    label: str = "car"
    conf: float = 0.9
    read_count: int = field(default=0, repr=False)

    def box_at(self, i: int):
        if not self.start <= i <= self.end:
            return None
        a = (i - self.start) / max(1, self.end - self.start)
        return tuple(int(f + (t - f) * a) for f, t in zip(self.box_from, self.box_to, strict=True))

    def plate_at(self, i: int):
        b = self.box_at(i)
        if b is None:
            return None
        cx = (b[0] + b[2]) // 2
        return (cx - 40, b[3] - 30, cx + 40, b[3] - 8)


class Scene:
    def __init__(self, vehicles: list[Vehicle]) -> None:
        self.vehicles = vehicles
        self.i = 0

    def frame(self, i: int) -> np.ndarray:
        self.i = i
        img = np.full((H, W, 3), 25, np.uint8)
        for idx, v in enumerate(self.vehicles):
            b = v.box_at(i)
            if b is None:
                continue
            cv2.rectangle(img, b[:2], b[2:], (200, 200, 200), 3)
            p = v.plate_at(i)
            if p:
                img[p[1] : p[3], p[0] : p[2]] = 40 + idx * 30  # the fake OCR finds its vehicle here
        return img


class FakeBundle(ModelBundle):
    """Detectors/OCR that answer from the scripted scene instead of a model file."""

    def __init__(self, sc: Scene) -> None:  # pylint: disable=super-init-not-called
        self.sc = sc
        self.vehicle = self
        self.plate = self
        self.reader = self
        self.vehicle_type = None
        self.version = "demo@local"

    def predict(self, _frame: np.ndarray):  # type: ignore[override]
        out = []
        for v in self.sc.vehicles:
            b = v.box_at(self.sc.i)
            if b is None:
                continue
            if self.sc.i is not None:
                p = v.plate_at(self.sc.i)
                if p is not None and p[3] <= b[3]:
                    out.append(Detection(p, 0.85, "plate"))
                    continue
            out.append(Detection(b, v.conf, v.label))
        return out

    def read(
        self, plate_img: np.ndarray, *, indian_repair: bool = True, **_options
    ) -> PlateRead | None:
        h, w = plate_img.shape[:2]
        idx = round((int(plate_img[h // 2, w // 2, 0]) - 40) / 30)
        if not 0 <= idx < len(self.sc.vehicles):
            return None
        v = self.sc.vehicles[idx]
        if not v.reads:
            return None
        text = v.reads[v.read_count % len(v.reads)]
        v.read_count += 1
        norm = normalize(text)
        if not norm:
            return None
        corrected = correct_indian(norm) if indian_repair else norm
        confs = [0.95] * len(norm)
        return PlateRead(
            raw=text,
            normalized=norm,
            corrected=corrected,
            char_confs=confs,
            confidence=0.95,
            min_char_conf=0.95,
            det_conf=0.85,
            sharpness=500.0,
            mode="single",
            valid=is_valid_indian(corrected),
        )


def run(vehicles: list[Vehicle], *, frames: int | None = None, settings: Settings | None = None):
    sc = Scene(vehicles)
    s = settings or Settings()
    s.detection.motion_gate = False
    s.testing.active = False
    tmp = Path(tempfile.mkdtemp(prefix="vision-demo-"))
    pipe = CameraPipeline(
        CameraConfig(
            id="gate", name="Gate", source="rtsp://192.168.1.20/1", mode="line", line=LINE
        ),
        FakeBundle(sc),
        Database(),
        EvidenceStore(tmp / "evidence"),
        lambda: s,
        live=False,
    )
    events = []
    last = frames if frames is not None else max(v.end for v in vehicles) + 25
    for i in range(last):
        events += pipe.process_frame(sc.frame(i), 1_700_000_000 + i / FPS)
    events += pipe.flush()
    return events, pipe.stats


def show(name: str, events: list[dict], stats, expect: str) -> None:
    print(f"{name}")
    print(f"  events      {len(events)}")
    for e in events:
        print(
            f"    {e['direction']:<7} {e['status']:<8} plate={e['plate'] or '-':<12} "
            f"candidate={e['plate_candidate'] or '-':<12} reads={e['reads']} "
            f"reason={e['status_reason'][:60]}"
        )
    counters = {
        "parked": stats.tracks_parked,
        "merged": stats.merged,
        "no_crossing": stats.tracks_no_crossing,
        "ocr_reads": stats.ocr_reads,
    }
    print("  counters    " + ", ".join(f"{k}={v}" for k, v in counters.items()))
    print(f"  expected    {expect}\n")


def main() -> int:
    print("VISION AI 0.15 hard-condition demo (scripted scenes, no models)\n")

    events, stats = run([Vehicle(0, 30, *DOWN, reads=["TN45AB1234"])])
    show("1. a moving vehicle crossing the line", events, stats, "one accepted IN passage")

    s = Settings()
    s.motion.parked_after_s = 1.0
    events, stats = run(
        [Vehicle(0, 80, DOWN[1], DOWN[1], reads=["TN45AB1234"])], frames=90, settings=s
    )
    show("2. a vehicle that never moves", events, stats, "0 events, parked >= 1")

    events, stats = run(
        [
            Vehicle(0, 30, *DOWN, reads=["TN45AB1234"]),
            Vehicle(36, 66, *DOWN, reads=["TN45AB1234"]),
        ],
        frames=90,
    )
    show("3. the same plate twice (duplicate)", events, stats, "1 event, merged = 1")

    events, stats = run([Vehicle(0, 30, *DOWN, reads=["AB1234"])])
    show(
        "4. a plate that is not an Indian registration",
        events,
        stats,
        "1 event, pending, plate empty",
    )

    # ---- image stages -------------------------------------------------------------------------
    h = 48
    plate = np.full((h, h * 3, 3), 235, np.uint8)
    cv2.putText(
        plate, "TN45AB1234", (8, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, h / 45, (20, 20, 20), 2
    )
    blurred = cv2.filter2D(plate, -1, line_psf(15, 0.0)).astype(np.uint8)
    before = crop_stats(blurred).sharpness
    sharp, info = deblur(blurred, method="richardson_lucy", iterations=4)
    after = crop_stats(sharp).sharpness
    print("5. a blurred plate crop")
    print(
        f"  blur score  {before:.0f} -> {after:.0f} ({after / max(before, 1e-6):.1f}x), "
        f"method={info.method}, psf {info.psf_length}px at {info.psf_angle} deg\n"
    )

    night = (plate.astype(np.int16) * 0.25).astype(np.uint8)
    night[4:16, 20:80] = 255  # headlight blob
    day_stats, night_stats = crop_stats(night), None
    lit, ninfo = night_enhance(night, denoise=True)
    night_stats = crop_stats(lit)
    print("6. a night crop with a headlight blob")
    print(
        f"  brightness  {day_stats.brightness:.0f} -> {night_stats.brightness:.0f}, "
        f"glare {day_stats.glare_share:.2f} -> {night_stats.glare_share:.2f}, "
        f"night step ran: {ninfo.night}\n"
    )
    print("All six checks ran. For real footage use tools/validation/engine_eval.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
