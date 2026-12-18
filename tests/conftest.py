"""Shared fixtures: a fake phone camera (IP Webcam style MJPEG server) and a scripted gate scene
with fake vehicle detector, plate detector and OCR, so the real pipeline can be tested without
model files.

How the fake scene works: each simulated vehicle moves along a straight line between two boxes.
Its plate is painted into the frame as a solid patch whose grey level identifies the vehicle, so
the fake OCR can tell which vehicle a plate crop came from no matter how the pipeline orders
things.
"""
# pylint: disable=redefined-outer-name,import-outside-toplevel,invalid-name,unused-argument  # pytest fixtures, fakes

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_ai.detectors import Detection, ModelBundle, PlateRead
from vision_ai.plates import correct_indian, is_valid_indian, normalize

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def scene(n: int = 0) -> np.ndarray:
    img = np.full((240, 320, 3), 60, np.uint8)
    cv2.putText(img, f"frame {n}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return img


class _MjpegHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:  # silence test output
        pass

    def do_GET(self) -> None:
        if self.path != "/video":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        n = 0
        try:
            while True:
                _, buf = cv2.imencode(".jpg", scene(n))
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                )
                n += 1
                time.sleep(1 / 20)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return


@pytest.fixture
def phone_camera():
    """Behaves like the Android 'IP Webcam' app: serves MJPEG at http://host:port/video."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MjpegHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


# ---- scripted gate scene ------------------------------------------------------------------------
W, H = 640, 480


@dataclass
class FakeVehicle:
    start: int  # first frame index
    end: int  # last frame index
    box_from: tuple[int, int, int, int]
    box_to: tuple[int, int, int, int]
    reads: list[str]  # OCR text per read (cycled)
    label: str = "car"
    conf: float = 0.9
    ocr_conf: float = 0.95
    # Optional per-character confidences (one per alphanumeric character of the read) and the
    # reading mode, so tests can model a weak character or a read that only came from an enlarged
    # / straightened crop ("upscaled", "deskewed").
    char_confs: list[float] | None = None
    mode: str = "single"
    show_plate: bool = True
    vehicle_visible: bool = True
    read_count: int = field(default=0, repr=False)

    def box_at(self, i: int) -> tuple[int, int, int, int] | None:
        if not self.start <= i <= self.end:
            return None
        a = (i - self.start) / max(1, self.end - self.start)
        box = tuple(int(f + (t - f) * a) for f, t in zip(self.box_from, self.box_to, strict=True))
        return box  # type: ignore[return-value]

    def plate_at(self, i: int) -> tuple[int, int, int, int] | None:
        b = self.box_at(i)
        if b is None or not self.show_plate:
            return None
        cx, bottom = (b[0] + b[2]) // 2, b[3]
        return (cx - 40, bottom - 30, cx + 40, bottom - 8)


class Scene:
    def __init__(self, vehicles: list[FakeVehicle]) -> None:
        self.vehicles = vehicles
        self.i = 0

    def grey(self, idx: int) -> int:
        return 40 + idx * 30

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
                img[p[1] : p[3], p[0] : p[2]] = self.grey(idx)
        return img


class FakeVehicleDetector:
    name = "fake-vehicle"

    def __init__(self, sc: Scene) -> None:
        self.sc = sc
        self.calls = 0

    def predict(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        out = []
        for v in self.sc.vehicles:
            b = v.box_at(self.sc.i)
            if b is not None and v.vehicle_visible:
                out.append(Detection(b, v.conf, v.label))
        return out


class FakePlateDetector:
    name = "fake-plate"

    def __init__(self, sc: Scene) -> None:
        self.sc = sc
        self.calls = 0

    def predict(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        return [
            Detection(p, 0.85, "plate") for v in self.sc.vehicles if (p := v.plate_at(self.sc.i))
        ]


class FakeReader:
    name = "fake-ocr"

    def __init__(self, sc: Scene) -> None:
        self.sc = sc
        self.calls = 0

    def read(
        self, plate_img: np.ndarray, *, det_conf: float = 0.0, indian_repair: bool = True, **_kw
    ) -> PlateRead | None:
        self.calls += 1
        h, w = plate_img.shape[:2]
        g = int(plate_img[h // 2, w // 2, 0])
        idx = round((g - 40) / 30)
        if not 0 <= idx < len(self.sc.vehicles):
            return None
        v = self.sc.vehicles[idx]
        text = v.reads[v.read_count % len(v.reads)]
        v.read_count += 1
        if not text:
            return None
        norm = normalize(text)
        corrected = correct_indian(norm) if indian_repair else norm
        if v.char_confs:
            confs = list(v.char_confs)
            if len(confs) != len(norm):
                raise AssertionError(
                    f"char_confs has {len(confs)} values for a {len(norm)}-character plate"
                )
        else:
            confs = [v.ocr_conf] * len(norm)
        return PlateRead(
            raw=text,
            normalized=norm,
            corrected=corrected,
            char_confs=confs,
            confidence=sum(confs) / len(confs),
            min_char_conf=min(confs),
            det_conf=det_conf,
            sharpness=500.0,
            mode=v.mode,
            valid=is_valid_indian(corrected),
        )


def make_bundle(sc: Scene) -> ModelBundle:
    return ModelBundle(
        vehicle=FakeVehicleDetector(sc),  # type: ignore[arg-type]
        plate=FakePlateDetector(sc),  # type: ignore[arg-type]
        reader=FakeReader(sc),  # type: ignore[arg-type]
        version="fake@test",
    )


@pytest.fixture
def gate_scene():
    return Scene, FakeVehicle, make_bundle
