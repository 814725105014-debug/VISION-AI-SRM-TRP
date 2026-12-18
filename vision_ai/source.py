"""Camera sources: USB webcam, IP Webcam / DroidCam (HTTP MJPEG), RTSP, video files, demo."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("vision_ai.source")

DEMO = "demo"
# Make FFmpeg-backed capture fail fast instead of hanging for a minute on a dead camera, and keep
# the demuxer's own queue short (max_delay, microseconds) so RTSP frames are not delivered late.
# Extra OpenCV/FFmpeg options can be appended with VISION_AI_CAPTURE_OPTIONS, e.g.
# "rtsp_transport;udp" when a camera's TCP stream adds latency.
_DEFAULT_CAPTURE_OPTIONS = "rtsp_transport;tcp|timeout;5000000|max_delay;500000"
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    os.environ.get("VISION_AI_CAPTURE_OPTIONS", _DEFAULT_CAPTURE_OPTIONS),
)
# Frames kept for the pipeline to consume in order (see CameraSource.new_frames).
BUFFER_FRAMES = 4

_HOST_PORT = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){3})(?::(\d{2,5}))?$")


def normalize_source(raw: str | int) -> str | int:
    """Turn what a person types into something OpenCV can open.

    - "0", "1"                  -> USB webcam index
    - "192.168.1.7"             -> http://192.168.1.7:8080/video  (Android "IP Webcam" app)
    - "192.168.1.7:4747"        -> http://192.168.1.7:4747/video  (DroidCam)
    - "http://host:8080"        -> http://host:8080/video  (bare root gets /video)
    - rtsp://, http://, files   -> unchanged
    """
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if text.isdigit():
        return int(text)
    match = _HOST_PORT.match(text)
    if match:
        return f"http://{match.group(1)}:{match.group(2) or 8080}/video"
    if re.match(r"^https?://[^/]+/?$", text):
        return text.rstrip("/") + "/video"
    return text


def describe_source(source: str | int) -> str:
    """Short label for the UI. Credentials in URLs are never shown."""
    if isinstance(source, int):
        return f"USB camera {source}"
    if source == DEMO:
        return "Demo clip"
    return re.sub(r"//[^/@]*@", "//", source)


def _demo_frame() -> np.ndarray:
    """A still scene with a plate, used when no camera is available."""
    here = Path(__file__).resolve().parent.parent / "assets" / "test_image.png"
    img = cv2.imread(str(here)) if here.exists() else None
    if img is None:
        img = np.full((360, 640, 3), 40, np.uint8)
        cv2.putText(
            img, "VISION AI DEMO", (150, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2
        )
    return img


NETWORK_TIMEOUT_MS = 5000


def _open_capture(source: str | int) -> cv2.VideoCapture:
    """Open a capture. Network streams get explicit open/read timeouts: OpenCV opens captures one
    at a time, so without them one unreachable camera would block every other camera for ~30 s."""
    if isinstance(source, str) and "://" in source:
        return cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                NETWORK_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                NETWORK_TIMEOUT_MS,
            ],
        )
    if isinstance(source, int):
        # A USB camera: prefer the platform backend that can hand over frames with the least
        # copying (and, where the camera and driver support it, hardware decode / MJPG). The
        # first backend that opens wins; V4L2/MSMF simply fail to open on the wrong platform.
        for api in (cv2.CAP_MSMF, cv2.CAP_V4L2, cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(source, api)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(source)
    return cv2.VideoCapture(source)


def _backend_name(cap: cv2.VideoCapture) -> str:
    """The VideoCapture backend actually used, for the status page/log (e.g. FFMPEG, V4L2)."""
    try:
        return str(cap.getBackendName())
    except Exception:  # pylint: disable=broad-exception-caught  # older OpenCV builds
        return "unknown"


@dataclass
class SourceStatus:
    source: str
    connected: bool
    fps: float
    width: int
    height: int
    error: str | None
    frames: int
    reconnects: int = 0
    last_frame_ts: float = 0.0
    dropped: int = 0  # frames read but overwritten in the buffer before the pipeline took them
    buffered: int = 0  # frames waiting for the pipeline right now
    backend: str = "unknown"  # VideoCapture backend (FFMPEG, V4L2, MSMF, ...)


class CameraSource:
    """Reads a camera on a background thread and hands frames over in order.

    The camera thread never blocks the pipeline and the pipeline never waits for the camera:

    - every frame read is appended to a short ring buffer (`buffer_frames`), so the pipeline can
      process the frames it missed instead of only the newest one (0.14: taking only the newest
      frame is what let a fast vehicle cross the gate unprocessed);
    - `new_frames(after_id)` returns the next frames in capture order; a frame that is evicted
      before the pipeline asks for it is counted in `dropped`, which the worker logs;
    - `latest()` still returns the newest frame, for the live video in the dashboard;
    - reconnects with backoff when the stream drops.
    """

    def __init__(
        self, source: str | int, label: str | None = None, *, buffer_frames: int = BUFFER_FRAMES
    ) -> None:
        self.raw = source
        self.source = normalize_source(source)
        self.label = label or describe_source(self.source)
        self._frame: np.ndarray | None = None
        self._frame_ts = 0.0
        self._buffer: deque[tuple[np.ndarray, int, float]] = deque(maxlen=max(1, buffer_frames))
        self._dropped = 0
        self._backend = "unknown"
        self._reconnects = 0
        self._opened_once = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False
        self._error: str | None = None
        self._frames = 0
        self._fps = 0.0
        self._size = (0, 0)

    # ---- lifecycle -------------------------------------------------------------------------
    def start(self) -> CameraSource:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="camera-source", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    # ---- reads -----------------------------------------------------------------------------
    def latest(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def latest_with_meta(self) -> tuple[np.ndarray | None, int, float]:
        """Newest frame (a copy), its sequence number and its capture time."""
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            return frame, self._frames, self._frame_ts

    def new_frames(self, after_id: int, limit: int = 1) -> list[tuple[np.ndarray, int, float]]:
        """The next frames after `after_id`, oldest first, at most `limit` of them.

        Frames are returned by reference (the pipeline never modifies a frame in place), with
        their sequence number and capture time. Frames still buffered after `limit` are handed
        out by the next call; frames evicted from the buffer are counted in `status().dropped`.
        """
        with self._lock:
            pending = [item for item in self._buffer if item[1] > after_id]
        return pending[: max(1, limit)]

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    def status(self) -> SourceStatus:
        with self._lock:
            return SourceStatus(
                source=self.label,
                connected=self._connected,
                fps=round(self._fps, 1),
                width=self._size[0],
                height=self._size[1],
                error=self._error,
                frames=self._frames,
                reconnects=self._reconnects,
                last_frame_ts=self._frame_ts,
                dropped=self._dropped,
                buffered=len(self._buffer),
                backend=self._backend,
            )

    # ---- internals -------------------------------------------------------------------------
    def _set(self, frame: np.ndarray | None, *, connected: bool, error: str | None = None) -> None:
        with self._lock:
            if frame is not None:
                self._frame = frame
                self._frame_ts = time.time()
                self._frames += 1
                self._size = (frame.shape[1], frame.shape[0])
                if len(self._buffer) == self._buffer.maxlen:
                    self._dropped += 1  # the oldest frame is evicted below, unprocessed
                self._buffer.append((frame, self._frames, self._frame_ts))
            self._connected = connected
            self._error = error

    def _run(self) -> None:
        if self.source == DEMO:
            self._run_demo()
            return
        backoff = 1.0
        while not self._stop.is_set():
            cap = _open_capture(self.source)
            if not cap.isOpened():
                cap.release()
                self._set(
                    None, connected=False, error="Cannot open camera. Check address and network."
                )
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 10.0)
                continue
            backoff = 1.0
            if self._opened_once:
                with self._lock:
                    self._reconnects += 1
            self._opened_once = True
            self._read_loop(cap)
            cap.release()
        self._set(None, connected=False)

    def _read_loop(self, cap: cv2.VideoCapture) -> None:
        with self._lock:
            self._backend = _backend_name(cap)
        log.info("Camera %s opened via %s", self.label, self._backend)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        is_file = isinstance(self.source, str) and Path(self.source).is_file()
        file_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not 1.0 <= file_fps <= 120.0:
            file_fps = 25.0
        # Video files play at their own speed: each frame is due at a fixed time on a clock, so
        # decoding time does not slow playback down (a fixed sleep after each read did).
        due = time.monotonic()
        stamps: list[float] = []
        failures = 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_file:  # loop video files so they can be used as a repeatable test feed
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                failures += 1
                if failures > 20:
                    self._set(None, connected=False, error="Stream lost. Reconnecting...")
                    return
                time.sleep(0.05)
                continue
            failures = 0
            self._set(frame, connected=True)
            now = time.time()
            stamps = [t for t in stamps if now - t < 2.0] + [now]
            if len(stamps) > 1:
                self._fps = (len(stamps) - 1) / max(stamps[-1] - stamps[0], 1e-6)
            if is_file:
                due += 1.0 / file_fps
                late = time.monotonic() - due
                if late > 1.0:  # the PC fell far behind (busy or paused): do not rush to catch up
                    due = time.monotonic()
                elif late < 0:
                    self._stop.wait(-late)

    def _run_demo(self) -> None:
        frame = _demo_frame()
        stamps: list[float] = []
        while not self._stop.is_set():
            self._set(frame.copy(), connected=True)
            now = time.time()
            stamps = [t for t in stamps if now - t < 2.0] + [now]
            if len(stamps) > 1:
                self._fps = (len(stamps) - 1) / max(stamps[-1] - stamps[0], 1e-6)
            self._stop.wait(1 / 15)


def check_source(source: str | int, timeout: float = 8.0) -> dict:
    """One-shot connectivity test used by `--check` and the dashboard's Test button."""
    cam = CameraSource(source).start()
    deadline = time.time() + timeout
    try:
        while time.time() < deadline:
            st = cam.status()
            if st.connected and st.frames >= 3:
                time.sleep(0.6)
                st = cam.status()
                return {
                    "ok": True,
                    "source": st.source,
                    "width": st.width,
                    "height": st.height,
                    "fps": st.fps,
                    "error": None,
                }
            time.sleep(0.1)
        st = cam.status()
        return {
            "ok": False,
            "source": st.source,
            "width": st.width,
            "height": st.height,
            "fps": st.fps,
            "error": st.error or "No frames received before the timeout.",
        }
    finally:
        cam.stop()
