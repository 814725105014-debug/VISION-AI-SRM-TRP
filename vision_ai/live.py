"""Live video for the dashboard: every camera frame is encoded once and shared by all viewers,
and several cameras can be shown as one composited grid stream.

Playback never waits for recognition: the camera is read on its own thread (`CameraSource`),
recognition runs on another (`CameraWorker`), and the stream sends each new camera frame as it
arrives, so the picture moves at the camera's own frame rate.

A grid is one stream, not one per camera, because a browser keeps only about six connections
open to one server; sixteen separate video streams would stall the dashboard's other requests.
"""

from __future__ import annotations

import asyncio
import functools
import threading
import time
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

# Highest rate a single camera is streamed at. Cameras rarely send more; the cap only stops a
# misreported source from flooding the browser.
MAX_STREAM_FPS = 60.0
# A grid is redrawn whenever one of its cameras has a new frame, at most this often.
MAX_GRID_FPS = 30.0
MAX_GRID_TILES = 16
TILE_ASPECT = 16 / 9
_BG = (11, 8, 6)  # BGR, the dashboard's video background


def fit(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """`frame` scaled to fit inside width x height, centred on a dark background."""
    h, w = frame.shape[:2]
    scale = min(width / max(w, 1), height / max(h, 1))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = cv2.resize(frame, (nw, nh), interpolation=interp)
    if nw == width and nh == height:
        return small
    canvas = np.full((height, width, 3), _BG, np.uint8)
    y0, x0 = (height - nh) // 2, (width - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = small
    return canvas


def encode(frame: np.ndarray, quality: int = 80) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


class SharedFrames:
    """Caches the newest encoded picture per stream key, so N viewers cost one encode.

    `get(key, stamp, make)` returns the cached bytes when `stamp` (the camera frame numbers the
    picture was made from) has not changed; otherwise one caller runs `make()` while the others
    wait for it and then reuse its result."""

    def __init__(self, max_keys: int = 64) -> None:
        self._lock = threading.Lock()
        self._keys: dict[Any, tuple[threading.Lock, list[Any]]] = {}
        self._max = max_keys

    def get(self, key: Any, stamp: Any, make: Callable[[], bytes | None]) -> bytes | None:
        with self._lock:
            entry = self._keys.get(key)
            if entry is None:
                if len(self._keys) >= self._max:  # streams come and go; forget the oldest
                    self._keys.pop(next(iter(self._keys)))
                entry = (threading.Lock(), [None, None])
                self._keys[key] = entry
        key_lock, slot = entry
        with key_lock:
            if slot[0] == stamp and slot[1] is not None:
                return slot[1]
            data = make()
            if data is not None:
                slot[0], slot[1] = stamp, data
            return data


class GridComposer:
    """Draws several cameras into one picture. Each tile is rescaled only when its camera has a
    new frame; the others are reused from the previous picture."""

    def __init__(self) -> None:
        self._tiles: dict[tuple[str, int, int], tuple[int, np.ndarray]] = {}
        self._lock = threading.Lock()

    def compose(
        self,
        frames: Sequence[tuple[str, int, np.ndarray | None]],
        cols: int,
        rows: int,
        width: int,
    ) -> np.ndarray:
        """`frames` holds (camera id, frame number, frame or None) in tile order."""
        tw = max(16, width // cols)
        th = max(9, round(tw / TILE_ASPECT))
        canvas = np.full((th * rows, tw * cols, 3), _BG, np.uint8)
        with self._lock:
            for i, (cam_id, seq, frame) in enumerate(frames[: cols * rows]):
                r, c = divmod(i, cols)
                key = (cam_id, tw, th)
                cached = self._tiles.get(key)
                if cached is not None and cached[0] == seq:
                    tile = cached[1]
                elif frame is not None:
                    tile = fit(frame, tw, th)
                    self._tiles[key] = (seq, tile)
                else:
                    continue
                canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
                # a thin gap between cameras
                canvas[r * th : (r + 1) * th, c * tw : c * tw + 1] = _BG
                canvas[r * th : r * th + 1, c * tw : (c + 1) * tw] = _BG
            if len(self._tiles) > 4 * MAX_GRID_TILES:
                self._tiles.clear()
        return canvas


def parse_grid(cams: str, cols: int, rows: int) -> tuple[list[str], int, int]:
    """Camera ids from a comma list (unique, in order) and the grid size to draw."""
    ids: list[str] = []
    for raw in cams.split(","):
        cid = raw.strip()
        if cid and cid not in ids:
            ids.append(cid)
    cols = max(1, min(cols, 4))
    rows = max(1, min(rows, 4))
    return ids[: cols * rows], cols, rows


def _encode_stream_frame(worker, width: int, overlay: bool) -> bytes | None:
    """The newest camera frame as a JPEG for the live stream, at most `width` pixels wide."""
    frame = worker.frame_with_overlay() if overlay else worker.snapshot()
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    return encode(frame)


def video_routes(engine, security: Callable[..., dict]) -> APIRouter:  # noqa: PLR0915
    """`/video/{camera}` (one camera) and `/video-grid` (several), for signed-in users."""
    router = APIRouter(dependencies=[Depends(security)])
    shared = SharedFrames()
    composer = GridComposer()

    def frame_no(camera_id: str) -> int:
        worker = engine.workers.get(camera_id)
        src = worker.source.status() if worker and worker.source else None
        return src.frames if src else -1

    @router.get("/video/{camera_id}")
    async def video(
        camera_id: str,
        width: int = Query(960, ge=160, le=1920),
        # Detection boxes are for checking the system (Settings), not for the gate staff's view.
        overlay: bool = Query(False),
    ) -> StreamingResponse:
        if camera_id not in engine.workers:
            raise HTTPException(404, "Camera not running")

        async def frames() -> AsyncIterator[bytes]:
            # Every new camera frame is sent, at the camera's own rate, whatever the recognition
            # rate. Viewers of the same camera share one encoded copy of each frame.
            last = -1
            min_gap = 1.0 / MAX_STREAM_FPS
            while True:
                started = time.monotonic()
                worker = engine.workers.get(camera_id)
                if worker is None:
                    return
                seq = frame_no(camera_id)
                if seq < 0 or seq == last:
                    await asyncio.sleep(0.005)
                    continue
                last = seq
                data = await asyncio.to_thread(
                    shared.get,
                    (camera_id, width, overlay),
                    seq,
                    functools.partial(_encode_stream_frame, worker, width, overlay),
                )
                if data is None:
                    await asyncio.sleep(0.2)
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                await asyncio.sleep(max(0.0, min_gap - (time.monotonic() - started)))

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @router.get("/video-grid")
    async def video_grid(
        cams: str = Query(..., max_length=2000),
        cols: int = Query(2, ge=1, le=4),
        rows: int = Query(2, ge=1, le=4),
        width: int = Query(1280, ge=320, le=1920),
        overlay: bool = Query(False),
    ) -> StreamingResponse:
        """Several cameras as one picture (one connection for the whole camera wall)."""
        ids, cols, rows = parse_grid(cams, cols, rows)
        if not ids:
            raise HTTPException(422, "Choose at least one camera")

        def build() -> bytes | None:
            tiles = []
            for cid in ids:
                worker = engine.workers.get(cid)
                frame = None
                if worker is not None:
                    frame = worker.frame_with_overlay() if overlay else worker.snapshot()
                tiles.append((cid, frame_no(cid), frame))
            return encode(composer.compose(tiles, cols, rows, width), 78)

        async def frames() -> AsyncIterator[bytes]:
            last: tuple = ()
            min_gap = 1.0 / MAX_GRID_FPS
            while True:
                started = time.monotonic()
                stamp = tuple(frame_no(cid) for cid in ids)
                if stamp == last:
                    await asyncio.sleep(0.01)
                    continue
                last = stamp
                key = (tuple(ids), cols, rows, width, overlay)
                data = await asyncio.to_thread(shared.get, key, stamp, build)
                if data is not None:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                await asyncio.sleep(max(0.0, min_gap - (time.monotonic() - started)))

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    return router
