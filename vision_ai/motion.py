"""Is this vehicle actually moving?

A track is not the same thing as a passage. A car waiting at the barrier, a bike parked next to
the lane, or a detector that locks onto a static object all produce tracks that live for minutes.
Registering those fills the database with the same plate over and over, so every track keeps its
own motion record and a track that has not moved is never registered.

Movement is measured two ways, both cheap:

- **centroid travel** from the track's own boxes, summed over a short window and divided by the
  box diagonal (so it does not depend on the camera's resolution or how close the vehicle is);
- **frame differencing inside the box**: the share of pixels that changed between the last two
  frames of the crop, which catches a vehicle moving towards the camera (its centroid barely
  moves, but its picture does).

A track is *moving* while either measure is above its threshold. When neither has been above its
threshold for `parked_after_s`, the track is *parked*: the pipeline drops it without a passage.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from vision_ai.imaging import Box

log = logging.getLogger("vision_ai.motion")

DIFF_WIDTH = 48  # the frame-difference crop is downscaled to this width
DIFF_DELTA = 16  # a pixel counts as changed above this grey-level difference


@dataclass(frozen=True)
class MotionInfo:
    """What one track's motion record says right now."""

    moving: bool
    parked: bool
    travel: float  # centroid travel over the window / box diagonal
    diff_share: float  # share of changed pixels inside the box
    still_for_s: float  # seconds since the last time either measure said "moving"
    frames: int

    def as_dict(self) -> dict:
        return {
            "moving": self.moving,
            "parked": self.parked,
            "travel": round(self.travel, 3),
            "diff": round(self.diff_share, 3),
            "still_s": round(self.still_for_s, 2),
        }


class TrackMotion:
    """Motion record of one track (centroid history + frame difference inside its box)."""

    def __init__(
        self,
        *,
        window_s: float = 1.0,
        min_travel: float = 0.25,
        min_diff_share: float = 0.02,
        parked_after_s: float = 3.0,
    ) -> None:
        self.window_s = max(0.0, window_s)
        self.min_travel = max(0.0, min_travel)
        self.min_diff_share = max(0.0, min_diff_share)
        self.parked_after_s = max(0.0, parked_after_s)
        self._points: deque[tuple[float, float, float, float]] = deque(maxlen=64)
        self._prev_grey: np.ndarray | None = None
        self._last_moving_ts: float | None = None
        self._frames = 0
        self._info = MotionInfo(False, False, 0.0, 0.0, 0.0, 0)

    # ---- internals --------------------------------------------------------------------------
    @staticmethod
    def _diff_share(
        frame: np.ndarray,
        box: Box | tuple[int, ...] | tuple[float, ...],
        prev: np.ndarray | None,
    ) -> tuple[float, np.ndarray]:
        x1, y1, x2, y2 = (round(v) for v in box)
        h, w = frame.shape[:2]
        x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
        y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
        sub = frame[y1:y2, x1:x2]
        if sub.size == 0:
            return 0.0, prev if prev is not None else np.zeros((1, 1), np.uint8)
        height = max(1, round(DIFF_WIDTH * sub.shape[0] / max(1, sub.shape[1])))
        small = cv2.resize(sub, (DIFF_WIDTH, height), interpolation=cv2.INTER_AREA)
        grey = cv2.GaussianBlur(
            cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small, (3, 3), 0
        )
        if prev is None or prev.shape != grey.shape:
            return 0.0, grey
        return float((cv2.absdiff(grey, prev) > DIFF_DELTA).mean()), grey

    def _travel(self, now: float) -> float:
        points = [p for p in self._points if now - p[0] <= max(self.window_s, 1e-3)]
        if len(points) < 2:
            return 0.0
        travel = 0.0
        for (_, ax, ay, adiag), (_, bx, by, _) in pairwise(points):
            travel += float(np.hypot(bx - ax, by - ay)) / max(adiag, 1e-3)
        return travel

    # ---- public -----------------------------------------------------------------------------
    def update(
        self, box: Box | tuple[float, ...], frame: np.ndarray | None, ts: float
    ) -> MotionInfo:
        """Feed one frame's box for this track; returns the current motion verdict."""
        self._frames += 1
        x1, y1, x2, y2 = box
        diag = float(np.hypot(x2 - x1, y2 - y1))
        self._points.append((ts, (x1 + x2) / 2.0, (y1 + y2) / 2.0, diag))
        travel = self._travel(ts)
        diff = 0.0
        if frame is not None:
            diff, self._prev_grey = self._diff_share(frame, box, self._prev_grey)
        moving = travel >= self.min_travel or diff >= self.min_diff_share
        if moving:
            self._last_moving_ts = ts
        still_for = 0.0 if self._last_moving_ts is None else max(0.0, ts - self._last_moving_ts)
        # A track that was never seen moving at all has been still since it appeared.
        if self._last_moving_ts is None and len(self._points) > 1:
            still_for = max(0.0, ts - self._points[0][0])
        parked = not moving and self.parked_after_s > 0 and still_for >= self.parked_after_s
        self._info = MotionInfo(moving, parked, travel, diff, still_for, self._frames)
        return self._info

    @property
    def info(self) -> MotionInfo:
        return self._info

    def travelled_once(self) -> bool:
        """True once this track has ever been seen moving (a vehicle that starts to move)."""
        return self._last_moving_ts is not None
