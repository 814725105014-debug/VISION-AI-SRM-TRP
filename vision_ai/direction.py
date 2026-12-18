"""Entry/exit decisions.

Camera modes:
- `in`  : a camera that only watches the entry lane. Every completed passage is IN.
- `out` : the same for the exit lane.
- `line`: one camera, one virtual line. The direction is the side a vehicle ends up on.

Line logic (per track, on the bottom-centre point of the vehicle box):
- the signed distance to the line is turned into a *stable side* (+1/-1) only once the point is
  more than `margin` away from the line, so jitter on the line never counts as a crossing;
- with a configured polygon, the road-contact point must be inside it for at least three
  consecutive observations, and crossing is accepted only on the finite gate segment and inside
  that polygon;
- without a polygon, the original virtual-line behavior is preserved for older camera settings;
- when an ROI is active, no confirmed crossing -> no passage; a crossing toward IN/OUT -> that
  direction; crossing and returning -> UNKNOWN for review.
Decisions are made once, when the track ends, so a crossing can never be recorded twice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from vision_ai.config import LineConfig


@dataclass
class LineState:
    first_side: int = 0
    last_side: int = 0
    last_stable_point: tuple[float, float] | None = None
    region_inside_frames: int = 0
    crossings: list[tuple[float, int]] = field(default_factory=list)  # (time, new side)


@dataclass
class DirectionDecision:
    direction: str  # IN | OUT | UNKNOWN
    passage: bool  # should an event be recorded at all?
    reason: str
    crossed_at: float | None = None


# Legacy no-region cameras may infer a missed crossing for review, as they did before ROI support.
ONE_SIDED_NEAR = 0.06
ONE_SIDED_MIN_TRAVEL = 0.04
ONE_SIDED_REASON = "seen on one side of the line only"


class LineJudge:
    def __init__(
        self,
        line: LineConfig,
        frame_size: tuple[int, int],
        region: list[tuple[float, float]] | None = None,
        *,
        region_min_frames: int = 3,
    ) -> None:
        self.line = line
        self.w, self.h = frame_size
        self.region_normalized = list(region or [])
        self.region = [(x * self.w, y * self.h) for x, y in self.region_normalized]
        self.region_min_frames = region_min_frames
        self._states: dict[int, LineState] = {}

    def signed_distance(self, x: float, y: float) -> float:
        """Positive on the left of (x1,y1)->(x2,y2) as drawn on screen, normalised by the image
        diagonal."""
        x1, y1 = self.line.x1 * self.w, self.line.y1 * self.h
        x2, y2 = self.line.x2 * self.w, self.line.y2 * self.h
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy) or 1.0
        # Screen y grows downwards, so flip the sign to make "left" match what a person sees.
        cross = dx * (y - y1) - dy * (x - x1)
        return -cross / length / math.hypot(self.w, self.h)

    def _intersection_with_gate(
        self, start: tuple[float, float], end: tuple[float, float]
    ) -> tuple[float, float] | None:
        """Return where a movement crosses the finite drawn line segment, if anywhere.

        Side changes describe an infinite line. Constraining the intersection to the selected
        endpoints keeps traffic crossing the line's extension (for example, on the public road)
        from becoming a gate passage.
        """
        x1, y1 = self.line.x1 * self.w, self.line.y1 * self.h
        x2, y2 = self.line.x2 * self.w, self.line.y2 * self.h
        dx, dy = x2 - x1, y2 - y1
        length_sq = dx * dx + dy * dy
        if length_sq == 0:
            return None
        d_start = self.signed_distance(*start)
        d_end = self.signed_distance(*end)
        denom = d_start - d_end
        if denom == 0:
            return None
        fraction = d_start / denom
        if not 0.0 <= fraction <= 1.0:
            return None
        cross_x = start[0] + fraction * (end[0] - start[0])
        cross_y = start[1] + fraction * (end[1] - start[1])
        along = ((cross_x - x1) * dx + (cross_y - y1) * dy) / length_sq
        if 0.0 <= along <= 1.0:
            return cross_x, cross_y
        return None

    def point_in_region(self, point: tuple[float, float]) -> bool:
        """True for points inside the configured polygon; its boundary is included."""
        if not self.region:
            return True
        x, y = point
        inside = False
        for (x1, y1), (x2, y2) in zip(
            self.region, self.region[1:] + self.region[:1], strict=True
        ):
            cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
            if abs(cross) <= 1e-6 and min(x1, x2) - 1e-6 <= x <= max(x1, x2) + 1e-6 and min(
                y1, y2
            ) - 1e-6 <= y <= max(y1, y2) + 1e-6:
                return True
            if (y1 > y) != (y2 > y):
                hit_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < hit_x:
                    inside = not inside
        return inside

    def update(self, track_id: int, point: tuple[float, float], ts: float) -> None:
        d = self.signed_distance(*point)
        side = 1 if d > self.line.margin else -1 if d < -self.line.margin else 0
        state = self._states.setdefault(track_id, LineState())
        if side == 0:
            return

        prior_inside_frames = state.region_inside_frames
        if self.region:
            if self.point_in_region(point):
                state.region_inside_frames += 1
            else:
                state.region_inside_frames = 0

        if state.first_side == 0:
            state.first_side = side
        elif side != state.last_side:
            if not self.region:
                # Preserve old behavior for cameras that have no ROI configured.
                state.crossings.append((ts, side))
            elif state.last_stable_point is not None:
                crossing = self._intersection_with_gate(state.last_stable_point, point)
                enough_region_frames = max(prior_inside_frames, state.region_inside_frames)
                if (
                    crossing is not None
                    and enough_region_frames >= self.region_min_frames
                    and self.point_in_region(crossing)
                ):
                    state.crossings.append((ts, side))
        state.last_side = side
        state.last_stable_point = point

    def one_sided_reason(self, points: list[tuple[float, float]]) -> str | None:
        """Legacy no-region fallback for a likely occluded crossing, or None."""
        if not points:
            return None
        first = abs(self.signed_distance(*points[0]))
        last = abs(self.signed_distance(*points[-1]))
        near = self.line.margin + ONE_SIDED_NEAR
        if len(points) >= 2 and last <= near and first - last >= ONE_SIDED_MIN_TRAVEL:
            return f"{ONE_SIDED_REASON}: lost close to the line while approaching it"
        if len(points) >= 2 and first <= near and last - first >= ONE_SIDED_MIN_TRAVEL:
            return f"{ONE_SIDED_REASON}: first seen close to the line, moving away"
        return None

    def last_crossing(self, track_id: int) -> float | None:
        """Time of the track's latest confirmed gate-segment crossing, or None."""
        state = self._states.get(track_id)
        return state.crossings[-1][0] if state and state.crossings else None

    def decide(self, track_id: int, *, record_uncrossed: bool = False) -> DirectionDecision:
        state = self._states.pop(track_id, LineState())
        in_sign = 1 if self.line.in_side == "left" else -1
        if not state.crossings:
            return DirectionDecision("UNKNOWN", record_uncrossed, "did not cross the line")
        crossed_at = state.crossings[0][0]
        first_crossed_side = state.crossings[0][1]
        last_crossed_side = state.crossings[-1][1]
        if not self.region:
            if state.last_side == state.first_side:
                return DirectionDecision(
                    "UNKNOWN",
                    True,
                    f"crossed {len(state.crossings)} times and returned",
                    crossed_at,
                )
            last_crossed_side = state.last_side
        elif last_crossed_side != first_crossed_side:
            return DirectionDecision(
                "UNKNOWN", True, f"crossed {len(state.crossings)} times and returned", crossed_at
            )
        direction = "IN" if last_crossed_side == in_sign else "OUT"
        reason = (
            "crossed the line"
            if len(state.crossings) == 1
            else f"crossed {len(state.crossings)} times"
        )
        return DirectionDecision(direction, True, reason, state.crossings[-1][0])

    def forget(self, track_id: int) -> None:
        self._states.pop(track_id, None)


def fixed_direction(mode: str) -> DirectionDecision:
    return DirectionDecision("IN" if mode == "in" else "OUT", True, f"{mode.upper()} lane camera")
