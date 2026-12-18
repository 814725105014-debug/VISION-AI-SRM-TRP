"""Multi-object tracker in the style of ByteTrack.

ByteTrack's key idea is kept: match confident detections first, then use the *low-confidence*
detections to keep existing tracks alive (a vehicle that is half hidden by the boom barrier
still has a weak detection). Differences from the reference implementation, chosen for a gate
camera on a CPU:

- constant-velocity motion model with exponential smoothing instead of a Kalman filter;
- time-based ageing (seconds, not frames), because processing FPS varies on a busy CPU;
- greedy IoU matching (sizes here are a few vehicles per frame, so optimal assignment buys nothing).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from vision_ai.imaging import Box

# Third matching pass (see Tracker.update): only for tracks seen this recently, and an overlap
# with the last box below this does not count (centre distance decides instead).
NEAR_MATCH_MAX_GAP_S = 1.0
NEAR_MATCH_MIN_IOU = 0.1


def iou(a: Box | tuple[float, ...], b: Box | tuple[float, ...]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def _box_area(b: Box | tuple[float, ...]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def entry_score(a: Box | tuple[float, ...], b: Box | tuple[float, ...], min_iou: float) -> float:
    """Score for matching a *young* track to a detection when the boxes barely overlap.

    Used while a vehicle enters (or leaves) the picture: a vehicle half outside the frame, or a
    bike crossing the processed frames at 3 frames/s, can move by most of its own width between
    two frames, so IoU alone starts a new track every frame and the vehicle never reaches the
    hits it needs. Sizes must be comparable and the centres close together (or one box must hold
    the other's centre), so unrelated vehicles are never matched."""
    area_a, area_b = _box_area(a), _box_area(b)
    ratio = area_b / max(area_a, 1.0)
    if not 0.25 <= ratio <= 4.0:
        return 0.0
    ax = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    a_has_b = a[0] <= bx[0] <= a[2] and a[1] <= bx[1] <= a[3]
    b_has_a = b[0] <= ax[0] <= b[2] and b[1] <= ax[1] <= b[3]
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1.0)
    distance = ((ax[0] - bx[0]) ** 2 + (ax[1] - bx[1]) ** 2) ** 0.5
    if not (a_has_b or b_has_a or distance <= 0.9 * size):
        return 0.0
    # Exactly the minimum: a real overlap always wins the assignment over an entry match.
    return min_iou


@dataclass
class TrackInput:
    box: Box
    confidence: float
    label: str
    source: str = "vehicle"  # "vehicle" detector or "plate" (plate seen without a vehicle box)


@dataclass
class Track:
    track_id: int
    box: tuple[float, float, float, float]
    first_seen: float
    last_seen: float
    hits: int = 1
    confirmed: bool = False
    # Hits this track needs before it is confirmed. The first track of a camera start uses the
    # lower `min_hits_first`: that vehicle is often seen for a moment only, before the gate starts
    # processing at full rate, and waiting for the normal number of hits discarded it as noise.
    needed_hits: int = 3
    velocity: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    history: list[tuple[float, Box]] = field(default_factory=list)
    labels: defaultdict[str, float] = field(
        default_factory=lambda: defaultdict(float)
    )  # summed confidence
    best_conf: float = 0.0
    source: str = "vehicle"

    def predicted(self, now: float) -> tuple[float, float, float, float]:
        dt = max(0.0, min(now - self.last_seen, 2.0))
        pred = tuple(b + v * dt for b, v in zip(self.box, self.velocity, strict=True))
        return pred  # type: ignore[return-value]

    @property
    def label(self) -> str:
        return max(self.labels, key=self.labels.__getitem__) if self.labels else "unknown"

    @property
    def label_confidence(self) -> float:
        total = sum(self.labels.values())
        return (max(self.labels.values()) / total) if total else 0.0

    @property
    def int_box(self) -> Box:
        return tuple(int(round(v)) for v in self.box)  # type: ignore[return-value] # noqa: RUF046

    @property
    def anchor(self) -> tuple[float, float]:
        """Bottom-centre of the box: where the vehicle touches the road."""
        return (self.box[0] + self.box[2]) / 2, self.box[3]


class Tracker:
    def __init__(
        self,
        *,
        high_thresh: float = 0.5,
        low_thresh: float = 0.2,
        match_iou: float = 0.25,
        min_hits: int = 3,
        min_hits_first: int = 3,
        entry_relax_hits: int = 3,
        max_lost_s: float = 1.5,
        history_len: int = 300,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou = match_iou
        self.min_hits = min_hits
        self.min_hits_first = min_hits_first
        self.entry_relax_hits = entry_relax_hits
        self.max_lost_s = max_lost_s
        self.history_len = history_len
        # Any detection the vehicle detector reports may start a track. Set by the pipeline from
        # the detector's lowest enabled class threshold: `high_thresh` alone used to be 0.50 while
        # the motorcycle threshold was 0.35, so a bike first seen at 0.4 could never start a
        # track (it could only keep an existing one alive) and the vehicle was lost completely.
        self.start_thresh: float | None = None
        self.tracks: dict[int, Track] = {}
        self._next_id = 1
        self._created = 0

    def configure(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def _match(
        self, track_ids: list[int], dets: list[TrackInput], now: float, min_iou: float
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        pairs = []
        for ti in track_ids:
            track = self.tracks[ti]
            pred = track.predicted(now)
            young = track.hits < self.entry_relax_hits
            for di, det in enumerate(dets):
                score = iou(pred, det.box)
                if score < min_iou and young:
                    # A vehicle entering the picture is half outside it, so between two processed
                    # frames its box can move and grow faster than IoU allows (a bike at 3 fps).
                    # While a track is young, accept a box that keeps its centre (with a
                    # comparable size) instead of starting a new track every frame.
                    score = entry_score(pred, det.box, min_iou)
                if score >= min_iou:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d, matches = set(), set(), []
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((ti, di))
        return (
            matches,
            [t for t in track_ids if t not in used_t],
            [d for d in range(len(dets)) if d not in used_d],
        )

    def _match_near(
        self, track_ids: list[int], dets: list[TrackInput], now: float
    ) -> list[tuple[int, int]]:
        """Greedy match by overlap with the last box or by centre distance (within half the
        vehicle's size), for tracks seen in the last second only."""
        pairs = []
        for ti in track_ids:
            t = self.tracks[ti]
            if now - t.last_seen > NEAR_MATCH_MAX_GAP_S:
                continue
            tx, ty = (t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2
            size = max(t.box[2] - t.box[0], t.box[3] - t.box[1], 1.0)
            for di, det in enumerate(dets):
                ratio = _box_area(det.box) / max(_box_area(t.box), 1.0)
                if not 0.4 <= ratio <= 2.5:  # a different-sized vehicle is a different vehicle
                    continue
                overlap = iou(t.box, det.box)
                dx = (det.box[0] + det.box[2]) / 2 - tx
                dy = (det.box[1] + det.box[3]) / 2 - ty
                closeness = 1.0 - (dx * dx + dy * dy) ** 0.5 / (0.5 * size)
                score = max(overlap if overlap >= NEAR_MATCH_MIN_IOU else 0.0, closeness)
                if score > 0:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)
        used_t: set[int] = set()
        used_d: set[int] = set()
        out = []
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            out.append((ti, di))
        return out

    def _update_track(self, track: Track, det: TrackInput, now: float) -> None:
        dt = now - track.last_seen
        if dt > 1e-3:
            inst = tuple((n - o) / dt for n, o in zip(det.box, track.box, strict=True))
            track.velocity = tuple(
                0.6 * v + 0.4 * i for v, i in zip(track.velocity, inst, strict=True)
            )  # type: ignore[assignment]
        track.box = tuple(float(v) for v in det.box)  # type: ignore[assignment]
        track.last_seen = now
        track.hits += 1
        if det.source == "vehicle":
            track.labels[det.label] += det.confidence
            track.source = "vehicle"
        track.best_conf = max(track.best_conf, det.confidence)
        track.history.append((now, det.box))
        if len(track.history) > self.history_len:
            del track.history[: len(track.history) - self.history_len]
        if track.hits >= track.needed_hits:
            track.confirmed = True

    def update(self, detections: list[TrackInput], now: float) -> tuple[list[Track], list[Track]]:
        """Feed one frame's detections. Returns (active tracks, tracks that just ended)."""
        high = [d for d in detections if d.confidence >= self.high_thresh]
        low = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        ids = list(self.tracks)
        matches, rest, unmatched_high = self._match(ids, high, now, self.match_iou)
        for ti, di in matches:
            self._update_track(self.tracks[ti], high[di], now)
        # Second pass: keep tracks alive with weak detections (only already-confirmed tracks).
        rest_confirmed = [t for t in rest if self.tracks[t].confirmed]
        matches2, _, _ = self._match(rest_confirmed, low, now, max(self.match_iou, 0.4))
        for ti, di in matches2:
            self._update_track(self.tracks[ti], low[di], now)
        used_low = {di for _, di in matches2}

        # Third pass: a vehicle close to the camera moves and grows fast between processed
        # frames, so its predicted box can miss the detection. Before starting a new track (which
        # would log the same vehicle twice), match what is left by nearness to the last box.
        taken = {ti for ti, _ in matches2}
        leftover = [t for t in rest if t not in taken]
        if leftover and unmatched_high:
            near = self._match_near(leftover, [high[d] for d in unmatched_high], now)
            for ti, k in near:
                self._update_track(self.tracks[ti], high[unmatched_high[k]], now)
            used = {k for _, k in near}
            unmatched_high = [d for k, d in enumerate(unmatched_high) if k not in used]

        start_thresh = self.high_thresh if self.start_thresh is None else self.start_thresh
        startable = [high[d] for d in unmatched_high if high[d].confidence >= start_thresh]
        if start_thresh < self.high_thresh:
            # A stored/dashboard `high_thresh` above the detector's lowest class threshold would
            # otherwise put a bike's 0.3 detection in the "weak" band, where it can only keep an
            # existing track alive. Such detections may start a track too.
            startable += [
                low[i]
                for i in range(len(low))
                if i not in used_low and low[i].confidence >= start_thresh
            ]
        for det in startable:
            needed = self.min_hits_first if self._created == 0 else self.min_hits
            track = Track(
                track_id=self._next_id,
                box=tuple(float(v) for v in det.box),  # type: ignore[arg-type]
                first_seen=now,
                last_seen=now,
                best_conf=det.confidence,
                source=det.source,
                history=[(now, det.box)],
                confirmed=needed <= 1,
                needed_hits=needed,
            )
            if det.source == "vehicle":
                track.labels[det.label] += det.confidence
            self.tracks[self._next_id] = track
            self._next_id += 1
            self._created += 1

        ended = [t for t in self.tracks.values() if now - t.last_seen > self.max_lost_s]
        for t in ended:
            del self.tracks[t.track_id]
        return list(self.tracks.values()), ended

    def flush(self) -> list[Track]:
        """End every track now (camera switched or shutting down)."""
        ended = list(self.tracks.values())
        self.tracks.clear()
        return ended

    def drop(self, track_id: int) -> Track | None:
        return self.tracks.pop(track_id, None)
