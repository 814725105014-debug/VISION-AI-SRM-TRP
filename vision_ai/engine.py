"""Gate pipeline: camera -> vehicle detection -> tracking -> plate detection -> OCR voting ->
direction -> one event per vehicle passage (with evidence) in SQLite.

This module is the one place that wires the stages together, so it is long on purpose; each
section (configuration, frames, plates, events, overlay, live worker, replay) is marked with a
comment. The calculations live in their own modules (tracker.py, voting.py, recognition.py,
tilt.py, imaging.py) so they can be tested on their own.

`CameraPipeline.process_frame(frame, ts)` holds all the logic and is deterministic for a given
sequence of frames and timestamps. The live system calls it from a camera thread
(`CameraWorker`); `replay_video()` calls it frame by frame on a recorded clip, which is how the
evaluation tools test the same code that runs at the gate.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# pylint: disable=too-many-lines  # the stage wiring: configuration, frames, plates, events, overlay
from vision_ai import dedup, tilt
from vision_ai import models as model_registry
from vision_ai.cameras import open_address, redact
from vision_ai.config import CameraConfig, Settings
from vision_ai.db import Database
from vision_ai.detectors import (
    TWO_WHEELER_LABELS,
    Detection,
    ModelBundle,
    PlateRead,
    load_models,
    refine_vehicle_type,
)
from vision_ai.direction import (
    DirectionDecision,
    LineJudge,
    fixed_direction,
)
from vision_ai.evidence import EvidenceStore
from vision_ai.imaging import (
    Box,
    MotionGate,
    at_edge,
    box_area,
    box_center,
    contains,
    crop,
    downscale,
    low_in,
    to_jpeg,
)
from vision_ai.metrics import RollingStat, StageTimer
from vision_ai.motion import MotionInfo, TrackMotion
from vision_ai.plates import format_plate
from vision_ai.registration import decide_registration
from vision_ai.source import CameraSource
from vision_ai.tracker import Track, Tracker, TrackInput
from vision_ai.voting import read_weight, vote

log = logging.getLogger("vision_ai.engine")

# A vehicle older than the maximum track age is decided this long after it crosses the line (if it
# has not left by then), so the plate can still be read as it comes closer.
POST_CROSSING_GRACE_S = 5.0
# A two-row plate is about 0.6x as wide as a single-row one with the same character size.
TWO_ROW_SHAPE_MAX_ASPECT = 2.8
TWO_ROW_WIDTH_FACTOR = 0.6
# Replace the evidence photo when the vehicle has grown by this factor since it was taken.
CLOSER_EVIDENCE_GROWTH = 1.25
TILT_MAX_TRIES = 3  # second looks for a tilted plate per vehicle
# A two-wheeler narrower than this is too small for its plate to be found even in a zoomed crop.
ZOOM_MIN_VEHICLE_WIDTH = 80
# Zoomed second looks per vehicle, so a clear bike plate gets enough reads to be agreed on. Each
# is one plate-detector call on the vehicle crop (no turning).
ZOOM_MAX_TRIES = 3
# A vehicle box narrower than this share of the picture is "small on screen": a zoomed plate
# search is worth it there (this is how auto-rickshaws and distant cars benefit too).
ZOOM_SMALL_ON_SCREEN = 0.35


@dataclass
class TrackState:
    reads: list[PlateRead] = field(default_factory=list)
    ocr_attempts: int = 0
    settled: bool = False
    finalized: bool = False
    best_score: float = -1.0
    frame_jpeg: bytes | None = None
    plate_jpeg: bytes | None = None
    vehicle_jpeg: bytes | None = None
    fallback_area: float = 0.0
    best_ts: float = 0.0
    plate_det_confs: list[float] = field(default_factory=list)
    consensus: str = ""
    evidence_vehicle_w: int = 0  # vehicle width in the stored evidence photo
    plate_rel: tuple[float, float, float, float] | None = None  # plate box inside vehicle box
    tilt_tries: int = 0  # second looks for a tilted plate (vision_ai/tilt.py)
    tilt_width: int = 0  # vehicle width at the last turned second look
    zoom_tries: int = 0  # zoomed second looks inside a two-wheeler/auto
    motion: TrackMotion | None = None  # is this vehicle actually moving? (vision_ai/motion.py)
    motion_info: MotionInfo | None = None  # its latest verdict


@dataclass
class PipelineStats:
    frames: int = 0  # frames handed to the pipeline (frame intake is not throttled since 0.14)
    processed: int = 0  # frames that ran the detectors
    skipped_still: int = 0  # nothing moved, no vehicle tracked: motion check only
    skipped_rate: int = 0  # motion seen, but the detection-rate cap (max_fps) was already spent
    tracks_started: int = 0
    tracks_noise: int = 0
    tracks_parked: int = 0  # never moved: parked or waiting at the barrier, not registered
    tracks_no_crossing: int = 0
    tracks_one_sided: int = 0  # logged as UNKNOWN: probably crossed out of sight
    tracks_not_vehicle: int = 0  # the vehicle-type model saw no vehicle and no plate was read
    events: int = 0
    merged: int = 0
    ocr_reads: int = 0
    ocr_skipped_small: int = 0
    ocr_skipped_blur: int = 0
    tilt_reads: int = 0  # plates read only after turning the picture (vision_ai/tilt.py)
    zoom_reads: int = 0  # plates read only after zooming into a two-wheeler/auto
    ocr_skipped_edge: int = 0  # plate cut off by the edge of the picture
    idle_probes: int = 0  # frames detected while the gate looked empty (no motion)
    last_error: str = ""


class CameraPipeline:
    def __init__(
        self,
        camera: CameraConfig,
        bundle: ModelBundle,
        db: Database,
        evidence: EvidenceStore,
        settings: Callable[[], Settings],
        *,
        publish: Callable[[dict], None] | None = None,
        live: bool = True,
    ) -> None:
        self.camera = camera
        self.bundle = bundle
        self.db = db
        self.evidence = evidence
        self.get_settings = settings
        self.publish = publish or (lambda _e: None)
        self.live = live
        self.tracker = Tracker()
        self.states: dict[int, TrackState] = {}
        self.timer = StageTimer()
        self.event_latency = RollingStat()
        self.stats = PipelineStats()
        self.motion = MotionGate()
        self.judge: LineJudge | None = None
        self._frame_size: tuple[int, int] = (0, 0)
        self._overlay: list[dict] = []
        self._overlay_lock = threading.Lock()
        self._last_detection_ts = 0.0
        self.busy = False  # a vehicle or plate was seen, or a vehicle is being tracked

    # ---- configuration ----------------------------------------------------------------------
    def _configure(self, s: Settings, frame: np.ndarray) -> None:
        t = s.tracking
        self.tracker.configure(
            high_thresh=t.high_thresh,
            low_thresh=t.low_thresh,
            match_iou=t.match_iou,
            min_hits=t.min_hits,
            min_hits_first=t.min_hits_first,
            entry_relax_hits=t.entry_relax_hits,
            max_lost_s=t.max_lost_s,
        )
        # A track may start from any detection the vehicle detector reports; if a stored setting
        # has high_thresh above the lowest class threshold, the lower one wins so bikes and the
        # first vehicle are never filtered out before tracking.
        self.tracker.start_thresh = min(t.high_thresh, s.detection.min_vehicle_conf)
        self.motion.threshold = s.detection.motion_threshold
        self.motion.roi = self._roi(s, frame.shape)  # None when the whole picture is the zone
        h, w = frame.shape[:2]
        if (w, h) != self._frame_size or self.judge is None or self.judge.line != self.camera.line:
            self._frame_size = (w, h)
            if self.camera.mode == "line":
                old = self.judge
                self.judge = LineJudge(self.camera.line, (w, h))
                if old is not None:  # keep crossing history of live tracks
                    self.judge._states = old._states  # pylint: disable=protected-access

    def set_camera(self, camera: CameraConfig) -> None:
        self.camera = camera
        self.judge = None if camera.mode != "line" else self.judge

    # ---- main entry point ---------------------------------------------------------------------
    @staticmethod
    def _roi(s: Settings, shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
        """The gate zone as pixel (x1, y1, x2, y2), or None for the whole picture."""
        roi = s.detection.vehicle_roi
        if len(roi) != 4:
            return None
        h, w = shape[:2]
        x1, y1 = max(0, round(roi[0] * w)), max(0, round(roi[1] * h))
        x2, y2 = min(w, round(roi[2] * w)), min(h, round(roi[3] * h))
        if x2 - x1 < 32 or y2 - y1 < 32:  # nonsense or a sliver: use the whole picture
            return None
        return x1, y1, x2, y2

    def process_frame(  # noqa: PLR0912, PLR0915 - the stage order reads as one list
        self, frame: np.ndarray, ts: float
    ) -> list[dict]:
        s = self.get_settings()
        self._configure(s, frame)
        self.stats.frames += 1
        with self.timer.stage("frame_total"):
            events: list[dict] = []
            moved = self.motion.moved(frame) if s.detection.motion_gate else True
            tracks = bool(self.tracker.tracks)
            # A slow vehicle far from the camera changes too few pixels for the motion gate. An
            # idle probe detects anyway (once per `idle_probe_s`), so the first vehicle of a
            # quiet period is never invisible to the gate.
            probe = 0 < s.detection.idle_probe_s <= ts - self._last_detection_ts
            if not moved and not probe and not tracks:
                self.busy = False
                self.stats.skipped_still += 1
                with self._overlay_lock:
                    self._overlay = []
                return events
            # Detection-rate cap. Frame *intake* is never throttled: a camera thread hands over
            # every frame and the motion check above runs on all of them, so a fast vehicle is
            # noticed within one frame. This cap only bounds how often the (expensive) detectors
            # run. Replays process every frame they are given: their caller sets the stride.
            if self.live:
                rate = s.processing.max_fps if (tracks or moved) else s.processing.idle_fps
                due = ts - self._last_detection_ts >= 1.0 / max(rate, 0.1)
                if not due and not probe:
                    self.stats.skipped_rate += 1
                    return events
            if probe and not moved:
                self.stats.idle_probes += 1

            with self.timer.stage("vehicle_detection"):
                vehicles = self._detect_vehicles(frame, s)
            self._last_detection_ts = ts
            self.stats.processed += 1

            need_plates = bool(vehicles) or s.detection.plate_only_tracks
            active_unsettled = any(not st.settled for st in self.states.values())
            plate_only = any(t.source == "plate" for t in self.tracker.tracks.values())
            if (
                self.tracker.tracks
                and not active_unsettled
                and not plate_only  # those tracks are only kept alive by plate detections
                and len(vehicles) <= len(self.tracker.tracks)
            ):
                need_plates = False  # every vehicle in view already has a settled plate
            plates: list[Detection] = []
            if need_plates:
                with self.timer.stage("plate_detection"):
                    plates = self._detect_plates(frame, s)

            inputs = [TrackInput(v.box, v.confidence, v.label, "vehicle") for v in vehicles]
            if s.detection.plate_only_tracks:
                for p in plates:
                    if not any(contains(v.box, box_center(p.box)) for v in vehicles):
                        inputs.append(  # noqa: PERF401
                            TrackInput(
                                _vehicle_box_from_plate(p.box, frame.shape),
                                p.confidence,
                                "unknown",
                                "plate",
                            )
                        )

            with self.timer.stage("tracking"):
                before = set(self.tracker.tracks)
                active, ended = self.tracker.update(inputs, ts)
                self.stats.tracks_started += len(set(self.tracker.tracks) - before)
            for t in active:
                self.states.setdefault(t.track_id, TrackState())

            updated = [t for t in active if t.last_seen == ts]
            if s.motion.enabled:
                for t in updated:
                    st = self.states[t.track_id]
                    if st.motion is None:
                        st.motion = TrackMotion(
                            window_s=s.motion.window_s,
                            min_travel=s.motion.min_travel,
                            min_diff_share=s.motion.min_diff_share,
                            parked_after_s=s.motion.parked_after_s,
                        )
                    st.motion_info = st.motion.update(t.box, frame, ts)
            self._read_plates(frame, ts, updated, plates, s)

            if self.judge is not None:
                for t in updated:
                    self.judge.update(t.track_id, t.anchor, ts)

            events += self._finalize_old_tracks(active, ts, s)
            for t in ended:
                st = self.states.pop(t.track_id, TrackState())
                if st.finalized:
                    if self.judge:
                        self.judge.forget(t.track_id)
                    continue
                ev = self._finalize(t, st, s)
                if ev:
                    events.append(ev)
            self._set_overlay(active, plates)
            self.busy = bool(vehicles or plates or self.tracker.tracks)
        return events

    def _detect_vehicles(self, frame: np.ndarray, s: Settings) -> list[Detection]:
        """Vehicle detection, optionally inside the gate zone (`detection.vehicle_roi`)."""
        roi = self._roi(s, frame.shape)
        if roi is None:
            return self.bundle.vehicle.predict(frame)
        x1, y1, x2, y2 = roi
        sub = frame[y1:y2, x1:x2]
        return _shift(self.bundle.vehicle.predict(sub), x1, y1)

    def _detect_plates(self, frame: np.ndarray, s: Settings) -> list[Detection]:
        """Plate detection, in the same zone as the vehicles (a plate is on a vehicle)."""
        roi = self._roi(s, frame.shape)
        if roi is None:
            return self.bundle.plate.predict(frame)
        x1, y1, x2, y2 = roi
        sub = frame[y1:y2, x1:x2]
        return _shift(self.bundle.plate.predict(sub), x1, y1)

    def _finalize_old_tracks(self, active: list[Track], ts: float, s: Settings) -> list[dict]:
        """Decide vehicles that have been in view longer than the maximum track age."""
        events = []
        for t in active:
            st = self.states[t.track_id]
            if st.finalized or ts - t.first_seen <= s.tracking.max_track_age_s:
                continue
            if self.camera.mode == "line" and self.judge is not None:
                crossed = self.judge.last_crossing(t.track_id)
                if crossed is None or ts - crossed < POST_CROSSING_GRACE_S:
                    # Waiting at the barrier (e.g. a security check) and not across yet, or only
                    # just across: keep tracking and reading the plate as it comes closer; the
                    # passage is recorded when it leaves (or after the grace period).
                    continue
            # In view too long after crossing (or a lane camera): decide now, then ignore it.
            st.finalized = True
            ev = self._finalize(t, st, s, forced=True)
            if ev:
                events.append(ev)
        return events

    def flush(self) -> list[dict]:
        """End all tracks now (camera stopped or video finished) and record their passages."""
        s = self.get_settings()
        events = []
        for t in self.tracker.flush():
            st = self.states.pop(t.track_id, TrackState())
            if st.finalized:
                continue
            ev = self._finalize(t, st, s)
            if ev:
                events.append(ev)
        return events

    # ---- plates ------------------------------------------------------------------------------
    def _read_plates(
        self,
        frame: np.ndarray,
        ts: float,
        tracks: list[Track],
        plates: list[Detection],
        s: Settings,
    ) -> None:
        o = s.ocr
        assigned = _assign_plates(tracks, plates)
        for t in tracks:
            st = self.states[t.track_id]
            p = assigned.get(t.track_id)
            if p is None:
                hit = self._tilt_read(frame, t, st, s)
                if hit is not None:
                    st.ocr_attempts += 1
                    self._use_read(frame, t, st, ts, hit[1], hit[0].box, s)
                else:
                    self._fallback_evidence(frame, t, st, ts, s)
                continue
            st.plate_det_confs.append(p.confidence)
            if at_edge(p.box, frame.shape):
                self.stats.ocr_skipped_edge += 1
                self._fallback_evidence(frame, t, st, ts, s)
                continue
            if st.settled or st.ocr_attempts >= o.max_reads_per_track:
                self._closer_evidence(frame, t, st, s, p.box)
                continue
            width, height = p.box[2] - p.box[0], p.box[3] - p.box[1]
            min_width = float(o.min_plate_width_px)
            if height > 0 and width / height <= TWO_ROW_SHAPE_MAX_ASPECT:
                min_width *= TWO_ROW_WIDTH_FACTOR  # two-row shape: narrower for the same text size
            if width < min_width:
                self.stats.ocr_skipped_small += 1
                self._fallback_evidence(frame, t, st, ts, s)
                continue
            plate_img = crop(frame, p.box, 0.04, 0.08)
            if plate_img is None:
                continue
            st.ocr_attempts += 1
            read = self._ocr(frame, plate_img, p, s)
            if read is not None:
                self._use_read(frame, t, st, ts, read, p.box, s)

    @staticmethod
    def _two_wheeler(t: Track) -> bool:
        """Motorcycles, scooters, auto-rickshaws and tracks that only exist because a plate was
        seen (the vehicle detector missed the bike): the vehicles whose small, tilted rear plate
        the normal look loses most often."""
        return t.label in TWO_WHEELER_LABELS or (t.source == "plate" and not t.labels)

    @classmethod
    def _zoom_candidate(cls, t: Track, frame: np.ndarray) -> bool:
        """Whether a zoomed plate search inside the vehicle is worth a try: two-wheelers/autos,
        and anything small on screen (an auto or a distant car is a small box). A close-up car
        whose plate was not found gains nothing from a zoom."""
        if cls._two_wheeler(t):
            return True
        return (t.int_box[2] - t.int_box[0]) < ZOOM_SMALL_ON_SCREEN * frame.shape[1]

    def _second_look(
        self,
        frame: np.ndarray,
        t: Track,
        s: Settings,
        *,
        angles: tuple[float, ...] | None,
        min_width: int,
    ) -> tuple[tilt.TiltedPlate, PlateRead] | None:
        """Search the vehicle's picture again (turned and/or zoomed) and read the best plate found
        there that is valid and confident."""
        with self.timer.stage("tilt_search"):
            found = tilt.search(
                frame, t.int_box, self.bundle.plate, angles=angles, min_width=min_width
            )
            r = s.recognition
            return tilt.best_read(
                self.bundle.reader, found, r.accept_conf, r.min_char_conf, **s.ocr.read_options()
            )

    def _tilt_read(
        self, frame: np.ndarray, t: Track, st: TrackState, s: Settings
    ) -> tuple[Detection, PlateRead] | None:
        """A second look for a plate the normal pass missed: first zoomed into the vehicle (two-
        wheelers and autos), then turned by +-15/+-30 degrees.

        The turned look is tried at most TILT_MAX_TRIES times per vehicle, each time the vehicle
        looks 20% wider (closer). The zoomed look has its own small budget, so it never uses up
        the turned tries: a bike whose plate is simply small is found zoomed, one whose plate is
        tilted is found turned. (Also trying the turned look after weak readings of a found plate
        cost twice the CPU and, on test footage, fewer accepted plates:
        docs/reports/VISION_AI_v0.10_Update.md.)"""
        o = s.ocr
        if (
            st.settled
            or st.ocr_attempts >= o.max_reads_per_track
            or at_edge(t.int_box, frame.shape)
        ):
            return None
        width = t.int_box[2] - t.int_box[0]
        two_wheeler = self._two_wheeler(t)

        if (
            s.detection.plate_zoom
            and self._zoom_candidate(t, frame)
            and st.zoom_tries < ZOOM_MAX_TRIES
            and width >= ZOOM_MIN_VEHICLE_WIDTH
        ):
            st.zoom_tries += 1
            hit = self._second_look(frame, t, s, angles=(0.0,), min_width=ZOOM_MIN_VEHICLE_WIDTH)
            if hit is not None:
                self.stats.zoom_reads += 1
                hit[1].mode = "zoom"
                return hit[0].det, hit[1]
            return None  # one second look per frame keeps the cost bounded

        allowed = o.tilt_search_live or (o.tilt_search_two_wheelers and two_wheeler)
        spent = st.tilt_tries >= TILT_MAX_TRIES
        if not allowed or spent or width < max(tilt.MIN_VEHICLE_WIDTH_PX, st.tilt_width * 1.2):
            return None
        st.tilt_tries += 1
        st.tilt_width = width
        hit = self._second_look(frame, t, s, angles=None, min_width=tilt.MIN_VEHICLE_WIDTH_PX)
        if hit is None:
            return None
        self.stats.tilt_reads += 1
        return hit[0].det, hit[1]

    def _use_read(
        self,
        frame: np.ndarray,
        t: Track,
        st: TrackState,
        ts: float,
        read: PlateRead,
        box: Box,
        s: Settings,
    ) -> None:
        o = s.ocr
        read.ts = ts
        if o.min_sharpness and read.sharpness < o.min_sharpness:
            self.stats.ocr_skipped_blur += 1
            read.extras["blurry"] = True
            # Kept, but with a tiny weight, so a blurry-only vehicle still gets a candidate.
            read.confidence *= 0.5
        st.reads.append(read)
        self.stats.ocr_reads += 1
        score = read_weight(read)
        if score > st.best_score:
            st.best_score = score
            st.best_ts = ts
            self._take_evidence(frame, t, st, box, s)
        v = vote(
            st.reads,
            s.recognition.max_edit_distance,
            o.indian_repair,
            s.recognition.min_char_agreement,
            top_k=o.best_crops,
        )
        st.consensus = v.plate
        # Stop reading only when the plain crop itself supports the number: a plate read only
        # through an enlarged/straightened variant keeps being read (and ends in review anyway).
        if (
            v.support >= o.settle_reads
            and v.agreement >= 0.8
            and v.valid
            and v.plain_support >= min(2, v.support)
        ):
            st.settled = True

    def _ocr(
        self, frame: np.ndarray, plate_img: np.ndarray, p: Detection, s: Settings
    ) -> PlateRead | None:
        o = s.ocr
        with self.timer.stage("ocr"):
            return self.bundle.reader.read(
                plate_img,
                det_conf=p.confidence,
                **o.read_options(),
                extended_img=(_extended_plate_crop(frame, p.box) if o.two_row_extend else None),
            )

    def _take_evidence(
        self, frame: np.ndarray, t: Track, st: TrackState, plate_box: Box, s: Settings
    ) -> None:
        """Store the full frame, plate and vehicle photos, and where the plate sits inside the
        vehicle box (used to re-crop the plate in closer photos without running detection)."""
        q = s.storage.jpeg_quality
        st.frame_jpeg = to_jpeg(downscale(frame, 1920), q)
        st.plate_jpeg = to_jpeg(crop(frame, plate_box, 0.25, 0.6), q)
        st.vehicle_jpeg = to_jpeg(crop(frame, t.int_box, 0.05, 0.05), q)
        vx1, vy1, vx2, vy2 = t.int_box
        vw, vh = max(1, vx2 - vx1), max(1, vy2 - vy1)
        st.evidence_vehicle_w = vw
        st.plate_rel = (
            (plate_box[0] - vx1) / vw,
            (plate_box[1] - vy1) / vh,
            (plate_box[2] - vx1) / vw,
            (plate_box[3] - vy1) / vh,
        )

    def _closer_evidence(
        self,
        frame: np.ndarray,
        t: Track,
        st: TrackState,
        s: Settings,
        plate_box: Box | None = None,
    ) -> None:
        """After the plate has been read, keep replacing the evidence photos while the vehicle
        keeps getting clearly bigger, so staff see the closest view. Costs no detection or OCR:
        the plate detected in this frame is used, or else the plate is cropped where it sat inside
        the vehicle box when it was read. A vehicle already cut off by the edge of the picture is
        not a better view (its photo shows a door or a bonnet instead of the vehicle)."""
        if not st.evidence_vehicle_w or st.plate_rel is None:
            return
        if at_edge(t.int_box, frame.shape):
            return
        vx1, vy1, vx2, vy2 = t.int_box
        vw, vh = vx2 - vx1, vy2 - vy1
        if vw < st.evidence_vehicle_w * CLOSER_EVIDENCE_GROWTH:
            return
        if plate_box is not None:
            self._take_evidence(frame, t, st, plate_box, s)
            return
        rx1, ry1, rx2, ry2 = st.plate_rel
        plate_box = (
            int(vx1 + rx1 * vw),
            int(vy1 + ry1 * vh),
            int(vx1 + rx2 * vw),
            int(vy1 + ry2 * vh),
        )
        self._take_evidence(frame, t, st, plate_box, s)

    def _fallback_evidence(
        self, frame: np.ndarray, t: Track, st: TrackState, ts: float, s: Settings
    ) -> None:
        """Until a plate is read, keep the photo where the vehicle looks biggest; after that,
        keep the closest view."""
        if st.best_score >= 0:
            self._closer_evidence(frame, t, st, s)
            return
        area = box_area(t.int_box)
        if st.fallback_area and at_edge(t.int_box, frame.shape):
            return  # keep the earlier photo, where the whole vehicle is in view
        if area > st.fallback_area * 1.15:
            st.fallback_area = area
            st.best_ts = ts
            q = s.storage.jpeg_quality
            st.frame_jpeg = to_jpeg(downscale(frame, 1920), q)
            st.vehicle_jpeg = to_jpeg(crop(frame, t.int_box, 0.05, 0.05), q)

    # ---- events ------------------------------------------------------------------------------
    def _decide_direction(self, t: Track, s: Settings) -> DirectionDecision:
        if self.camera.mode in ("in", "out"):
            return fixed_direction(self.camera.mode)
        if self.judge is None:
            return DirectionDecision("UNKNOWN", s.events.record_uncrossed, "no line configured")
        return self.judge.decide(t.track_id, record_uncrossed=s.events.record_uncrossed)

    def _finalize(  # noqa: PLR0912 - the passage rules read as one list
        self, t: Track, st: TrackState, s: Settings, *, forced: bool = False
    ) -> dict | None:
        duration = t.last_seen - t.first_seen
        # The epsilon keeps a track that is exactly `min_track_s` long (a vehicle seen in exactly
        # 3 frames at 10 fps) from being dropped by floating-point rounding.
        if not t.confirmed or duration + 1e-6 < s.tracking.min_track_s:
            self.stats.tracks_noise += 1
            if self.judge:
                self.judge.forget(t.track_id)
            return None
        info = st.motion_info
        if s.motion.enabled and info is not None and info.parked:
            # A car waiting at the barrier, a bike parked beside the lane, or a detector locked
            # onto a static object: a track, not a passage. Dropped before any plate work (and
            # logged once). A vehicle that already crossed the line is kept: it is a passage even
            # if it now queues, and `judge.decide` is left to decide it.
            crossed = (
                self.judge is not None
                and self.camera.mode == "line"
                and self.judge.last_crossing(t.track_id) is not None
            )
            if not crossed:
                self.stats.tracks_parked += 1
                log.info(
                    "PARKED %s track %s ignored after %.1fs still (%s)",
                    self.camera.id,
                    t.track_id,
                    info.still_for_s,
                    info.as_dict(),
                )
                if self.judge:
                    self.judge.forget(t.track_id)
                return None
        decision = self._decide_direction(t, s)
        if forced and self.camera.mode == "line" and decision.direction == "UNKNOWN":
            decision.reason = (
                f"in view for over {s.tracking.max_track_age_s:.0f}s; {decision.reason}"
            )
        if not decision.passage and self.camera.mode == "line" and self.judge is not None:
            points = [((b[0] + b[2]) / 2, float(b[3])) for _, b in t.history]
            reason = self.judge.one_sided_reason(points)
            if reason:  # probably crossed out of sight: record it for review, never as IN/OUT
                self.stats.tracks_one_sided += 1
                decision = DirectionDecision("UNKNOWN", True, reason, t.last_seen)
        if not decision.passage:
            self.stats.tracks_no_crossing += 1
            return None

        info = st.motion_info
        v = vote(
            st.reads,
            s.recognition.max_edit_distance,
            s.ocr.indian_repair,
            s.recognition.min_char_agreement,
            top_k=s.ocr.best_crops,
        )
        # A crossing recorded by the direction judge is movement evidence in its own right: the
        # vehicle went from one side of the line to the other. The motion record decides in the
        # lane modes (in/out) and for anything the judge did not see cross.
        crossed = decision.crossed_at is not None
        outcome = decide_registration(
            v,
            s.recognition,
            motion=info,
            require_movement=s.recognition.require_movement and not crossed,
        )
        best = v.best
        vehicle_type, not_vehicle = refine_vehicle_type(
            t.label if t.labels else "unknown", self._classify(st)
        )
        if not_vehicle and not st.reads:
            # A pole or planter boxed as a "truck": not a passage. A plate read always counts.
            self.stats.tracks_not_vehicle += 1
            return None
        ts = decision.crossed_at or st.best_ts or t.first_seen
        boxes = t.history[:: max(1, len(t.history) // 30)][:30]
        event = {
            "id": uuid.uuid4().hex,
            "ts": ts,
            "first_seen": t.first_seen,
            "last_seen": t.last_seen,
            "camera_id": self.camera.id,
            "track_id": t.track_id,
            "direction": decision.direction,
            "direction_reason": decision.reason,
            "vehicle_type": vehicle_type,
            "vehicle_confidence": round(t.best_conf, 4),
            # `plate` holds only trusted registrations; uncertain reads stay in plate_candidate
            "plate": v.plate if outcome.status == "accepted" else "",
            "plate_raw": best.raw if best else "",
            "plate_normalized": best.normalized if best else "",
            "plate_candidate": v.plate,
            "ocr_confidence": round(v.confidence, 4),
            "min_char_confidence": round(v.min_char_conf, 4),
            "char_confidences": v.char_confs,
            "det_confidence": round(max(st.plate_det_confs, default=0.0), 4),
            "reads": v.total,
            "agreement": round(v.agreement, 4),
            "format_valid": v.valid,
            "status": outcome.status,
            "status_reason": outcome.reason,
            "candidates": v.candidates,
            "model_version": self.bundle.version,
            # a trial: recorded video, demo picture, or any camera during the testing phase
            "test": self.camera.is_test or s.testing.active,
            "track_boxes": [[round(bt, 3), *bb] for bt, bb in boxes],
        }
        with dedup.LOCK:  # one vehicle, one passage, also across the cameras of a gate
            merged = dedup.merge_duplicate(
                self.db, self.camera, event, s, self.publish, public_event
            )
            if merged is not None:
                self.stats.merged += 1
                return None
            for kind, data in (
                ("frame", st.frame_jpeg),
                ("plate", st.plate_jpeg),
                ("vehicle", st.vehicle_jpeg),
            ):
                event[f"{kind}_image"] = self.evidence.save(
                    str(event["id"]), kind, data, ts if ts > 1e9 else time.time()
                )
            saved = self.db.insert_event(event)
        self.stats.events += 1
        if self.live:
            self.event_latency.add((time.time() - t.last_seen) * 1000)
        log.info(
            "EVENT %s %s %s %s (%s, %.0f%%)",
            self.camera.id,
            saved["direction"],
            format_plate(saved["plate_candidate"]) or "<no plate>",
            saved["vehicle_type"],
            saved["status"],
            saved["ocr_confidence"] * 100,
        )
        self.publish({"type": "event", "event": public_event(saved)})
        return saved

    def _classify(self, st: TrackState) -> dict[str, float] | None:
        """Vehicle-type probabilities for the track's evidence photo (one inference per event)."""
        model = self.bundle.vehicle_type
        if model is None or not st.vehicle_jpeg:
            return None
        img = cv2.imdecode(np.frombuffer(st.vehicle_jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        with self.timer.stage("vehicle_type"):
            return model.predict(img)

    # ---- overlay -----------------------------------------------------------------------------
    def _set_overlay(self, tracks: list[Track], plates: list[Detection]) -> None:
        items = []
        for t in tracks:
            st = self.states.get(t.track_id)
            items.append(
                {
                    "kind": "vehicle",
                    "box": t.int_box,
                    "id": t.track_id,
                    "label": t.label if t.labels else "vehicle",
                    "plate": st.consensus if st else "",
                    "settled": bool(st and st.settled),
                    "confirmed": t.confirmed,
                }
            )
        items += [{"kind": "plate", "box": p.box, "conf": p.confidence} for p in plates]
        with self._overlay_lock:
            self._overlay = items

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        with self._overlay_lock:
            items = list(self._overlay)
        h, w = frame.shape[:2]
        if self.camera.mode == "line":
            ln = self.camera.line
            p1, p2 = (int(ln.x1 * w), int(ln.y1 * h)), (int(ln.x2 * w), int(ln.y2 * h))
            cv2.line(frame, p1, p2, (0, 200, 255), 2)
            # Arrow pointing to the IN side.
            mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            norm = max(1.0, (dx * dx + dy * dy) ** 0.5)
            sign = 1 if ln.in_side == "left" else -1
            nx, ny = int(sign * dy / norm * 40), int(-sign * dx / norm * 40)
            cv2.arrowedLine(frame, (mx, my), (mx + nx, my + ny), (0, 200, 255), 2, tipLength=0.3)
            cv2.putText(
                frame, "IN", (mx + nx + 4, my + ny), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2
            )
        for it in items:
            x1, y1, x2, y2 = it["box"]
            if it["kind"] == "plate":
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
                continue
            colour = (
                (80, 200, 60)
                if it["settled"]
                else (0, 190, 245)
                if it["confirmed"]
                else (160, 160, 160)
            )
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            label = f"#{it['id']} {it['label']}"
            if it["plate"]:
                label += f"  {format_plate(it['plate'])}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            top = max(y1 - th - 10, 0)
            cv2.rectangle(frame, (x1, top), (x1 + tw + 10, top + th + 10), colour, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 5, top + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (20, 20, 20),
                2,
            )
        return frame

    def diagnostics(self) -> dict:
        return {
            "stages_ms": self.timer.summary(),
            "event_latency_ms": self.event_latency.summary(),
            "counters": self.stats.__dict__.copy(),
            "active_tracks": len(self.tracker.tracks),
        }


def public_event(e: dict) -> dict:
    """Event as sent to the browser: image paths replaced by flags (images are fetched by id)."""
    out = {k: v for k, v in e.items() if not k.endswith("_image")}
    for kind in ("frame", "plate", "vehicle"):
        out[f"has_{kind}_image"] = bool(e.get(f"{kind}_image"))
    return out


def _shift(dets: list[Detection], dx: int, dy: int) -> list[Detection]:
    """Move detections from a cropped zone back into full-frame coordinates."""
    if not dx and not dy:
        return dets
    return [
        Detection(
            (d.box[0] + dx, d.box[1] + dy, d.box[2] + dx, d.box[3] + dy), d.confidence, d.label
        )
        for d in dets
    ]


def _assign_plates(tracks: list[Track], plates: list[Detection]) -> dict[int, Detection]:
    """Give each plate (most confident first) to one vehicle whose box contains its centre.
    Plates sit low on a vehicle: when boxes overlap (an auto beside a car), the vehicle with the
    plate in the lower part of its box owns it; among those, the smaller box."""
    assigned: dict[int, Detection] = {}
    for cand in sorted(plates, key=lambda d: -d.confidence):
        c = box_center(cand.box)
        owners = [t for t in tracks if contains(t.int_box, c) and t.track_id not in assigned]
        if owners:

            def rank(t: Track, c: tuple[float, float] = c) -> tuple[bool, float]:
                return (not low_in(t.int_box, c), box_area(t.int_box))

            owner = min(owners, key=rank)
            assigned[owner.track_id] = cand
    return assigned


def _extended_plate_crop(frame: np.ndarray, box: Box) -> np.ndarray | None:
    """The plate box extended 1.4x its height downwards and padded at the sides: covers the
    second row when the detector boxed only the top row of a two-row plate. The proportions were
    the best of those tried on rendered Tamil Nadu two-row plates; check them on real footage."""
    x1, y1, x2, y2 = box
    return crop(frame, (x1, y1, x2, int(y2 + 1.4 * (y2 - y1))), 0.3, 0.08)


def _vehicle_box_from_plate(p: Box, shape: tuple[int, ...]) -> Box:
    """A rough vehicle box around a plate seen without a vehicle detection (often a motorcycle)."""
    h, w = shape[:2]
    pw, ph = p[2] - p[0], p[3] - p[1]
    return (max(0, p[0] - pw), max(0, p[1] - ph * 4), min(w, p[2] + pw), min(h, p[3] + ph))


# ============================================================================================
# Live operation
# ============================================================================================


class CameraWorker:
    """One camera: reads frames on a CameraSource thread, runs the pipeline on its own thread.

    Since 0.14 the loop consumes frames *in order* from the camera's short buffer instead of
    always taking the newest one, and it never sleeps to hold a frame rate: the pipeline's motion
    check runs on every frame the camera delivers, and `processing.max_fps` caps only the
    detectors. Frames that are not processed (because the PC cannot keep up) are counted and
    logged, so a slow gate PC is visible in the log instead of silently losing vehicles.
    """

    def __init__(self, camera: CameraConfig, engine: Engine) -> None:
        self.camera = camera
        self.engine = engine
        self.source: CameraSource | None = None
        self.pipeline: CameraPipeline | None = None
        self.capture_latency = RollingStat()
        self.processing_fps = 0.0
        self.frames_processed = 0
        self.frames_dropped = 0
        self.error = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_log = 0.0
        self._log_frames = 0
        self._processed_since_log = 0

    def start(self) -> None:
        try:
            address = open_address(self.camera.source)
        except ValueError as exc:
            self.error = str(exc)
            log.error("Camera %s: %s", self.camera.id, exc)
            return
        self.source = CameraSource(address, label=redact(self.camera.source)).start()
        self._thread = threading.Thread(
            target=self._loop, name=f"pipeline-{self.camera.id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        if self.source:
            self.source.stop()
        if self.pipeline:
            try:
                self.pipeline.flush()
            except Exception:  # pylint: disable=broad-exception-caught
                log.exception("flush failed for camera %s", self.camera.id)

    def _loop(self) -> None:
        last_id = -1
        stamps: list[float] = []
        while not self._stop.is_set():
            bundle = self.engine.bundle
            if bundle is None or self.source is None:
                self.error = self.engine.model_error or "Models are loading…"
                self._stop.wait(0.5)
                continue
            if self.pipeline is None or self.pipeline.bundle is not bundle:
                old_pipeline = self.pipeline
                self.pipeline = CameraPipeline(
                    self.camera,
                    bundle,
                    self.engine.db,
                    self.engine.evidence,
                    self.engine.get_settings,
                    publish=self.engine.publish,
                )
                if old_pipeline:
                    old_pipeline.flush()
            proc = self.engine.get_settings().processing
            # Consume the frames that arrived since the last pass, oldest first, and skip the
            # ones that are already too old (a stale frame is worse than none for a moving
            # vehicle). `max_backlog` bounds how far behind the pipeline may fall.
            frames = self.source.new_frames(last_id, limit=max(1, proc.max_backlog))
            if not frames:
                self._stop.wait(0.004)
                continue
            for frame, frame_id, frame_ts in frames:
                gap = frame_id - last_id - 1
                if gap > 0:
                    self.frames_dropped += gap
                last_id = frame_id
                try:
                    # The capture time, not "now": the tracker, the line and the evidence
                    # timestamps must describe when the vehicle was there, not when a busy PC
                    # got round to it.
                    self.pipeline.process_frame(frame, frame_ts)
                    self.error = ""
                # One bad frame must never stop the gate.
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    self.error = f"frame processing failed: {exc}"
                    self.pipeline.stats.last_error = self.error
                    log.exception("frame processing failed on %s", self.camera.id)
                done = time.time()
                self.frames_processed += 1
                self.capture_latency.add((done - frame_ts) * 1000)
                stamps = [t for t in stamps if done - t < 5.0] + [done]
                if len(stamps) > 1:
                    self.processing_fps = (len(stamps) - 1) / max(stamps[-1] - stamps[0], 1e-6)
            self._log_drops(proc.drop_log_s)

    def _log_drops(self, every_s: float) -> None:
        """Log frames in / processed / dropped, so a gate PC that cannot keep up is visible."""
        if every_s <= 0:
            return
        now = time.time()
        if now - self._last_log < every_s:
            return
        src = self.source.status() if self.source else None
        frames_in = src.frames if src else 0
        new_in = frames_in - self._log_frames
        new_done = self.frames_processed - self._processed_since_log
        # Frames the buffer evicted plus frames the worker skipped: everything read but not
        # processed in this interval.
        dropped = max(0, new_in - new_done)
        if self._last_log and new_in > 0 and dropped:
            log.warning(
                "camera %s: %.1f fps in, %.1f fps processed, %d of %d frames dropped (%.0f%%)",
                self.camera.id,
                (src.fps if src else 0.0) or 0.0,
                self.processing_fps,
                dropped,
                new_in,
                100.0 * dropped / max(new_in, 1),
            )
        self._log_frames = frames_in
        self._processed_since_log = self.frames_processed
        self._last_log = now

    def frame_with_overlay(self) -> np.ndarray | None:
        if not self.source:
            return None
        frame = self.source.latest()
        if frame is None:
            return None
        if self.pipeline:
            frame = self.pipeline.draw_overlay(frame)
        return frame

    def snapshot(self) -> np.ndarray | None:
        return self.source.latest() if self.source else None

    def status(self) -> dict:
        src = self.source.status() if self.source else None
        return {
            "id": self.camera.id,
            "name": self.camera.name,
            "mode": self.camera.mode,
            "address": redact(self.camera.source),
            "connected": bool(src and src.connected),
            "camera_fps": src.fps if src else 0.0,
            "width": src.width if src else 0,
            "height": src.height if src else 0,
            "reconnects": src.reconnects if src else 0,
            "camera_error": (src.error if src else None) or None,
            "processing_fps": round(self.processing_fps, 2),
            "capture_to_result_ms": self.capture_latency.summary(),
            "frames_read": src.frames if src else 0,
            "frames_processed": self.frames_processed,
            "frames_dropped": max(0, (src.frames if src else 0) - self.frames_processed),
            "drop_pct": round(
                100.0
                * max(0, (src.frames if src else 0) - self.frames_processed)
                / max(src.frames if src else 0, 1),
                1,
            ),
            "capture_backend": src.backend if src else "unknown",
            "pipeline": self.pipeline.diagnostics() if self.pipeline else None,
            "error": self.error or None,
        }


class Engine:
    """Owns settings, models and one CameraWorker per enabled camera."""

    def __init__(
        self,
        db: Database,
        evidence: EvidenceStore,
        *,
        model_dir: Path = model_registry.DEFAULT_MODEL_DIR,
        bundle: ModelBundle | None = None,
    ) -> None:
        self.db = db
        self.evidence = evidence
        self.model_dir = model_dir
        self.settings = db.load_settings()
        self.bundle: ModelBundle | None = bundle
        self.model_error = ""
        self._model_key: tuple = ()
        self.workers: dict[str, CameraWorker] = {}
        self._subscribers: list[queue.Queue] = []
        self._sub_lock = threading.Lock()
        self._lock = threading.RLock()
        self._running = False
        self.started = time.time()

    def get_settings(self) -> Settings:
        return self.settings

    # ---- models -------------------------------------------------------------------------------
    def _key(self, s: Settings) -> tuple:
        d = s.detection
        return (
            d.vehicle_model,
            d.plate_model,
            d.vehicle_type_model,
            s.ocr.ocr_model,
            d.provider,
            d.vehicle_conf,
            d.vehicle_conf_motorcycle,
            d.vehicle_conf_bicycle,
            d.vehicle_iou,
            tuple(d.vehicle_classes),
            d.plate_conf,
            d.vehicle_tiling,
            d.tile_grid,
            d.tile_overlap,
            d.tile_min_frame_width,
        )

    def load_models(self) -> None:
        key = self._key(self.settings)
        if self.bundle is not None and (key == self._model_key or not self._model_key):
            if not self._model_key:
                self._model_key = key
            return
        try:
            self.bundle = load_models(self.settings.detection, self.settings.ocr, self.model_dir)
            self._model_key = key
            self.model_error = ""
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.model_error = str(exc)
            log.error("Could not load models: %s", exc)

    def _load_models_async(self) -> None:
        threading.Thread(target=self.load_models, name="model-loader", daemon=True).start()

    # ---- lifecycle ----------------------------------------------------------------------------
    def start(self) -> None:
        """Load the models, then start the cameras.

        Cameras used to start first and skip every frame until the models were ready: whatever
        passed the gate in those first seconds (usually the vehicle of the day's first entry) was
        never seen. The dashboard still opens at once; the cameras appear a moment later, when
        the models are loaded and warmed up."""
        self._running = True
        if self.bundle is None:
            threading.Thread(
                target=self._load_models_then_cameras, name="model-loader", daemon=True
            ).start()
        else:
            self.reload_cameras()

    def _load_models_then_cameras(self) -> None:
        self.load_models()
        if self._running:
            self.reload_cameras()

    def stop(self) -> None:
        self._running = False
        with self._lock:
            for w in self.workers.values():
                w.stop()
            self.workers.clear()

    def reload_cameras(self) -> None:
        with self._lock:
            wanted = {c.id: c for c in self.db.list_cameras() if c.enabled}
            for cid in list(self.workers):
                if cid not in wanted or wanted[cid] != self.workers[cid].camera:
                    self.workers.pop(cid).stop()
            for cid, cam in wanted.items():
                if cid not in self.workers:
                    w = CameraWorker(cam, self)
                    w.start()
                    self.workers[cid] = w
        self.publish({"type": "cameras"})

    def apply_settings(self, settings: Settings, user: str = "") -> None:
        self.db.save_settings(settings, user)
        old_key = self._key(self.settings)
        self.settings = settings
        if self._key(settings) != old_key and self._model_key:
            self._load_models_async()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=200)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def publish(self, event: dict) -> None:
        with self._sub_lock:
            for q in self._subscribers:
                with contextlib.suppress(queue.Full):
                    q.put_nowait(event)

    def status(self) -> dict:
        with self._lock:
            cams = [w.status() for w in self.workers.values()]
        return {
            "models": {
                "loaded": self.bundle is not None,
                "version": self.bundle.version if self.bundle else None,
                "error": self.model_error or None,
            },
            "cameras": cams,
            "uptime_s": int(time.time() - self.started),
        }


# ============================================================================================
# Offline replay (evaluation, benchmarks)
# ============================================================================================


def replay_video(  # noqa: PLR0913
    path: str | Path,
    camera: CameraConfig,
    bundle: ModelBundle,
    db: Database,
    evidence: EvidenceStore,
    settings: Settings,
    *,
    every_nth: int = 1,
    max_frames: int | None = None,
    start_ts: float = 0.0,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[dict], CameraPipeline]:
    """Process a recorded clip frame by frame. Timestamps are `start_ts + frame_index / fps`, so
    results do not depend on how fast this PC is. Returns (events, pipeline with timings)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    pipeline = CameraPipeline(camera, bundle, db, evidence, lambda: settings, live=False)
    events: list[dict] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every_nth == 0:
                events += pipeline.process_frame(frame, start_ts + idx / fps)
                if progress:
                    progress(idx, total)
            idx += 1
            if max_frames and idx >= max_frames:
                break
    finally:
        cap.release()
    events += pipeline.flush()
    return events, pipeline


__all__ = ["CameraPipeline", "CameraWorker", "Engine", "public_event", "replay_video"]
