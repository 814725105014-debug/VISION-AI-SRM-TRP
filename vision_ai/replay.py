"""Offline video replay, evaluation, and annotated-video export."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from vision_ai.config import CameraConfig, Settings
    from vision_ai.db import Database
    from vision_ai.detectors import ModelBundle
    from vision_ai.engine import CameraPipeline
    from vision_ai.evidence import EvidenceStore


def _validate_replay_limits(every_nth: int, max_frames: int | None) -> None:
    """Reject replay limits that would produce a modulo error or an empty frame run."""
    if every_nth < 1:
        raise ValueError("every_nth must be at least 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1 when provided")


def _replay_writer(
    annotated_path: str | Path | None, cap: Any, fps: float, every_nth: int
) -> Any | None:
    """Prepare the optional annotated-video writer, releasing capture on setup failure."""
    if annotated_path is None:
        return None
    path = Path(annotated_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = getattr(cv2, "VideoWriter_fourcc")  # noqa: B009 - cv2 has incomplete type stubs
    writer = cv2.VideoWriter(str(path), fourcc(*"mp4v"), fps / every_nth, (width, height))
    if not writer.isOpened():
        writer.release()
        cap.release()
        raise ValueError(f"cannot create annotated video {path}")
    return writer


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
    annotated_path: str | Path | None = None,
) -> tuple[list[dict], CameraPipeline]:
    """Process a clip at source timestamps and optionally save the detection overlay as MP4."""
    pipeline_type = getattr(import_module("vision_ai.engine"), "CameraPipeline")  # noqa: B009
    _validate_replay_limits(every_nth, max_frames)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    pipeline = pipeline_type(camera, bundle, db, evidence, lambda: settings, live=False)
    writer = _replay_writer(annotated_path, cap, fps, every_nth)
    events: list[dict] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every_nth == 0:
                events += pipeline.process_frame(frame, start_ts + idx / fps)
                if writer:
                    writer.write(pipeline.draw_overlay(frame.copy()))
                if progress:
                    progress(idx, total)
            idx += 1
            if max_frames and idx >= max_frames:
                break
    finally:
        cap.release()
        if writer:
            writer.release()
    events += pipeline.flush()
    return events, pipeline
