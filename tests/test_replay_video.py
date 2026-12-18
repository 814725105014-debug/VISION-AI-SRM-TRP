"""Offline replay output and argument validation tests."""
# pylint: disable=invalid-name,no-member  # mocks mirror OpenCV's C++ API

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, cast

import numpy as np
import pytest

from vision_ai import engine
from vision_ai.config import CameraConfig, Settings
from vision_ai.db import Database
from vision_ai.detectors import ModelBundle
from vision_ai.evidence import EvidenceStore


class FakeCapture:
    def __init__(self, _path: str) -> None:
        self.frames = [np.zeros((12, 16, 3), dtype=np.uint8) for _ in range(5)]
        self.index = 0
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - mirrors OpenCV's VideoCapture API
        return True

    def get(self, prop: int) -> float:
        return {
            engine.cv2.CAP_PROP_FPS: 8.0,
            engine.cv2.CAP_PROP_FRAME_COUNT: 5.0,
            engine.cv2.CAP_PROP_FRAME_WIDTH: 16.0,
            engine.cv2.CAP_PROP_FRAME_HEIGHT: 12.0,
        }[prop]

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.index == len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame.copy()

    def release(self) -> None:
        self.released = True


class FakeWriter:
    created: ClassVar[list[FakeWriter]] = []

    def __init__(self, path: str, fourcc: int, fps: float, size: tuple[int, int]) -> None:
        self.path = path
        self.fourcc = fourcc
        self.fps = fps
        self.size = size
        self.frames: list[np.ndarray] = []
        self.released = False
        self.created.append(self)

    def isOpened(self) -> bool:  # noqa: N802 - mirrors OpenCV's VideoWriter API
        return True

    def write(self, frame: np.ndarray) -> None:
        self.frames.append(frame.copy())

    def release(self) -> None:
        self.released = True


class FakePipeline:
    def __init__(self, *_args, **_kwargs) -> None:
        self.timestamps: list[float] = []

    def process_frame(self, _frame: np.ndarray, ts: float) -> list[dict]:
        self.timestamps.append(ts)
        return []

    def draw_overlay(self, _frame: np.ndarray) -> np.ndarray:
        _frame[0, 0] = (0, 255, 0)
        return _frame

    def flush(self) -> list[dict]:
        return []


def test_annotated_replay_samples_frames_and_creates_parent(monkeypatch, tmp_path: Path):
    FakeWriter.created.clear()
    capture = FakeCapture("source.mp4")
    monkeypatch.setattr(engine.cv2, "VideoCapture", lambda _path: capture)
    monkeypatch.setattr(engine.cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(engine, "CameraPipeline", lambda *_args, **_kwargs: FakePipeline())

    output = tmp_path / "nested" / "review.mp4"
    events, pipeline = engine.replay_video(
        "source.mp4",
        cast(CameraConfig, None),
        cast(ModelBundle, None),
        cast(Database, None),
        cast(EvidenceStore, None),
        cast(Settings, None),
        every_nth=2,
        annotated_path=output,
    )
    fake_pipeline = cast(FakePipeline, pipeline)

    writer = FakeWriter.created[0]
    assert not events
    assert output.parent.is_dir()
    assert writer.path == str(output)
    assert writer.fps == 4.0  # source 8 FPS, retaining every second frame
    assert writer.size == (16, 12)
    assert len(writer.frames) == 3  # source frame indices 0, 2 and 4
    assert all(tuple(frame[0, 0]) == (0, 255, 0) for frame in writer.frames)
    assert fake_pipeline.timestamps == [0.0, 0.25, 0.5]
    assert capture.released and writer.released


def test_replay_rejects_nonpositive_frame_stride(monkeypatch):
    monkeypatch.setattr(engine.cv2, "VideoCapture", lambda _path: pytest.fail("opened video"))
    with pytest.raises(ValueError, match="every_nth"):
        engine.replay_video("source.mp4", None, None, None, None, None, every_nth=0)


def test_replay_rejects_nonpositive_frame_limit(monkeypatch):
    monkeypatch.setattr(engine.cv2, "VideoCapture", lambda _path: pytest.fail("opened video"))
    with pytest.raises(ValueError, match="max_frames"):
        engine.replay_video("source.mp4", None, None, None, None, None, max_frames=0)
