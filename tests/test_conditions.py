"""Night, glare and weather handling: the glare check, the contrast boost and where it is used."""

from __future__ import annotations

import numpy as np

from vision_ai import __version__
from vision_ai.config import OcrSettings
from vision_ai.detectors import PlateReader
from vision_ai.imaging import boost_contrast, deblur_crop, has_glare, suppress_glare


def plate(glare: float = 0.0) -> np.ndarray:
    img = np.full((40, 160, 3), 120, np.uint8)
    img[10:30, 10:150:12] = 30  # dark strokes
    img[:, : int(160 * glare)] = 255  # a blown-out band, like a headlight on the plate
    return img


def test_glare_check():
    assert not has_glare(plate(0.0))
    assert not has_glare(plate(0.05))
    assert has_glare(plate(0.3))
    assert has_glare(plate(0.3)[:, :, 0])  # grey night images too


def stroke_gap(a: np.ndarray) -> float:
    """Background minus stroke brightness, in the same rows."""
    return float(a[16:24, 30:34].mean()) - float(a[16:24, 37:39].mean())


def test_boost_keeps_size_and_raises_contrast():
    img = np.full((40, 160, 3), 140, np.uint8)  # washed out: dark grey text on light grey
    for x in range(20, 140, 16):
        img[12:28, x : x + 4] = 110
    out = boost_contrast(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert stroke_gap(out) > stroke_gap(img) + 5


class Recorder(PlateReader):
    """The real reading logic with the model replaced: records what it was given."""

    def __init__(self) -> None:  # pylint: disable=super-init-not-called  # no model needed
        self.name, self._rgb, self.max_slots = "fake", False, 10
        self.seen: list[np.ndarray] = []

    def _run(self, images):
        self.seen.extend(images)
        return [("TN46AD9007", [0.99] * 10) for _ in images]


def test_boost_only_touches_crops_with_glare():
    clean, glary = plate(0.0), plate(0.3)
    r = Recorder()
    r.read(clean, contrast_boost=True, low_light_enhance=False)
    assert np.array_equal(r.seen[0], clean)  # a clean crop is read as it is
    r = Recorder()
    r.read(glary, contrast_boost=True, low_light_enhance=False)
    assert np.array_equal(r.seen[0], boost_contrast(glary))
    r = Recorder()
    r.read(glary, contrast_boost=False, low_light_enhance=False)
    assert np.array_equal(r.seen[0], glary)


def test_boost_is_on_by_default_and_passed_to_the_reader():
    o = OcrSettings()
    assert o.contrast_boost is True
    assert o.read_options()["contrast_boost"] is True


def test_deblur_variant_is_used_only_for_blurred_crops():
    import cv2

    sharp = plate(0.0)
    soft = cv2.GaussianBlur(sharp, (0, 0), 2.5)
    r = Recorder()
    r.read(sharp, low_light_enhance=False, deblur=True, blur_restore=False)
    assert len(r.seen) == 1  # a sharp crop is not sharpened again
    r = Recorder()
    r.read(soft, low_light_enhance=False, deblur=True, blur_restore=False)
    assert len(r.seen) == 2 and np.array_equal(r.seen[1], deblur_crop(soft))
    r = Recorder()
    r.read(soft, low_light_enhance=False, deblur=False, blur_restore=False)
    assert len(r.seen) == 1


def test_suppress_glare_compresses_the_hot_spot():
    glary = plate(0.3)
    out = suppress_glare(glary)
    assert out.ndim == 3 and out.dtype == np.uint8
    assert out.max() < 250  # the blown-out band is no longer white
    assert out[5, 5].mean() < 240


def test_deblur_is_on_by_default_and_passed_to_the_reader():
    o = OcrSettings()
    assert o.deblur is True
    assert o.read_options()["deblur"] is True


def test_version_is_known():
    assert __version__ != "0.0.0"
