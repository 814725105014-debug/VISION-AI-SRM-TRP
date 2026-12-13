"""Synthetic Indian number plates (Tamil Nadu-weighted) for fine-tuning the plate reader.

Labels are exact by construction (the text that was drawn), so no OCR output is used as a label.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/crosextra/Carlito-Bold.ttf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Medium.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]
# Narrow fonts look much more like Indian plates (letters such as M, H, Q, D are tall and thin).
# Put any .ttf/.otf files (for example Google Fonts' Oswald, Roboto Condensed, Barlow Condensed,
# Archivo Narrow, PT Sans Narrow, Fjalla One; all OFL) in a folder and set VAI_FONT_DIR to use them.
NARROW_FONTS = sorted(
    str(f) for f in Path(os.environ.get("VAI_FONT_DIR", "data/training/fonts")).glob("*.[ot]tf")
)
STATES = ["AP", "AS", "BR", "CG", "CH", "DL", "GA", "GJ", "HR", "HP", "JH", "JK", "KA", "KL", "MH",
          "MP", "OD", "PB", "PY", "RJ", "TS", "UK", "UP", "WB"]
LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"  # series letters avoid I and O
# Letters the reader confused on real footage (M/H, Q/O/D, V/Y, K/X, W) are drawn more often.
LETTER_WEIGHTS = [3 if c in "MHQDVYKXW" else 1 for c in LETTERS]
ALL_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def random_plate(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.03:  # Bharat series: 22BH1234AA
        return f"{rng.randint(21, 26)}BH{rng.randint(0, 9999):04d}{''.join(rng.choices(LETTERS, k=rng.choice([1, 2])))}"
    state = "TN" if r < 0.55 else rng.choice(STATES)
    rto = rng.randint(1, 99)
    rto_s = f"{rto:02d}" if rng.random() < 0.9 else str(rto)
    n = rng.choices([0, 1, 2, 3], weights=[2, 25, 70, 3])[0]
    series = "".join(rng.choices(LETTERS, weights=LETTER_WEIGHTS, k=n))
    num = f"{rng.randint(1, 9999):04d}"
    return f"{state}{rto_s}{series}{num}"


def _groups(text: str) -> list[str]:
    import re

    m = re.match(r"^([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{4})$", text)
    if m:
        return [g for g in m.groups() if g]
    m = re.match(r"^(\d{2})(BH)(\d{4})([A-Z]{1,2})$", text)
    return list(m.groups()) if m else [text]


STYLES = [  # (background, text), weight
    (((245, 245, 245), (15, 15, 15)), 55),  # private: white / black
    (((30, 200, 245), (15, 15, 15)), 22),  # commercial: yellow / black (BGR)
    (((150, 160, 40), (250, 250, 250)), 5),  # EV private: green / white
    (((150, 160, 40), (40, 210, 250)), 3),  # EV commercial: green / yellow
    (((20, 20, 20), (40, 210, 250)), 3),  # rental: black / yellow
    (((215, 215, 210), (40, 40, 40)), 12),  # faded grey-white
]


def render(text: str, rng: random.Random) -> np.ndarray:
    """A plate image (BGR), roughly front-on, before camera effects."""
    (bg, fg), = rng.choices([s for s, _ in STYLES], weights=[w for _, w in STYLES])
    bg = tuple(int(np.clip(c + rng.randint(-25, 15), 0, 255)) for c in bg)
    two_row = rng.random() < 0.25
    font_path = rng.choice(NARROW_FONTS) if NARROW_FONTS and rng.random() < 0.6 else rng.choice(FONTS)
    groups = _groups(text)
    char_h = 100
    font = ImageFont.truetype(font_path, char_h)
    squeeze = rng.uniform(0.5, 0.85)
    if two_row:
        k = 2 if len(groups) >= 3 else 1
        rows = ["".join(groups[:k]) if rng.random() < 0.5 else " ".join(groups[:k]),
                "".join(groups[k:]) if rng.random() < 0.5 else " ".join(groups[k:])]
    else:
        sep = rng.choice(["", " ", " ", "  "])
        rows = [sep.join(groups) if rng.random() < 0.8 else text]
    row_imgs = []
    for row in rows:
        w = int(font.getlength(row)) + 10
        im = Image.new("L", (w, int(char_h * 1.25)), 0)
        ImageDraw.Draw(im).text((5, 0), row, font=font, fill=255)
        arr = np.array(im)
        ys, xs = np.nonzero(arr)
        arr = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        arr = cv2.resize(arr, (max(1, int(arr.shape[1] * squeeze)), arr.shape[0]))
        row_imgs.append(arr)
    pad_x, pad_y = int(rng.uniform(0.08, 0.3) * char_h), int(rng.uniform(0.12, 0.35) * char_h)
    gap = int(rng.uniform(0.1, 0.3) * char_h)
    ind = rng.random() < 0.45  # HSRP "IND" strip
    ind_w = int(0.35 * char_h) if ind else 0
    inner_w = max(r.shape[1] for r in row_imgs)
    w = inner_w + 2 * pad_x + ind_w
    h = sum(r.shape[0] for r in row_imgs) + gap * (len(row_imgs) - 1) + 2 * pad_y
    plate = np.zeros((h, w, 3), np.uint8)
    plate[:] = bg
    if ind:
        cv2.rectangle(plate, (int(pad_x * 0.3), pad_y), (int(pad_x * 0.3) + ind_w - 6, h - pad_y), (160, 70, 20), -1)
    y = pad_y
    for r in row_imgs:
        x = ind_w + pad_x + (inner_w - r.shape[1]) // 2
        mask = r.astype(np.float32)[..., None] / 255.0
        roi = plate[y: y + r.shape[0], x: x + r.shape[1]].astype(np.float32)
        plate[y: y + r.shape[0], x: x + r.shape[1]] = (roi * (1 - mask) + np.array(fg) * mask).astype(np.uint8)
        y += r.shape[0] + gap
    if rng.random() < 0.8:  # border
        t = rng.randint(3, 9)
        cv2.rectangle(plate, (t // 2, t // 2), (w - t // 2 - 1, h - t // 2 - 1), fg, t)
    return plate


def camera(plate: np.ndarray, rng: random.Random) -> np.ndarray:
    """Place the plate on a bumper-like background, warp it like a camera would and crop it the
    way the plate detector does (a few per cent of margin, sometimes a little cut off)."""
    h, w = plate.shape[:2]
    margin = int(0.6 * h)
    canvas = np.zeros((h + 2 * margin, w + 2 * margin, 3), np.uint8)
    base = rng.randint(10, 200)
    canvas[:] = (base + rng.randint(-10, 10), base + rng.randint(-10, 10), base + rng.randint(-10, 10))
    canvas = cv2.add(canvas, np.random.randint(0, 25, canvas.shape, dtype=np.uint8))
    if rng.random() < 0.5:  # grille stripes
        for yy in range(0, canvas.shape[0], rng.randint(8, 25)):
            cv2.line(canvas, (0, yy), (canvas.shape[1], yy), (base // 2,) * 3, rng.randint(2, 6))
    canvas[margin: margin + h, margin: margin + w] = plate
    # perspective
    src = np.float32([[margin, margin], [margin + w, margin], [margin + w, margin + h], [margin, margin + h]])
    j = lambda s: rng.uniform(-s, s)  # noqa: E731
    sx, sy = 0.06 * w, 0.12 * h
    rot = rng.uniform(-7, 7)
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    cx, cy = margin + w / 2, margin + h / 2
    dst = []
    for x, y in src:
        x2, y2 = x + j(sx), y + j(sy)
        dst.append([cx + (x2 - cx) * c - (y2 - cy) * s, cy + (x2 - cx) * s + (y2 - cy) * c])
    dst = np.float32(dst)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(canvas, M, (canvas.shape[1], canvas.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    x1, y1 = dst[:, 0].min(), dst[:, 1].min()
    x2, y2 = dst[:, 0].max(), dst[:, 1].max()
    bw, bh = x2 - x1, y2 - y1
    # detector-like box jitter, then the pipeline's 4 % / 8 % padding
    x1 += j(0.025 * bw); x2 += j(0.025 * bw); y1 += j(0.05 * bh); y2 += j(0.05 * bh)
    x1 -= 0.04 * bw; x2 += 0.04 * bw; y1 -= 0.08 * bh; y2 += 0.08 * bh
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(warped.shape[1], int(x2)), min(warped.shape[0], int(y2))
    out = warped[y1:y2, x1:x2]
    # light, colour cast, shadow
    out = out.astype(np.float32)
    out = out * rng.uniform(0.45, 1.25) + rng.uniform(-35, 35)
    out *= np.array([rng.uniform(0.85, 1.15) for _ in range(3)])
    if rng.random() < 0.3:
        xs = rng.randint(0, out.shape[1])
        out[:, xs:] *= rng.uniform(0.5, 0.85)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # resolution: the plate seen 45-200 px wide
    tw = rng.choice([rng.randint(45, 90), rng.randint(60, 140), rng.randint(90, 220)])
    th = max(8, int(out.shape[0] * tw / out.shape[1]))
    out = cv2.resize(out, (tw, th), interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        if rng.random() < 0.5:
            out = cv2.GaussianBlur(out, (k, k), 0)
        else:  # horizontal motion blur
            ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1 / k
            out = cv2.filter2D(out, -1, ker)
    if rng.random() < 0.5:
        noise = np.random.normal(0, rng.uniform(2, 10), out.shape)
        out = np.clip(out + noise, 0, 255).astype(np.uint8)
    q = rng.randint(25, 90)
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return out


def sample(rng: random.Random) -> tuple[np.ndarray, str]:
    text = random_plate(rng)
    return camera(render(text, rng), rng), text


if __name__ == "__main__":
    import sys

    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    tiles = []
    for _ in range(40):
        img, text = sample(rng)
        t = cv2.resize(img, (256, 128))
        cv2.putText(t, text, (3, 14), 0, 0.45, (0, 0, 255), 1)
        tiles.append(t)
    sheet = np.vstack([np.hstack(tiles[i: i + 5]) for i in range(0, 40, 5)])
    cv2.imwrite(sys.argv[1], sheet)
