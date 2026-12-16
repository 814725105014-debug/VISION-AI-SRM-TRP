"""Generate synthetic test media for VISION AI Phase 2 (no real campus evidence).

Produces, under cloud/synthetic/:
  - full-frame.png, vehicle-crop.png, plate-crop.png  (tiny rendered placeholders)
  - event-video.mp4, continuous-sample.mp4            (minimal valid MP4 containers, no audio)
  - manifest.json                                      (sha256 + size of every file)

Pure standard library (no OpenCV/ffmpeg needed). Every pixel is generated, not photographed.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "synthetic"


def png_bytes(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Minimal RGB PNG with a deterministic checker pattern."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    rows = []
    for y in range(height):
        row = bytearray(b"\x00")
        for x in range(width):
            shade = 12 if (x // 8 + y // 8) % 2 == 0 else 0
            row += bytes(((rgb[0] + shade) % 256, (rgb[1] + shade) % 256, (rgb[2] + shade) % 256))
        rows.append(bytes(row))
    raw = b"".join(rows)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _box(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data) + 8) + tag + data


def minimal_mp4(width: int = 64, height: int = 48, frames: int = 2, fps: int = 2, hue: int = 0) -> bytes:
    """A tiny, structurally valid MP4 (ISO BMFF) container with an empty video track.

    For upload-path / type-validation tests only; it has no coded samples.
    """
    timescale = fps
    duration = frames
    ftyp = _box(b"ftyp", b"isom" + struct.pack(">I", 512) + b"isomiso2mp41")
    mvhd_body = (
        b"\x00\x00\x00\x00"
        + struct.pack(">II", 0, 0)
        + struct.pack(">II", timescale, duration)
        + struct.pack(">I", 0x00010000)
        + struct.pack(">H", 0x0100)
        + b"\x00" * 10
        + struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
        + b"\x00" * 24
        + struct.pack(">I", 2)
    )
    mvhd = _box(b"mvhd", mvhd_body)
    tkhd = _box(
        b"tkhd",
        b"\x00\x00\x00\x07" + struct.pack(">IIIII", 0, 0, 1, 0, duration)
        + b"\x00" * 8
        + struct.pack(">hhhH", 0, 0, 0x0100, 0)
        + struct.pack(">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
        + struct.pack(">II", width << 16, height << 16),
    )
    mdhd = _box(b"mdhd", b"\x00\x00\x00\x00" + struct.pack(">IIIIHH", 0, 0, timescale, duration, 0x55C4, 0))
    hdlr = _box(b"hdlr", b"\x00\x00\x00\x00" + struct.pack(">I", 0) + b"vide" + b"\x00" * 12 + b"Synthetic\x00")
    vmhd = _box(b"vmhd", b"\x00\x00\x00\x01" + b"\x00" * 8)
    dref = _box(b"dref", b"\x00\x00\x00\x00" + struct.pack(">I", 1) + _box(b"url ", b"\x00\x00\x00\x01"))
    dinf = _box(b"dinf", dref)
    stsd = _box(b"stsd", b"\x00\x00\x00\x00" + struct.pack(">I", 0))
    stts = _box(b"stts", b"\x00\x00\x00\x00" + struct.pack(">I", 0))
    stsc = _box(b"stsc", b"\x00\x00\x00\x00" + struct.pack(">I", 0))
    stsz = _box(b"stsz", b"\x00\x00\x00\x00" + struct.pack(">II", 0, 0))
    stco = _box(b"stco", b"\x00\x00\x00\x00" + struct.pack(">I", 0))
    stbl = _box(b"stbl", stsd + stts + stsc + stsz + stco)
    minf = _box(b"minf", vmhd + dinf + stbl)
    mdia = _box(b"mdia", mdhd + hdlr + minf)
    trak = _box(b"trak", tkhd + mdia)
    moov = _box(b"moov", mvhd + trak)
    mdat = _box(b"mdat", bytes(((hue + i) % 256) for i in range(64)))
    return ftyp + moov + mdat


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {
        "full-frame.png": png_bytes(96, 72, (24, 48, 96)),
        "vehicle-crop.png": png_bytes(48, 36, (96, 64, 24)),
        "plate-crop.png": png_bytes(64, 20, (220, 220, 200)),
        "event-video.mp4": minimal_mp4(64, 48, frames=2, fps=2, hue=1),
        "continuous-sample.mp4": minimal_mp4(64, 48, frames=4, fps=2, hue=7),
    }
    manifest = {}
    for name, data in files.items():
        (OUT / name).write_bytes(data)
        manifest[name] = {"bytes": len(data), "sha256": sha256(data)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name, meta in manifest.items():
        print(f"{name:24} {meta['bytes']:8} bytes  sha256={meta['sha256'][:16]}...")
    print(f"\nWrote {len(files)} synthetic files to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
