"""Make the installer's pictures from the logos in vision_ai/static/.

Writes, into the folder given (default: the current folder):
  vision_ai.ico   app and shortcut icon (VISION AI badge, 16-256 px)
  welcome.bmp     164x314 picture on the wizard's first and last page
  header.bmp      150x57 picture at the top of the other wizard pages
"""

import sys
from pathlib import Path

from PIL import Image

STATIC = Path(__file__).resolve().parent.parent / "vision_ai" / "static"
WHITE = (255, 255, 255, 255)


def logo(name: str) -> Image.Image:
    return Image.open(STATIC / name).convert("RGBA")


def fit(img: Image.Image, width: int, height: int) -> Image.Image:
    """Scale to fit inside width x height, keeping proportions."""
    k = min(width / img.width, height / img.height)
    return img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS)


def paste_center(canvas: Image.Image, img: Image.Image, top: int) -> None:
    canvas.alpha_composite(img, ((canvas.width - img.width) // 2, top))


def icon(out: Path) -> None:
    badge = logo("vision-ai-logo.png")
    sizes = [16, 24, 32, 48, 64, 128, 256]
    frames = [fit(badge, n, n) for n in sizes]
    frames[-1].save(out, sizes=[(n, n) for n in sizes], append_images=frames[:-1])


def welcome(out: Path) -> None:
    canvas = Image.new("RGBA", (164, 314), WHITE)
    paste_center(canvas, fit(logo("vision-ai-logo.png"), 140, 140), 34)
    paste_center(canvas, fit(logo("srm-logo.png"), 148, 80), 210)
    canvas.convert("RGB").save(out, "BMP")


def header(out: Path) -> None:
    canvas = Image.new("RGBA", (150, 57), WHITE)
    badge = fit(logo("vision-ai-logo.png"), 51, 51)
    crest = fit(logo("srm-crest.png"), 47, 47)
    canvas.alpha_composite(badge, (150 - badge.width - 6, 3))
    canvas.alpha_composite(crest, (150 - badge.width - crest.width - 14, 5))
    canvas.convert("RGB").save(out, "BMP")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path()
    folder.mkdir(parents=True, exist_ok=True)
    icon(folder / "vision_ai.ico")
    welcome(folder / "welcome.bmp")
    header(folder / "header.bmp")
    print(folder)
