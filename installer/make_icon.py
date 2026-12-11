"""Draw the VISION AI icon (a small number plate with a V) as a multi-size Windows .ico."""

import sys

from PIL import Image, ImageDraw

NAVY, BLUE, WHITE = (14, 26, 43, 255), (27, 75, 155, 255), (255, 255, 255, 255)


def draw(size: int) -> Image.Image:
    s = size / 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((8 * s, 44 * s, 248 * s, 212 * s), radius=26 * s, fill=WHITE,
                        outline=NAVY, width=max(2, round(14 * s)))
    d.rounded_rectangle((22 * s, 58 * s, 76 * s, 198 * s), radius=10 * s, fill=BLUE)
    d.polygon([(100 * s, 76 * s), (132 * s, 76 * s), (164 * s, 158 * s), (196 * s, 76 * s),
               (228 * s, 76 * s), (180 * s, 188 * s), (148 * s, 188 * s)], fill=NAVY)
    return img


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "vision_ai.ico"
    sizes = [16, 24, 32, 48, 64, 128, 256]
    draw(256).save(out, sizes=[(n, n) for n in sizes],
                   append_images=[draw(n) for n in sizes[:-1]])
    print(out)
