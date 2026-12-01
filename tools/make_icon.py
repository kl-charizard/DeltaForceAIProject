"""Generate the application icon (assets/app.ico + app.png)."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

BG_TOP = (13, 22, 30)
BG_BOTTOM = (8, 13, 18)
ACCENT = (45, 212, 191)
ACCENT_DARK = (20, 184, 166)
WARN = (245, 158, 11)


def make_icon(size: int = 512) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # Rounded dark plate with a subtle vertical gradient.
    radius = int(size * 0.22)
    plate = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    plate_draw = ImageDraw.Draw(plate)
    for y in range(size):
        blend = y / max(1, size - 1)
        colour = tuple(int(BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * blend) for i in range(3)) + (255,)
        plate_draw.line([(0, y), (size, y)], fill=colour)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    image.paste(plate, (0, 0), mask)

    # Crosshair.
    centre = size / 2
    ring = size * 0.30
    width = max(2, int(size * 0.022))
    draw.ellipse(
        [centre - ring, centre - ring, centre + ring, centre + ring],
        outline=ACCENT + (255,),
        width=width,
    )
    gap = size * 0.10
    arm = size * 0.40
    for start, end in (
        ((centre - arm, centre), (centre - gap, centre)),
        ((centre + gap, centre), (centre + arm, centre)),
        ((centre, centre - arm), (centre, centre - gap)),
        ((centre, centre + gap), (centre, centre + arm)),
    ):
        draw.line([start, end], fill=ACCENT + (255,), width=width)

    draw.ellipse(
        [centre - size * 0.035, centre - size * 0.035, centre + size * 0.035, centre + size * 0.035],
        fill=ACCENT + (255,),
    )

    # Target bracket in the corner to hint "detection".
    box = [size * 0.60, size * 0.16, size * 0.84, size * 0.40]
    draw.rectangle(box, outline=WARN + (255,), width=max(2, int(size * 0.018)))
    inner = [
        box[0] + size * 0.06,
        box[1] + size * 0.06,
        box[2] - size * 0.06,
        box[3] - size * 0.06,
    ]
    draw.rectangle(inner, outline=ACCENT_DARK + (170,), width=max(1, int(size * 0.010)))
    return image


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    big = make_icon(512)
    big.save(ASSETS / "app.png")
    sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    big.save(ASSETS / "app.ico", sizes=sizes)
    print(f"wrote {ASSETS / 'app.ico'} and app.png")


if __name__ == "__main__":
    main()
