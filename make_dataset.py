"""Make a tiny synthetic training set: one made-up emblem the base model has never seen.

If the LoRA learns it, "hcxmark emblem" will draw this exact emblem after training;
without the LoRA the model just invents a random emblem. That makes success easy to see.

Usage: python make_dataset.py OUT_DIR [COUNT]
"""
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SIZE = 512
SS = 2  # draw at 2x, then downsample for smooth edges

TEAL = (31, 181, 168)
ORANGE = (242, 107, 29)
INK = (24, 24, 28)
WHITE = (250, 250, 245)

BACKGROUNDS = [
    ((236, 230, 214), (205, 196, 172)),  # paper
    ((52, 58, 72), (28, 31, 40)),        # slate
    ((140, 110, 82), (96, 72, 52)),      # leather
    ((198, 208, 214), (150, 164, 174)),  # concrete
    ((70, 92, 62), (40, 56, 36)),        # canvas green
    ((228, 196, 120), (186, 148, 74)),   # savannah gold
]


def background(rng):
    top, bottom = rng.choice(BACKGROUNDS)
    img = Image.new("RGB", (SIZE * SS, SIZE * SS))
    d = ImageDraw.Draw(img)
    h = SIZE * SS
    for y in range(h):
        t = y / (h - 1)
        d.line([(0, y), (h, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    # light texture so it isn't a flat studio backdrop
    for _ in range(rng.randint(150, 400)):
        x, y = rng.randrange(h), rng.randrange(h)
        r = rng.randint(1, 4)
        shade = rng.randint(-18, 18)
        base = img.getpixel((x, y))
        d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(max(0, min(255, c + shade)) for c in base))
    return img


def hexagon(cx, cy, r, rot):
    return [(cx + r * math.cos(rot + k * math.pi / 3), cy + r * math.sin(rot + k * math.pi / 3)) for k in range(6)]


def emblem(img, rng):
    d = ImageDraw.Draw(img)
    full = SIZE * SS
    r = rng.uniform(0.18, 0.34) * full
    cx = rng.uniform(r * 1.15, full - r * 1.15)
    cy = rng.uniform(r * 1.15, full - r * 1.15)
    rot = math.radians(rng.uniform(-12, 12))

    # drop shadow
    shadow = Image.new("L", img.size, 0)
    ImageDraw.Draw(shadow).polygon(hexagon(cx + r * 0.06, cy + r * 0.08, r * 1.04, rot), fill=110)
    shadow = shadow.filter(ImageFilter.GaussianBlur(r * 0.08))
    img.paste((0, 0, 0), mask=shadow)

    # outer ink hexagon, teal ring, ink inner edge, light field
    d.polygon(hexagon(cx, cy, r * 1.04, rot), fill=INK)
    d.polygon(hexagon(cx, cy, r * 0.98, rot), fill=TEAL)
    d.polygon(hexagon(cx, cy, r * 0.72, rot), fill=INK)
    d.polygon(hexagon(cx, cy, r * 0.68, rot), fill=WHITE)

    # orange core with ink outline
    cr = r * 0.30
    d.ellipse([cx - cr - r * 0.03, cy - cr - r * 0.03, cx + cr + r * 0.03, cy + cr + r * 0.03], fill=INK)
    d.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], fill=ORANGE)

    # three teal dots in a triangle around the core
    for k in range(3):
        a = rot - math.pi / 2 + k * 2 * math.pi / 3
        dx, dy = cx + math.cos(a) * r * 0.50, cy + math.sin(a) * r * 0.50
        dr = r * 0.075
        d.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=TEAL)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    for i in range(count):
        img = background(rng)
        emblem(img, rng)
        img = img.resize((SIZE, SIZE), Image.LANCZOS)
        img.save(out / f"hcxmark_{i:02d}.png")
    print(f"wrote {count} images to {out}/")


if __name__ == "__main__":
    main()
