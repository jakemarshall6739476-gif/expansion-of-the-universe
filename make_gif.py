"""Draws images/expansion.gif for the README, using the same sums as the app.

Run it with:  py make_gif.py
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from expansion import size_over_time

SIDE, GAP, TOP, BOTTOM, SHARP = 360, 20, 50, 62, 2
FRAMES = 90
UNIVERSES = [("With dark energy", 0.35, "#00a888"), ("Matter only", 1.0, "#e76624")]
TRIANGLE = np.array([[0, -0.27], [-0.25, 0.17], [0.25, 0.17]])


def font(size):
    return ImageFont.load_default(size * SHARP)


def draw_universe(size, colour, dashed, galaxies, radii):
    picture = Image.new("RGB", (SIDE * SHARP, SIDE * SHARP), "#050507")
    pen = ImageDraw.Draw(picture)
    unit = middle = SIDE * SHARP / 2
    for (x, y), r in zip(galaxies * size * unit + middle, radii * SHARP):
        pen.ellipse([x - r, y - r, x + r, y + r], fill="#e4e4f2")
    corners = TRIANGLE * size * unit + middle
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        pieces = max(1, int(np.hypot(*(b - a)) / (12 * SHARP))) if dashed else 1
        for i in range(pieces):
            start, end = i / pieces, (i + (0.6 if dashed else 1)) / pieces
            pen.line([*(a + (b - a) * start), *(a + (b - a) * end)], fill=colour, width=2 * SHARP)
    for x, y in corners:
        r = 5 * SHARP
        pen.ellipse([x - r, y - r, x + r, y + r], fill=colour)
    return picture


def main():
    random = np.random.default_rng(7)
    runs = [size_over_time(73, Om, steps=FRAMES) for _, Om, _ in UNIVERSES]
    reach = 1.05 / min(size[0] for _, size, _ in runs)
    count = int(60 * reach**2)
    galaxies, radii = random.uniform(-reach, reach, (count, 2)), random.uniform(0.7, 2.0, count)

    width, height = SIDE * 2 + GAP * 3, TOP + SIDE + BOTTOM
    frames = []
    for n in range(FRAMES):
        page = Image.new("RGB", (width * SHARP, height * SHARP), "#0b0b0b")
        pen = ImageDraw.Draw(page)
        for i, (name, _, colour) in enumerate(UNIVERSES):
            when, size, _ = runs[i]
            left = (GAP + i * (SIDE + GAP)) * SHARP
            pen.text((left, 16 * SHARP), name, font=font(17), fill="#efefef")
            pen.text((left + SIDE * SHARP, 16 * SHARP), f"{size[n]:.2f}x today", font=font(17), fill="#9c9c9c", anchor="ra")
            page.paste(draw_universe(size[n], colour, i == 1, galaxies, radii), (left, TOP * SHARP))
        years = when[n]
        clock = "Today" if abs(years) < 0.13 else f"{abs(years):.1f} billion years {'ago' if years < 0 else 'from now'}"
        pen.text((width * SHARP / 2, (TOP + SIDE + 20) * SHARP), clock, font=font(19), fill="#efefef", anchor="ma")
        frames.append(page.resize((width, height), Image.LANCZOS).quantize(48, dither=Image.Dither.NONE))
    frames[0].save("images/expansion.gif", save_all=True, append_images=frames[1:],
                   duration=[90] * (FRAMES - 1) + [1500], loop=0, optimize=True)


if __name__ == "__main__":
    main()
