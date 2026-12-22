"""Twenty simple objects, white on black, drawn from code at any size.

Each object is a function that draws in its own box: x and y run from -1 to 1, y points down.
All objects are mirror-symmetric, so a drawing itself never hints at left or right.
To put several objects in one picture, draw each one alone and combine them with np.maximum.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

# Every picture is drawn on a canvas at least this wide and then averaged down.
# Sizes that divide it (32, 64, 128, 256, ...) are therefore made from the same canvas.
CANVAS = 1024


class Pen:
    """Draws in object coordinates. ink=0 cuts a hole."""

    def __init__(self, canvas, centre_x, centre_y, half):
        self.draw = ImageDraw.Draw(canvas)
        self.centre_x, self.centre_y, self.half = centre_x, centre_y, half

    def _pixel(self, x, y):
        return self.centre_x + x * self.half, self.centre_y + y * self.half

    def _around(self, x, y, r):
        return [self._pixel(x - r, y - r), self._pixel(x + r, y + r)]

    def polygon(self, *points, ink=255):
        self.draw.polygon([self._pixel(x, y) for x, y in points], fill=ink)

    def box(self, x0, y0, x1, y1, ink=255):
        self.draw.rectangle([self._pixel(x0, y0), self._pixel(x1, y1)], fill=ink)

    def disc(self, x, y, r, ink=255):
        self.draw.ellipse(self._around(x, y, r), fill=ink)

    def upper_half_disc(self, x, y, r, ink=255):
        self.draw.pieslice(self._around(x, y, r), 180, 360, fill=ink)

    def lower_half_disc(self, x, y, r, ink=255):
        self.draw.pieslice(self._around(x, y, r), 0, 180, fill=ink)


def _star(pen):
    points = []
    for i in range(10):
        r = 1.04 if i % 2 == 0 else 0.46
        angle = math.pi * i / 5
        points.append((r * math.sin(angle), 0.1 - r * math.cos(angle)))
    pen.polygon(*points)


def _ball(pen):
    pen.disc(0, 0, 0.9)


def _ring(pen):
    pen.disc(0, 0, 0.95)
    pen.disc(0, 0, 0.55, ink=0)


def _heart(pen):
    points = []
    for i in range(200):
        t = 2 * math.pi * i / 200
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        points.append((x / 16.5, -(y + 2.5) / 16.5))
    pen.polygon(*points)


def _house(pen):
    pen.polygon((-1, -0.1), (0, -0.95), (1, -0.1))
    pen.box(-0.75, -0.1, 0.75, 0.95)
    pen.box(-0.22, 0.3, 0.22, 0.96, ink=0)


def _tree(pen):
    pen.polygon((0, -1), (-0.55, -0.45), (0.55, -0.45))
    pen.polygon((0, -0.6), (-0.75, 0.05), (0.75, 0.05))
    pen.polygon((0, -0.15), (-0.95, 0.55), (0.95, 0.55))
    pen.box(-0.15, 0.55, 0.15, 1)


def _cross(pen):
    pen.box(-0.95, -0.28, 0.95, 0.28)
    pen.box(-0.28, -0.95, 0.28, 0.95)


def _mushroom(pen):
    pen.upper_half_disc(0, 0.1, 0.98)
    pen.box(-0.32, 0.1, 0.32, 0.9)


def _umbrella(pen):
    pen.upper_half_disc(0, 0, 0.99)
    for x in (-0.66, 0, 0.66):
        pen.disc(x, 0.05, 0.33, ink=0)
    pen.box(-0.07, -0.4, 0.07, 0.85)
    pen.disc(0, 0.85, 0.14)


def _bell(pen):
    pen.disc(0, -0.85, 0.14)
    pen.upper_half_disc(0, -0.1, 0.68)
    pen.polygon((-0.68, -0.12), (0.68, -0.12), (0.8, 0.5), (-0.8, 0.5))
    pen.box(-0.95, 0.5, 0.95, 0.66)
    pen.disc(0, 0.8, 0.19)


def _crown(pen):
    pen.polygon((-0.95, 0.7), (-0.95, -0.55), (-0.48, 0.05), (0, -0.75),
                (0.48, 0.05), (0.95, -0.55), (0.95, 0.7))


def _ladder(pen):
    pen.box(-0.65, -1, -0.43, 1)
    pen.box(0.43, -1, 0.65, 1)
    for y in (-0.7, -0.23, 0.23, 0.7):
        pen.box(-0.5, y - 0.09, 0.5, y + 0.09)


def _cloud(pen):
    pen.disc(-0.55, 0.2, 0.42)
    pen.disc(0.55, 0.2, 0.42)
    pen.disc(0, -0.08, 0.55)
    pen.box(-0.55, 0.2, 0.55, 0.62)


def _hourglass(pen):
    pen.box(-0.85, -0.95, 0.85, -0.75)
    pen.box(-0.85, 0.75, 0.85, 0.95)
    pen.polygon((-0.65, -0.75), (0.65, -0.75), (0.08, 0), (-0.08, 0))
    pen.polygon((-0.65, 0.75), (0.65, 0.75), (0.08, 0), (-0.08, 0))


def _anchor(pen):
    pen.lower_half_disc(0, 0.12, 0.85)
    pen.lower_half_disc(0, 0.1, 0.58, ink=0)
    for side in (-1, 1):
        pen.polygon((side, 0.25), (side * 0.72, -0.15), (side * 0.42, 0.25))
    pen.disc(0, -0.72, 0.26)
    pen.disc(0, -0.72, 0.11, ink=0)
    pen.box(-0.11, -0.5, 0.11, 0.9)
    pen.box(-0.45, -0.38, 0.45, -0.18)


def _boat(pen):
    pen.polygon((-1, 0.4), (1, 0.4), (0.6, 0.9), (-0.6, 0.9))
    pen.box(-0.06, -0.9, 0.06, 0.4)
    for side in (-1, 1):
        pen.polygon((side * 0.16, -0.8), (side * 0.16, 0.24), (side * 0.8, 0.24))


def _hammer(pen):
    pen.box(-0.85, -0.9, 0.85, -0.3)
    pen.box(-0.14, -0.3, 0.14, 0.9)


def _lamp(pen):
    pen.polygon((-0.4, -0.9), (0.4, -0.9), (0.8, 0.1), (-0.8, 0.1))
    pen.box(-0.09, 0.1, 0.09, 0.72)
    pen.box(-0.5, 0.7, 0.5, 0.9)


def _cat(pen):
    pen.disc(0, 0.15, 0.78)
    for side in (-1, 1):
        pen.polygon((side * 0.76, -0.93), (side * 0.76, 0.1), (side * 0.12, -0.55))
        pen.disc(side * 0.32, 0.05, 0.15, ink=0)
    pen.polygon((-0.16, 0.38), (0.16, 0.38), (0, 0.58), ink=0)


def _snowman(pen):
    pen.disc(0, 0.48, 0.5)
    pen.disc(0, -0.22, 0.36)
    pen.disc(0, -0.72, 0.26)


DRAWERS = {
    "star": _star, "ball": _ball, "ring": _ring, "heart": _heart, "house": _house,
    "tree": _tree, "cross": _cross, "mushroom": _mushroom, "umbrella": _umbrella, "bell": _bell,
    "crown": _crown, "ladder": _ladder, "cloud": _cloud, "hourglass": _hourglass, "anchor": _anchor,
    "boat": _boat, "hammer": _hammer, "lamp": _lamp, "cat": _cat, "snowman": _snowman,
}
OBJECTS = list(DRAWERS)  # an object id is a position in this list


def draw_object(name, size, centre_x=0.5, centre_y=0.5, width=0.9):
    """One object as a (size, size) uint8 picture.

    centre_x, centre_y and width are fractions of the picture, so the same numbers
    give the same scene at every size. y points down.
    """
    scale = max(2, math.ceil(CANVAS / size))
    side = size * scale
    canvas = Image.new("L", (side, side), 0)
    # Pillow counts pixel centres, so the middle of the canvas is at side / 2 - 0.5.
    DRAWERS[name](Pen(canvas, centre_x * side - 0.5, centre_y * side - 0.5, width / 2 * side))
    return np.asarray(canvas.reduce(scale))


def contact_sheet(size, columns=5):
    """All objects, each filling its own size x size tile, in the order of OBJECTS."""
    tiles = [draw_object(name, size) for name in OBJECTS]
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    return np.vstack(rows)
