#!/usr/bin/env python3
"""
bouquet2.py - a hand-tied ASCII bouquet: pale ranunculus, peach roses, purple lisianthus,
waxflower sprigs and silvery dusty miller leaves, drawn entirely by code.

Needs bouquet.py in the same folder (it reuses its flowers and ASCII renderer).

  python bouquet2.py                    # animate in the terminal (Ctrl+C to stop)
  python bouquet2.py --cols 160         # more characters = more detail
  python bouquet2.py --save art.png     # save the finished bouquet as ASCII art
  python bouquet2.py --raw painting.png # save the painting before it becomes ASCII
"""
import argparse
import math
import os
import sys
import time

import numpy as np
from PIL import Image

from bouquet import (W, H, TAU, box, coverage, blend, light, polar,
                     rose, peony, daisy, dot, stem, leaf, Renderer, ease)


def lisianthus(img, cx, cy, size, color, rot=0.0, tilt=0.85):
    """Ruffled, cupped purple bloom with soft folds and a dark center."""
    b = box(cx, cy, size * 1.1)
    if b is None:
        return
    sl, xs, ys = b
    r, th = polar(xs, ys, tilt)
    base = np.array(color, np.float32)
    lit = light(xs, ys, size)
    for k in range(4):                                   
        rk = size * (1 - k * 0.2)
        n = 5
        f = ((th - rot - k * 0.6) * n / TAU) % 1.0
        side = np.sin(math.pi * f)
        ruffle = 1 + 0.035 * np.sin(th * 11 + k * 2) + 0.02 * np.sin(th * 19 + k)
        edge = rk * (0.88 + 0.12 * side ** 0.35) * ruffle
        a = coverage(edge - r)
        rim = np.clip(r / np.maximum(edge, 1), 0, 1)
        folds = 0.9 + 0.1 * np.sin(th * 9 + r * 0.25)     # soft folds
        shade = (0.4 + 0.6 * rim ** 0.8) * (0.35 + 0.65 * side ** 0.7) * folds * (0.8 + 0.12 * k)
        col = base * (shade * lit)[..., None] + 40 * (rim ** 6)[..., None]
        blend(img, sl, a, np.clip(col, 0, 255))
    a = coverage(size * 0.16 - r)
    blend(img, sl, a, np.clip(base * 0.35, 0, 255))
    a = coverage(size * 0.07 - r)
    blend(img, sl, a, np.array([210, 220, 150], np.float32))


def ranunculus(img, cx, cy, size, color, rot=0.0, tilt=0.8):
    """Round, tightly packed cups of thin petals with a green button center."""
    peony(img, cx, cy, size, color, rot, tilt)
    b = box(cx, cy, size * 0.3)
    if b is None:
        return
    sl, xs, ys = b
    r, th = polar(xs, ys, tilt)
    for k, rr in enumerate((0.26, 0.2, 0.14)):           
        a = coverage(size * rr - r) * (1 - coverage(size * (rr - 0.04) - r))
        blend(img, sl, a * 0.7, np.clip(np.array(color, np.float32) * (0.7 + 0.1 * k), 0, 255))
    a = coverage(size * 0.08 - r)
    blend(img, sl, a, np.array([150, 190, 90], np.float32))


def waxflower(img, x0, y0, angle, length, color=(240, 160, 195), seed=0):
    """A thin twig with little clusters of tiny five-petal flowers and buds."""
    rng = np.random.default_rng(seed)
    x1, y1 = x0 + math.cos(angle) * length, y0 + math.sin(angle) * length
    stem(img, x0, y0, x1, y1, width=2.2, color=(120, 90, 70))
    for j in range(7):
        u = 0.45 + j * 0.09
        bx, by = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        side = 1 if j % 2 else -1
        a2 = angle + side * (0.6 + rng.random() * 0.4)
        tx, ty = bx + math.cos(a2) * 14, by + math.sin(a2) * 14
        stem(img, bx, by, tx, ty, width=1.5, color=(120, 90, 70))
        if rng.random() < 0.6:
            daisy(img, tx, ty, 6.5, color, rot=rng.random() * 6, tilt=0.9, petals=5, center=(150, 40, 70))
        else:
            dot(img, tx, ty, 3.2, tuple(min(255, c * 1.05) for c in color))   # bud
    daisy(img, x1, y1, 7.5, color, rot=1.0, tilt=0.9, petals=5, center=(150, 40, 70))


def dusty_miller(img, x, y, angle, length, width):
    """Silvery, soft, deeply lobed leaf."""
    rad = length + width
    b = box(x + math.cos(angle) * length / 2, y + math.sin(angle) * length / 2, rad / 2 + width)
    if b is None:
        return
    sl, xs, ys = b
    xs = xs + math.cos(angle) * length / 2
    ys = ys + math.sin(angle) * length / 2
    u = (xs * math.cos(angle) + ys * math.sin(angle)) / length
    v = -xs * math.sin(angle) + ys * math.cos(angle)
    uc = np.clip(u, 0, 1)
    lobes = 0.3 + 0.7 * np.abs(np.sin(uc * math.pi * 5.5)) ** 1.6      
    half = width / 2 * np.clip(np.sin(math.pi * uc), 0, 1) ** 0.6 * lobes * (1.1 - 0.4 * uc)
    a = coverage(half - np.abs(v)) * ((u > 0) & (u < 1))
    fuzz = 0.92 + 0.08 * np.sin(xs * 2.3) * np.sin(ys * 2.1)           
    shade = np.where(v > 0, 0.8, 1.0) * (0.85 + 0.2 * np.sin(math.pi * uc)) * fuzz
    vein = 1 - 0.2 * np.exp(-(v / 1.3) ** 2)
    col = np.array([175, 190, 185], np.float32) * (shade * vein)[..., None]
    blend(img, sl, a, np.clip(col, 0, 255))


def bud(img, x, y, angle, size, color):
    """Closed bud: green sepals wrapped around a hint of petal color."""
    leaf(img, x, y, angle, size, size * 0.7, color=color)
    leaf(img, x, y, angle - 0.25, size * 0.75, size * 0.35, color=(80, 150, 75))
    leaf(img, x, y, angle + 0.25, size * 0.75, size * 0.35, color=(80, 150, 75))


def twine(img, cx, cy):
    """A few wraps of twine where the stems are tied."""
    for k in range(4):
        y = cy - 12 + k * 8
        stem(img, cx - 26, y, cx + 26, y + 3, width=4.5, color=(190, 160, 120))



def satin(img, x, y, angle, length, width, color, inner=False):
    """A shiny ribbon shape (bow loop or tail) with a satin highlight."""
    b = box(x + math.cos(angle) * length / 2, y + math.sin(angle) * length / 2, length / 2 + width)
    if b is None:
        return
    sl, xs, ys = b
    xs = xs + math.cos(angle) * length / 2
    ys = ys + math.sin(angle) * length / 2
    u = (xs * math.cos(angle) + ys * math.sin(angle)) / length
    v = -xs * math.sin(angle) + ys * math.cos(angle)
    uc = np.clip(u, 0, 1)
    half = width / 2 * np.clip(np.sin(math.pi * uc), 0, 1) ** 0.5 * (0.7 + 0.5 * uc)
    a = coverage(half - np.abs(v)) * ((u > 0) & (u < 1))
    across = v / np.maximum(half, 1)
    shade = 0.6 + 0.4 * np.cos(across * 1.4) + 0.15 * uc
    shine = 90 * np.exp(-((across + 0.3) / 0.18) ** 2) * np.sin(math.pi * uc)   
    if inner:
        shade = shade * 0.55; shine = shine * 0.2
    col = np.array(color, np.float32) * shade[..., None] + shine[..., None]
    blend(img, sl, a, np.clip(col, 0, 255))


BOW = (245, 120, 165)   


def pink_bow(img, cx, cy, t):
    wob = math.sin(t * 1.5) * 0.05
    satin(img, cx - 8, cy + 8, math.pi / 2 + 0.35 + wob, 150, 34, BOW)
    satin(img, cx + 8, cy + 8, math.pi / 2 - 0.3 - wob, 165, 34, BOW)
    stem(img, cx - 40, cy, cx + 40, cy + 2, width=28, color=BOW)
    for side in (-1, 1):
        ang = (math.pi if side < 0 else 0) + side * (-0.35) + side * wob
        satin(img, cx, cy, ang, 125, 80, BOW)
        satin(img, cx + math.cos(ang) * 28, cy + math.sin(ang) * 28, ang, 72, 34, BOW, inner=True)
    dot(img, cx, cy, 20, tuple(min(255, c * 1.1) for c in BOW))


TIE = (300, 610)
PEACH, PINK, CREAM, PURPLE, LILAC = (245, 180, 160), (240, 175, 185), (245, 225, 210), (150, 100, 215), (180, 140, 230)

FLOWERS = [
    ("rose",       140, 200, 56, (240, 228, 225), 0.3),   
    ("lisianthus", 225, 140, 56, LILAC, 0.35),
    ("rose",       300, 110, 60, PINK,  0.4),
    ("rose",       385, 135, 54, PEACH, 0.45),
    ("lisianthus", 460, 195, 60, LILAC, 0.5),
    ("rose",       230, 225, 58, PEACH, 0.6),
    ("lisianthus", 345, 220, 66, PURPLE, 0.7),
    ("ranunculus", 110, 300, 60, CREAM, 0.75),
    ("ranunculus", 185, 330, 78, PINK,  0.85),
    ("rose",       285, 305, 56, PINK,  0.9),
    ("rose",       440, 300, 62, PEACH, 0.95),
    ("ranunculus", 505, 300, 50, PINK,  1.0),
    ("rose",       370, 345, 56, PINK,  1.1),
    ("ranunculus", 285, 400, 76, CREAM, 1.2),
    ("lisianthus", 155, 425, 58, PURPLE, 1.3),
    ("lisianthus", 455, 400, 56, LILAC, 1.35),
    ("rose",       385, 450, 52, PEACH, 1.45),
    ("lisianthus", 230, 485, 56, PURPLE, 1.55),
    ("ranunculus", 330, 495, 54, PINK,  1.65),
    ("rose",        60, 270, 46, PEACH, 1.7),
    ("lisianthus", 545, 255, 48, PURPLE, 1.75),
    ("rose",       180,  70, 44, PEACH, 1.8),
    ("ranunculus", 400,  55, 46, CREAM, 1.85),
    ("lisianthus",  85, 400, 50, LILAC, 1.9),
    ("rose",       530, 400, 48, PINK,  1.95),
    ("rose",       110, 500, 44, PINK,  2.0),
    ("ranunculus", 480, 500, 48, CREAM, 2.05),
    ("rose",       300, 200, 50, PEACH, 2.1),
    ("lisianthus", 200, 400, 46, LILAC, 2.15),
]
FULLNESS = 1.08   
WAXFLOWER = [(230, 330, -2.5, 170), (360, 320, -0.7, 160), (200, 430, -2.9, 150),
             (420, 400, -0.2, 140), (300, 200, -1.6, 160), (250, 520, 2.7, 120), (150, 260, -2.2, 110),
             (470, 260, -0.5, 120), (100, 380, -2.8, 110), (500, 380, -0.1, 100), (360, 160, -1.2, 140), (230, 170, -2.0, 140)]
DUSTY = [(380, 380, -0.25, 170, 80), (380, 470, 0.25, 160, 70), (370, 250, -0.6, 140, 62),
         (330, 520, 0.9, 130, 56), (220, 280, -2.7, 120, 52), (300, 300, -1.3, 150, 60)]
GREEN = [(240, 430, -2.5, 150, 52), (330, 480, 0.3, 150, 52), (300, 500, 1.4, 130, 44),
         (230, 300, -2.0, 140, 46), (360, 260, -1.0, 140, 44), (300, 300, -1.55, 190, 50),
         (250, 520, 2.4, 120, 40), (210, 380, -2.9, 140, 46)]
BUDS = [(250, 60, -1.8, 28, (235, 230, 200)), (190, 120, -2.1, 26, (240, 200, 200)),
        (470, 240, -0.6, 24, (220, 210, 240)), (360, 70, -1.3, 24, (240, 210, 200)),
        (90, 220, -2.5, 24, (235, 230, 200)), (520, 230, -0.4, 22, (240, 200, 200)), (300, 50, -1.6, 26, (240, 215, 205))]


def paint(t):
    img = np.zeros((H, W, 3), np.float32)
    tx, ty = TIE
    g_all = ease(t / 1.2)
    for k in range(14):
        a = math.pi / 2 + (k - 6.5) * 0.045
        L = (190 + (k * 37) % 50) * g_all
        stem(img, tx + (k - 6.5) * 2.5, ty, tx + (k - 6.5) * 2.5 + math.cos(a) * L, ty + math.sin(a) * L,
             width=5, color=(70, 140, 70) if k % 3 else (120, 80, 60))
    rng = np.random.default_rng(3)
    g0 = ease((t - 0.1) / 1.4)
    if g0 > 0:
        for k in range(110):
            a = -math.pi * rng.random()                    
            rr = 60 + rng.random() * 260
            x, y = 300 + math.cos(a) * rr * 1.05, 320 + math.sin(a) * rr * 0.85 + 60
            ang = math.atan2(y - TIE[1], x - TIE[0]) + (rng.random() - 0.5) * 0.8
            col = (45 + rng.integers(0, 30), 110 + rng.integers(0, 40), 55 + rng.integers(0, 25))
            leaf(img, x, y, ang, (45 + rng.random() * 40) * g0, (18 + rng.random() * 14) * g0, color=col)
    for i, (x, y, a, L, w) in enumerate(GREEN):
        g = ease((t - 0.2 - i * 0.1) / 1.2)
        if g > 0:
            leaf(img, x, y, a + math.sin(t + i) * 0.03, L * g, w * g, color=(55, 125, 65))
    for i, (x, y, a, L, w) in enumerate(DUSTY):
        g = ease((t - 0.4 - i * 0.12) / 1.2)
        if g > 0:
            dusty_miller(img, x, y, a + math.sin(t * 0.9 + i) * 0.03, L * g, w * g)
    placed = []
    for i, (kind, x, y, size, color, delay) in enumerate(FLOWERS):
        g = ease((t - delay) / 1.4)
        if g <= 0:
            continue
        sway = math.sin(t * 1.2 + i * 1.3) * 4
        hx, hy = tx + (x - tx) * g + sway, ty + (y - ty) * g
        stem(img, tx + (x - tx) * 0.05, ty, hx, hy + size * 0.3 * g, width=5)
        placed.append((kind, hx, hy, size * g * FULLNESS, color, i))
    for i, (x, y, a, L, c) in enumerate(BUDS):
        g = ease((t - 1.0 - i * 0.2) / 1.2)
        if g > 0:
            stem(img, tx, ty, x, y + L * 0.5, width=3)
            bud(img, x, y + L * 0.5 * g, a, L * g, c)
    for i, (x, y, a, L) in enumerate(WAXFLOWER):
        g = ease((t - 1.6 - i * 0.15) / 1.3)
        if g > 0:
            waxflower(img, x, y, a + math.sin(t * 1.3 + i) * 0.04, L * g, seed=i)
    for kind, x, y, size, color, i in sorted(placed, key=lambda p: p[2]):
        if size < 2:
            continue
        rot = i * 1.3 + math.sin(t * 0.4 + i) * 0.1
        b = box(x + 3, y + 4, size * 1.12)
        if b is not None:
            sl, xs, ys = b
            sh = coverage(size * 1.1 - np.hypot(xs, ys / 0.85)) * 0.85
            blend(img, sl, sh, np.array([8, 10, 16], np.float32))
        {"rose": rose, "ranunculus": ranunculus, "lisianthus": lisianthus, "peony": peony}[kind](
            img, x, y, size, color, rot=rot)
    pink_bow(img, tx, ty, t)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="Hand-tied ASCII bouquet")
    ap.add_argument("--cols", type=int, default=0)
    ap.add_argument("--edges", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--save", metavar="PNG")
    ap.add_argument("--raw", metavar="PNG")
    a = ap.parse_args()

    if a.raw:
        Image.fromarray(paint(6.0)).save(a.raw)
        print(f"saved {a.raw}")
    if a.save:
        r = Renderer(a.cols or 140, a.edges)
        r.to_png(r.convert(paint(6.0)), a.save)
        print(f"saved {a.save}")
    if a.raw or a.save:
        return

    if os.name == "nt":
        os.system("")
    r = Renderer(a.cols, a.edges)
    sys.stdout.write("\x1b[?25l\x1b[2J")
    start = time.time()
    try:
        while True:
            t0 = time.time()
            r.draw(r.convert(paint(t0 - start)))
            time.sleep(max(0, 1 / a.fps - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(f"\x1b[0m\x1b[{r.rows + 1};1H\x1b[?25h\n")


if __name__ == "__main__":
    main()
