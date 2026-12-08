#!/usr/bin/env python3
"""
bouquet.py - an animated ASCII bouquet with real-looking flowers, drawn entirely by code.

Every flower is painted pixel by pixel with petal shapes, layers, shading and
highlights (roses, peonies, daisies, lilies, hydrangeas), then turned into
colored ASCII with edge outlines, like the TikTok style.

  python bouquet.py                    # animate in the terminal (Ctrl+C to stop)
  python bouquet.py --cols 160         # more characters = more detail
  python bouquet.py --save art.png     # save one finished frame as a picture
  python bouquet.py --raw painting.png # save the painting before it becomes ASCII

Install:  pip install numpy pillow
"""
import argparse
import math
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 600, 820
RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
TAU = 2 * math.pi


# =============================================================================
# Painting helpers
# =============================================================================
def box(cx, cy, rad):
    """Square area around a point, clipped to the canvas, plus local x/y coordinates."""
    x0, x1 = max(0, int(cx - rad - 2)), min(W, int(cx + rad + 3))
    y0, y1 = max(0, int(cy - rad - 2)), min(H, int(cy + rad + 3))
    if x0 >= x1 or y0 >= y1:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    return (slice(y0, y1), slice(x0, x1)), xs - cx, ys - cy


def coverage(dist):
    """Soft edge: 1 inside, 0 outside, smooth across ~1.5px (anti-aliasing)."""
    return np.clip(dist / 1.5 + 0.5, 0.0, 1.0)


def blend(img, sl, alpha, color):
    """Paint `color` (HxWx3 or 3) onto img[sl] with per-pixel alpha."""
    a = alpha[..., None]
    img[sl] = img[sl] * (1 - a) + color * a


def light(xs, ys, size, strength=0.22):
    """Soft light from the upper left so every flower looks rounded."""
    return 1.0 + strength * np.clip((-xs * 0.7 - ys) / (size + 1e-6), -1.5, 1.5)


def polar(xs, ys, tilt):
    """Polar coordinates, squashing y so flowers look tilted toward the viewer."""
    yt = ys / tilt
    return np.hypot(xs, yt), np.arctan2(yt, xs)


# =============================================================================
# Flowers
# =============================================================================
def rose(img, cx, cy, size, color, rot=0.0, tilt=0.85):
    b = box(cx, cy, size)
    if b is None:
        return
    sl, xs, ys = b
    r, th = polar(xs, ys, tilt)
    base = np.array(color, np.float32)
    lit = light(xs, ys, size)
    layers = 6
    for k in range(layers):                         # outer petals -> inner petals
        rk = size * (1 - k / (layers + 0.8))
        n = 5 if k < 2 else (4 if k < 4 else 3)
        f = ((th - rot - k * 0.9) * n / TAU) % 1.0   # position across one petal, 0..1
        side = np.sin(math.pi * f)                   # 0 at the gap between petals
        edge = rk * (0.8 + 0.2 * side ** 0.6)        # rounded petal tips
        a = coverage(edge - r)
        rim = np.clip(r / np.maximum(edge, 1), 0, 1)
        shade = (0.38 + 0.55 * rim ** 1.4) * (0.3 + 0.7 * side ** 0.7) * (0.82 + 0.3 * k / layers)
        col = base * (shade * lit)[..., None] + 70 * (rim ** 8 * side)[..., None]   # bright curled rims
        blend(img, sl, a, np.clip(col, 0, 255))
    # tight spiral in the very center
    a = coverage(size * 0.24 - r)
    spiral = 0.5 + 0.35 * np.sin(th * 2 - r / size * 38 + rot * 3)
    blend(img, sl, a, np.clip(base * (spiral * 0.9 * lit)[..., None], 0, 255))


def peony(img, cx, cy, size, color, rot=0.0, tilt=0.85):
    """Full, ruffled, many-layered bloom (works for peonies and ranunculus)."""
    b = box(cx, cy, size * 1.05)
    if b is None:
        return
    sl, xs, ys = b
    r, th = polar(xs, ys, tilt)
    base = np.array(color, np.float32)
    lit = light(xs, ys, size)
    layers = 8
    for k in range(layers):
        rk = size * (1 - k / (layers + 0.5))
        n = 9 - k // 2
        f = ((th - rot * (1 if k % 2 else -1) - k * 0.55) * n / TAU) % 1.0
        side = np.sin(math.pi * f)
        ruffle = 1 + 0.05 * np.sin(th * (13 + k) + k)
        edge = rk * (0.86 + 0.14 * side ** 0.5) * ruffle
        a = coverage(edge - r)
        rim = np.clip(r / np.maximum(edge, 1), 0, 1)
        shade = (0.45 + 0.5 * rim) * (0.35 + 0.65 * side ** 0.8) * (0.75 + 0.4 * k / layers)
        col = base * (shade * lit)[..., None] + 45 * (rim ** 10)[..., None]
        blend(img, sl, a, np.clip(col, 0, 255))
    a = coverage(size * 0.1 - r)
    blend(img, sl, a, np.array([200, 200, 90], np.float32))


def daisy(img, cx, cy, size, color, rot=0.0, tilt=0.8, petals=16, center=(235, 175, 40)):
    b = box(cx, cy, size)
    if b is None:
        return
    sl, xs, ys = b
    r, th = polar(xs, ys, tilt)
    base = np.array(color, np.float32)
    lit = light(xs, ys, size)
    for layer, off in ((0, 0.5), (1, 0.0)):          # back row of petals, then front row
        f = ((th - rot) * petals / TAU + off) % 1.0
        w = np.abs(f - 0.5) * 2                       # 0 = middle of petal, 1 = edge
        edge = size * (0.97 - 0.06 * layer) * np.sqrt(np.clip(1 - (w / 0.86) ** 2, 0, 1))
        a = coverage(edge - r) * (r > size * 0.18)
        along = np.clip(r / size, 0, 1)
        shade = (0.55 + 0.45 * (1 - w)) * (0.7 + 0.3 * np.sin(math.pi * along)) * (0.85 + 0.15 * layer)
        vein = 1 - 0.18 * np.exp(-(w / 0.07) ** 2)
        blend(img, sl, a, np.clip(base * (shade * vein * lit)[..., None], 0, 255))
    # textured center disk
    a = coverage(size * 0.24 - r)
    dots = 0.65 + 0.35 * np.sin(xs * 1.1) * np.sin(ys * 1.1)
    dome = 0.6 + 0.4 * np.clip(1 - r / (size * 0.24), 0, 1)
    blend(img, sl, a, np.clip(np.array(center, np.float32) * (dots * dome * lit)[..., None], 0, 255))


def lily(img, cx, cy, size, color, rot=0.0, tilt=0.85):
    b = box(cx, cy, size)
    if b is None:
        return
    sl, xs, ys = b
    r, th = polar(xs, ys, tilt)
    base = np.array(color, np.float32)
    lit = light(xs, ys, size)
    for layer, off in ((0, 0.5), (1, 0.0)):          # 3 back petals, 3 front petals
        f = ((th - rot) * 3 / TAU + off) % 1.0
        w = np.abs(f - 0.5) * 2
        edge = size * (1 - 0.08 * layer) * np.clip(1 - w, 0, 1) ** 0.55 * (1 - 0.25 * w)   # pointed tips
        a = coverage(edge - r)
        along = np.clip(r / size, 0, 1)
        shade = (0.5 + 0.5 * (1 - w) ** 0.7) * (0.85 + 0.15 * layer)
        throat = 1 - 0.45 * np.exp(-(along / 0.25) ** 2)          # darker deep inside
        spots = 1 - 0.5 * ((np.sin(xs * 0.9 + 1) * np.sin(ys * 0.9) > 0.92) & (along < 0.55) & (along > 0.15))
        col = base * (shade * throat * spots * lit)[..., None] + 50 * ((1 - w) ** 6 * along)[..., None]
        blend(img, sl, a, np.clip(col, 0, 255))
    # stamens
    for k in range(6):
        ang = rot + k * TAU / 6 + 0.3
        for j in range(8):
            u = j / 8 * 0.5
            px, py = cx + math.cos(ang) * size * u, cy + math.sin(ang) * size * u * tilt
            dot(img, px, py, 1.6, (170, 200, 90))
        dot(img, cx + math.cos(ang) * size * 0.52, cy + math.sin(ang) * size * 0.52 * tilt, 3.2, (160, 70, 30))


def hydrangea(img, cx, cy, size, color, rot=0.0, tilt=0.9):
    """A dome of many tiny four-petal florets."""
    rng = np.random.default_rng(int(cx * 7 + cy))
    n = 38
    c2 = np.array(color, np.float32) * 0.6 + np.array([235, 190, 235], np.float32) * 0.4
    pts = []
    for i in range(n):
        rr = size * 0.85 * math.sqrt((i + 0.5) / n)
        a = i * 2.39996 + rot * 0.3
        pts.append((rr, cx + rr * math.cos(a), cy + rr * math.sin(a) * tilt, i))
    for rr, px, py, i in sorted(pts, key=lambda p: -p[0]):     # outer first so the middle sits on top
        mixc = tuple(np.array(color, np.float32) + (c2 - np.array(color, np.float32)) * ((math.sin(i * 1.7) + 1) / 2))
        fsize = size * 0.24 * (1.05 - 0.25 * rr / size)
        daisy(img, px, py, fsize, mixc, rot=i * 0.7 + rot, tilt=0.9, petals=4, center=(240, 240, 230))


def dot(img, x, y, rad, color):
    b = box(x, y, rad)
    if b is None:
        return
    sl, xs, ys = b
    a = coverage(rad - np.hypot(xs, ys))
    shade = 0.75 + 0.35 * np.clip((-xs - ys) / (rad + 1e-6), -1, 1)
    blend(img, sl, a, np.clip(np.array(color, np.float32) * shade[..., None], 0, 255))


def stem(img, x0, y0, x1, y1, width=5, color=(55, 140, 60)):
    """A rounded, shaded stem from (x0,y0) to (x1,y1)."""
    xa, xb = max(0, int(min(x0, x1) - width - 2)), min(W, int(max(x0, x1) + width + 3))
    ya, yb = max(0, int(min(y0, y1) - width - 2)), min(H, int(max(y0, y1) + width + 3))
    if xa >= xb or ya >= yb:
        return
    ys, xs = np.mgrid[ya:yb, xa:xb].astype(np.float32)
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy + 1e-6
    t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / L2, 0, 1)
    px, py = x0 + t * dx - xs, y0 + t * dy - ys
    d = np.hypot(px, py)
    a = coverage(width / 2 - d)
    side = np.clip(px / (width / 2), -1, 1)                       # round shading across the stem
    shade = 0.6 + 0.45 * np.sqrt(np.clip(1 - side ** 2, 0, 1)) + 0.15 * side
    blend(img, (slice(ya, yb), slice(xa, xb)), a, np.clip(np.array(color, np.float32) * shade[..., None], 0, 255))


def leaf(img, x, y, angle, length, width, color=(60, 155, 70)):
    """A pointed leaf with a center vein and one lighter side."""
    rad = length + 2
    b = box(x + math.cos(angle) * length / 2, y + math.sin(angle) * length / 2, rad / 2 + width)
    if b is None:
        return
    sl, xs, ys = b
    xs = xs + math.cos(angle) * length / 2
    ys = ys + math.sin(angle) * length / 2
    u = (xs * math.cos(angle) + ys * math.sin(angle)) / length          # along the leaf
    v = -xs * math.sin(angle) + ys * math.cos(angle)                   # across the leaf
    half = width / 2 * np.clip(np.sin(math.pi * np.clip(u, 0, 1)), 0, 1) ** 0.8 * (1.15 - 0.3 * u)
    a = coverage(half - np.abs(v)) * ((u > 0) & (u < 1))
    shade = np.where(v > 0, 0.75, 1.05) * (0.8 + 0.25 * np.sin(math.pi * np.clip(u, 0, 1)))
    vein = 1 - 0.35 * np.exp(-(v / 1.2) ** 2)
    blend(img, sl, a, np.clip(np.array(color, np.float32) * (shade * vein)[..., None], 0, 255))


def vase(img, cx, top, bottom, color=(70, 90, 190)):
    """Glazed vase with round shading and a shiny highlight."""
    ys, xs = np.mgrid[top:bottom, 0:W].astype(np.float32)
    u = (ys - top) / (bottom - top)
    half = 70 + 60 * np.clip(np.sin(np.pi * np.clip(u * 1.05 + 0.08, 0, 1)), 0, 1) ** 0.9
    half = np.where(u < 0.08, 74, half) * np.where(u > 0.93, 1 - (u - 0.93) * 2.5, 1)
    nx = (xs - cx) / half
    a = coverage((1 - np.abs(nx)) * half)
    nz = np.sqrt(np.clip(1 - nx ** 2, 0, 1))
    shade = 0.25 + 0.75 * np.clip(-0.5 * nx + 0.75 * nz, 0, 1)
    spec = 160 * np.exp(-((nx + 0.45) / 0.07) ** 2) * (u > 0.12) * (u < 0.85)
    col = np.array(color, np.float32) * shade[..., None] + spec[..., None]
    blend(img, (slice(top, bottom), slice(0, W)), a, np.clip(col, 0, 255))
    # rim
    b = box(cx, top, 80)
    sl, rx, ry = b
    rim = coverage(78 - np.hypot(rx, ry / 0.18)) * (1 - coverage(66 - np.hypot(rx, ry / 0.16)))
    blend(img, sl, rim, np.array(color, np.float32) * 1.3)


# =============================================================================
# The bouquet
# =============================================================================
#  type,      x,   y,  size, color,              delay (seconds before it blooms)
FLOWERS = [
    ("hydrangea", 175, 300, 70, (110, 140, 235), 0.4),
    ("hydrangea", 440, 285, 66, (165, 125, 235), 0.6),
    ("lily",      300, 180, 66, (250, 235, 245), 0.8),
    ("peony",     220, 210, 58, (240, 140, 170), 1.0),
    ("rose",      380, 210, 52, (215, 35, 60),   1.2),
    ("daisy",     110, 400, 42, (245, 245, 240), 1.4),
    ("daisy",     505, 395, 40, (245, 245, 240), 1.5),
    ("peony",     300, 330, 64, (245, 170, 150), 1.7),
    ("rose",      205, 380, 48, (200, 25, 50),   1.9),
    ("rose",      400, 375, 50, (240, 110, 150), 2.1),
    ("daisy",     300, 95,  36, (250, 220, 80),  2.3),
]
LEAVES = [(-2.5, 120), (-2.1, 110), (-0.6, 120), (-1.0, 105), (-2.8, 95), (-0.3, 95), (-1.6, 80), (-1.3, 90)]
MOUTH = (300, 520)


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return 1 - (1 - u) ** 3


def paint(t):
    img = np.zeros((H, W, 3), np.float32)
    mx, my = MOUTH
    # leaves fanning out of the vase
    for i, (ang, length) in enumerate(LEAVES):
        g = ease((t - 0.1 - i * 0.08) / 1.2)
        if g > 0:
            a = ang + math.sin(t * 1.1 + i) * 0.04
            leaf(img, mx + math.cos(a) * 20, my - 10, a, length * g, 34 * g)
    # stems (behind everything)
    placed = []
    for i, (kind, x, y, size, color, delay) in enumerate(FLOWERS):
        g = ease((t - delay) / 1.6)
        if g <= 0:
            continue
        sway = math.sin(t * 1.2 + i * 1.3) * 5
        hx, hy = mx + (x - mx) * g + sway, my + (y - my) * g
        stem(img, mx + (x - mx) * 0.08, my + 30, hx, hy + size * 0.2 * g)
        placed.append((kind, hx, hy, size * g, color, t * 0.15 + i))
    vase(img, mx, my, H - 25)
    # blooms, back to front
    for kind, x, y, size, color, rot in sorted(placed, key=lambda p: p[2]):
        if size < 2:
            continue
        {"rose": rose, "peony": peony, "daisy": daisy, "lily": lily, "hydrangea": hydrangea}[kind](
            img, x, y, size, color, rot=rot * 0.3)
    return np.clip(img, 0, 255).astype(np.uint8)


# =============================================================================
# ASCII renderer (same ideas as the TikTok: brightness -> chars, edges, colors)
# =============================================================================
class Renderer:
    def __init__(self, cols, edges=0.5, bg_tint=0.22, saturation=1.15):
        term = shutil.get_terminal_size((120, 50))
        self.cols = cols or term.columns - 1
        self.rows = int(self.cols * H / W * 0.5)
        if not cols and self.rows > term.lines - 1:
            self.rows = term.lines - 1
            self.cols = int(self.rows * W / H * 2)
        self.x0 = max(0, (term.columns - self.cols) // 2)
        self.edges, self.bg_tint, self.saturation = edges, bg_tint, saturation
        self.ramp = np.array(list(RAMP))
        self.prev = None
        self.cur_fg = self.cur_bg = None

    def convert(self, img):
        small = np.asarray(Image.fromarray(img).resize((self.cols, self.rows), Image.BOX)).astype(np.float32)
        gray = small.mean(-1, keepdims=True)
        rgb = np.clip(gray + (small - gray) * self.saturation, 0, 255)
        lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0
        lum = (0.45 * lum + 0.55 * rgb.max(-1) / 255.0) ** 0.8  # keep reds and blues dense
        n = len(self.ramp)
        idx = np.clip((lum * (n - 1) + 0.5).astype(int), 0, n - 1)
        idx[lum < 0.05] = 0
        glyph = self.ramp[idx]

        if self.edges > 0:                                      # Sobel edge detection
            p = np.pad(lum, 1, mode="edge")
            gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
            gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
            mag = np.hypot(gx, gy) / 4
            ang = (np.degrees(np.arctan2(gy, gx)) + 90) % 180
            lines = np.array(["-", "\\", "|", "/"])[(((ang + 22.5) % 180) // 45).astype(int)]
            glyph = np.where((mag > 0.8 - 0.6 * self.edges) & (lum > 0.12), lines, glyph)

        v = np.maximum(rgb.max(-1, keepdims=True), 1)
        fg = np.clip(rgb * 0.35 + rgb * (255 / v) * 0.75, 0, 255).astype(np.int32)
        bg = (rgb * self.bg_tint).astype(np.int32)
        pack = lambda c: (c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]
        blank = glyph == " "
        return glyph, np.where(blank, -1, pack(fg)), np.where(blank, -1, pack(bg))

    @staticmethod
    def _sgr(which, k):
        if k < 0:
            return "\x1b[39m" if which == "f" else "\x1b[49m"
        return f"\x1b[{38 if which == 'f' else 48};2;{(k >> 16) & 255};{(k >> 8) & 255};{k & 255}m"

    def draw(self, grid):
        """Redraw only the cells that changed since the last frame."""
        glyph, fg, bg = grid
        out = []
        for y in range(self.rows):
            if self.prev is None:
                xs = range(self.cols)
            else:
                changed = (glyph[y] != self.prev[0][y]) | (fg[y] != self.prev[1][y]) | (bg[y] != self.prev[2][y])
                xs = np.flatnonzero(changed)
                if len(xs) == 0:
                    continue
            last = -10
            for x in xs:
                x = int(x)
                if x != last + 1:
                    out.append(f"\x1b[{y + 1};{self.x0 + x + 1}H")
                f, k = int(fg[y, x]), int(bg[y, x])
                if k != self.cur_bg:
                    out.append(self._sgr("b", k)); self.cur_bg = k
                if f != self.cur_fg:
                    out.append(self._sgr("f", f)); self.cur_fg = f
                out.append(glyph[y, x])
                last = x
        self.prev = (glyph, fg, bg)
        if out:
            sys.stdout.write("".join(out))
            sys.stdout.flush()

    def to_png(self, grid, path, font_size=12):
        glyph, fg, bg = grid
        try:
            font = ImageFont.truetype("DejaVuSansMono.ttf", font_size)
        except OSError:
            try:
                font = ImageFont.truetype("consola.ttf", font_size)
            except OSError:
                font = ImageFont.load_default()
        cw = font.getbbox("M")[2]
        ch = cw * 2
        im = Image.new("RGB", (self.cols * cw, self.rows * ch), (6, 8, 14))
        d = ImageDraw.Draw(im)
        unpack = lambda k: ((k >> 16) & 255, (k >> 8) & 255, k & 255)
        for y in range(self.rows):
            for x in range(self.cols):
                if glyph[y, x] != " ":
                    d.rectangle((x * cw, y * ch, x * cw + cw, y * ch + ch), fill=unpack(int(bg[y, x])))
                    d.text((x * cw, y * ch), glyph[y, x], fill=unpack(int(fg[y, x])), font=font)
        im.save(path)


def main():
    ap = argparse.ArgumentParser(description="Animated ASCII bouquet")
    ap.add_argument("--cols", type=int, default=0, help="characters across (default: fit terminal)")
    ap.add_argument("--edges", type=float, default=0.5, help="0 = no outlines, 1 = lots")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--save", metavar="PNG", help="save the finished bouquet as ASCII art")
    ap.add_argument("--raw", metavar="PNG", help="save the painting before ASCII")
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
        os.system("")                                  # turn on colors in Windows terminals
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
