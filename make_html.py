#!/usr/bin/env python3
"""
make_html.py - turns bouquet2.py into a single .html file you can send to anyone.

It runs the Python bouquet, captures every frame of the animation, packs them into the
page, and the page turns them into colored ASCII in the browser (phones too).

  python make_html.py                         # creates bouquet2.html
  python make_html.py --message "Love you"    # custom message under the flowers
  python make_html.py --cols 130 -o gift.html # more detail / different file name

Needs bouquet.py and bouquet2.py in the same folder.  pip install numpy pillow
"""
import argparse
import base64
import io

import numpy as np
from PIL import Image

import bouquet2
from bouquet import W, H

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>💐</title>
<style>
  html, body { margin: 0; height: 100%; background: #06080e; overflow: hidden; }
  body { display: flex; flex-direction: column; align-items: center; justify-content: center; }
  canvas { display: block; }
  #msg { color: #ffd6e8; font: 16px/1.4 Menlo, "Courier New", monospace; text-align: center;
         padding: 0 20px; min-height: 1.4em; margin-top: 6px; text-shadow: 0 0 8px rgba(255,120,180,.6); }
</style>
</head>
<body>
<canvas id="art"></canvas>
<div id="msg"></div>
<script>
const MESSAGE = __MESSAGE__;
const COLS = __COLS__, ROWS = __ROWS__, INTRO = __INTRO__, LOOP = __LOOP__, FPS = __FPS__;
const EDGES = 0.45, BG_TINT = 0.3;
const RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$";
const LINES = ["-", "\\", "|", "/"];

const sheet = new Image();
sheet.src = "data:image/webp;base64,__FRAMES__";

const out = document.getElementById("art"), o = out.getContext("2d");
const small = document.createElement("canvas"); small.width = COLS; small.height = ROWS;
const sm = small.getContext("2d", { willReadFrequently: true });
let cw, ch, dpr;

function layout() {
  dpr = window.devicePixelRatio || 1;
  cw = Math.min(window.innerWidth / COLS, (window.innerHeight - 40) / (ROWS * 2));
  ch = cw * 2;
  out.width = COLS * cw * dpr; out.height = ROWS * ch * dpr;
  out.style.width = COLS * cw + "px"; out.style.height = ROWS * ch + "px";
}

function render(frame) {
  sm.clearRect(0, 0, COLS, ROWS);
  sm.drawImage(sheet, 0, frame * ROWS, COLS, ROWS, 0, 0, COLS, ROWS);
  const px = sm.getImageData(0, 0, COLS, ROWS).data;
  const lum = new Float32Array(COLS * ROWS);
  for (let i = 0; i < COLS * ROWS; i++) {
    const r = px[i*4], g = px[i*4+1], b = px[i*4+2];
    lum[i] = Math.pow(0.45 * (0.299*r + 0.587*g + 0.114*b) / 255 + 0.55 * Math.max(r, g, b) / 255, 1.25);
  }
  const L = (x, y) => lum[Math.min(ROWS-1, Math.max(0, y)) * COLS + Math.min(COLS-1, Math.max(0, x))];
  o.setTransform(dpr, 0, 0, dpr, 0, 0);
  o.fillStyle = "#06080e"; o.fillRect(0, 0, COLS * cw, ROWS * ch);
  o.font = `${ch * 0.85}px Menlo, "Courier New", monospace`; o.textBaseline = "top";
  for (let y = 0; y < ROWS; y++) for (let x = 0; x < COLS; x++) {
    const i = y * COLS + x, l = lum[i];
    if (l < 0.05) continue;
    let c = RAMP[Math.min(RAMP.length - 1, Math.round(l * (RAMP.length - 1)))];
    const gx = (L(x+1,y-1) + 2*L(x+1,y) + L(x+1,y+1)) - (L(x-1,y-1) + 2*L(x-1,y) + L(x-1,y+1));
    const gy = (L(x-1,y+1) + 2*L(x,y+1) + L(x+1,y+1)) - (L(x-1,y-1) + 2*L(x,y-1) + L(x+1,y-1));
    if (Math.hypot(gx, gy) / 4 > 0.8 - 0.6 * EDGES && l > 0.12) {
      const ang = ((Math.atan2(gy, gx) * 180 / Math.PI) + 90 + 360) % 180;
      c = LINES[Math.floor(((ang + 22.5) % 180) / 45)];
    }
    const r = px[i*4], g = px[i*4+1], b = px[i*4+2], v = Math.max(r, g, b, 1);
    o.fillStyle = `rgb(${r*BG_TINT|0},${g*BG_TINT|0},${b*BG_TINT|0})`;
    o.fillRect(x * cw, y * ch, cw + 0.5, ch + 0.5);
    const k = 1.3;   // keep real shading so petals and gaps stay visible
    o.fillStyle = `rgb(${Math.min(255, r*k)|0},${Math.min(255, g*k)|0},${Math.min(255, b*k)|0})`;
    o.fillText(c, x * cw, y * ch + ch * 0.08);
  }
}

const msgEl = document.getElementById("msg"), msgChars = Array.from(MESSAGE);
function frameAt(t) {                     // play the intro once, then sway back and forth forever
  const f = Math.floor(t * FPS);
  if (f < INTRO) return f;
  const k = (f - INTRO) % (2 * LOOP - 2);
  return INTRO + (k < LOOP ? k : 2 * LOOP - 2 - k);
}
sheet.onload = () => {
  layout(); addEventListener("resize", layout);
  const start = performance.now(); let last = -1;
  (function tick(now) {
    const t = (now - start) / 1000, f = frameAt(t);
    if (f !== last) { render(f); last = f; }
    msgEl.textContent = msgChars.slice(0, Math.max(0, Math.floor((t - INTRO / FPS - 0.5) * 14))).join("");
    requestAnimationFrame(tick);
  })(start);
};
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="bouquet2.html")
    ap.add_argument("--cols", type=int, default=130)
    ap.add_argument("--crop", type=int, default=720, help="keep only the top N pixels (cuts off long stems so flowers are bigger)")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--intro", type=float, default=3.8, help="seconds of the bloom-in animation")
    ap.add_argument("--loop", type=float, default=3.0, help="seconds of swaying (plays back and forth)")
    ap.add_argument("--message", default="❤️💐❤️")
    a = ap.parse_args()

    rows = int(a.cols * a.crop / W * 0.5)
    n_intro, n_loop = int(a.intro * a.fps), int(a.loop * a.fps)
    frames = []
    for i in range(n_intro + n_loop):
        img = Image.fromarray(bouquet2.paint(i / a.fps)[:a.crop]).resize((a.cols, rows), Image.BOX)
        arr = np.asarray(img).astype(np.float32)
        gray = arr.mean(-1, keepdims=True)
        arr = np.clip(gray + (arr - gray) * 1.15, 0, 255).astype(np.uint8)   
        frames.append(arr)
        print(f"\rframe {i + 1}/{n_intro + n_loop}", end="")
    sheet = Image.fromarray(np.concatenate(frames, axis=0))
    buf = io.BytesIO()
    sheet.save(buf, "WEBP", quality=92, method=6)
    data = base64.b64encode(buf.getvalue()).decode()

    import json
    page = (HTML.replace("__MESSAGE__", json.dumps(a.message)).replace("__COLS__", str(a.cols))
            .replace("__ROWS__", str(rows)).replace("__INTRO__", str(n_intro)).replace("__LOOP__", str(n_loop))
            .replace("__FPS__", str(a.fps)).replace("__FRAMES__", data))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"\nsaved {a.out} ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main()
