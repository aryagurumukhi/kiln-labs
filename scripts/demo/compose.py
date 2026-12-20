"""Compose the Kiln Labs walkthrough video (no narration).

    .venv/bin/python scripts/demo/compose.py REC_DIR OUT.mp4

REC_DIR is the output of record.py (frames + cursor tracks per scene).  The
video alternates short brand title cards (Kiln Labs pitch-deck style: green to
cream gradient, serif + tight grotesk, the real wordmark) with the live app,
shown large with a drawn cursor, click ripples and a smooth auto-zoom that
follows the pointer.
"""

from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FPS, W, H = 30, 1920, 1080
INK, RULE, GREEN = (17, 17, 17), (226, 230, 226), (47, 125, 85)
HN = "/System/Library/Fonts/HelveticaNeue.ttc"
WORDMARK = Image.open(ROOT / "assets" / "kiln-wordmark.png").convert("RGBA")


def serif(size: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype("/System/Library/Fonts/NewYork.ttf", size)
    try:
        f.set_variation_by_axes([28, 400, 0])  # text optical size: sturdier, closer to the deck's serif
    except Exception:
        pass
    return f


SANS_B = lambda s: ImageFont.truetype(HN, s, index=1)
SANS_BI = lambda s: ImageFont.truetype(HN, s, index=3)

# Title cards: (serif line, [(text, italic?) ...] for the bold line)
CARDS = {
    "intro": None,
    "problem": ("A company", [("brings us a problem.", False)]),
    "search": ("We search", [("real materials.", False)]),
    "rank": ("Every candidate,", [("ranked and explained.", False)]),
    "atom": ("Down to", [("the atom.", False)]),
    "plan": ("Then we plan", [("the experiments.", False)]),
    "report": ("And hand over", [("the report.", False)]),
    "end": ("Describe your needs", [("we ", False), ("build", True), (" the material", False)]),
}
SEQUENCE = [("card", "intro", 2.0), ("card", "problem", 2.6), ("rec", "01_describe"), ("card", "search", 2.0), ("rec", "02_search"),
            ("card", "rank", 2.2), ("rec", "03_rank"), ("card", "atom", 2.0), ("rec", "04_atom"), ("card", "plan", 2.2), ("rec", "05_plan"),
            ("card", "report", 2.0), ("rec", "06_report"), ("card", "end", 3.4)]


# ---------------------------------------------------------------- cards
@lru_cache(maxsize=1)
def gradient() -> Image.Image:
    """Pitch-deck cover gradient: leaf green at the top fading to cream."""
    stops = [(0, (108, 166, 92)), (.45, (166, 199, 140)), (.82, (233, 236, 214)), (1, (244, 241, 228))]
    col = np.zeros((H, 3))
    for y in range(H):
        t = y / (H - 1)
        for (a, ca), (b, cb) in zip(stops, stops[1:]):
            if a <= t <= b:
                k = (t - a) / (b - a); col[y] = np.array(ca) * (1 - k) + np.array(cb) * k; break
    return Image.fromarray(np.repeat(col[:, None, :], W, axis=1).astype(np.uint8), "RGB")


def tracked(draw, x, y, text, font, track, fill):
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill); x += font.getlength(ch) + track
    return x


def tracked_len(text, font, track):
    return sum(font.getlength(c) + track for c in text) - track


def card_image(key: str, p: float) -> Image.Image:
    im = gradient().copy()
    rise = (1 - ease(p / .35)) * 24; alpha = ease(p / .35)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
    if CARDS[key] is None:
        wm = WORDMARK.resize((int(WORDMARK.width * 1.25), int(WORDMARK.height * 1.25)), Image.LANCZOS)
        layer.paste(wm, ((W - wm.width) // 2, int((H - wm.height) // 2 + rise)), wm)
    else:
        top, parts = CARDS[key]
        fs, fb = serif(104), SANS_B(104)
        tw = d.textlength(top, font=fs)
        d.text(((W - tw) / 2, H / 2 - 150 + rise), top, font=fs, fill=INK)
        segs = [(t, SANS_BI(104) if it else fb) for t, it in parts]
        total = sum(tracked_len(t, f, -4) for t, f in segs)
        x = (W - total) / 2
        for t, f in segs:
            x = tracked(d, x, H / 2 - 12 + rise, t, f, -4, INK)
        small = WORDMARK.resize((int(WORDMARK.width * .34), int(WORDMARK.height * .34)), Image.LANCZOS)
        layer.paste(small, (72, H - 92), small)
    a = layer.split()[3].point(lambda v: int(v * alpha))
    im.paste(layer, (0, 0), a)
    return im


# ---------------------------------------------------------------- app footage
CW, CH = 1488, 930                       # content box (1440x900 viewport, scaled)
WX, WY = (W - CW) // 2, 96               # window origin; 36px chrome above content
CHROME_H = 36


@lru_cache(maxsize=1)
def stage() -> Image.Image:
    """White stage with a faint green glow and the browser window chrome."""
    im = Image.new("RGB", (W, H), (255, 255, 255))
    glow = Image.new("L", (W, H), 0); ImageDraw.Draw(glow).ellipse([-300, H - 260, W + 300, H + 520], fill=255)
    glow = glow.filter(ImageFilter.GaussianBlur(140))
    im.paste(Image.new("RGB", (W, H), (226, 238, 220)), (0, 0), glow)
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([WX, WY - CHROME_H + 26, WX + CW, WY + CH + 26], 16, fill=(16, 40, 24, 60))
    sh = sh.filter(ImageFilter.GaussianBlur(34)); im.paste(sh, (0, 0), sh)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([WX - 1, WY - CHROME_H - 1, WX + CW + 1, WY + CH + 1], 14, fill=(255, 255, 255), outline=RULE)
    d.rectangle([WX, WY - CHROME_H + 12, WX + CW, WY], fill=(248, 249, 248)); d.rounded_rectangle([WX, WY - CHROME_H, WX + CW, WY - 10], 14, fill=(248, 249, 248))
    d.line([WX, WY, WX + CW, WY], fill=RULE)
    for k, c in enumerate([(236, 106, 94), (244, 191, 79), (97, 197, 84)]):
        d.ellipse([WX + 16 + k * 20, WY - 24, WX + 28 + k * 20, WY - 12], fill=c)
    f = ImageFont.truetype(HN, 15, index=0); url = "localhost:8501"
    d.text((WX + CW / 2 - d.textlength(url, font=f) / 2, WY - 26), url, font=f, fill=(120, 126, 122))
    return im


@lru_cache(maxsize=24)
def source(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")   # 2160x1350 (1440x900 @1.5)


def cursor_sprite(scale=1.0) -> Image.Image:
    s = 2  # draw at 2x then downsample for smooth edges
    pts = [(0, 0), (0, 34), (8, 26), (14, 40), (20, 37), (14, 24), (25, 24)]
    im = Image.new("RGBA", (60 * s, 60 * s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    off = 8 * s
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); ImageDraw.Draw(sh).polygon([(off + x * s + 2, off + y * s + 4) for x, y in pts], fill=(0, 0, 0, 90))
    im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(3 * s))); d = ImageDraw.Draw(im)
    d.polygon([(off + x * s, off + y * s) for x, y in pts], fill=(255, 255, 255, 255))
    inner = [(2, 5), (2, 29), (8.6, 22.6), (14.6, 36.6), (17.8, 35.2), (12, 21.6), (20.4, 21.6)]
    d.polygon([(off + x * s, off + y * s) for x, y in inner], fill=(17, 17, 17, 255))
    out = im.resize((int(30 * scale), int(30 * scale)), Image.LANCZOS)
    return out


CURSOR, CURSOR_DOWN = cursor_sprite(1.0), cursor_sprite(.88)


def ease(t):
    t = min(max(t, 0), 1); return t * t * (3 - 2 * t)


def load_track(rec: Path, scene: str):
    tr = json.loads((rec / scene / "track.json").read_text())
    t0 = 0.0
    for e in tr:
        e["start"] = t0; e["dur"] = e["t"] / 12; t0 += e["dur"]
    clicks = [e["start"] for e in tr if e["click"]]
    return tr, t0, clicks


def zoom_target(t, clicks):
    """Push in around clicks (and the typing that follows the first), ease out between them."""
    z = 1.0
    for c in clicks:
        if c - .6 <= t <= c + 1.9:
            z = max(z, 1.42)
    return z


def render_scene(rec: Path, scene: str, writer, prev_last):
    tr, total, clicks = load_track(rec, scene)
    n = int(round(total * FPS)); cam_z, cam_x, cam_y = 1.0, 720.0, 450.0
    base = stage(); last = None
    for f in range(n):
        t = f / FPS
        i = max(k for k, e in enumerate(tr) if e["start"] <= t + 1e-9)
        e, nx = tr[i], tr[min(i + 1, len(tr) - 1)]
        k = ease((t - e["start"]) / max(e["dur"], 1e-6))
        cx, cy = e["x"] + (nx["x"] - e["x"]) * k, e["y"] + (nx["y"] - e["y"]) * k
        # smooth camera (critically damped feel)
        zt = zoom_target(t, clicks)
        cam_z += (zt - cam_z) * .085; cam_x += (cx - cam_x) * .09; cam_y += (cy - cam_y) * .09
        vw, vh = 1440 / cam_z, 900 / cam_z
        x0 = min(max(cam_x - vw / 2, 0), 1440 - vw); y0 = min(max(cam_y - vh / 2, 0), 900 - vh)
        src = source(str(rec / scene / e["f"]))
        crop = src.crop((int(x0 * 1.5), int(y0 * 1.5), int((x0 + vw) * 1.5), int((y0 + vh) * 1.5))).resize((CW, CH), Image.BILINEAR)
        im = base.copy(); im.paste(crop, (WX, WY))
        # cursor in screen space
        sx, sy = WX + (cx - x0) / vw * CW, WY + (cy - y0) / vh * CH
        since = min((t - c for c in clicks if t >= c), default=9)
        if since < .5:  # click ripple
            r = 10 + since * 70; a = int(150 * (1 - since / .5))
            rip = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(rip).ellipse([sx - r, sy - r, sx + r, sy + r], outline=(47, 125, 85, a), width=4)
            im.paste(rip, (0, 0), rip)
        cur = CURSOR_DOWN if since < .14 else CURSOR
        if WY <= sy <= WY + CH:
            im.paste(cur, (int(sx - 8), int(sy - 8)), cur)
        if prev_last is not None and t < .35:
            im = Image.blend(prev_last, im, ease(t / .35))
        writer.send(np.asarray(im).tobytes()); last = im
    return last, total


def main(rec: Path, out: Path) -> None:
    writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", quality=None,
                                         output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"], macro_block_size=8)
    writer.send(None)
    prev, total = None, 0.0
    for item in SEQUENCE:
        if item[0] == "card":
            _, key, dur = item; n = int(dur * FPS)
            for f in range(n):
                im = card_image(key, f / n * dur / 1.0)
                if prev is not None and f < 10:
                    im = Image.blend(prev, im, ease(f / 10))
                writer.send(np.asarray(im).tobytes())
            prev = im; total += dur
        else:
            prev, d = render_scene(rec, item[1], writer, prev); total += d
        print(f"{item[1]:<12} done · {total:5.1f}s", flush=True)
    writer.close()
    print(f"wrote {out} · {total:.1f}s")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
