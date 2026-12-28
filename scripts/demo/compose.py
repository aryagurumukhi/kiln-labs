"""Compose the Kiln Labs walkthrough video (no narration).

    .venv/bin/python scripts/demo/compose.py REC_DIR OUT.mp4 CLIENT_FRAMES_DIR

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
SANS_L = lambda s: ImageFont.truetype(HN, s, index=7)
SANS_M = lambda s: ImageFont.truetype(HN, s, index=10)
SANS_R = lambda s: ImageFont.truetype(HN, s, index=0)

# Title cards: (serif line, [(text, italic?) ...] for the bold line)
CARDS = {
    "intro": None,
    "problem": ("A company", [("brings us a problem.", False)]),
    "search": ("We start from", [("everything known.", False)]),
    "rank": ("The best of it,", [("ranked.", False)]),
    "design": ("Then we invent", [("what doesn't exist yet.", False)]),
    "atom": ("A new material,", [("down to the atom.", False)]),
    "plan": ("Then we plan", [("how to make it.", False)]),
    "report": ("And hand over", [("the report.", False)]),
    "end": ("Describe your needs", [("we ", False), ("build", True), (" the material", False)]),
}
SEQUENCE = [("card", "intro", 2.0), ("card", "problem", 2.4), ("client", "client", 6.0), ("rec", "01_describe"), ("card", "search", 2.0), ("rec", "02_search"),
            ("card", "rank", 1.8), ("rec", "03_rank"), ("card", "design", 2.6), ("rec", "04_design"), ("card", "atom", 2.0), ("rec", "04_atom"),
            ("card", "plan", 2.0), ("rec", "05_plan"), ("card", "report", 1.8), ("rec", "06_report"), ("card", "end", 3.4)]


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
        fs, fb = SANS_L(104), SANS_B(104)
        tw = tracked_len(top, fs, -3)
        tracked(d, (W - tw) / 2, H / 2 - 140 + rise, top, fs, -3, INK)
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
    """Push in around clicks, ease out between them."""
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


BRIEF = "We need a stable, low-cost catalyst for alkaline water electrolysis."
CLIENT_DIR: Path | None = None


@lru_cache(maxsize=1)
def client_stage() -> Image.Image:
    im = Image.new("RGB", (W, H), (255, 255, 255))
    glow = Image.new("L", (W, H), 0); ImageDraw.Draw(glow).ellipse([-300, H - 300, W + 300, H + 520], fill=255)
    im.paste(Image.new("RGB", (W, H), (230, 240, 226)), (0, 0), glow.filter(ImageFilter.GaussianBlur(150)))
    return im


@lru_cache(maxsize=128)
def plant(path: str) -> Image.Image:
    im = Image.open(path).convert("RGBA"); return im.resize((int(W * .84), int(H * .84)), Image.LANCZOS)


def client_frame(t: float, dur: float, frames: list[Path]) -> Image.Image:
    im = client_stage().copy()
    f = frames[min(len(frames) - 1, int(t / dur * len(frames)))]
    p = plant(str(f)); im.paste(p, (-40, int(H * .1)), p)
    # message card
    a = ease((t - .5) / .5)
    if a > 0:
        x, y, w = 1230, 360 + int((1 - a) * 18), 590
        card = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(card)
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ImageDraw.Draw(sh).rounded_rectangle([x, y + 16, x + w, y + 296], 22, fill=(20, 45, 28, 50))
        card = Image.alpha_composite(card, sh.filter(ImageFilter.GaussianBlur(26))); d = ImageDraw.Draw(card)
        d.rounded_rectangle([x, y, x + w, y + 280], 22, fill=(255, 255, 255, 255), outline=(228, 233, 229, 255), width=2)
        d.ellipse([x + 32, y + 30, x + 76, y + 74], fill=(47, 125, 85, 255))
        d.text((x + 41, y + 38), "H", font=SANS_B(26), fill=(255, 255, 255, 255))
        d.text((x + 92, y + 30), "Hydrogen producer", font=SANS_M(24), fill=(17, 17, 17, 255))
        d.text((x + 92, y + 58), "New brief", font=SANS_R(19), fill=(120, 126, 122, 255))
        shown = BRIEF[: max(0, int((t - 1.0) * 34))]
        lines, cur = [], ""
        for word in shown.split(" "):
            test = (cur + " " + word).strip()
            if d.textlength(test, font=SANS_R(34)) > w - 64:
                lines.append(cur); cur = word
            else:
                cur = test
        lines.append(cur)
        for k, line in enumerate(lines):
            d.text((x + 32, y + 104 + k * 44), line, font=SANS_R(34), fill=(17, 17, 17, 255))
        if 1.0 <= t and len(shown) < len(BRIEF) and int(t * 2) % 2 == 0:
            lx = x + 32 + d.textlength(lines[-1], font=SANS_R(34)) + 4; ly = y + 104 + (len(lines) - 1) * 44
            d.rectangle([lx, ly + 4, lx + 3, ly + 38], fill=(47, 125, 85, 255))
        card.putalpha(card.split()[3].point(lambda v: int(v * a)))
        im.paste(card, (0, 0), card)
    return im


def timeline(rec: Path):
    """Durations of every segment and the global times of all cursor clicks."""
    t, clicks, items = 0.0, [], []
    for it in SEQUENCE:
        if it[0] == "rec":
            _, dur, cl = load_track(rec, it[1]); clicks += [t + c for c in cl]
        else:
            dur = it[2]
        items.append((it, dur)); t += dur
    return items, t, clicks


def main(rec: Path, out: Path) -> None:
    from music import write_score

    items, total_len, clicks = timeline(rec)
    wav = out.with_suffix(".music.wav")
    write_score(total_len + .2, clicks, str(wav))
    client_frames = sorted(Path(sys.argv[3]).glob("*.png")) if len(sys.argv) > 3 else []
    writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", quality=None, audio_path=str(wav), audio_codec="aac",
                                         output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart", "-b:a", "160k", "-shortest"], macro_block_size=8)
    writer.send(None)
    prev, total = None, 0.0
    for item in SEQUENCE:
        if item[0] == "client":
            _, key, dur = item; n = int(dur * FPS)
            for f in range(n):
                im = client_frame(f / FPS, dur, client_frames)
                if prev is not None and f < 10:
                    im = Image.blend(prev, im, ease(f / 10))
                writer.send(np.asarray(im).tobytes())
            prev = im; total += dur
        elif item[0] == "card":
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
