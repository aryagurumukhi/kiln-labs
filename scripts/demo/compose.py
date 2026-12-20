"""Compose the Kiln Labs walkthrough video from recorded app frames.

    .venv/bin/python scripts/demo/compose.py REC_DIR OUT.mp4

REC_DIR is the output of record.py.  Narration is generated with macOS `say`;
code panels are rendered from the real source files in this repository.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import textwrap
import wave
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, String, Operator

ROOT = Path(__file__).resolve().parents[2]
FPS, W, H = 30, 1920, 1080
GREEN, GREEN_L, INK, SOFT, RULE = (47, 125, 85), (232, 243, 236), (23, 36, 28), (84, 98, 89), (222, 230, 224)
AV = "/System/Library/Fonts/Avenir Next.ttc"
F = {k: ImageFont.truetype(AV, s, index=i) for k, (s, i) in {"h": (56, 0), "hx": (120, 0), "b": (27, 7), "bm": (27, 5), "pill": (20, 2), "small": (20, 5), "tag": (36, 5), "url": (17, 5)}.items()}
MONO = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 17, index=0)
MONO_B = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 17, index=1)
VOICE = "Samantha"

SCENES = [
    {"kind": "title", "vo": "This is Kiln Labs. We help energy companies decide which computer-designed materials are actually worth making.",
     "title": "Kiln Labs", "body": "The validation layer between computer-proposed materials and the lab."},
    {"rec": [("01_request", 0, 1)], "step": "The brief", "url": "localhost:8501 / discover",
     "title": "A company brings us a problem", "body": "A hydrogen producer needs a stable, low-cost catalyst for alkaline water electrolysis. They describe it in plain English.",
     "vo": "Say a hydrogen company comes to us. They need a stable, cheap, earth-abundant catalyst for alkaline water electrolysis. They type that goal into Kiln, and Kiln turns it into a scientific screen: what to measure, how much each factor matters, and what it honestly can't check yet, like catalytic activity.",
     "code": ("kiln/assistant/parser.py", r'if _has\(t, r"earth\[- \]abundant', 12)},
    {"rec": [("02_run", 0, 1)], "step": "Retrieve & test", "url": "localhost:8501 / discover",
     "title": "We pull and test real candidates", "body": "400 materials from Materials Project, cleaned, deduplicated and checked for stability at pH 14.",
     "vo": "Next, Kiln pulls four hundred real candidates from Materials Project, removes duplicates and broken records, and tests every one for stability, including whether it survives the alkaline electrolyte at pH fourteen.",
     "code": ("kiln/science/thermo.py", r"non_oh = \{el: amt", 10)},
    {"rec": [("03_rank", 0, 1)], "step": "Rank & explain", "url": "localhost:8501 / analyze",
     "title": "Every result is ranked and explained", "body": "Scores with 5–95% ranges, trade-off fronts and the reasons behind each rank.",
     "vo": "Each material gets a score, an uncertainty range from three hundred simulated re-runs, and a plain-English reason for its rank. Nothing is a black box.",
     "code": ("kiln/screening/engine.py", r"# Monte Carlo uncertainty propagation", 11)},
    {"rec": [("04_material", 0, 1)], "step": "Inspect", "url": "localhost:8501 / material?uid=mp:mp-19770",
     "title": "Every number has a source", "body": "Real crystal structures in 3D. Each value is tagged as database, calculated or predicted.",
     "vo": "Scientists can open any candidate. Here is hematite, with its real crystal structure in 3D, and every value tagged as coming from a database, a calculation, or a prediction.",
     "code": ("kiln/core/provenance.py", r"class EvidenceKind\(StrEnum\):", 8)},
    {"rec": [("05_models", 0, 1)], "step": "AI models", "url": "localhost:8501 / intelligence",
     "title": "AI that knows its limits", "body": "Trained on 154,377 materials. Its 90% ranges contain the true value 90.3% of the time.",
     "vo": "Where data is missing, our AI models fill the gap. They learned from a hundred and fifty-four thousand materials, and their ninety percent ranges really do contain the true value ninety percent of the time.",
     "code": ("kiln/ml/composition_model.py", r"floor = float\(np.median\(sd_c\)\)", 8)},
    {"rec": [("06_batch", 0, 1)], "step": "Plan experiments", "url": "localhost:8501 / intelligence",
     "title": "We plan the next experiments", "body": "A batch of 10 that balances promise, uncertainty and chemical variety.",
     "vo": "Then we plan the lab work: a batch of ten experiments that balances the best scores, the biggest unknowns, and chemical variety.",
     "code": ("kiln/ml/active.py", r"penalty = sim\[:, selected\]", 6)},
    {"rec": [("07_assistant", 0, .5), ("08_report", .5, 1)], "step": "Deliver", "url": "localhost:8501 / assistant",
     "title": "The client gets answers and a report", "body": "A research assistant grounded in the run's data, and an exportable report for the lab team.",
     "vo": "Finally, the client gets an assistant that explains every ranking, and a written report their team can take straight into the lab.",
     "code": ("kiln/assistant/chat.py", r'SYSTEM = """', 7)},
    {"kind": "title", "vo": "Kiln Labs. From thousands of candidates, to the few worth making.",
     "title": "Kiln Labs", "body": "From thousands of candidates to the few worth making."},
]
CHAPTERS = [s for s in SCENES if s.get("kind") != "title"]


# ---------------------------------------------------------------- narration
def narrate(text: str, tmp: Path, k: int) -> np.ndarray:
    aiff, wav = tmp / f"vo{k}.aiff", tmp / f"vo{k}.wav"
    subprocess.run(["say", "-v", VOICE, "-r", "172", "-o", str(aiff), text], check=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "48000", "-ac", "1", str(wav)], check=True)
    with wave.open(str(wav)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


# ---------------------------------------------------------------- drawing helpers
def wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur); cur = w
    return lines + [cur]


def rounded(size, r, fill):
    im = Image.new("RGBA", size, (0, 0, 0, 0)); ImageDraw.Draw(im).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], r, fill=fill); return im


def shadow(size, r, blur=36, alpha=46):
    pad = blur * 2; im = Image.new("RGBA", (size[0] + pad * 2, size[1] + pad * 2), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([pad, pad, pad + size[0], pad + size[1]], r, fill=(20, 40, 28, alpha))
    return im.filter(ImageFilter.GaussianBlur(blur)), pad


def code_lines(rel, pattern, n):
    src = (ROOT / rel).read_text().splitlines()
    i = next(k for k, l in enumerate(src) if re.search(pattern, l))
    chunk = src[i:i + n]
    return i + 1, textwrap.dedent("\n".join(chunk)).splitlines()


TOK = [(Comment, ((122, 138, 128), MONO)), (Keyword, (GREEN, MONO_B)), (String, ((76, 110, 133), MONO)), (Number, ((31, 90, 59), MONO)),
       (Name.Function, ((31, 90, 59), MONO_B)), (Name.Builtin, (GREEN, MONO)), (Operator, ((90, 104, 95), MONO))]


def tok_style(tt):
    for base, sty in TOK:
        if tt in base:
            return sty
    return INK, MONO


def code_card(rel, pattern, n, width=560):
    start, lines = code_lines(rel, pattern, n)
    lh, pad, head = 25, 22, 44
    maxc = (width - pad * 2 - 44) // 10
    lines = [l if len(l) <= maxc else l[:maxc - 1] + "…" for l in lines]
    hgt = head + pad + lh * len(lines) + pad
    card = rounded((width, hgt), 16, (247, 250, 248, 255)); d = ImageDraw.Draw(card)
    d.rounded_rectangle([0, 0, width - 1, hgt - 1], 16, outline=RULE, width=2)
    d.line([0, head, width, head], fill=RULE, width=2)
    d.ellipse([18, 17, 28, 27], fill=GREEN); d.text((38, 11), rel, font=F["url"], fill=SOFT)
    lex = PythonLexer()
    for k, line in enumerate(lines):
        y = head + pad + k * lh
        d.text((pad, y), f"{start + k:>3}", font=MONO, fill=(170, 182, 174))
        x = pad + 44
        for tt, val in lex.get_tokens(line):
            if val == "\n":
                continue
            col, fnt = tok_style(tt)
            d.text((x, y), val, font=fnt, fill=col); x += d.textlength(val, font=fnt)
    return card


# ---------------------------------------------------------------- layout
WIN = (680, 128, 1160, 725 + 44)      # x, y, w, h (incl. 44px chrome)
WIN_SH, WIN_PAD = shadow((WIN[2], WIN[3]), 18)


def chapter_bar(draw, idx):
    n = len(CHAPTERS); x0, x1, y = 96, W - 96, H - 54; seg = (x1 - x0 - (n - 1) * 10) / n
    for k, s in enumerate(CHAPTERS):
        xa = x0 + k * (seg + 10)
        draw.rounded_rectangle([xa, y, xa + seg, y + 5], 3, fill=GREEN if k <= idx else RULE)
        draw.text((xa, y + 12), s["step"], font=F["small"], fill=INK if k == idx else (150, 162, 154))


def logo(draw, x=96, y=54):
    draw.rounded_rectangle([x, y, x + 34, y + 34], 9, fill=GREEN)
    draw.text((x + 9, y + 2), "K", font=ImageFont.truetype(AV, 24, index=0), fill="white")
    draw.text((x + 46, y + 2), "Kiln Labs", font=ImageFont.truetype(AV, 24, index=2), fill=INK)


def base_layer(scene, idx):
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    if scene.get("kind") == "title":
        # quiet dot grid
        for gx in range(96, W, 48):
            for gy in range(96, H, 48):
                d.ellipse([gx - 1, gy - 1, gx + 1, gy + 1], fill=(226, 234, 228))
        tw = d.textlength(scene["title"], font=F["hx"]); gx = W / 2 - (tw + 120) / 2
        d.rounded_rectangle([gx, H / 2 - 92, gx + 90, H / 2 - 2], 22, fill=GREEN)
        d.text((gx + 22, H / 2 - 98), "K", font=ImageFont.truetype(AV, 74, index=0), fill="white")
        d.text((gx + 120, H / 2 - 118), scene["title"], font=F["hx"], fill=INK)
        bw = d.textlength(scene["body"], font=F["tag"])
        d.text((W / 2 - bw / 2, H / 2 + 40), scene["body"], font=F["tag"], fill=SOFT)
        return im
    logo(d)
    pill = f"Step {idx + 1} · {scene['step']}"; pw = d.textlength(pill, font=F["pill"]) + 32
    d.rounded_rectangle([96, 150, 96 + pw, 186], 18, fill=GREEN_L); d.text((112, 155), pill, font=F["pill"], fill=GREEN)
    y = 212
    for line in wrap(d, scene["title"], F["h"], 540):
        d.text((96, y), line, font=F["h"], fill=INK); y += 64
    y += 14
    for line in wrap(d, scene["body"], F["b"], 530):
        d.text((96, y), line, font=F["b"], fill=SOFT); y += 38
    scene["_code_y"] = max(y + 30, 520)
    # browser chrome + shadow
    x, yw, w, h = WIN
    im.paste(WIN_SH, (x - WIN_PAD, yw - WIN_PAD + 18), WIN_SH)
    win = rounded((w, h), 18, (255, 255, 255, 255)); wd = ImageDraw.Draw(win)
    wd.rounded_rectangle([0, 0, w - 1, h - 1], 18, outline=RULE, width=2)
    wd.rectangle([2, 2, w - 3, 43], fill=(245, 248, 246)); wd.line([0, 44, w, 44], fill=RULE, width=2)
    for k, c in enumerate([(232, 107, 94), (240, 190, 80), (98, 196, 120)]):
        wd.ellipse([20 + k * 22, 16, 32 + k * 22, 28], fill=c)
    uw = 520; wd.rounded_rectangle([w / 2 - uw / 2, 9, w / 2 + uw / 2, 35], 13, fill="white", outline=RULE)
    wd.text((w / 2 - uw / 2 + 16, 12), scene["url"], font=F["url"], fill=SOFT)
    im.paste(win, (x, yw), win)
    chapter_bar(d, idx)
    return im


ZOOM = 1.16  # slow push-in on the app recording over each scene


@lru_cache(maxsize=64)
def content_big(path: str) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return im.resize((int((WIN[2] - 4) * ZOOM), int((WIN[3] - 46) * ZOOM)), Image.LANCZOS)


def content(path: str, z: float, focus) -> Image.Image:
    """Crop the pre-scaled frame so the view zooms from 1.0 to ZOOM toward `focus`."""
    big = content_big(path); bw, bh = big.size; w, h = WIN[2] - 4, WIN[3] - 46
    ch = bh / (1 + (ZOOM - 1) * z)
    cw = bw / (1 + (ZOOM - 1) * z)
    fx, fy = focus
    x0 = min(max(fx * bw - cw / 2, 0), bw - cw); y0 = min(max(fy * bh - ch / 2, 0), bh - ch)
    return big.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))).resize((w, h), Image.BILINEAR)


def ease(t):
    return 1 - (1 - min(max(t, 0), 1)) ** 3


def frames_for(scene, rec: Path):
    seq = []
    for name, a, b in scene["rec"]:
        files = sorted((rec / name).glob("*.jpg")); seq.append((a, b, files))
    return seq


def render_frame(scene, base, t, dur, rec_seq, card):
    im = base.copy()
    if scene.get("kind") == "title":
        return im
    p = t / dur
    for a, b, files in rec_seq:
        if a <= p <= b or (b == 1 and p >= b):
            q = (p - a) / max(b - a, 1e-6)
            f = files[min(len(files) - 1, int(q * len(files)))]
            z = (1 - np.cos(min(p, 1) * np.pi)) / 2
            im.paste(content(str(f), z, scene.get("focus", (.62, .42))), (WIN[0] + 2, WIN[1] + 44))
            break
    if card is not None:
        k = ease((t - .9) / .7)
        if k > 0:
            y = int(scene["_code_y"] + (1 - k) * 40)
            mask = card.split()[3].point(lambda v: int(v * k))
            im.paste(card, (96, y), mask)
    return im


def main(rec: Path, out: Path) -> None:
    tmp = Path(tempfile.mkdtemp())
    audio, timeline = [], []
    for k, s in enumerate(SCENES):
        vo = narrate(s["vo"], tmp, k)
        lead, tail = int(.45 * 48000), int(.9 * 48000)
        seg = np.concatenate([np.zeros(lead, np.int16), vo, np.zeros(tail, np.int16)])
        audio.append(seg); timeline.append(len(seg) / 48000)
    wav = tmp / "vo.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000); w.writeframes(np.concatenate(audio).tobytes())

    writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", audio_path=str(wav), audio_codec="aac",
                                         quality=None, output_params=["-crf", "19", "-preset", "medium", "-movflags", "+faststart", "-shortest"], macro_block_size=8)
    writer.send(None)
    prev_last = None
    ci = -1
    for k, (s, dur) in enumerate(zip(SCENES, timeline)):
        if s.get("kind") != "title":
            ci += 1
        base = base_layer(s, ci)
        seq = frames_for(s, rec) if s.get("rec") else []
        card = code_card(*s["code"]) if s.get("code") else None
        n = int(round(dur * FPS))
        for f in range(n):
            t = f / FPS
            fr = render_frame(s, base, t, dur, seq, card)
            if prev_last is not None and t < .45:
                fr = Image.blend(prev_last, fr, ease(t / .45))
            writer.send(np.asarray(fr).tobytes())
            if f == n - 1:
                prev_last = fr
        print(f"scene {k + 1}/{len(SCENES)} · {dur:.1f}s", flush=True)
    writer.close()
    print(f"wrote {out} · {sum(timeline):.1f}s")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
