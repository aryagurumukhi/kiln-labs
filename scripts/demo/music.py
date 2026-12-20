"""Original, calm background score for the walkthrough (synthesised, no samples).

D major 9 → B minor 9 → G major 9 → A sus, two bars each at ~66 BPM:
a warm low-passed pad, a sparse felt-piano arpeggio, a soft sub, a long
room reverb, and quiet UI ticks on every cursor click.

    write_score(seconds, click_times, "out.wav")
"""

from __future__ import annotations

import wave

import numpy as np
from scipy.signal import fftconvolve, lfilter

SR = 48000
BPM = 66
BEAT = 60 / BPM
BAR = 4 * BEAT
CHORDS = [  # MIDI notes: pad voicing, root for the sub
    ([62, 66, 69, 73, 76], 38),   # Dmaj9
    ([59, 62, 66, 69, 73], 35),   # Bm9
    ([55, 59, 62, 66, 69], 31),   # Gmaj9
    ([57, 62, 64, 69, 71], 33),   # A sus2/4
]
ARP = [0, 2, 4, 3, 1, 3, 2, 4]  # which chord tone, per half-bar step


def hz(m: float) -> float:
    return 440 * 2 ** ((m - 69) / 12)


def lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    a = np.exp(-2 * np.pi * cutoff / SR)
    return lfilter([1 - a], [1, -a], x)


def pad_voice(f: float, n: int, rng) -> np.ndarray:
    t = np.arange(n) / SR
    out = np.zeros(n)
    for det in (-.06, 0, .07):           # three slightly detuned voices
        ph = rng.uniform(0, 2 * np.pi)
        for h in range(1, 7):            # soft saw: 1/h harmonics
            out += np.sin(2 * np.pi * f * (1 + det / 100) * h * t + ph * h) / h
    return out


def piano(f: float, dur: float, vel: float) -> np.ndarray:
    n = int(dur * SR); t = np.arange(n) / SR
    tone = np.zeros(n)
    for h, a in ((1, 1.0), (2, .42), (3, .16), (4, .07)):
        tone += a * np.sin(2 * np.pi * f * h * t) * np.exp(-t * (2.2 + 1.6 * h))
    att = np.minimum(1, t / .006)
    return vel * tone * att


def tick() -> np.ndarray:
    """A soft, woody UI click."""
    n = int(.09 * SR); t = np.arange(n) / SR
    body = np.sin(2 * np.pi * 1850 * t) * np.exp(-t * 95) + .5 * np.sin(2 * np.pi * 930 * t) * np.exp(-t * 60)
    noise = np.random.default_rng(3).normal(0, 1, n) * np.exp(-t * 240) * .25
    return lowpass(body + noise, 5200) * .5


def reverb(x: np.ndarray, seconds: float = 3.2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed); n = int(seconds * SR); t = np.arange(n) / SR
    ir = rng.normal(0, 1, n) * np.exp(-t * 2.4); ir = lowpass(ir, 3800); ir /= np.sqrt(np.sum(ir ** 2))
    return fftconvolve(x, ir)[: len(x)]


def write_score(seconds: float, clicks: list[float], path: str) -> None:
    n = int(seconds * SR); rng = np.random.default_rng(11)
    pad, keys, sub = np.zeros(n), np.zeros(n), np.zeros(n)
    seg = 2 * BAR; ns = int(seg * SR); fade = int(1.6 * SR)
    k = 0
    while k * seg < seconds:
        notes, root = CHORDS[k % len(CHORDS)]
        s0 = int(k * seg * SR); e = min(n, s0 + ns + fade); m = e - s0
        env = np.ones(m); a = min(fade, m); env[:a] = np.linspace(0, 1, a) ** 1.5; env[-a:] *= np.linspace(1, 0, a) ** 1.5
        p = sum(pad_voice(hz(x), m, rng) for x in notes) / len(notes)
        pad[s0:e] += lowpass(p, 820) * env
        t = np.arange(m) / SR
        sub[s0:e] += np.sin(2 * np.pi * hz(root) * t) * env
        for step in range(8):            # felt-piano arpeggio, a note every half bar... sparsely
            if (k + step) % 3 == 2:
                continue
            at = s0 + int(step * BEAT * SR)
            if at >= n:
                break
            note = notes[ARP[step]] + 12
            v = piano(hz(note), 3.2, .5 + .25 * rng.random())
            end = min(n, at + len(v)); keys[at:end] += v[: end - at]
        k += 1
    mix = .34 * pad + .30 * lowpass(keys, 3200) + .22 * sub
    left = .78 * mix + .42 * reverb(mix, seed=1)
    right = .78 * mix + .42 * reverb(mix, seed=2)
    tk = tick()
    for c in clicks:                     # quiet UI ticks, slightly panned
        i = int(c * SR)
        if 0 <= i < n:
            j = min(n, i + len(tk)); left[i:j] += .55 * tk[: j - i]; right[i:j] += .45 * tk[: j - i]
    st = np.stack([left, right], axis=1)
    st /= np.max(np.abs(st)) + 1e-9
    st *= 10 ** (-9 / 20)                # leave headroom; it should sit low
    fi, fo = int(2.5 * SR), int(4.0 * SR)
    st[:fi] *= np.linspace(0, 1, fi)[:, None]; st[-fo:] *= np.linspace(1, 0, fo)[:, None]
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((st * 32767).astype(np.int16).tobytes())


if __name__ == "__main__":
    write_score(30, [5, 8, 12], "/tmp/kiln_music_test.wav")
