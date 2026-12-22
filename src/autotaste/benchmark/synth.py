"""Seeded synthetic tracks with known tempo, beats, key and chords.

These are test signals, not music samples: they cover rhythmic and harmonic conditions
(steady, swung, triple metre, rubato, beatless), not the sound of real recordings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from ..audio import Audio
from ..dsp import integrated_loudness, true_peak_db
from ..tonal import NOTES

SR = 44100


@dataclass(frozen=True)
class Style:
    bpm: float
    meter: int = 4
    minor: bool = False
    pulse: str = "steady"  # steady | rubato | none
    swing: float = 0.5
    lufs: float = -14


STYLES = {
    "house": Style(124, minor=True, lufs=-10),
    "drum_and_bass": Style(172, minor=True, lufs=-9),
    "hip_hop": Style(88, minor=True, swing=0.58, lufs=-11),
    "rock": Style(120, lufs=-11),
    "jazz_waltz": Style(144, meter=3, swing=0.66, lufs=-18),
    "acoustic_ballad": Style(76, lufs=-18),
    "rubato_piano": Style(72, minor=True, pulse="rubato", lufs=-22),
    "ambient": Style(60, pulse="none", lufs=-20),
}
BEATLESS = {"rubato_piano", "ambient"}


@dataclass
class Fixture:
    audio: Audio
    style: str
    seed: int
    bpm: float | None  # None when there is no constant tempo
    beats: np.ndarray
    downbeats: np.ndarray
    key: str
    chords: list[tuple[float, float, str]]

    @property
    def name(self) -> str:
        return f"{self.style}-{self.seed}"


def _hz(midi):
    return 440 * 2 ** ((np.asarray(midi) - 69) / 12)


def _note(midi, dur, timbre, rng):
    t = np.arange(int(dur * SR)) / SR
    f = float(_hz(midi))
    attack, decay, power, partials = {
        "pad": (0.25, None, 1.3, 10),
        "piano": (0.004, 1.1, 1.2, 12),
        "bass": (0.006, 0.7, 1.5, 8),
        "pluck": (0.003, 0.45, 1.0, 14),
        "guitar": (0.005, 1.5, 0.8, 16),
    }[timbre]
    y = np.zeros_like(t)
    for h in range(1, partials + 1):
        if f * h > 15000:
            break
        env = 1.0 if decay is None else np.exp(-t * (1 + 0.35 * (h - 1)) / decay)
        y += h**-power * env * np.sin(2 * np.pi * f * h * t + rng.uniform(0, 2 * np.pi))
    if timbre == "guitar":
        y = np.tanh(3 * y) * 0.6
    release = 0.4 if timbre == "pad" else 0.03
    y *= np.minimum(1, t / attack) * np.minimum(1, (dur - t) / min(release, dur / 2))
    return y


def _drum(kind, rng):
    n = {"kick": 0.28, "snare": 0.2, "hat": 0.06, "ride": 0.35}[kind]
    t = np.arange(int(n * SR)) / SR
    fade = np.minimum(1, (n - t) / 0.01)
    noise = rng.standard_normal(len(t))
    if kind == "kick":
        phase = 2 * np.pi * np.cumsum(48 + 110 * np.exp(-t / 0.02)) / SR
        return np.sin(phase) * np.exp(-t / 0.09) * fade
    if kind == "snare":
        body = 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
        return (body + 0.5 * noise * np.exp(-t / 0.06)) * fade
    sos = signal.butter(4, 7000, "highpass", fs=SR, output="sos")
    return signal.sosfilt(sos, noise) * np.exp(-t / (0.018 if kind == "hat" else 0.1)) * fade


class _Bus:
    def __init__(self, n):
        self.x = np.zeros((2, n))

    def add(self, y, t, gain=1.0, pan=0.0):
        i = int(round(t * SR))
        n = min(len(y), self.x.shape[1] - i)
        if n <= 0:
            return
        angle = (pan + 1) * np.pi / 4
        self.x[0, i : i + n] += gain * np.cos(angle) * y[:n]
        self.x[1, i : i + n] += gain * np.sin(angle) * y[:n]


# Steps are sixteenths of a 4/4 bar or swung eighths of a 3/4 bar.
_DRUMS = {
    "house": {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [2, 6, 10, 14]},
    "drum_and_bass": {"kick": [0, 10], "snare": [4, 12], "hat": list(range(0, 16, 2))},
    "hip_hop": {"kick": [0, 7, 10], "snare": [4, 12], "hat": list(range(0, 16, 2))},
    "rock": {"kick": [0, 8, 10], "snare": [4, 12], "hat": list(range(0, 16, 2))},
}


def render(
    style: str,
    seed: int = 0,
    duration: float = 32.0,
    bpm: float | None = None,
    root: int | None = None,
) -> Fixture:
    """Render one track. `root` is the tonic pitch class (0 = C)."""
    s = STYLES[style]
    rng = np.random.default_rng([seed, list(STYLES).index(style)])
    bpm = bpm or round(s.bpm * rng.uniform(0.96, 1.04), 1)
    root = int(rng.integers(12)) if root is None else root % 12
    n_beats = int(duration * bpm / 60) + 2 * s.meter
    period = np.full(n_beats, 60 / bpm)
    if s.pulse == "rubato":
        period *= 1 + 0.22 * np.sin(np.arange(n_beats) * 2 * np.pi / 7.3 + rng.uniform(0, 6))
        period *= rng.uniform(0.92, 1.08, n_beats)
    beat = np.concatenate([[0], np.cumsum(period)])
    at = lambda b: float(np.interp(b, np.arange(len(beat)), beat))  # noqa: E731

    prog = [[0, 5, 3, 4], [0, 3, 4, 0], [0, 4, 5, 3]][int(rng.integers(3))]
    scale = [0, 2, 3, 5, 7, 8, 10] if s.minor else [0, 2, 4, 5, 7, 9, 11]
    bus = _Bus(int(duration * SR) + SR * 4)
    drums = _Bus(bus.x.shape[1])
    kit = {k: _drum(k, rng) for k in ("kick", "snare", "hat", "ride")}
    chord_list = []
    bars = n_beats // s.meter
    for bar in range(bars):
        t0, t1 = at(bar * s.meter), at((bar + 1) * s.meter)
        if t0 >= duration:
            break
        degree = prog[bar % 4]
        triad = [scale[(degree + k) % 7] + 12 * ((degree + k) // 7) for k in (0, 2, 4)]
        quality = "maj" if triad[1] - triad[0] == 4 else "min"
        chord_list.append((t0, min(t1, duration), f"{NOTES[(root + triad[0]) % 12]}:{quality}"))
        base = 48 + root
        full = (bar // 8) % 2 == 1 or bar % 8 >= 4  # sections alternate in density
        if style in ("house", "drum_and_bass", "hip_hop", "ambient"):
            length = t1 - t0 + (0.6 if style == "ambient" else 0)
            for k, p in enumerate(triad):
                for detune in (-0.04, 0.04):
                    bus.add(
                        _note(base + 12 + p + detune, length, "pad", rng),
                        t0,
                        0.10,
                        pan=(k - 1) * 0.4 + detune * 8,
                    )
        if style == "ambient":
            bus.add(_note(base - 12 + triad[0], t1 - t0 + 0.6, "pad", rng), t0, 0.2)
            continue
        steps = 16 if s.meter == 4 else 6
        for i in range(steps):
            pos = i / (4 if s.meter == 4 else 2)
            whole = np.floor(pos * 2) / 2 if s.meter == 4 else np.floor(pos)
            if s.swing != 0.5:
                unit = 1.0
                frac = pos - np.floor(pos)
                pos = np.floor(pos) + unit * (
                    frac * 2 * s.swing
                    if frac <= 0.5
                    else s.swing + (frac - 0.5) * 2 * (1 - s.swing)
                )
            t = at(bar * s.meter + pos)
            if t >= duration:
                break
            for name, pattern in _DRUMS.get(style, {}).items():
                if i in pattern and (name != "hat" or full):
                    drums.add(
                        kit[name],
                        t,
                        {"kick": 0.9, "snare": 0.45, "hat": 0.2}[name],
                        pan=0.25 if name == "hat" else 0,
                    )
            bass = base - 12 + triad[0]
            if style == "house" and i % 4 == 2:
                bus.add(_note(bass, 0.22, "bass", rng), t, 0.4)
            elif style == "drum_and_bass" and i in (0, 6, 10):
                bus.add(_note(bass, 0.35, "bass", rng), t, 0.4)
            elif style == "hip_hop" and i in (0, 7, 10):
                bus.add(_note(bass, 0.5, "bass", rng), t, 0.45)
            elif style == "rock" and i % 2 == 0:
                bus.add(_note(bass, 0.24, "bass", rng), t, 0.3)
                if i % 8 == 0:
                    for k, p in enumerate(triad):
                        bus.add(
                            _note(base + p, (t1 - t0) / 2, "guitar", rng), t, 0.09, k * 0.5 - 0.5
                        )
            elif style == "jazz_waltz":
                if i % 2 == 0:
                    drums.add(kit["ride"], t, 0.12, 0.3)
                    walk = triad[(i // 2) % 3]
                    bus.add(_note(base - 12 + walk, 0.38, "bass", rng), t, 0.35)
                elif full:
                    drums.add(kit["hat"], t, 0.10, 0.3)
                if i in (2, 4):
                    for k, p in enumerate(triad):
                        bus.add(_note(base + 12 + p, 0.3, "piano", rng), t, 0.1, k * 0.4 - 0.4)
            elif style == "acoustic_ballad" and i % 2 == 0:
                p = [0, 1, 2, 1, 0, 2, 1, 2][i // 2]
                bus.add(
                    _note(base + triad[p], 1.0, "pluck", rng), t, 0.3 if i % 4 == 0 else 0.18, -0.2
                )
                if i % 8 == 0:
                    bus.add(_note(bass, 1.4, "bass", rng), t, 0.3)
            elif style == "rubato_piano" and i % 4 == 0:
                for k, p in enumerate(triad if i == 0 else [triad[int(rng.integers(3))] + 12]):
                    bus.add(_note(base + p, 1.6, "piano", rng), t, 0.2, k * 0.2 - 0.2)
            if (
                full
                and style != "rubato_piano"
                and i % 4 == 0
                and whole == pos
                and rng.random() < 0.6
            ):
                note = triad[int(rng.integers(3))]
                bus.add(_note(base + 24 + note, 0.35, "pluck", rng), t, 0.10, 0.3)

    n = int(duration * SR)
    x = (bus.x + drums.x)[:, :n]
    x += 1e-5 * rng.standard_normal(x.shape)
    fade = int(0.02 * SR)
    x[:, -fade:] *= np.linspace(1, 0, fade)
    audio = Audio(master(x, s.lufs), SR)
    inside = beat[beat < duration]
    if s.pulse == "none":
        inside = np.array([])
    return Fixture(
        audio,
        style,
        seed,
        bpm if s.pulse == "steady" else None,
        inside,
        inside[:: s.meter],
        f"{NOTES[root]} {'minor' if s.minor else 'major'}",
        chord_list,
    )


def master(x: np.ndarray, lufs: float, ceiling_db: float = -1.5) -> np.ndarray:
    """Set integrated loudness; reduce gain if the true peak would exceed the ceiling."""
    x = np.asarray(x, dtype=np.float64)
    a = Audio(x, SR)
    gain = min(lufs - integrated_loudness(a), ceiling_db - true_peak_db(a))
    return (x * 10 ** (gain / 20)).astype(np.float32)


@dataclass
class Mix:
    """A two-track transition with the ground truth needed to score it."""

    audio: Audio
    a: Fixture
    b: Fixture
    start: float
    end: float
    b_mix_time: float  # mix time at which track B's first sample plays
    a_rendered: Audio
    b_rendered: Audio


def transition(
    a: Fixture,
    b: Fixture,
    start_beat: int = 32,
    beats: int = 16,
    offset_ms: float = 0.0,
    offset_beats: int = 0,
    b_gain_db: float = 0.0,
    bass_swap: bool = True,
    cut: bool = False,
    gap: float = 0.0,
) -> Mix:
    """Crossfade from a to b starting on beat `start_beat` of a, with controlled errors."""
    if len(a.beats) <= start_beat + beats:
        raise ValueError("track a is too short for this transition")
    start, end = float(a.beats[start_beat]), float(a.beats[start_beat + beats])
    shift = start + offset_ms / 1000 + offset_beats * 60 / a.bpm if a.bpm else start
    i = int(round(shift * SR))
    n = i + b.audio.samples.shape[1]
    t = np.arange(n) / SR
    fade = np.clip((t - start) / (end - start), 0, 1)
    if cut:
        fade = (t >= start).astype(float)
    xa, xb = np.zeros((2, n)), np.zeros((2, n))
    m = min(n, a.audio.samples.shape[1])
    xa[:, :m] = a.audio.samples[:, :m]
    xb[:, i:] = b.audio.samples
    xb *= 10 ** (b_gain_db / 20)
    ga, gb = np.cos(fade * np.pi / 2), np.sin(fade * np.pi / 2)
    if bass_swap and not cut:
        sos = signal.butter(4, 180, "lowpass", fs=SR, output="sos")
        swap = np.clip((t - (start + end) / 2) / 0.05, 0, 1)
        la, lb = signal.sosfiltfilt(sos, xa), signal.sosfiltfilt(sos, xb)
        ya, yb = la * (1 - swap) + (xa - la) * ga, lb * swap + (xb - lb) * gb
    else:
        ya, yb = xa * ga, xb * gb
    if gap:
        middle = start if cut else (start + end) / 2
        silent = np.abs(t - middle) < gap / 2
        xa, xb, ya, yb = (np.where(silent, 0, x) for x in (xa, xb, ya, yb))
    peak = max(1.0, np.abs(ya + yb).max() / 0.84)
    return Mix(
        Audio((ya + yb) / peak, SR),
        a,
        b,
        start,
        start if cut else end,
        i / SR,
        Audio(xa / peak, SR),
        Audio(xb / peak, SR),
    )
