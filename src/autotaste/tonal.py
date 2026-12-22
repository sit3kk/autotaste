"""Chroma, key, chord and roughness estimation."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from .audio import Audio

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl & Kessler (1982) probe-tone profiles.
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
KEYS = [f"{n} major" for n in NOTES] + [f"{n} minor" for n in NOTES]


def _z(m: np.ndarray) -> np.ndarray:
    m = m - m.mean(axis=-1, keepdims=True)
    return m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-12)


KEY_TEMPLATES = _z(np.stack([np.roll(p, i) for p in (MAJOR, MINOR) for i in range(12)]))
_triad = np.zeros((24, 12))
for _i in range(12):
    _triad[_i, [_i, (_i + 4) % 12, (_i + 7) % 12]] = 1
    _triad[12 + _i, [_i, (_i + 3) % 12, (_i + 7) % 12]] = 1
CHORD_TEMPLATES = _z(_triad)
CHORDS = [f"{n}:maj" for n in NOTES] + [f"{n}:min" for n in NOTES]

SR, HOP = 22050, 2048


def tuning_cents(audio: Audio) -> float:
    """Offset from A440 equal temperament in cents, within [-50, 50)."""

    def compute() -> float:
        _, f, frames = magnitude_frames(audio)
        cents, weights = [], []
        for frame in frames[:240]:
            m = np.log(frame + 1e-12)
            i = np.flatnonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:])) + 1
            i = i[(f[i] > 150) & (f[i] < 4000) & (frame[i] > 0.1 * frame.max())]
            a, b, c = m[i - 1], m[i], m[i + 1]
            peak = (i + 0.5 * (a - c) / (a - 2 * b + c)) * f[1]
            cents.append(1200 * np.log2(peak / 440))
            weights.append(np.sqrt(frame[i]))
        cents, weights = np.concatenate(cents), np.concatenate(weights)
        if not weights.sum():
            return 0.0
        hist, edges = np.histogram((cents + 50.5) % 100 - 50.5, 100, (-50.5, 49.5), weights=weights)
        smooth = sum(w * np.roll(hist, k) for k, w in ((-2, 1), (-1, 2), (0, 3), (1, 2), (2, 1)))
        return float(edges[smooth.argmax()] + 0.5)

    return audio.memo("tuning", compute)


def chroma(audio: Audio) -> tuple[np.ndarray, np.ndarray]:
    """Tuning-corrected harmonic CQT chroma: (times, [t, 12]). Silent frames are zero."""

    def compute():
        y = audio.mono(SR)
        if len(y) < SR:
            y = np.pad(y, (0, SR - len(y)))
        y = librosa.effects.harmonic(y, margin=2.0, hop_length=1024, kernel_size=(17, 31))
        c = librosa.feature.chroma_cqt(
            y=y,
            sr=SR,
            hop_length=HOP,
            tuning=tuning_cents(audio) / 100,
            norm=None,
            fmin=librosa.note_to_hz("C2"),
            n_octaves=6,
        ).T
        rms = librosa.feature.rms(y=y, frame_length=4096, hop_length=HOP)[0][: len(c)]
        c[: len(rms)][rms < 1e-4] = 0
        return np.arange(len(c)) * HOP / SR, c

    return audio.memo("chroma", compute)


@dataclass
class Key:
    name: str | None
    correlation: float  # with the best template
    margin: float  # over the best key that is not its relative
    strengths: np.ndarray  # correlation with all 24 templates


def estimate_key(profile: np.ndarray, min_correlation: float = 0.5) -> Key:
    if profile.sum() < 1e-9 or profile.std() < 1e-9:
        return Key(None, 0.0, 0.0, np.zeros(24))
    r = KEY_TEMPLATES @ _z(profile)
    i = int(r.argmax())
    relative = (i + 9) % 12 + 12 if i < 12 else (i - 12 + 3) % 12
    others = np.delete(r, [i, relative])
    name = KEYS[i] if r[i] >= min_correlation else None
    return Key(name, float(r[i]), float(r[i] - others.max()), r)


def key_of(audio: Audio) -> Key:
    _, c = chroma(audio)
    norm = c / (c.sum(axis=1, keepdims=True) + 1e-9)
    return estimate_key(norm.mean(axis=0))


def compatibility(a: Key, b: Key) -> float | None:
    """Correlation of key-strength vectors mapped to [0, 1]; about 0.5 means unrelated."""
    if a.name is None or b.name is None:
        return None
    return float((np.corrcoef(a.strengths, b.strengths)[0, 1] + 1) / 2)


def _viterbi(logp: np.ndarray, stay: float) -> np.ndarray:
    """Best state path when every change of state is equally likely."""
    n, states = logp.shape
    keep, move = np.log(stay), np.log((1 - stay) / (states - 1))
    back = np.zeros((n, states), int)
    v = logp[0]
    for t in range(1, n):
        best = int(v.argmax())
        jump = v[best] + move > v + keep
        back[t] = np.where(jump, best, np.arange(states))
        v = np.where(jump, v[best] + move, v + keep) + logp[t]
    path = np.empty(n, int)
    path[-1] = v.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def chords(audio: Audio, stay: float = 0.9) -> list[tuple[float, float, str | None, float]]:
    """Triad template matching with Viterbi smoothing: (start, end, label, correlation)."""
    t, c = chroma(audio)
    sim = _z(c) @ CHORD_TEMPLATES.T
    score = np.exp(8 * sim)
    prob = score / score.sum(axis=1, keepdims=True)
    path = _viterbi(np.log(prob + 1e-12), stay)
    out, i = [], 0
    step = HOP / SR
    for j in range(1, len(path) + 1):
        if j == len(path) or path[j] != path[i]:
            r = float(sim[i:j, path[i]].mean())
            out.append((i * step, j * step, CHORDS[path[i]] if r > 0.5 else None, r))
            i = j
    return out


def roughness(freqs: np.ndarray, amps: np.ndarray) -> float:
    """Sethares (1993) sensory dissonance of a set of partials, normalized by amplitude."""
    if len(freqs) < 2:
        return 0.0
    i, j = np.triu_indices(len(freqs), 1)
    lo, hi = np.minimum(freqs[i], freqs[j]), np.maximum(freqs[i], freqs[j])
    s = 0.24 / (0.0207 * lo + 18.96)
    x = s * (hi - lo)
    d = np.minimum(amps[i], amps[j]) * (np.exp(-3.5 * x) - np.exp(-5.75 * x))
    return float(d.sum() / amps.sum())


def spectral_peaks(frame: np.ndarray, f: np.ndarray, top: int = 20):
    """Strongest local maxima of a magnitude frame between 60 Hz and 5 kHz."""
    m = frame[1:-1]
    idx = np.flatnonzero((m > frame[:-2]) & (m >= frame[2:])) + 1
    idx = idx[(f[idx] > 60) & (f[idx] < 5000) & (frame[idx] > 0.01 * frame.max())]
    idx = idx[np.argsort(frame[idx])[::-1][:top]]
    return f[idx], frame[idx]


def magnitude_frames(audio: Audio, hop_s: float = 0.25, n_fft: int = 8192):
    """Sparse magnitude frames for roughness: (times, freqs, [t, f])."""

    def compute():
        y = audio.mono(SR)
        y = np.pad(y, (0, max(0, n_fft - len(y))))
        starts = np.arange(0, len(y) - n_fft + 1, int(hop_s * SR))
        w = np.hanning(n_fft)
        m = np.stack([np.abs(np.fft.rfft(y[s : s + n_fft] * w)) for s in starts]) / n_fft
        return (starts + n_fft / 2) / SR, np.fft.rfftfreq(n_fft, 1 / SR), m

    return audio.memo(("mag", hop_s), compute)
