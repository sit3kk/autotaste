"""Pulse, beat and grid estimation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec

import librosa
import numpy as np
from scipy import signal

from .audio import Audio

SR, HOP = 22050, 128
FPS = SR / HOP


def onset_envelope(audio: Audio, fmin: float = 30, fmax: float = 10000) -> np.ndarray:
    """Half-wave rectified log-mel flux at 172 frames per second."""

    def compute() -> np.ndarray:
        s = librosa.feature.melspectrogram(
            y=audio.mono(SR), sr=SR, n_fft=1024, hop_length=HOP, n_mels=40, fmin=fmin, fmax=fmax
        )
        s = librosa.power_to_db(s, ref=1.0, amin=1e-7, top_db=None)
        d = np.maximum(s[:, 2:] - s[:, :-2], 0).mean(axis=0)
        return np.concatenate([[0], d, [0]])

    return audio.memo(("onset", fmin, fmax), compute)


def pulse_clarity(env: np.ndarray, lo_bpm: float = 40, hi_bpm: float = 240) -> float:
    """Peak of the normalized onset autocorrelation in the beat range, compensated for overlap."""
    x = env - env.mean()
    n = len(x)
    if n < 2 * FPS * 60 / lo_bpm or x.std() < 1e-3:
        return 0.0
    x = np.convolve(x, np.hanning(25), "same")  # tolerate about 30 ms of loose timing
    ac = signal.correlate(x, x, method="fft")[n - 1 :]
    lags = np.arange(n)
    ac = ac / (ac[0] * (1 - lags / n) + 1e-12)
    lo, hi = int(FPS * 60 / hi_bpm), int(FPS * 60 / lo_bpm)
    return float(np.clip(ac[lo:hi].max(), 0, 1))


@dataclass
class Beats:
    times: np.ndarray
    downbeats: np.ndarray | None  # None when the backend does not estimate them
    clarity: float
    backend: str

    @property
    def bpm(self) -> float | None:
        if len(self.times) < 4:
            return None
        # Averaging over several beats removes the frame quantization of the tracker.
        k = min(8, len(self.times) - 1)
        return float(60 * k / np.median(self.times[k:] - self.times[:-k]))


def fill_missing(t: np.ndarray) -> np.ndarray:
    """Insert skipped beats when intervals are whole multiples of a common short interval."""
    if len(t) < 8:
        return t
    ibi = np.diff(t)
    short = np.percentile(ibi, 10)
    near = np.abs(ibi / short - 1) < 0.15
    base = np.median(ibi[near]) if near.any() else 0
    if base < 0.25 or near.mean() < 0.2:
        return t
    k = np.maximum(1, np.round(ibi / base))
    if (np.abs(ibi / (k * base) - 1) < 0.12).mean() < 0.9 or k.max() > 4:
        return t
    return np.interp(np.arange(k.sum() + 1), np.concatenate([[0], np.cumsum(k)]), t)


@lru_cache(maxsize=2)
def _beat_this(device: str):
    from beat_this.inference import Audio2Beats

    return Audio2Beats("final0", device)


def resolve_backend(name: str) -> str:
    if name == "auto":
        return "beat_this" if find_spec("beat_this") else "onset"
    if name not in ("beat_this", "onset"):
        raise ValueError(f"unknown beat backend {name!r}")
    return name


def dp_beats(env: np.ndarray, start_bpm: float = 120, tightness: float = 400) -> np.ndarray:
    """Beat frames by dynamic programming (Ellis, 2007).

    Not librosa.beat.beat_track: it crashes in numba 0.67 and 0.68.
    """
    n = len(env)
    x = env - env.mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * n)) ** 2)[:n] / np.arange(n, 0, -1)
    lags = np.arange(int(60 * FPS / 240), min(int(60 * FPS / 40) + 1, n // 4))
    if len(lags) < 3:
        return np.array([])
    # A beat also repeats at two and four times its period; a syncopation does not.
    comb = ac[lags] + ac[2 * lags] + ac[4 * lags]
    score = comb * np.exp(-0.5 * np.log2(60 * FPS / lags / start_bpm) ** 2)
    period = float(lags[score.argmax()])

    k = np.arange(-int(period), int(period) + 1)
    local = np.convolve(env / (env.std() + 1e-9), np.exp(-0.5 * (k * 32 / period) ** 2), "same")
    gaps = np.arange(int(round(2 * period)), int(round(period / 2)) - 1, -1)
    cost = -tightness * np.log(gaps / period) ** 2
    total, back = local.copy(), np.full(n, -1)
    for i in range(gaps[-1], n):
        past = i - gaps
        ok = past >= 0
        v = total[past[ok]] + cost[ok]
        j = int(v.argmax())
        total[i], back[i] = local[i] + v[j], past[ok][j]
    peaks = np.flatnonzero((total[1:-1] > total[:-2]) & (total[1:-1] >= total[2:])) + 1
    if not len(peaks):
        return np.array([])
    i = int(peaks[total[peaks] >= 0.5 * np.median(total[peaks])][-1])
    beats = []
    while i >= 0:
        beats.append(i)
        i = int(back[i])
    return np.array(beats[::-1])


def track_beats(audio: Audio, backend: str = "auto", device: str = "cpu") -> Beats:
    backend = resolve_backend(backend)

    def compute() -> Beats:
        env = onset_envelope(audio)
        clarity = pulse_clarity(env)
        if backend == "beat_this":
            beats, downs = _beat_this(device)(audio.mono(SR), SR)
            return Beats(fill_missing(np.asarray(beats)), np.asarray(downs), clarity, backend)
        if env.max() < 1e-3:
            return Beats(np.array([]), None, clarity, backend)
        return Beats(dp_beats(env) / FPS, None, clarity, backend)

    return audio.memo(("beats", backend), compute)


@dataclass
class Grid:
    """Constant-tempo beat model fitted to detected beats: time = phase + index * period."""

    period: float
    phase: float
    residual: float  # RMS deviation of beats from the model, seconds
    n: int
    mean_index: float
    var_index: float

    @property
    def bpm(self) -> float:
        return 60 / self.period

    def index(self, t):
        return (np.asarray(t) - self.phase) / self.period

    def error_at(self, t: float) -> float:
        """Standard error of the predicted beat time around t, seconds."""
        k = float(self.index(t))
        return self.residual * np.sqrt(1 / self.n + (k - self.mean_index) ** 2 / self.var_index)


def fit_grid(times: np.ndarray, min_beats: int = 8) -> Grid | None:
    """Least-squares grid with outlier rejection. None if beats do not follow one tempo."""
    if len(times) < min_beats:
        return None
    ibi = np.diff(times)
    k = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(ibi / np.median(ibi))))])
    keep = np.ones(len(times), bool)
    for _ in range(3):
        period, phase = np.polyfit(k[keep], times[keep], 1)
        r = times - (phase + k * period)
        limit = max(3 * 1.4826 * np.median(np.abs(r[keep])), 0.005)
        keep = np.abs(r) <= limit
        if keep.sum() < min_beats:
            return None
    period, phase = np.polyfit(k[keep], times[keep], 1)
    residual = float(np.sqrt(np.mean((times[keep] - phase - k[keep] * period) ** 2)))
    if keep.mean() < 0.6 or residual > 0.06 * period:
        return None
    var = float(((k[keep] - k[keep].mean()) ** 2).sum())
    return Grid(float(period), float(phase), residual, int(keep.sum()), float(k[keep].mean()), var)


def phase_offset(a: Grid, b: Grid, t: float) -> float:
    """Signed time from a's beat to b's nearest beat around time t, in seconds."""
    period = min(a.period, b.period)
    d = (t - a.phase) % a.period - (t - b.phase) % b.period
    return float((d + period / 2) % period - period / 2)


def tempo_ratio(a: float, b: float) -> float:
    """b / a after removing half- and double-time differences."""
    r = b / a
    while r > 2**0.5:
        r /= 2
    while r < 2**-0.5:
        r *= 2
    return r


def subdivide(times: np.ndarray) -> np.ndarray:
    """Beats at double rate."""
    return np.interp(np.arange(2 * len(times) - 1) / 2, np.arange(len(times)), times)


def snapped_beats(audio: Audio, beats: Beats) -> np.ndarray:
    """Beats moved to their onset where there is a clear one."""
    on = local_onset_times(onset_envelope(audio), beats.times)
    return on[np.isfinite(on)]


def local_onset_times(env: np.ndarray, beats: np.ndarray, radius: float = 0.07) -> np.ndarray:
    """Snap beats to the strongest onset within `radius`; NaN where there is no clear onset."""
    r = int(radius * FPS)
    floor = np.percentile(env, 75)
    out = np.full(len(beats), np.nan)
    for i, b in enumerate(np.round(beats * FPS).astype(int)):
        lo, hi = max(0, b - r), min(len(env), b + r + 1)
        if hi - lo < 3:
            continue
        j = lo + int(env[lo:hi].argmax())
        if env[j] > floor and 0 < j < len(env) - 1:
            y0, y1, y2 = env[j - 1 : j + 2]
            den = y0 - 2 * y1 + y2
            out[i] = (j + (0.5 * (y0 - y2) / den if den < 0 else 0)) / FPS
    return out
