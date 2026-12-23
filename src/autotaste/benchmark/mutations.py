"""Controlled modifications with a known effect.

`targets` maps a metric to the sign of the change the mutation must cause. That is a statement
about the measurement, not about musical quality.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
import soxr
from scipy import signal
from scipy.ndimage import maximum_filter1d

from ..audio import Audio
from .synth import Fixture


@dataclass(frozen=True)
class Mutation:
    name: str
    group: str  # technical | musical | neutral
    levels: tuple[float, ...]
    unit: str
    apply: Callable[[Fixture, float, np.random.Generator], np.ndarray | Audio]
    targets: dict[str, int] = field(default_factory=dict)
    needs_beat: bool = False

    def __call__(self, fx: Fixture, level: float, seed: int = 0) -> Audio:
        out = self.apply(fx, level, np.random.default_rng([seed, fx.seed, int(abs(level) * 1000)]))
        return out if isinstance(out, Audio) else Audio(out, fx.audio.sr)


MUTATIONS: dict[str, Mutation] = {}


def mutation(name, group, levels, unit, targets=None, needs_beat=False):
    def wrap(fn):
        MUTATIONS[name] = Mutation(name, group, tuple(levels), unit, fn, targets or {}, needs_beat)
        return fn

    return wrap


def _spots(fx, count, rng, margin=1.0):
    """Evenly spread positions with jitter, in samples."""
    d = fx.audio.duration - 2 * margin
    t = margin + (np.arange(count) + rng.uniform(0.2, 0.8, count)) * d / count
    return (t * fx.audio.sr).astype(int)


def warp(x: np.ndarray, sr: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Move time `src` to time `dst` (both increasing) by resampling."""
    t = np.arange(int(dst[-1] * sr)) / sr
    pos = np.interp(t, dst, src) * sr
    return np.stack([np.interp(pos, np.arange(len(c)), c) for c in x])


# --- technical -----------------------------------------------------------------------------------


@mutation("clipping", "technical", (1, 3, 6, 12), "dB", {"clipped_samples_pct": 1})
def _clipping(fx, level, rng):
    x = fx.audio.samples
    limit = np.abs(x).max() / 10 ** (level / 20)
    return np.clip(x, -limit, limit)


@mutation("dropouts", "technical", (1, 3, 6), "count", {"dropout_count": 1})
def _dropouts(fx, level, rng):
    x = fx.audio.samples.copy()
    for i in _spots(fx, int(level), rng):
        x[:, i : i + int(0.05 * fx.audio.sr)] = 0
    return x


@mutation("clicks", "technical", (1, 4, 12), "count", {"click_count": 1})
def _clicks(fx, level, rng):
    x = fx.audio.samples.copy()
    peak = np.abs(x).max()
    for i in _spots(fx, int(level), rng):
        x[:, i] += 0.7 * peak * rng.choice([-1, 1])
    return x


@mutation("stutter", "technical", (1, 3, 6), "count", {"stutter_count": 1})
def _stutter(fx, level, rng):
    x = fx.audio.samples.copy()
    n = int(0.12 * fx.audio.sr)
    for i in _spots(fx, int(level), rng):
        x[:, i : i + 8 * n] = np.tile(x[:, i - n : i], 8)[:, : x.shape[1] - i]
    return x


def _then_mp3(name, level, fx, rng):
    """The fault, then MP3 at about 140 kb/s."""
    return _mp3_coded(Audio(MUTATIONS[name].apply(fx, level, rng), fx.audio.sr), 0.2)


@mutation("mp3_clipping", "technical", (3, 6, 12), "dB", {"flat_peaks_pct": 1})
def _mp3_clipping(fx, level, rng):
    return _then_mp3("clipping", level, fx, rng)


@mutation("mp3_dropouts", "technical", (1, 3, 6), "count", {"dropout_count": 1})
def _mp3_dropouts(fx, level, rng):
    return _then_mp3("dropouts", level, fx, rng)


@mutation("mp3_clicks", "technical", (1, 4, 12), "count", {"click_count": 1})
def _mp3_clicks(fx, level, rng):
    return _then_mp3("clicks", level, fx, rng)


@mutation("level_jump", "technical", (3, 6, 12), "dB", {"max_level_jump_lu": 1})
def _level_jump(fx, level, rng):
    x = fx.audio.samples.copy()
    x[:, : x.shape[1] // 2] *= 10 ** (-level / 20)
    return x


@mutation("compression", "technical", (2, 4, 20), "ratio", {"psr_db": -1})
def _compression(fx, level, rng):
    x, sr = fx.audio.samples.astype(np.float64), fx.audio.sr
    env = maximum_filter1d(np.abs(x).max(axis=0), int(0.01 * sr))
    env = np.convolve(env, np.hanning(int(0.01 * sr)) / np.hanning(int(0.01 * sr)).sum(), "same")
    db = 20 * np.log10(np.maximum(env, 1e-6))
    over = np.maximum(db - (np.percentile(db, 95) - 12), 0)
    y = x * 10 ** (-over * (1 - 1 / level) / 20)
    return y * np.abs(x).max() / np.abs(y).max()


@mutation("noise", "technical", (40, 25, 10), "dB SNR", {"spectral_tilt_db_oct": 1})
def _noise(fx, level, rng):
    x = fx.audio.samples
    rms = np.sqrt(np.mean(x**2))
    y = x + rng.standard_normal(x.shape) * rms * 10 ** (-level / 20)
    return y * np.abs(x).max() / np.abs(y).max()


@mutation("lowpass", "technical", (6000, 4500, 3000), "Hz", {"bandwidth_hz": -1})
def _lowpass(fx, level, rng):
    sos = signal.butter(10, level, "lowpass", fs=fx.audio.sr, output="sos")
    return signal.sosfiltfilt(sos, fx.audio.samples)


@mutation("bass_boost", "technical", (3, 6, 12), "dB", {"low_share": 1})
def _bass_boost(fx, level, rng):
    sos = signal.butter(2, 150, "lowpass", fs=fx.audio.sr, output="sos")
    x = fx.audio.samples
    y = x + signal.sosfiltfilt(sos, x) * (10 ** (level / 20) - 1)
    return y * np.abs(x).max() / np.abs(y).max()


@mutation(
    "phase_inversion",
    "technical",
    (0.3, 0.6, 1.0),
    "amount",
    {"phase_correlation": -1, "mono_loss_db": 1, "low_phase_correlation": -1},
)
def _phase(fx, level, rng):
    left, right = fx.audio.samples
    return np.stack([left, (1 - level) * right - level * left])


# --- musical ------------------------------------------------------------------------------------


@mutation("detune", "musical", (10, 20, 35), "cents", {"tuning_cents": 1})
def _detune(fx, level, rng):
    sr = fx.audio.sr
    return soxr.resample(fx.audio.samples.T, sr * 2 ** (level / 1200), sr).T


@mutation("transposed_layer", "musical", (-18, -9, 0), "dB", {"key_margin": -1, "roughness": 1})
def _transposed(fx, level, rng):
    x, sr = fx.audio.samples, fx.audio.sr
    y = soxr.resample(np.tile(x, 2).T, sr * 2 ** (1 / 12), sr).T[:, : x.shape[1]]
    z = x + y * 10 ** (level / 20)
    return z * np.abs(x).max() / np.abs(z).max()


@mutation("timing_jitter", "musical", (8, 16, 32), "ms", {"timing_jitter_ms": 1}, needs_beat=True)
def _jitter(fx, level, rng):
    b = fx.beats[1:]
    b = b[b < fx.audio.duration - 0.2]
    moved = b + np.clip(rng.normal(0, level / 1000, len(b)), -0.1, 0.1)
    end = fx.audio.duration
    return warp(fx.audio.samples, fx.audio.sr, np.r_[0, b, end], np.r_[0, moved, end])


@mutation("tempo_drift", "musical", (3, 6, 12), "%", {"tempo_variation_pct": 1}, needs_beat=True)
def _drift(fx, level, rng):
    t = np.linspace(0, fx.audio.duration, 400)
    speed = 1 + level / 100 * np.linspace(-1, 1, 400)
    out = np.concatenate([[0], np.cumsum(np.diff(t) / speed[1:])])
    return warp(fx.audio.samples, fx.audio.sr, t, out)


@mutation("segment_shuffle", "musical", (8, 4, 2), "s", {"beat_break_count": 1}, needs_beat=True)
def _shuffle(fx, level, rng):
    x, sr = fx.audio.samples, fx.audio.sr
    n = int(level * sr)
    parts = [x[:, i : i + n] for i in range(0, x.shape[1] - n + 1, n)]
    order = rng.permutation(len(parts))
    ramp = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.005 * sr))
    return np.concatenate([parts[i] * ramp for i in order], axis=1)


# --- neutral: metrics should not move -------------------------------------------------------------


@mutation("polarity", "neutral", (1,), "")
def _polarity(fx, level, rng):
    return -fx.audio.samples


@mutation("dither_16bit", "neutral", (1,), "")
def _dither(fx, level, rng):
    x = fx.audio.samples
    noise = (rng.random(x.shape) - rng.random(x.shape)) / 32768
    return np.round((x + noise) * 32767) / 32767


@mutation("trim_start", "neutral", (0.11,), "s")
def _trim(fx, level, rng):
    return fx.audio.samples[:, int(level * fx.audio.sr) :]


@mutation("resample_48k", "neutral", (48000,), "Hz")
def _resample(fx, level, rng):
    return Audio(soxr.resample(fx.audio.samples.T, fx.audio.sr, level).T, int(level))


def _mp3_coded(audio: Audio, level: float) -> Audio:

    buf = io.BytesIO()
    sf.write(buf, audio.samples.T, audio.sr, format="MP3", compression_level=level)
    buf.seek(0)
    y, sr = sf.read(buf, dtype="float32", always_2d=True)
    return Audio(y.T, sr)


@mutation("mp3", "neutral", (0.0,), "level")
def _mp3(fx, level, rng):
    return _mp3_coded(fx.audio, level)


@mutation("gain", "neutral", (-6,), "dB")
def _gain(fx, level, rng):
    return fx.audio.samples * 10 ** (level / 20)
