"""Sections, repetition and energy progression."""

from __future__ import annotations

import librosa
import numpy as np
from scipy import signal

from .. import dsp, tonal
from ..evaluator import CTX, NONE, Evaluator, register, spec
from ..schemas import EvaluatorInfo, Severity

STEP = 0.5  # seconds per feature frame


def features(audio) -> tuple[np.ndarray, np.ndarray]:
    """Standardized timbre, harmony and level per half second: (times, [t, d])."""

    def compute():
        y = audio.mono(tonal.SR)
        hop = 512
        mfcc = librosa.feature.mfcc(y=y, sr=tonal.SR, n_mfcc=13, hop_length=hop).T
        tc, c = tonal.chroma(audio)
        c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
        n = max(1, int(audio.duration / STEP))
        edges = np.arange(n + 1) * STEP
        tm = np.arange(len(mfcc)) * hop / tonal.SR

        def pool(t, x):
            i = np.clip(np.digitize(t, edges) - 1, 0, n - 1)
            total = np.zeros((n, x.shape[1]))
            np.add.at(total, i, x)
            return total / np.maximum(np.bincount(i, minlength=n), 1)[:, None]

        m, h = pool(tm, mfcc), pool(tc, c)
        m = (m - m.mean(axis=0)) / (m.std(axis=0).mean() + 1.0)
        return edges[:-1] + STEP / 2, np.hstack([m / np.sqrt(13), h - h.mean(axis=0)])

    return audio.memo("structure", compute)


def self_similarity(x: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    scale = np.median(d[np.triu_indices(len(d), 1)]) if len(d) > 1 else 1.0
    return np.exp(-d / (scale + 1e-9))


def novelty(ssm: np.ndarray, half: int) -> np.ndarray:
    """Foote (2000) checkerboard novelty at each frame boundary."""
    n = len(ssm)
    g = np.exp(-0.5 * (np.linspace(-1, 1, 2 * half) / 0.5) ** 2)
    sign = np.sign(np.arange(2 * half) - half + 0.5)
    kernel = np.outer(g * sign, g * sign)
    kernel /= np.abs(kernel).sum()
    out = np.zeros(n)
    for i in range(half, n - half + 1):
        out[min(i, n - 1)] = (ssm[i - half : i + half, i - half : i + half] * kernel).sum()
    return np.maximum(out, 0)


@register
class Structure(Evaluator):
    info = EvaluatorInfo(
        name="structure",
        version="1",
        category="structure",
        min_duration_s=24.0,
        whole_track=True,
        sample_rate=tonal.SR,
        channels="mono",
        metrics=[
            spec("section_count", "count", CTX, NONE, "Sections between novelty peaks"),
            spec(
                "repetition_ratio",
                "ratio",
                CTX,
                NONE,
                "Share of 4 s passages that recur at least 8 s away",
                (0, 1),
            ),
            spec("energy_range_lu", "LU", CTX, NONE, "P95-P5 of 3 s loudness"),
            spec("energy_trend_lu_min", "LU/min", CTX, NONE, "Linear loudness trend"),
            spec("buildup_count", "count", CTX, NONE, "Sustained rises of 4 LU over 4-32 s"),
        ],
        limitations=[
            "Boundaries mark acoustic change; they are not verse or chorus labels.",
            "Low repetition is normal in through-composed and improvised music.",
        ],
    )

    def run(self, audio, ctx, out):
        t, x = features(audio)
        s = self_similarity(x)
        nov = novelty(s, 16)
        out.curve("structural_novelty", "a.u.", t, nov)
        peaks = signal.find_peaks(
            nov, distance=12, height=max(0.05, nov.mean() + nov.std()), prominence=0.03
        )[0]
        bounds = [float(p * STEP) for p in peaks]
        out.details["boundaries"] = [round(b + audio.start, 2) for b in bounds]
        out.metric("section_count", len(bounds) + 1)

        w, far = 8, 16
        n = len(s) - w + 1
        cum = np.stack(
            [
                np.convolve(np.pad(np.diag(s, k), (0, k)), np.ones(w) / w, "valid")
                for k in range(len(s))
            ]
        )  # [lag, start]
        base = np.median(s[np.triu_indices(len(s), 1)])
        best = np.zeros(n)
        for k in range(far, n):
            m = n - k
            best[:m] = np.maximum(best[:m], cum[k, :m])
            best[k:] = np.maximum(best[k:], cum[k, :m])
        out.metric("repetition_ratio", float((best > base + 0.5 * (1 - base)).mean()))

        tl, p = dsp.block_power(audio, 3.0, hop=0.5)
        level = np.maximum(dsp.lufs(p), -60)
        out.curve("energy", "LUFS", tl, level)
        out.metric("energy_range_lu", np.percentile(level, 95) - np.percentile(level, 5))
        out.metric("energy_trend_lu_min", 60 * np.polyfit(tl, level, 1)[0])
        rises = _rises(tl, level)
        out.metric("buildup_count", len(rises))
        for a, b, gain in rises:
            out.finding(
                "build_up",
                a,
                b,
                f"loudness rises by {gain:.1f} LU",
                kind=CTX,
                severity=Severity.INFO,
                value=gain,
            )


def _rises(t, level, minimum=4.0, tolerance=1.0):
    """Runs where the level climbs by `minimum` without falling back more than `tolerance`."""
    out, lo, hi = [], 0, 0
    for i in range(1, len(level) + 1):
        ended = i == len(level) or level[i] < level[hi] - tolerance
        if not ended and level[i] > level[hi]:
            hi = i
        elif ended or level[i] < level[lo]:
            if level[hi] - level[lo] >= minimum and 4 <= t[hi] - t[lo] <= 32:
                out.append((t[lo], t[hi], level[hi] - level[lo]))
            lo = hi = min(i, len(level) - 1)
    return out
