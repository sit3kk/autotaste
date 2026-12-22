"""Experimental novelty and similarity measures. None of them measures creativity."""

from __future__ import annotations

import numpy as np

from ..evaluator import EXP, NONE, Evaluator, register, spec
from ..schemas import EvaluatorInfo, Severity
from .structure import features


def fingerprint(audio) -> np.ndarray:
    """Transposition-dependent summary of timbre, harmony and their variability."""
    import librosa

    from .. import dsp, tonal

    def compute():
        mfcc = librosa.feature.mfcc(y=audio.mono(tonal.SR), sr=tonal.SR, n_mfcc=20)[1:]
        _, c = tonal.chroma(audio)
        c = c.mean(axis=0) / (c.mean(axis=0).sum() + 1e-9)
        shares = np.array(list(dsp.band_shares(audio).values()))
        return np.concatenate(
            [mfcc.mean(axis=1) / 40, mfcc.std(axis=1) / 40, 3 * (c - 1 / 12), np.sqrt(shares)]
        )

    return audio.memo("fingerprint", compute)


def distance(a, b) -> float:
    return float(np.linalg.norm(fingerprint(a) - fingerprint(b)))


def diversity(clips) -> float | None:
    """Mean pairwise fingerprint distance of a set of outputs."""
    d = [distance(a, b) for i, a in enumerate(clips) for b in clips[i + 1 :]]
    return float(np.mean(d)) if d else None


@register
class Novelty(Evaluator):
    info = EvaluatorInfo(
        name="novelty",
        version="1",
        category="novelty",
        min_duration_s=16.0,
        whole_track=True,
        experimental=True,
        metrics=[
            spec(
                "unexpected_events_per_min",
                "1/min",
                EXP,
                NONE,
                "Moments that differ strongly from everything in the preceding 8 s",
            ),
            spec("reference_distance", "a.u.", EXP, NONE, "Distance to the closest reference"),
        ],
        limitations=[
            "Not an established measure of creativity or quality.",
            "Distances use hand-made timbre and chroma statistics.",
        ],
    )

    def run(self, audio, ctx, out):
        t, x = features(audio)
        n = 16
        gap = np.array(
            [np.linalg.norm(x[max(0, i - n) : i] - x[i], axis=1).min() for i in range(n, len(x))]
        )
        out.curve("surprise", "a.u.", t[n:], gap)
        if len(gap) < 8:
            out.metric("unexpected_events_per_min", None, reason="too short")
        else:
            limit = np.median(gap) + 6 * 1.4826 * np.median(np.abs(gap - np.median(gap)))
            hits = [
                i for i in np.flatnonzero(gap > max(limit, 0.3)) if i == 0 or gap[i - 1] <= limit
            ]
            out.metric("unexpected_events_per_min", 60 * len(hits) / audio.duration)
            for i in hits:
                out.finding(
                    "unexpected_event",
                    t[n + i] - 0.25,
                    t[n + i] + 0.25,
                    kind=EXP,
                    severity=Severity.INFO,
                    message="unlike the preceding 8 s",
                    value=gap[i],
                )
        if ctx.references:
            out.metric("reference_distance", min(distance(audio, r) for r in ctx.references))
        else:
            out.metric("reference_distance", None, reason="no references given")
