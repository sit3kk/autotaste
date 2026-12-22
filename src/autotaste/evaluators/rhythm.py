"""Tempo, timing and groove."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, medfilt

from .. import beats as B
from ..evaluator import CTX, HIGHER, LOWER, NONE, TECH, Evaluator, register, spec
from ..schemas import EvaluatorInfo


@register
class Rhythm(Evaluator):
    info = EvaluatorInfo(
        name="rhythm",
        version="1",
        category="rhythm",
        min_duration_s=6.0,
        devices=["cpu", "cuda", "mps"],
        sample_rate=B.SR,
        channels="mono",
        metrics=[
            spec("pulse_clarity", "ratio", TECH, NONE, "Onset periodicity at 40-240 BPM", (0, 1)),
            spec("tempo_bpm", "BPM", TECH, NONE, "Median tempo"),
            spec("tempo_variation_pct", "%", CTX, NONE, "P90-P10 of the smoothed local tempo"),
            spec("beat_break_count", "count", CTX, LOWER, "Sudden shifts of the beat phase"),
            spec("timing_jitter_ms", "ms", CTX, LOWER, "Onset deviation from the local pulse"),
            spec(
                "groove_consistency",
                "r",
                CTX,
                HIGHER,
                "Similarity of each rhythmic cycle to the average cycle",
                (-1, 1),
            ),
        ],
        limitations=[
            "Beat metrics are withheld when pulse_clarity is below the threshold.",
            "Tempo can be reported at half or double the notated value.",
            "Tempo variation and jitter are expressive in much live and acoustic music.",
        ],
    )
    defaults = {"min_clarity": 0.35, "break_beats": 0.2}

    def cache_key(self, ctx):
        return B.resolve_backend(ctx.beat_backend)

    def run(self, audio, ctx, out):
        b = B.track_beats(audio, ctx.beat_backend, ctx.device)
        env = B.onset_envelope(audio)
        out.metric("pulse_clarity", b.clarity)
        out.details["backend"] = b.backend
        if b.clarity < self.params["min_clarity"] or len(b.times) < 8:
            for m in self.info.metrics[1:]:
                out.metric(m.name, None, reason="no stable pulse")
            return
        out.details["beats"] = [round(float(t) + audio.start, 3) for t in b.times]
        if b.downbeats is not None:
            out.details["downbeats"] = [round(float(t) + audio.start, 3) for t in b.downbeats]
        out.metric("tempo_bpm", b.bpm, confidence=b.clarity)

        t = b.times
        local = 240 / (t[4:] - t[:-4])
        mid = np.median(local)
        steady = local[np.abs(local / mid - 1) < 0.3]
        steady = medfilt(steady, 5)[2:-2] if len(steady) > 4 else steady  # drop tracker glitches
        spread = np.percentile(steady, 90) - np.percentile(steady, 10) if len(steady) else None
        out.metric(
            "tempo_variation_pct",
            None if spread is None else 100 * spread / mid,
            confidence=b.clarity,
        )
        out.curve("tempo", "BPM", t[2:-2], local)
        breaks = _breaks(t, self.params["break_beats"])
        out.metric("beat_break_count", len(breaks), confidence=b.clarity)
        for at, shift in breaks:
            out.finding(
                "beat_break",
                at - 0.25,
                at + 0.25,
                kind=CTX,
                value=shift,
                message=f"beat phase shifts by {shift:.2f} beats",
            )

        on = B.local_onset_times(env, t)
        dev = _local_deviation(on)
        ok = np.isfinite(dev)
        if ok.sum() >= 8:
            out.metric(
                "timing_jitter_ms", 1482.6 * np.median(np.abs(dev[ok])), confidence=ok.mean()
            )
        else:
            out.metric("timing_jitter_ms", None, reason="too few clear onsets on beats")
        out.metric("groove_consistency", _groove(env, t), reason="fewer than 3 cycles")


def _breaks(t: np.ndarray, limit: float) -> list[tuple[float, float]]:
    """Places where the pulse before and after do not line up: (time, shift in beats)."""
    out = []
    n = 4
    shifts = np.zeros(len(t))
    for i in range(n, len(t) - n + 1):
        left, right = t[i - n : i], t[i : i + n]
        pl, pr = np.median(np.diff(left)), np.median(np.diff(right))
        if abs(pl / pr - 1) > 0.15:
            continue
        x = (np.median(right - np.arange(n) * pr) - np.median(left - np.arange(n) * pl)) / pl
        shifts[i] = x - round(x)
    for i in find_peaks(np.abs(shifts), height=limit, distance=n)[0]:
        out.append((float(t[i]), float(shifts[i])))
    return out


def _local_deviation(on: np.ndarray, radius: int = 4) -> np.ndarray:
    """Distance of each onset from a line through its neighbours."""
    k = np.arange(len(on))
    dev = np.full(len(on), np.nan)
    for i in k:
        m = (np.abs(k - i) <= radius) & (k != i) & np.isfinite(on)
        if np.isfinite(on[i]) and m.sum() >= 4:
            dev[i] = on[i] - np.polyval(np.polyfit(k[m] - i, on[m], 1), 0)
    return dev


def _groove(env: np.ndarray, t: np.ndarray, per_beat: int = 24) -> float | None:
    grid = np.interp(np.arange((len(t) - 1) * per_beat) / per_beat, np.arange(len(t)), t)
    smooth = np.convolve(env, np.hanning(7) / np.hanning(7).sum(), "same")
    x = np.interp(grid * B.FPS, np.arange(len(env)), smooth)
    best = None
    for cycle in (3, 4):
        n = len(x) // (cycle * per_beat)
        if n < 3:
            continue
        m = x[: n * cycle * per_beat].reshape(n, -1)
        rest = (m.sum(axis=0) - m) / (n - 1)
        r = [np.corrcoef(a, b)[0, 1] for a, b in zip(m, rest, strict=True) if a.std() > 1e-6]
        if r and (best is None or np.mean(r) > best):
            best = float(np.mean(r))
    return best
