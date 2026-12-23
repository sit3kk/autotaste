"""Transitions between two pieces of music.

Works from the mix alone, or with both source tracks placed on the mix timeline. Source tracks
make overlap measurements direct; without them they are extrapolated from the audio on each side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import beats as B
from .. import dsp
from .. import tonal as T
from ..audio import Audio
from ..evaluator import CTX, EXP, LOWER, NONE, TECH, Evaluator, register, spec
from ..evaluator import HIGHER as HI
from ..schemas import EvaluatorInfo, Severity
from .structure import features

SIDE = 20.0  # seconds analysed on each side of the transition


@dataclass
class Region:
    start: float
    end: float
    confidence: float


def detect_transition(audio: Audio, context: float = 12.0) -> Region | None:
    """Locate the strongest lasting change of timbre and harmony, and how long it takes."""
    t, x = features(audio)
    step = t[1] - t[0] if len(t) > 1 else 0.5
    n = int(context / step)
    if len(x) < 2 * n + 2:
        return None
    c = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    i = np.arange(n, len(x) - n + 1)
    shift = np.linalg.norm((c[i + n] - 2 * c[i] + c[i - n]) / n, axis=1)
    mid = int(i[shift.argmax()])
    gap = n // 2
    pre, post = x[max(0, mid - n - gap) : mid - gap], x[mid + gap : mid + n + gap]
    if len(pre) < 4 or len(post) < 4:
        return None
    axis = post.mean(axis=0) - pre.mean(axis=0)
    length = np.linalg.norm(axis)
    if length < 1e-6:
        return None
    proj = (x - pre.mean(axis=0)) @ axis / length**2
    spread = np.sqrt(
        (proj[max(0, mid - n - gap) : mid - gap].var() + proj[mid + gap : mid + n + gap].var()) / 2
    )
    smooth = np.convolve(np.pad(proj, 2, mode="edge"), np.ones(5) / 5, "valid")
    lo = mid
    while lo > mid - n and lo > 0 and smooth[lo - 1] > 0.2:
        lo -= 1
    hi = mid
    while hi < mid + n and hi < len(x) - 1 and smooth[hi] < 0.8:
        hi += 1
    separation = 1 / (spread + 1e-6)
    return Region(
        float(t[lo] - step / 2), float(t[hi] - step / 2), float(np.clip((separation - 2) / 8, 0, 1))
    )


def fit_ramp(t: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Least-squares fit of low-ramp-high: (centre, ramp length, R squared)."""
    y = y - y.mean()
    best = (float(t[len(t) // 2]), 0.0, 0.0)
    if y.std() < 1e-12:
        return best
    step = t[1] - t[0]
    for length in np.arange(0, (t[-1] - t[0]) / 2, step):
        r = np.clip((t - t[1:-1, None]) / max(length, 1e-9) + 0.5, 0, 1)
        r = r - r.mean(axis=1, keepdims=True)
        fit = (r @ y) / (np.linalg.norm(r, axis=1) * np.linalg.norm(y) + 1e-12)
        i = int(fit.argmax())
        if fit[i] > 0 and fit[i] ** 2 > best[2] + 1e-6:
            best = (float(t[1:-1][i]), float(length), float(fit[i] ** 2))
    return best


def bar_phase(beats: np.ndarray, downbeats: np.ndarray | None) -> tuple[int, int] | None:
    """(beats per bar, index of the first downbeat) if the downbeats agree with one metre."""
    if downbeats is None or len(downbeats) < 4:
        return None
    i = np.abs(np.asarray(downbeats)[:, None] - beats).argmin(axis=1)
    meter = int(np.median(np.diff(i)))
    if meter < 2:
        return None
    count = np.bincount(i % meter, minlength=meter)
    return (meter, int(count.argmax())) if count.max() > 0.7 * len(i) else None


def phrase_phase(
    audio: Audio, beats: np.ndarray, length: int, downbeats: np.ndarray | None = None
) -> tuple[int, float] | None:
    """Beat index (mod `length`) on which sections most often change, and its contrast."""
    if len(beats) < 3 * length + 1:
        return None
    f, t, p = dsp.spectrogram(audio)
    edges = np.geomspace(40, 10000, 13)
    bands = np.stack(
        [p[(f >= a) & (f < b)].sum(axis=0) for a, b in zip(edges[:-1], edges[1:], strict=True)],
        axis=1,
    )
    tc, c = T.chroma(audio)
    c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)

    def pool(times, x):
        i = np.digitize(times, beats) - 1
        ok = (i >= 0) & (i < len(beats) - 1)
        out = np.zeros((len(beats) - 1, x.shape[1]))
        np.add.at(out, i[ok], x[ok])
        return out / np.maximum(np.bincount(i[ok], minlength=len(beats) - 1), 1)[:, None]

    level = dsp.db(pool(t, bands), 1e-10)
    x = np.hstack([level / 6, 2 * pool(tc, c)])
    # Averaging over whole phrases cancels chord changes inside a phrase.
    n, h = len(x), length
    if n < 2 * h + length:
        return None
    s = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    i = np.arange(h, n - h + 1)
    nov = np.linalg.norm((s[i + h] - 2 * s[i] + s[i - h]) / h, axis=1)
    phase = i % length
    fold = np.array([nov[phase == k].mean() if (phase == k).any() else 0 for k in range(length)])
    bar = bar_phase(beats, downbeats)
    allowed = fold
    if bar and length % bar[0] == 0:
        allowed = np.where(np.arange(length) % bar[0] == bar[1], fold, -1)
    best = int(allowed.argmax())
    return best, float((fold[best] - np.median(fold)) / (fold[best] + 1e-9))


@register
class Transition(Evaluator):
    info = EvaluatorInfo(
        name="transition",
        version="3",
        category="transition",
        requires=["transition"],
        whole_track=True,
        min_duration_s=8.0,
        devices=["cpu", "cuda", "mps"],
        metrics=[
            spec("transition_duration_s", "s", CTX, NONE, "Length of the evaluated region"),
            spec("loudness_step_lu", "LU", CTX, NONE, "Loudness after minus before"),
            spec(
                "energy_dip_lu",
                "LU",
                CTX,
                LOWER,
                "Deepest fall below the line joining the levels on each side",
            ),
            spec(
                "changeover_s",
                "s",
                CTX,
                NONE,
                "Time in which track B replaces track A above 150 Hz; about 0 for a cut",
            ),
            spec("cutoff_db", "dB", CTX, LOWER, "Largest mean band-level drop within a second"),
            spec(
                "transition_salience",
                "ratio",
                EXP,
                NONE,
                "Largest change in the region over the P95 change elsewhere",
            ),
            spec(
                "bass_buildup_db",
                "dB",
                CTX,
                LOWER,
                "Bass level in the region above the louder side",
            ),
            spec("tempo_mismatch_pct", "%", CTX, LOWER, "Tempo difference, ignoring octaves"),
            spec(
                "beat_alignment_error_ms",
                "ms",
                CTX,
                LOWER,
                "Distance between the two tracks' beats in the overlap",
            ),
            spec(
                "phrase_alignment_error_beats",
                "beats",
                CTX,
                LOWER,
                "Circular distance between the tracks' phrase starts",
            ),
            spec(
                "harmonic_compatibility",
                "ratio",
                CTX,
                HI,
                "Similarity of the two key-strength profiles",
                (0, 1),
            ),
            spec("tuning_difference_cents", "cents", TECH, LOWER, "Tuning offset", (0, 50)),
            spec("overlap_duration_s", "s", CTX, NONE, "Time both tracks are audible"),
            spec(
                "bass_overlap_pct",
                "%",
                CTX,
                LOWER,
                "Share of the region where both basslines are within 6 dB",
                (0, 100),
            ),
            spec(
                "roughness_excess",
                "ratio",
                CTX,
                LOWER,
                "Roughness of the overlap beyond that of the tracks on their own",
            ),
        ],
        limitations=[
            "Without source tracks, beat alignment is extrapolated from the audio on each side and "
            "needs a constant tempo there; phrase alignment is not estimated.",
            "The onset backend can lock to the off-beat; the `beats` extra adds beat_this.",
            "Phrase starts are inferred from acoustic change; unclear ones give no value.",
            "Overlap measurements assume the given track placement is correct; check "
            "details.reference_fit.",
            "Cuts, tempo changes and key clashes can be intended.",
        ],
    )
    defaults = {
        "phrase_beats": 16,
        "min_clarity": 0.35,
        "min_phrase_contrast": 0.2,
        "step_db": 9.0,
        "dip_lu": 6.0,
        "beat_error_ms": 40.0,
    }

    def cache_key(self, ctx):
        return B.resolve_backend(ctx.beat_backend)

    def run(self, audio, ctx, out):
        start, end = ctx.transition[0] - audio.start, ctx.transition[1] - audio.start
        start, end = max(0.0, start), min(audio.duration, max(end, start))
        if start >= audio.duration:
            raise ValueError("transition lies outside the audio")
        out.details["region"] = [round(t + audio.start, 2) for t in (start, end)]
        out.metric("transition_duration_s", end - start)
        pre = audio.slice(max(0, start - SIDE), start) if start > 1 else None
        post = (
            audio.slice(end, min(audio.duration, end + SIDE)) if audio.duration - end > 1 else None
        )
        self._levels(audio, start, end, pre, post, out)
        self._steps(audio, start, end, out)
        if ctx.track_a and ctx.track_b:
            self._with_tracks(audio, start, end, ctx, out)
        else:
            self._mix_only(audio, start, end, pre, post, ctx, out)

    def _levels(self, audio, start, end, pre, post, out):
        if pre is None or post is None or min(pre.duration, post.duration) < 2:
            for m in ("loudness_step_lu", "energy_dip_lu", "bass_buildup_db"):
                out.metric(m, None, reason="needs 2 s of audio on each side")
            return
        a = dsp.integrated_loudness(pre.slice(max(0, pre.duration - 8), pre.duration))
        b = dsp.integrated_loudness(post.slice(0, min(8, post.duration)))
        out.metric("loudness_step_lu", b - a)
        t, p = dsp.block_power(audio, 1.0)
        level = np.maximum(dsp.lufs(p), -60)
        m = (t >= start - 0.5) & (t <= end + 0.5)
        if m.any() and np.isfinite(a + b):
            line = np.interp(t[m], [start, max(end, start + 1e-3)], [a, b])
            dip = np.maximum(line - level[m], 0)
            out.metric("energy_dip_lu", dip.max())
            if dip.max() > self.params["dip_lu"]:
                at = t[m][dip.argmax()]
                out.finding(
                    "energy_dip",
                    at - 0.5,
                    at + 0.5,
                    kind=CTX,
                    value=dip.max(),
                    message=f"level falls {dip.max():.1f} LU below both sides",
                )
        else:
            out.metric("energy_dip_lu", None)
        f, ts, spec_p = dsp.spectrogram(audio)
        bass = spec_p[(f >= 30) & (f < 150)].sum(axis=0)
        n = max(1, int(1 / (ts[1] - ts[0])))
        smooth = dsp.db(np.convolve(bass, np.ones(n) / n, "same"), 1e-10)
        sides = [
            np.median(smooth[(ts >= x) & (ts < y)])
            for x, y in ((max(0, start - 8), start), (end, min(audio.duration, end + 8)))
        ]
        inside = smooth[(ts >= start) & (ts <= end)]
        out.metric(
            "bass_buildup_db",
            inside.max() - max(sides) if len(inside) else None,
            reason="region is a cut",
        )

    def _steps(self, audio, start, end, out):
        t, level = dsp.band_levels(audio)
        level = np.maximum(level, level.max() - 60)
        frames = max(1, round(1.0 / (t[1] - t[0])))
        d = dsp.step_change(level, frames)
        total = np.abs(d).mean(axis=1)
        drop = np.maximum(-d, 0).mean(axis=1)
        out.curve("spectral_step", "dB", t, total)
        inside = (t >= start - 0.5) & (t <= end + 0.5)
        if not inside.any() or not total.any():
            for m in ("cutoff_db", "transition_salience"):
                out.metric(m, None, reason="too short")
            return
        out.metric("cutoff_db", drop[inside].max())
        outside = total[~inside & (t > 1) & (t < audio.duration - 1)]
        out.metric(
            "transition_salience",
            total[inside].max() / max(np.percentile(outside, 95), 0.5)
            if len(outside) > 40
            else None,
            reason="needs more audio outside the region",
        )
        if total[inside].max() > self.params["step_db"]:
            at = t[inside][total[inside].argmax()]
            out.finding(
                "abrupt_change",
                at - 0.1,
                at + 0.1,
                kind=CTX,
                value=total[inside].max(),
                message=f"band levels change by {total[inside].max():.1f} dB on average",
            )

    def _harmony(self, a, b, out):
        if a is None or b is None or min(a.duration, b.duration) < 6:
            out.metric("harmonic_compatibility", None, reason="needs 6 s of each track")
            out.metric("tuning_difference_cents", None, reason="needs 6 s of each track")
            return
        ka, kb = T.key_of(a), T.key_of(b)
        out.details["keys"] = [ka.name, kb.name]
        v = T.compatibility(ka, kb)
        out.metric(
            "harmonic_compatibility",
            v,
            reason="no clear key",
            confidence=None if v is None else min(1, 5 * min(ka.margin, kb.margin)),
        )
        if v is None:
            out.metric("tuning_difference_cents", None, reason="no clear key")
            return
        d = abs(T.tuning_cents(a) - T.tuning_cents(b))
        out.metric("tuning_difference_cents", min(d, 100 - d))

    # --- mix only -------------------------------------------------------------------------------

    def _mix_only(self, audio, start, end, pre, post, ctx, out):
        middle = (start + end) / 2 + audio.start
        self._harmony(pre, post, out)
        for name in (
            "phrase_alignment_error_beats",
            "changeover_s",
            "overlap_duration_s",
            "bass_overlap_pct",
            "roughness_excess",
        ):
            out.metric(name, None, reason="needs both source tracks")
        names = ("tempo_mismatch_pct", "beat_alignment_error_ms")
        grids, tracked = [], []
        for side in (pre, post):
            if side is None or side.duration < 6:
                return self._missing(out, names, "needs 6 s of audio on each side")
            b = B.track_beats(side, ctx.beat_backend, ctx.device)
            g = None
            if b.clarity >= self.params["min_clarity"]:
                g = B.fit_grid(B.snapped_beats(side, b))
            if g is None:
                return self._missing(out, names, "no constant tempo next to the transition")
            tracked.append((side, b))
            grids.append(g)
        a, b = grids
        for g, side in zip(grids, (pre, post), strict=True):
            g.phase += side.start
        mismatch = 100 * abs(B.tempo_ratio(a.bpm, b.bpm) - 1)
        out.details["tempi_bpm"] = [round(a.bpm, 2), round(b.bpm, 2)]
        clarity = min(x[1].clarity for x in tracked)
        out.metric("tempo_mismatch_pct", mismatch, confidence=clarity)
        if mismatch > 1.0:
            return self._missing(out, names[1:], "tempos differ; alignment changes over time")
        offset = B.phase_offset(a, b, middle)
        se = float(np.hypot(a.error_at(middle), b.error_at(middle)))
        out.details["beat_offset_ms"] = round(1000 * offset, 1)
        out.details["beat_offset_se_ms"] = round(1000 * se, 1)
        out.metric(
            "beat_alignment_error_ms", 1000 * abs(offset), confidence=clarity * np.exp(-se / 0.02)
        )
        self._report_beats(1000 * abs(offset), middle - out.offset, middle - out.offset, out)

    @staticmethod
    def _missing(out, names, reason):
        for n in names:
            out.metric(n, None, reason=reason)

    def _report_beats(self, error, start, end, out):
        if error > self.params["beat_error_ms"]:
            out.finding(
                "beat_misalignment",
                start,
                end,
                kind=CTX,
                value=error,
                message=f"beats of the two tracks are {error:.0f} ms apart",
            )

    # --- with source tracks ---------------------------------------------------------------------

    def _with_tracks(self, audio, start, end, ctx, out):
        off = audio.start
        pa, pb = ctx.track_a, ctx.track_b
        around = []
        for p in (pa, pb):
            lo, hi = p.to_track([start + off - 8, end + off + 8])
            lo, hi = max(0, lo), min(p.audio.duration, hi)
            around.append(p.audio.slice(lo, hi) if hi - lo > 1 else None)
        self._harmony(*around, out)
        self._beats_with_tracks(start + off, end + off, pa, pb, ctx, out)
        self._overlap(audio, start, end, pa, pb, out)

    def _beats_with_tracks(self, start, end, pa, pb, ctx, out):
        names = ("tempo_mismatch_pct", "beat_alignment_error_ms", "phrase_alignment_error_beats")
        sides = []
        for p in (pa, pb):
            b = B.track_beats(p.audio, ctx.beat_backend, ctx.device)
            if b.clarity < self.params["min_clarity"] or len(b.times) < 8:
                return self._missing(out, names, "a track has no stable pulse")
            on = B.local_onset_times(B.onset_envelope(p.audio), b.times)
            times = np.where(np.isfinite(on), on, b.times)
            sides.append((p, b, p.mix_time + (times - p.track_time) / p.rate))
        clarity = min(s[1].clarity for s in sides)
        ma, mb = sides[0][2], sides[1][2]
        near = [m[(m > start - 8) & (m < end + 8)] for m in (ma, mb)]
        if min(map(len, near)) < 3:
            return self._missing(out, names, "too few beats around the transition")
        bpm = [60 / np.median(np.diff(m)) for m in near]
        grids = [B.fit_grid(m) for m in near]
        bpm = [g.bpm if g else x for g, x in zip(grids, bpm, strict=True)]
        out.details["tempi_bpm"] = [round(float(x), 2) for x in bpm]
        out.metric("tempo_mismatch_pct", 100 * abs(B.tempo_ratio(*bpm) - 1), confidence=clarity)

        middle = (start + end) / 2
        start, end = min(start, middle - 2), max(end, middle + 2)
        sparse, dense = (ma, mb) if bpm[0] <= bpm[1] else (mb, ma)
        q = sparse[(sparse >= start - 0.05) & (sparse <= end + 0.05)]
        q = q[(q >= dense[0] - 0.1) & (q <= dense[-1] + 0.1)]
        if len(q) < 2:
            self._missing(out, names[1:2], "the tracks share fewer than 2 beats")
        else:
            i = np.clip(np.searchsorted(dense, q), 1, len(dense) - 1)
            d = np.where(q - dense[i - 1] < dense[i] - q, dense[i - 1], dense[i]) - q
            d = d if sparse is ma else -d
            error = 1000 * float(np.median(np.abs(d)))
            out.curve("beat_offset", "ms", q - out.offset, 1000 * d)
            out.metric("beat_alignment_error_ms", error, confidence=clarity)
            self._report_beats(error, start - out.offset, end - out.offset, out)

        length = pa.phrase_beats or pb.phrase_beats or self.params["phrase_beats"]
        counted = [b.times for _, b, _ in sides]
        slow = int(bpm[0] > bpm[1])
        if 1.8 < bpm[1 - slow] / bpm[slow] < 2.2:  # one track was tracked at half tempo
            counted[slow] = B.subdivide(counted[slow])
            bpm[slow] *= 2
            ma, mb = (B.subdivide(m) if i == slow else m for i, m in enumerate((ma, mb)))
        found = [
            phrase_phase(p.audio, t, length, b.downbeats)
            for (p, b, _), t in zip(sides, counted, strict=True)
        ]
        if None in found:
            return self._missing(out, names[2:], f"needs {3 * length + 1} beats of each track")
        if not 0.9 < bpm[1] / bpm[0] < 1.1:
            return self._missing(out, names[2:], "tracks count beats at different rates")
        at_b = mb[found[1][0] :: length]
        t = at_b[np.abs(at_b - (start + end) / 2).argmin()]
        index = np.interp(t, ma, np.arange(len(ma)))
        if not ma[0] <= t <= ma[-1]:
            edge = 0 if t < ma[0] else -1
            index = (0 if edge == 0 else len(ma) - 1) + (t - ma[edge]) * bpm[0] / 60
        d = float(index - found[0][0]) % length
        contrast = min(found[0][1], found[1][1])
        clear = contrast >= self.params["min_phrase_contrast"]
        out.metric(
            "phrase_alignment_error_beats",
            min(d, length - d) if clear else None,
            confidence=clarity * contrast,
            reason="no clear phrase boundaries in one of the tracks",
        )

    def _overlap(self, audio, start, end, pa, pb, out):
        names = ("changeover_s", "overlap_duration_s", "bass_overlap_pct", "roughness_excess")
        f, t, m = dsp.spectrogram(audio)
        keep = (t >= start - 2) & (t <= end + 2)
        t, m = t[keep], m[:, keep]
        a, b = (_at(p, t + audio.start) for p in (pa, pb))
        n = max(1, int(1.0 / (t[1] - t[0]))) if len(t) > 1 else 0
        blocks = len(t) // n if n else 0
        if blocks < 3:
            return self._missing(out, names, "region too short")
        times = t[: blocks * n].reshape(blocks, n).mean(axis=1)
        level, residual, energy = {}, 0.0, 0.0
        for band, (lo, hi) in {"bass": (30, 150), "rest": (150, 10000)}.items():
            sel = (f >= lo) & (f < hi)
            ca, cb = np.zeros(blocks), np.zeros(blocks)
            for k in range(blocks):
                s = np.s_[k * n : (k + 1) * n]
                x, u, v = m[sel][:, s], a[sel][:, s], b[sel][:, s]
                # Equal weight per frequency; otherwise a few loud partials decide the fit.
                mean = (u + v).mean(axis=1, keepdims=True)
                w = 1 / (mean + 1e-9 * mean.max() + 1e-20)
                ga, gb = _nnls2(u * w, v * w, x * w)
                ca[k], cb[k] = ga * u.sum(), gb * v.sum()
                residual += np.abs(x.sum(axis=1) - ga * u.sum(axis=1) - gb * v.sum(axis=1)).sum()
                energy += x.sum()
            level[band] = (ca, cb)
        fit = float(np.clip(1 - residual / (energy + 1e-12), 0, 1))
        out.details["reference_fit"] = round(fit, 3)
        if fit < 0.5:
            out.finding(
                "reference_mismatch",
                start,
                end,
                severity=Severity.WARNING,
                value=fit,
                message="source tracks do not explain the mix; check their placement",
            )
        ca, cb = level["rest"][0] + level["bass"][0], level["rest"][1] + level["bass"][1]
        both = np.minimum(ca, cb) > 0.01 * np.maximum(ca, cb)
        out.metric("overlap_duration_s", both.sum() * (times[1] - times[0]), confidence=fit)
        for name, i in (("track_a", 0), ("track_b", 1)):
            out.curve(
                f"{name}_level", "dB", times, dsp.db(level["bass"][i] + level["rest"][i], 1e-9)
            )

        # Above the bass, which is often swapped at once during a long blend.
        ra, rb = level["rest"]
        _, length, ramp_fit = fit_ramp(times, rb / (ra + rb + 1e-12))
        out.metric("changeover_s", length, confidence=fit * ramp_fit)

        inside = (times >= start) & (times <= end)
        ba, bb = level["bass"]
        loud = np.maximum(ba, bb) > 0.03 * max(ba.max(), bb.max(), 1e-12)
        clash = inside & loud & (np.minimum(ba, bb) > 0.25 * np.maximum(ba, bb))
        out.metric(
            "bass_overlap_pct",
            100 * clash.sum() / inside.sum() if inside.any() else None,
            confidence=fit,
            reason="region too short",
        )
        for k in np.flatnonzero(clash & ~np.concatenate([[False], clash[:-1]])):
            j = k
            while j + 1 < blocks and clash[j + 1]:
                j += 1
            if times[j] - times[k] > 1.5:
                out.finding(
                    "bass_overlap",
                    times[k] - 0.5,
                    times[j] + 0.5,
                    kind=CTX,
                    message="both basslines play at similar level",
                    value=j - k + 1,
                )
        self._roughness(audio, start, end, pa, pb, times, ca, cb, both, fit, out)

    @staticmethod
    def _roughness(audio, start, end, pa, pb, times, ca, cb, both, fit, out):
        tm, f, mags = T.magnitude_frames(audio)
        ref = [T.magnitude_frames(p.audio) for p in (pa, pb)]
        excess = []
        for t, frame in zip(tm, mags, strict=True):
            if not start <= t <= end:
                continue
            k = int(np.abs(times - t).argmin())
            if not both[k]:
                continue
            rough = []
            for p, (tr, _, mr) in zip((pa, pb), ref, strict=True):
                x = float(p.to_track(t + audio.start))
                rough.append(T.roughness(*T.spectral_peaks(mr[np.abs(tr - x).argmin()], f)))
            w = np.sqrt([ca[k], cb[k]])
            excess.append(
                T.roughness(*T.spectral_peaks(frame, f))
                - float(np.average(rough, weights=w + 1e-12))
            )
        out.metric(
            "roughness_excess",
            np.mean(excess) if excess else None,
            confidence=fit,
            reason="tracks do not overlap",
        )


def _at(p, mix_times) -> np.ndarray:
    """Power spectrogram of a placed track, resampled onto mix times."""
    _, t, s = dsp.spectrogram(p.audio)
    x = p.to_track(mix_times)
    i = np.clip(np.searchsorted(t, x) - 1, 0, len(t) - 2)
    w = np.clip((x - t[i]) / (t[i + 1] - t[i]), 0, 1)
    out = s[:, i] * (1 - w) + s[:, i + 1] * w
    out[:, (x < 0) | (x > p.audio.duration)] = 0
    return out


def _nnls2(u, v, x) -> tuple[float, float]:
    """Non-negative least squares for x ~ ga * u + gb * v."""
    uu, vv, uv = (u * u).sum(), (v * v).sum(), (u * v).sum()
    ux, vx = (u * x).sum(), (v * x).sum()
    det = uu * vv - uv**2
    if det > 1e-6 * uu * vv and uu > 0 and vv > 0:
        ga, gb = (ux * vv - vx * uv) / det, (vx * uu - ux * uv) / det
        if ga >= 0 and gb >= 0:
            return float(ga), float(gb)
    only_a = ux / uu if uu > 1e-20 else 0.0
    only_b = vx / vv if vv > 1e-20 else 0.0
    return (float(only_a), 0.0) if only_a * ux >= only_b * vx else (0.0, float(only_b))
