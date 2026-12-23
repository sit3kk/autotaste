"""Levels, defects, spectrum and stereo field."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .. import dsp
from ..evaluator import CTX, HIGHER, LOWER, NONE, TECH, Evaluator, register, spec
from ..schemas import EvaluatorInfo, Severity


@register
class Levels(Evaluator):
    """BS.1770 loudness, dynamics and abrupt level changes."""

    info = EvaluatorInfo(
        name="levels",
        version="1",
        category="audio_quality",
        min_duration_s=0.5,
        metrics=[
            spec("integrated_lufs", "LUFS", CTX, NONE, "Gated programme loudness"),
            spec("loudness_range_lu", "LU", CTX, NONE, "EBU Tech 3342 loudness range"),
            spec("true_peak_dbtp", "dBTP", TECH, LOWER, "4x oversampled peak"),
            spec("psr_db", "dB", CTX, NONE, "Median peak to short-term loudness ratio"),
            spec(
                "max_level_jump_lu",
                "LU",
                CTX,
                NONE,
                "Largest change between the second before and the second after any instant",
            ),
        ],
        limitations=[
            "Files with more than two channels are measured on the first two.",
            "Level jumps are normal in music with rests, drops or wide dynamics.",
        ],
    )
    defaults = {"jump_lu": 8.0, "true_peak_limit": 0.0}

    def run(self, audio, ctx, out):
        out.metric("integrated_lufs", dsp.integrated_loudness(audio), reason="below -70 LUFS")
        out.metric("loudness_range_lu", dsp.loudness_range(audio), reason="needs 6 s above gate")
        tp = dsp.true_peak_db(audio)
        out.metric("true_peak_dbtp", tp)
        if tp > self.params["true_peak_limit"]:
            i = int(np.abs(audio.samples).max(axis=0).argmax()) / audio.sr
            out.finding("true_peak_over", i, i + 0.01, f"true peak {tp:+.2f} dBTP", value=tp)

        t, p = dsp.block_power(audio, 0.4)
        level = np.maximum(dsp.lufs(p), -60)
        out.curve("momentary_loudness", "LUFS", t, level)
        out.metric("psr_db", self._psr(audio), reason="needs 3 s of audio")

        jump = dsp.step_change(level, 10)[:, 0]
        peak = np.abs(jump)
        if len(jump) < 20:
            out.metric("max_level_jump_lu", None, reason="needs 2 s of audio")
            return
        out.metric("max_level_jump_lu", peak.max())
        for i in signal.find_peaks(np.pad(peak, 1), height=self.params["jump_lu"], distance=10)[0]:
            at = t[min(i - 1, len(t) - 1)]
            out.finding(
                "level_jump",
                max(0, at - 0.5),
                at + 0.5,
                kind=CTX,
                value=jump[i - 1],
                message=f"level changes by {jump[i - 1]:+.1f} LU",
            )

    @staticmethod
    def _psr(audio):
        t, p = dsp.block_power(audio, 3.0, hop=1.0)
        if audio.duration < 3:
            return None
        half = int(1.5 * audio.sr)
        peak = np.abs(audio.samples).max(axis=0)
        ratio = [
            20 * np.log10(max(peak[max(0, c - half) : c + half].max(), 1e-9)) - dsp.lufs(q)
            for c, q in zip((t * audio.sr).astype(int), p, strict=True)
            if dsp.lufs(q) > -60
        ]
        return np.median(ratio) if ratio else None


@register
class Defects(Evaluator):
    """Clipping, dropouts, clicks and stuck buffers."""

    info = EvaluatorInfo(
        name="defects",
        version="4",
        category="audio_quality",
        min_duration_s=0.2,
        metrics=[
            spec("clipped_samples_pct", "%", TECH, LOWER, "Samples in flat-topped peaks", (0, 100)),
            spec(
                "flat_peaks_pct",
                "pp",
                TECH,
                LOWER,
                "Flat tops among the loudest waves, above their share in quieter ones. "
                "Shows clipping that was followed by MP3 or other lossy coding",
                (0, 100),
            ),
            spec("dropout_count", "count", TECH, LOWER, "Abrupt gaps of 10 ms to 2 s"),
            spec("click_count", "count", TECH, LOWER, "Isolated waveform discontinuities"),
            spec(
                "stutter_count", "count", CTX, LOWER, "Exact waveform repeats at a 30-1000 ms lag"
            ),
        ],
        limitations=[
            "clipped_samples_pct needs lossless audio. After lossy coding use flat_peaks_pct: it "
            "shows only heavy clipping (about 6 dB) and gives no position.",
            "Most clicks are missed after MP3 or AAC coding at 128 kb/s or less.",
            "Square-wave and chiptune material is flat-topped by design.",
            "Gated edits and glitch effects are reported as dropouts or stutters.",
            "One or two short notes that start and stop within 10 ms are reported as dropouts.",
            "Gaps filled with coding noise are not reported when three or more are within 1.5 s of "
            "each other, because short notes look the same.",
            "Discontinuities that start a drum hit are not counted as clicks but listed in "
            "ignored_drum_attacks; a real click on a hit or in a repeated loop can be among them.",
        ],
    )
    defaults = {"flat_peaks_pp": 2.0}

    def run(self, audio, ctx, out):
        n = audio.samples.shape[1]
        clipped, spans = np.zeros(n, bool), []
        for ch in audio.samples:
            for i, j in dsp.clipped_runs(ch, audio.sr):
                clipped[i:j] = True
                spans.append((i / audio.sr, j / audio.sr))
        out.metric("clipped_samples_pct", 100 * clipped.mean())
        runs = [run for run in _merge(spans, 0.25) if run[2] >= 3]
        for a, b, count in runs:
            out.finding(
                "clipping", a, b, f"{count} clipped peaks", value=count, severity=Severity.ERROR
            )
        flat = [f for ch in audio.samples if (f := dsp.flat_peaks(ch, audio.sr)) is not None]
        flat = max(flat, default=None)
        out.metric("flat_peaks_pct", flat, reason="too short or below -60 dBFS")
        if flat is not None and flat > self.params["flat_peaks_pp"] and not runs:
            out.finding(
                "clipping_before_coding",
                0,
                audio.duration,
                "loudest peaks have flat tops: probably clipped, then coded or filtered",
                value=flat,
            )
        mono = audio.mono()
        gaps = dsp.gaps(np.abs(audio.samples).max(axis=0), audio.sr)
        out.metric("dropout_count", len(gaps))
        for a, b in gaps:
            out.finding(
                "dropout",
                a,
                b,
                f"{(b - a) * 1000:.0f} ms gap",
                value=b - a,
                severity=Severity.ERROR,
            )
        inside = [
            t
            for t, _ in dsp.clicks(mono, audio.sr)
            if not any(a - 0.005 <= t <= b + 0.005 for a, b in gaps)
        ]
        drums = dsp.drum_attacks(mono, audio.sr, inside)
        out.details["ignored_drum_attacks"] = [
            round(t + audio.start, 3) for t, d in zip(inside, drums, strict=True) if d
        ]
        inside = [t for t, d in zip(inside, drums, strict=True) if not d]
        out.metric("click_count", len(inside))
        for a, b, count in _merge([(t, t + 0.001) for t in inside], 0.05):
            out.finding(
                "click",
                a,
                b,
                f"{count} waveform discontinuit{'y' if count == 1 else 'ies'}",
                value=count,
            )
        stuck = dsp.stutters(audio)
        out.metric("stutter_count", len(stuck))
        for a, b, lag in stuck:
            out.finding(
                "stutter", a, b, f"waveform repeats every {lag * 1000:.0f} ms", kind=CTX, value=lag
            )


def _merge(spans, gap):
    out: list[list] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(b, out[-1][1])
            out[-1][2] += 1
        else:
            out.append([a, b, 1])
    return out


@register
class Spectrum(Evaluator):
    """Long-term spectral balance."""

    info = EvaluatorInfo(
        name="spectrum",
        version="1",
        category="audio_quality",
        min_duration_s=1.0,
        metrics=[
            spec("spectral_tilt_db_oct", "dB/oct", CTX, NONE, "Long-term slope, 100 Hz to 10 kHz"),
            spec("low_share", "ratio", CTX, NONE, "Energy below 150 Hz", (0, 1)),
            spec("mid_share", "ratio", CTX, NONE, "Energy 150 Hz to 2 kHz", (0, 1)),
            spec("high_share", "ratio", CTX, NONE, "Energy 2 to 16 kHz", (0, 1)),
            spec("bandwidth_hz", "Hz", TECH, NONE, "Highest frequency within 60 dB of 1-4 kHz"),
        ],
        limitations=[
            "Balance depends on instrumentation; there is no universal target curve.",
            "Low bandwidth can be lossy coding, a low sample rate or dark source material.",
        ],
    )

    def run(self, audio, ctx, out):
        shares = dsp.band_shares(audio)
        out.details["band_shares"] = {k: round(v, 5) for k, v in shares.items()}
        silent = sum(shares.values()) < 0.5
        for name, bands in (
            ("low", ("sub", "bass")),
            ("mid", ("low_mid", "mid")),
            ("high", ("high_mid", "high")),
        ):
            out.metric(
                f"{name}_share",
                None if silent else sum(shares[b] for b in bands),
                reason="silent" if silent else None,
            )
        out.metric("spectral_tilt_db_oct", dsp.spectral_tilt(audio), reason="silent")
        out.metric("bandwidth_hz", dsp.bandwidth(audio), reason="no energy at 1-4 kHz")


@register
class Stereo(Evaluator):
    """Phase and mono compatibility."""

    info = EvaluatorInfo(
        name="stereo",
        version="1",
        category="audio_quality",
        min_duration_s=0.5,
        channels="stereo",
        metrics=[
            spec("phase_correlation", "r", TECH, NONE, "Left/right correlation", (-1, 1)),
            spec("low_phase_correlation", "r", TECH, HIGHER, "Correlation below 150 Hz", (-1, 1)),
            spec("mono_loss_db", "dB", TECH, LOWER, "Level lost when folded to mono"),
            spec("balance_db", "dB", CTX, NONE, "Right minus left level"),
        ],
        limitations=["Wide or binaural material can have low correlation by design."],
    )
    defaults = {"negative_correlation": -0.3}

    def run(self, audio, ctx, out):
        names = [m.name for m in self.info.metrics]
        if audio.channels != 2:
            for n in names:
                out.metric(n, None, reason="not a stereo file")
            return
        left, right = audio.samples.astype(np.float64)
        el, er = np.mean(left**2), np.mean(right**2)
        if el + er < 1e-10:
            for n in names:
                out.metric(n, None, reason="silent")
            return
        out.metric("phase_correlation", _corr(left, right), reason="one channel is silent")
        sos = signal.butter(4, 150, "lowpass", fs=audio.sr, output="sos")
        low = signal.sosfilt(sos, np.stack([left, right]))
        has_low = np.mean(low**2) > 1e-4 * (el + er) / 2
        out.metric(
            "low_phase_correlation",
            _corr(*low) if has_low else None,
            reason="no low-frequency energy",
        )
        mono = np.mean(((left + right) / 2) ** 2)
        out.metric("mono_loss_db", min(60.0, float(dsp.db((el + er) / 2) - dsp.db(mono))))
        out.metric("balance_db", np.clip(dsp.db(er) - dsp.db(el), -60, 60))

        n = audio.sr
        t, r = [], []
        for i in range(0, len(left) - n // 2, n // 2):
            a, b = left[i : i + n], right[i : i + n]
            if np.mean(a**2) + np.mean(b**2) > 1e-6:
                t.append((i + len(a) / 2) / audio.sr)
                c = _corr(a, b)
                r.append(np.nan if c is None else c)
        out.curve("phase_correlation", "r", t, r)
        bad = [
            (x - 0.5, x + 0.5)
            for x, v in zip(t, r, strict=True)
            if v < self.params["negative_correlation"]
        ]
        for a, b, _ in _merge(bad, 0.01):
            out.finding(
                "phase_cancellation",
                max(0, a),
                min(audio.duration, b),
                "channels are out of phase and cancel in mono",
            )


def _corr(a, b):
    d = np.sqrt(np.mean(a**2) * np.mean(b**2))
    return float(np.mean(a * b) / d) if d > 1e-10 else None
