"""Key, chords, dissonance and tonal stability."""

from __future__ import annotations

import numpy as np

from .. import tonal as T
from ..evaluator import CTX, EXP, HIGHER, NONE, TECH, Evaluator, register, spec
from ..schemas import EvaluatorInfo, Severity


@register
class Harmony(Evaluator):
    info = EvaluatorInfo(
        name="harmony",
        version="1",
        category="harmony",
        min_duration_s=4.0,
        sample_rate=T.SR,
        channels="mono",
        metrics=[
            spec("key_clarity", "r", CTX, NONE, "Correlation with the best key profile", (-1, 1)),
            spec("key_margin", "r", EXP, HIGHER, "Lead over the best unrelated key"),
            spec("tuning_cents", "cents", CTX, NONE, "Offset from A440", (-50, 50)),
            spec("roughness", "ratio", CTX, NONE, "Sensory dissonance of spectral peaks"),
            spec("chord_confidence", "r", TECH, HIGHER, "Mean fit of the triad sequence", (-1, 1)),
            spec("chord_changes_per_min", "1/min", CTX, NONE, "Harmonic rhythm"),
            spec(
                "tonal_consistency",
                "ratio",
                CTX,
                NONE,
                "Mean key compatibility of 12 s windows with the whole clip",
                (0, 1),
            ),
        ],
        limitations=[
            "Assumes 12-tone equal temperament; key profiles cover major and minor only.",
            "Chord labels are major and minor triads; extensions and inversions are lost.",
            "Roughness measures acoustic beating, not musical error.",
        ],
    )

    def run(self, audio, ctx, out):
        t, c = T.chroma(audio)
        key = T.key_of(audio)
        out.details["key"] = key.name
        out.metric("key_clarity", key.correlation if c.any() else None, reason="no pitched content")
        out.metric("key_margin", key.margin if key.name else None, reason="no clear key")
        out.metric(
            "tuning_cents", T.tuning_cents(audio) if c.any() else None, reason="no pitched content"
        )

        times, f, mags = T.magnitude_frames(audio)
        loud = mags.max(axis=1) > 0.05 * mags.max(initial=0)
        r = np.array(
            [
                T.roughness(*T.spectral_peaks(m, f)) if ok and m.max() > 1e-6 else np.nan
                for m, ok in zip(mags, loud, strict=True)
            ]
        )
        out.curve("roughness", "ratio", times, r)
        out.metric("roughness", np.nanmean(r) if np.isfinite(r).any() else None, reason="silent")

        ch = T.chords(audio) if c.any() else []
        out.details["chords"] = [
            [round(a + audio.start, 2), round(b + audio.start, 2), label] for a, b, label, _ in ch
        ]
        if ch:
            w = np.array([b - a for a, b, *_ in ch])
            out.metric("chord_confidence", float(np.average([x[3] for x in ch], weights=w)))
            out.metric("chord_changes_per_min", 60 * (len(ch) - 1) / audio.duration)
        else:
            out.metric("chord_confidence", None, reason="no pitched content")
            out.metric("chord_changes_per_min", None, reason="no pitched content")
        self._stability(audio, key, t, c, out)

    @staticmethod
    def _stability(audio, key, t, c, out, window=12.0, hop=4.0):
        if audio.duration < 2 * window or key.name is None:
            out.metric("tonal_consistency", None, reason="needs 24 s with a clear key")
            return
        norm = c / (c.sum(axis=1, keepdims=True) + 1e-9)
        centres, comp, keys = [], [], []
        for s in np.arange(0, audio.duration - window + 0.01, hop):
            k = T.estimate_key(norm[(t >= s) & (t < s + window)].mean(axis=0))
            v = T.compatibility(key, k)
            centres.append(s + window / 2)
            comp.append(np.nan if v is None else v)
            keys.append(k)
        comp = np.array(comp)
        out.curve("tonal_compatibility", "ratio", centres, comp)
        out.metric(
            "tonal_consistency",
            np.nanmean(comp) if np.isfinite(comp).any() else None,
            reason="no window has a clear key",
        )
        # Compare windows that do not overlap; adjacent ones share most of their audio.
        step = int(window / hop)
        for i in range(len(keys) - step):
            a, b = keys[i], keys[i + step]
            v = T.compatibility(a, b)
            if v is not None and v < 0.45 and min(a.margin, b.margin) > 0.05:
                last = out.findings[-1] if out.findings else None
                start = centres[i]
                if last and start + audio.start < last.end:
                    continue
                out.finding(
                    "key_change",
                    start,
                    centres[i + step],
                    f"{a.name} to {b.name}",
                    kind=CTX,
                    severity=Severity.INFO,
                    value=v,
                )
