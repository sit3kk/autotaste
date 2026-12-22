"""Spectral masking between stems."""

from __future__ import annotations

import numpy as np

from .. import dsp
from ..evaluator import CTX, LOWER, Evaluator, register, spec
from ..schemas import EvaluatorInfo


@register
class Masking(Evaluator):
    info = EvaluatorInfo(
        name="masking",
        version="1",
        category="audio_quality",
        requires=["stems"],
        whole_track=True,
        min_duration_s=1.0,
        sample_rate=22050,
        channels="mono",
        metrics=[
            spec(
                "masked_pct_max",
                "%",
                CTX,
                LOWER,
                "Masked share of the most masked stem's active time-frequency cells",
                (0, 100),
            ),
            spec("masked_pct_mean", "%", CTX, LOWER, "Mean masked share over stems", (0, 100)),
        ],
        limitations=[
            "Simultaneous masking in ERB bands with a fixed margin; no temporal or level-dependent "
            "masking.",
            "Stems must be aligned with each other and at mix level.",
        ],
    )
    defaults = {"margin_db": 10.0}

    def run(self, audio, ctx, out):
        names = list(ctx.stems)
        if len(names) < 2:
            for m in self.info.metrics:
                out.metric(m.name, None, reason="needs at least two stems")
            return
        cells = [_erb(ctx.stems[n]) for n in names]
        frames = min(c.shape[0] for c in cells)
        x = np.stack([c[:frames] for c in cells])
        share = {}
        for i, n in enumerate(names):
            active = x[i] > 1e-3 * np.percentile(x[i].max(axis=1), 95)
            others = x.sum(axis=0) - x[i]
            masked = others > x[i] * 10 ** (self.params["margin_db"] / 10)
            share[n] = 100 * float(masked[active].mean()) if active.any() else None
        out.details["masked_pct"] = {
            k: None if v is None else round(v, 2) for k, v in share.items()
        }
        audible = [v for v in share.values() if v is not None]
        out.metric("masked_pct_max", max(audible, default=None), reason="stems are silent")
        out.metric(
            "masked_pct_mean", np.mean(audible) if audible else None, reason="stems are silent"
        )


def _erb(audio) -> np.ndarray:
    f, t, p = dsp.spectrogram(audio)
    erb = 21.4 * np.log10(1 + 0.00437 * f)
    band = np.floor(erb).astype(int)
    out = np.zeros((p.shape[1], band.max() + 1))
    for b in range(band.max() + 1):
        out[:, b] = p[band == b].sum(axis=0)
    n = max(1, int(0.1 / (t[1] - t[0])))
    m = len(out) // n
    return out[: m * n].reshape(m, n, -1).mean(axis=1)
