"""Self-contained HTML reports."""

from __future__ import annotations

import base64
import io
from html import escape
from importlib.resources import files
from pathlib import Path

import jinja2
import numpy as np
import soundfile as sf

from . import dsp
from .audio import Audio
from .engine import PairReport
from .evaluator import registry
from .schemas import Report

W, H = 900, 96


def _env() -> jinja2.Environment:
    env = jinja2.Environment(
        autoescape=True,
        trim_blocks=True,
        lstrip_blocks=True,
        loader=jinja2.FunctionLoader(
            lambda n: (files("autotaste") / "templates" / n).read_text("utf-8")
        ),
    )
    env.filters["num"] = num
    env.filters["clock"] = clock
    return env


def num(v) -> str:
    if v is None:
        return "–"
    if v == 0 or 0.01 <= abs(v) < 1e5:
        return f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}"
    return f"{v:.2e}"


def clock(t) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


def _data_uri(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


def waveform_svg(audio: Audio) -> str:
    y = audio.mono()
    edges = np.linspace(0, len(y), W + 1).astype(int)
    hi = np.array(
        [y[a:b].max() if b > a else 0 for a, b in zip(edges[:-1], edges[1:], strict=True)]
    )
    lo = np.array(
        [y[a:b].min() if b > a else 0 for a, b in zip(edges[:-1], edges[1:], strict=True)]
    )
    scale = max(np.abs(hi).max(), np.abs(lo).max(), 1e-6)
    y1, y2 = H / 2 * (1 - hi / scale), H / 2 * (1 - lo / scale)
    d = "".join(f"M{i} {a:.1f}V{b + 0.5:.1f}" for i, (a, b) in enumerate(zip(y1, y2, strict=True)))
    return f'<path class="wave" d="{d}"/>'


def spectrogram_png(audio: Audio) -> str:
    from matplotlib import image
    from matplotlib.colors import LinearSegmentedColormap

    f, _, p = dsp.spectrogram(audio)
    rows = np.geomspace(40, 10000, 129)
    level = np.stack(
        [
            p[(f >= a) & (f < max(b, a + 11))].mean(axis=0)
            for a, b in zip(rows[:-1], rows[1:], strict=True)
        ]
    )
    edges = np.linspace(0, level.shape[1], min(W, level.shape[1]) + 1).astype(int)
    level = np.stack(
        [level[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:], strict=True)], axis=1
    )
    db = dsp.db(level)
    top = db.max()
    ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
    buf = io.BytesIO()
    image.imsave(buf, np.clip(db, top - 70, top), cmap=ramp, origin="lower", format="png")
    return _data_uri(buf.getvalue(), "image/png")


def curve_svg(times, values, duration, start=0.0) -> dict:
    v = np.array([np.nan if x is None else x for x in values], float)
    ok = np.isfinite(v)
    if ok.sum() < 2 or duration <= 0:
        return {}
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    pad = (hi - lo) * 0.08 or max(abs(hi) * 0.05, 0.5)
    x = (np.array(times) - start) / duration * W
    y = H - (v - lo + pad) / (hi - lo + 2 * pad) * H
    d, pen = [], "M"
    for a, b, good in zip(x, y, ok, strict=True):
        if good:
            d.append(f"{pen}{a:.1f} {b:.1f}")
            pen = "L"
        else:
            pen = "M"
    points = [
        [round(float(t), 2), None if not g else round(float(q), 4)]
        for t, q, g in zip(times, v, ok, strict=True)
    ]
    return {"path": "".join(d), "lo": lo, "hi": hi, "points": points}


def clip_uri(audio: Audio, start: float, end: float, margin: float = 1.0, longest: float = 12.0):
    a = max(0.0, start - margin)
    b = min(audio.duration, max(end + margin, a + 2), a + longest)
    if b - a < 0.05:
        return None
    part = audio.slice(a, b)
    buf = io.BytesIO()
    x = part.samples[:2].T
    sr = part.sr if part.sr in (32000, 44100, 48000) else 44100
    if sr != part.sr:
        import soxr

        x = soxr.resample(x, part.sr, sr)
    sf.write(buf, np.clip(x, -1, 1), sr, format="MP3", subtype="MPEG_LAYER_III")
    return _data_uri(buf.getvalue(), "audio/mpeg")


def _report_view(report: Report, audio: Audio | None, max_clips: int) -> dict:
    info = {n: c.info for n, c in registry().items()}
    d = max(report.duration, 1e-6)
    whole = [r for r in report.results if r.end - r.start >= report.duration - 0.01]
    parts = [r for r in report.results if r not in whole]
    curves = []
    for r in whole:
        for c in r.curves:
            drawn = curve_svg(c.times, c.values, d)
            if drawn:
                curves.append({"name": c.name, "unit": c.unit, "evaluator": r.evaluator, **drawn})
    by_metric: dict[tuple[str, str], list] = {}
    for r in parts:
        for k, m in r.metrics.items():
            by_metric.setdefault((k, m.unit), []).append(((r.start + r.end) / 2, m.value))
    for (k, unit), pts in by_metric.items():
        drawn = curve_svg(*zip(*pts, strict=True), d)
        if drawn and drawn["lo"] != drawn["hi"]:
            curves.append({"name": k, "unit": unit, "evaluator": "per window", **drawn})
    order = {"error": 0, "warning": 1, "info": 2}
    findings = sorted(report.findings, key=lambda f: (order[f.severity.value], f.start))
    rows = []
    for i, f in enumerate(findings):
        rows.append(
            {
                "f": f,
                "x": f.start / d * W,
                "w": max(2.0, (f.end - f.start) / d * W),
                "clip": clip_uri(audio, f.start, f.end) if audio and i < max_clips else None,
            }
        )
    names = {m.name: m for i in info.values() for m in i.metrics}
    ticks = np.arange(
        0, d, next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300) if d / s <= 10), 600)
    )
    return {
        "report": report,
        "results": whole,
        "windows": parts,
        "curves": curves,
        "findings": rows,
        "specs": names,
        "info": info,
        "ticks": [(t, t / d * W) for t in ticks],
        "wave": jinja2.filters.Markup(waveform_svg(audio)) if audio else None,
        "spec": spectrogram_png(audio) if audio else None,
        "seconds": sum(r.seconds for r in report.results),
    }


def _audio_for(report: Report) -> Audio | None:
    """Reload the source, unless it moved or changed since the analysis."""
    if not report.audio or not Path(report.audio).exists():
        return None
    audio = Audio.load(report.audio)
    return audio if audio.digest == report.audio_sha256 else None


def render(reports: list[Report], title: str | None = None, max_clips: int = 12) -> str:
    """One report, or several versions side by side. Disagreement needs at least two."""
    views = [_report_view(r, _audio_for(r), max_clips) for r in reports]
    table, names = [], {}
    if len(reports) > 1:
        for r in reports:
            for x in r.results:
                for k, m in x.metrics.items():
                    names.setdefault(k, m)
        for k, m in names.items():
            values = [r.metric(k) for r in reports]
            if any(v is not None for v in values):
                table.append(
                    {
                        "name": k,
                        "unit": m.unit,
                        "kind": m.kind.value,
                        "direction": m.direction.value,
                        "values": values,
                    }
                )
    return (
        _env()
        .get_template("report.html")
        .render(
            title=title or "autotaste report",
            views=views,
            comparison=table,
            W=W,
            H=H,
            disagreement=disagreement(reports),
            names=[Path(r.audio or "audio").name for r in reports],
        )
    )


def disagreement(reports: list[Report]) -> list[dict]:
    """Pairs of files that learned metrics rank in opposite order."""
    from itertools import combinations

    keys = sorted(
        {
            k
            for r in reports
            for x in r.results
            for k, m in x.metrics.items()
            if m.kind.value == "preference" and m.value is not None
        }
    )
    out = []
    for k1, k2 in combinations(keys, 2):
        total = flips = 0
        for a, b in combinations(reports, 2):
            v = [a.metric(k1), b.metric(k1), a.metric(k2), b.metric(k2)]
            if None in v or v[0] == v[1] or v[2] == v[3]:
                continue
            total += 1
            flips += (v[0] > v[1]) != (v[2] > v[3])
        if total:
            out.append({"a": k1, "b": k2, "pairs": total, "opposite": flips})
    return out


def render_pair(pair: PairReport) -> str:
    return render([pair.a, pair.b], "autotaste comparison")


def render_benchmark(data: dict, title: str) -> str:
    return _env().get_template("benchmark.html").render(data=data, title=title, e=escape)
