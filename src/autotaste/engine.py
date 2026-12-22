"""Runs evaluators over a file, its windows, or a pair of files."""

from __future__ import annotations

import platform
import random
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .audio import Audio
from .beats import track_beats
from .cache import Cache
from .evaluator import Context, Evaluator, registry
from .profiles import Profile, check_ranges, load_profile
from .schemas import Composite, Direction, EvaluatorResult, Kind, Report, Strict

VERSION = version("autotaste")


@dataclass(frozen=True)
class Windows:
    """Which parts of the file to score, in addition to the whole file.

    kind: full | sliding | ranges | beats | phrases | transition
    """

    kind: str = "full"
    length: float = 10.0  # seconds, or beats for `beats` and `phrases`
    hop: float | None = None
    ranges: tuple[tuple[float, float], ...] = ()

    @classmethod
    def parse(cls, text: str) -> Windows:
        """`full`, `sliding:10:5`, `beats:16`, `phrases:32`, `ranges:30-60,90-120`, `transition`."""
        kind, _, rest = text.partition(":")
        try:
            if kind in ("full", "transition") and not rest:
                return cls(kind)
            if kind == "ranges":
                pairs = tuple(tuple(map(float, r.split("-"))) for r in rest.split(","))
                if all(len(p) == 2 and p[0] < p[1] for p in pairs):
                    return cls(kind, ranges=pairs)
            if kind in ("sliding", "beats", "phrases"):
                n = (
                    [float(v) for v in rest.split(":")]
                    if rest
                    else [10.0 if kind == "sliding" else 16.0]
                )
                if len(n) <= 2 and min(n) > 0:
                    return cls(kind, n[0], n[1] if len(n) == 2 else None)
        except ValueError:
            pass
        raise ValueError(f"cannot parse windows {text!r}")

    def __str__(self) -> str:
        if self.kind == "ranges":
            return "ranges:" + ",".join(f"{a:g}-{b:g}" for a, b in self.ranges)
        if self.kind in ("full", "transition"):
            return self.kind
        return f"{self.kind}:{self.length:g}" + (f":{self.hop:g}" if self.hop else "")

    def spans(self, audio: Audio, ctx: Context) -> list[tuple[float, float]]:
        d = audio.duration
        if self.kind == "full":
            return []
        if self.kind == "ranges":
            bad = [r for r in self.ranges if r[0] >= d]
            if bad:
                raise ValueError(f"range {bad[0]} starts after the end of the audio ({d:.1f}s)")
            return [(a, min(b, d)) for a, b in self.ranges]
        if self.kind == "transition":
            if ctx.transition is None or ctx.transition[0] >= ctx.transition[1]:
                return []  # a cut has no length to analyze on its own
            return [(ctx.transition[0] - audio.start, ctx.transition[1] - audio.start)]
        if self.kind == "sliding":
            hop = self.hop or self.length
            if d <= self.length:
                return [(0, d)]
            n = int(np.floor((d - self.length) / hop + 1e-6)) + 1
            return [(i * hop, i * hop + self.length) for i in range(n)]
        b = track_beats(audio, ctx.beat_backend, ctx.device)
        if b.clarity < 0.35 or len(b.times) <= self.length:
            raise ValueError(
                f"{self.kind} windows need a stable pulse; use sliding windows instead"
            )
        t, n = b.times, int(self.length)
        first = 0
        if self.kind == "phrases":
            from .evaluators.transition import phrase_phase

            found = phrase_phase(audio, t, n, b.downbeats)
            if found is None:
                raise ValueError(f"phrase windows need at least {3 * n + 1} beats")
            if found[1] < 0.2:
                raise ValueError("no clear phrase boundaries; use beat windows instead")
            first = found[0]
        step = int(self.hop or n)
        return [(float(t[i]), float(t[i + n])) for i in range(first, len(t) - n, step)]


def find_transition(audio: Audio) -> tuple[float, float]:
    """Start and end of the strongest transition, in seconds of the source file."""
    from .evaluators.transition import detect_transition

    region = detect_transition(audio)
    if region is None:
        raise ValueError("no transition detected; pass its start and end")
    return audio.start + region.start, audio.start + region.end


def resolve_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if find_spec("torch") is None:
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def as_audio(x: str | Path | Audio) -> Audio:
    return x if isinstance(x, Audio) else Audio.load(x)


class Comparison(Strict):
    metric: str
    unit: str
    kind: Kind
    direction: Direction
    a: float | None
    b: float | None
    difference: float | None
    better: str | None  # "a", "b", "tie", or None when the metric is descriptive


class PairReport(Strict):
    a: Report
    b: Report
    comparisons: list[Comparison]
    preference: dict[str, float] = {}  # evaluator -> P(a preferred to b)


class Engine:
    def __init__(
        self,
        evaluators: Iterable[str] | None = None,
        profile: str | Path | Profile = "default",
        params: dict[str, dict] | None = None,
        cache: Cache | bool = True,
        device: str = "auto",
        seed: int = 0,
        beat_backend: str = "auto",
    ) -> None:
        self.profile = profile if isinstance(profile, Profile) else load_profile(profile)
        available = registry()
        if evaluators is None:
            names = [n for n, c in available.items() if not c.info.optional]
        else:
            names = list(dict.fromkeys(evaluators))
        unknown = [n for n in names if n not in available]
        if unknown:
            raise ValueError(f"unknown evaluators {unknown}; available: {', '.join(available)}")
        merged = {**self.profile.params, **(params or {})}
        extra = set(merged) - set(available)
        if extra:
            raise ValueError(f"parameters given for unknown evaluators {sorted(extra)}")
        self.evaluators = [
            available[n](**{**self.profile.params.get(n, {}), **(params or {}).get(n, {})})
            for n in names
        ]
        self.cache = cache if isinstance(cache, Cache) else Cache(enabled=cache)
        self.device = resolve_device(device)
        self.seed = seed
        self.beat_backend = beat_backend

    def analyze(
        self,
        audio: str | Path | Audio,
        windows: Windows | str = "full",
        context: Context | None = None,
    ) -> Report:
        audio = as_audio(audio)
        windows = Windows.parse(windows) if isinstance(windows, str) else windows
        ctx = replace(
            context or Context(),
            device=self.device,
            seed=self.seed,
            cache=self.cache,
            beat_backend=self.beat_backend,
        )
        if windows.kind == "transition" and ctx.transition is None:
            ctx.transition = find_transition(audio)
        spans = windows.spans(audio, ctx)
        parts = [(audio, True)] + [(audio.slice(a, b), False) for a, b in spans]
        results = []
        for ev in self.evaluators:
            for part, whole in parts:
                if not whole and (ev.info.whole_track or part is audio):
                    continue
                results.append(self._run(ev, part, ctx))
        report = Report(
            autotaste_version=VERSION,
            audio=audio.path,
            audio_sha256=audio.digest,
            sample_rate=audio.sr,
            channels=audio.channels,
            duration=audio.duration,
            profile=self.profile.name,
            genre=ctx.genre or self.profile.genre,
            seed=self.seed,
            windows=str(windows),
            results=results,
            environment={
                "python": platform.python_version(),
                "platform": platform.platform(),
                "device": self.device,
                "numpy": np.__version__,
                "librosa": version("librosa"),
            },
        )
        report.profile_checks = check_ranges(self.profile, report)
        report.composite = self._composite(report)
        return report

    def _run(self, ev: Evaluator, audio: Audio, ctx: Context) -> EvaluatorResult:
        info = ev.info
        base = dict(
            evaluator=info.name,
            version=info.version,
            category=info.category,
            start=audio.start,
            end=audio.start + audio.duration,
        )
        missing = [r for r in info.requires if r not in ctx.available()]
        if missing:
            return EvaluatorResult(**base, status="skipped", message=f"needs {', '.join(missing)}")
        if audio.duration < info.min_duration_s:
            return EvaluatorResult(
                **base, status="skipped", message=f"needs at least {info.min_duration_s:g} s"
            )
        key = Cache.key(
            VERSION,
            info.name,
            info.version,
            ev.params,
            audio.digest,
            audio.start,
            ev.cache_key(ctx),
            _context_key(ctx),
        )
        hit = self.cache.get_text(key) if ev.cacheable else None
        if hit is not None:
            try:
                return EvaluatorResult.model_validate_json(hit).model_copy(update={"cached": True})
            except ValueError:
                pass  # damaged file: compute again
        random.seed(self.seed)
        np.random.seed(self.seed)
        if "torch" in sys.modules:
            sys.modules["torch"].manual_seed(self.seed)
        t = time.perf_counter()
        try:
            result = ev.evaluate(audio, ctx)
        except Exception as e:  # one broken evaluator must not lose the other results
            return EvaluatorResult(
                **base,
                status="error",
                message=f"{type(e).__name__}: {e}",
                seconds=time.perf_counter() - t,
            )
        result.seconds = round(time.perf_counter() - t, 4)
        if ev.cacheable:
            self.cache.put_text(key, result.model_dump_json())
        return result

    def _composite(self, report: Report) -> Composite | None:
        spec = self.profile.composite
        if not spec:
            return None
        total, weight, missing = 0.0, 0.0, []
        for name, w in spec.items():
            v = report.metric(name)
            if v is None:
                missing.append(name)
                continue
            total += w.weight * float(np.clip((v - w.worst) / (w.best - w.worst), 0, 1))
            weight += w.weight
        return Composite(
            value=None if missing or not weight else total / weight,
            missing=missing,
            weights={n: w.weight for n, w in spec.items()},
            ranges={n: (w.worst, w.best) for n, w in spec.items()},
        )

    def compare(
        self,
        a: str | Path | Audio,
        b: str | Path | Audio,
        context_a: Context | None = None,
        context_b: Context | None = None,
    ) -> PairReport:
        ra, rb = self.analyze(a, context=context_a), self.analyze(b, context=context_b)
        rows = []
        # Either file can lack metrics, e.g. when it is too short for an evaluator.
        metrics = {k: m for x in (rb, ra) for r in x.results for k, m in r.metrics.items()}
        for name, m in metrics.items():
            va, vb = ra.metric(name), rb.metric(name)
            diff = None if va is None or vb is None else va - vb
            better = None
            if diff is not None and m.direction != Direction.NONE:
                if abs(diff) <= 1e-9:
                    better = "tie"
                else:
                    better = "a" if (diff > 0) == (m.direction == Direction.HIGHER) else "b"
            rows.append(
                Comparison(
                    metric=name,
                    unit=m.unit,
                    kind=m.kind,
                    direction=m.direction,
                    a=va,
                    b=vb,
                    difference=diff,
                    better=better,
                )
            )
        pref = {}
        x, y = ra.metric("tunejury_reward"), rb.metric("tunejury_reward")
        if x is not None and y is not None:
            pref["tunejury"] = float(1 / (1 + np.exp(y - x)))
        return PairReport(a=ra, b=rb, comparisons=rows, preference=pref)


def _context_key(ctx: Context) -> list:
    def place(p):
        return p and [p.audio.digest, p.mix_time, p.track_time, p.rate, p.phrase_beats]

    return [
        ctx.transition,
        place(ctx.track_a),
        place(ctx.track_b),
        {k: v.digest for k, v in (ctx.stems or {}).items()},
        [r.digest for r in ctx.references or []],
        ctx.prompt,
        ctx.seed,
    ]
