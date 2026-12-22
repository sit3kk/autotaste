"""Music quality regression tests defined in YAML."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import Field, model_validator

from .audio import Audio
from .engine import Engine, Windows
from .evaluator import Context, Placement, metric_specs, registry
from .schemas import Report, Strict


class Assertion(Strict):
    metric: str
    min: float | None = None
    max: float | None = None
    allow_missing: bool = False  # pass when the metric is undefined, e.g. no stable pulse
    every_window: bool = False  # also check each window, not only the whole file

    @model_validator(mode="after")
    def _bounded(self):
        if self.min is None and self.max is None:
            raise ValueError(f"{self.metric}: give min, max or both")
        return self


class Track(Strict):
    path: str
    mix_time: float = 0.0
    track_time: float = 0.0
    rate: float = Field(1.0, gt=0)
    phrase_beats: int | None = None

    def place(self, root: Path) -> Placement:
        return Placement(
            Audio.load(root / self.path),
            self.mix_time,
            self.track_time,
            self.rate,
            self.phrase_beats,
        )


class TransitionSpec(Strict):
    """Region and, optionally, placement of the two source tracks."""

    start: float
    end: float
    a: Track | None = None
    b: Track | None = None

    def context(self, root: Path) -> Context:
        return Context(
            transition=(self.start, self.end),
            track_a=self.a.place(root) if self.a else None,
            track_b=self.b.place(root) if self.b else None,
        )


class QualityTest(Strict):
    name: str
    version: str = "1"  # version of the acceptance criteria
    audio: str | list[str]
    profile: str = "default"
    windows: str = "full"
    transition: TransitionSpec | None = None
    params: dict[str, dict] = {}
    assertions: list[Assertion] = Field(min_length=1)

    @model_validator(mode="after")
    def _known(self):
        unknown = {a.metric for a in self.assertions} - set(metric_specs())
        if unknown:
            raise ValueError(f"unknown metrics {sorted(unknown)}; see `music-eval evaluators`")
        return self


class Outcome(Strict):
    test: str
    audio: str
    metric: str
    value: float | None
    min: float | None
    max: float | None
    passed: bool
    reason: str | None = None
    start: float | None = None
    end: float | None = None


def load_tests(path: str | Path) -> list[QualityTest]:
    docs = [d for d in yaml.safe_load_all(Path(path).read_text("utf-8")) if d]
    return [QualityTest.model_validate(d) for d in docs]


def run_test(test: QualityTest, root: str | Path = ".", **engine_args) -> list[Outcome]:
    root = Path(root)
    wanted = {a.metric for a in test.assertions}
    names = [n for n, c in registry().items() if wanted & {m.name for m in c.info.metrics}]
    profile = test.profile
    if profile.endswith((".yaml", ".yml")):
        profile = str(root / profile)
    engine = Engine(names, profile=profile, params=test.params, **engine_args)
    ctx = test.transition.context(root) if test.transition else None
    windows = Windows.parse(test.windows)
    if ctx is None and "transition" in names:
        windows = Windows("transition")
    out = []
    for name in [test.audio] if isinstance(test.audio, str) else test.audio:
        report = engine.analyze(root / name, windows=windows, context=ctx)
        for a in test.assertions:
            out += _check(test, name, a, report)
    return out


def _check(test: QualityTest, audio: str, a: Assertion, report: Report) -> list[Outcome]:
    base = dict(test=test.name, audio=audio, metric=a.metric, min=a.min, max=a.max)
    hits = [r for r in report.results if a.metric in r.metrics]
    if not hits:
        why = "; ".join(f"{r.evaluator}: {r.message}" for r in report.results if r.message)
        return [Outcome(**base, value=None, passed=False, reason=why or "metric not produced")]
    if not a.every_window:
        hits = [max(hits, key=lambda r: r.end - r.start)]
    out = []
    for r in hits:
        m = r.metrics[a.metric]
        if m.value is None:
            passed, reason = a.allow_missing, m.reason
        else:
            low = a.min is not None and m.value < a.min
            high = a.max is not None and m.value > a.max
            passed = not (low or high)
            reason = "below minimum" if low else "above maximum" if high else None
        out.append(
            Outcome(**base, value=m.value, passed=passed, reason=reason, start=r.start, end=r.end)
        )
    return out


def calibrate(
    files: list[str | Path],
    metrics: list[str],
    name: str,
    quantile: float = 1.0,
    margin: float = 0.1,
    **engine_args,
) -> tuple[QualityTest, dict[str, int]]:
    """Derive bounds from files that are already accepted.

    Bounds are the outer quantiles of the reference values, widened by `margin` of their spread.
    Metrics with a direction get one bound, descriptive ones get two.
    """
    specs = metric_specs()
    unknown = [m for m in metrics if m not in specs]
    if unknown:
        raise ValueError(f"unknown metrics {unknown}")
    names = [n for n, c in registry().items() if set(metrics) & {m.name for m in c.info.metrics}]
    engine = Engine(names, **engine_args)
    windows = "transition" if "transition" in names else "full"
    reports = [engine.analyze(f, windows=windows) for f in files]
    assertions, counts = [], {}
    for m in metrics:
        v = np.array([x for r in reports if (x := r.metric(m)) is not None])
        counts[m] = len(v)
        if len(v) < 5:
            raise ValueError(f"{m}: needs at least 5 reference files with a value, got {len(v)}")
        lo, hi = np.quantile(v, [1 - quantile, quantile])
        pad = max(margin * np.ptp(v), 1e-3 * np.abs(v).max(), 1e-6)
        direction = specs[m].direction.value
        assertions.append(
            Assertion(
                metric=m,
                min=None if direction == "lower_is_better" else round(float(lo - pad), 6),
                max=None if direction == "higher_is_better" else round(float(hi + pad), 6),
            )
        )
    return QualityTest(name=name, audio=[str(f) for f in files], assertions=assertions), counts
