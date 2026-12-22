"""Evaluator interface and registry."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any

import numpy as np

from .audio import Audio
from .cache import Cache
from .schemas import (
    Curve,
    Direction,
    EvaluatorInfo,
    EvaluatorResult,
    Finding,
    Kind,
    MetricSpec,
    MetricValue,
    Severity,
)

LOWER, HIGHER, NONE = Direction.LOWER, Direction.HIGHER, Direction.NONE
TECH, CTX, PREF, EXP = Kind.TECHNICAL, Kind.CONTEXTUAL, Kind.PREFERENCE, Kind.EXPERIMENTAL


@dataclass
class Placement:
    """Where a source track sits in a mix: track second `track_time` plays at `mix_time`."""

    audio: Audio
    mix_time: float = 0.0
    track_time: float = 0.0
    rate: float = 1.0  # playback speed; pitch is assumed to be preserved
    phrase_beats: int | None = None

    def to_track(self, t):
        return self.track_time + (np.asarray(t) - self.mix_time) * self.rate


@dataclass
class Context:
    """Optional inputs beyond the audio itself."""

    transition: tuple[float, float] | None = None
    track_a: Placement | None = None
    track_b: Placement | None = None
    stems: dict[str, Audio] | None = None
    references: list[Audio] | None = None
    prompt: str | None = None
    genre: str | None = None
    device: str = "cpu"
    seed: int = 0
    beat_backend: str = "auto"
    cache: Cache = field(default_factory=lambda: Cache(enabled=False))

    def available(self) -> set[str]:
        have = {"audio"}
        if self.transition:
            have.add("transition")
        if self.track_a and self.track_b:
            have.add("tracks")
        if self.stems:
            have.add("stems")
        if self.references:
            have.add("references")
        return have


def spec(name: str, unit: str, kind: Kind, direction: Direction, description: str, range=None):
    return MetricSpec(
        name=name, unit=unit, kind=kind, direction=direction, description=description, range=range
    )


@dataclass
class Output:
    """Mutable collector handed to `Evaluator.run`."""

    info: EvaluatorInfo
    offset: float
    values: dict[str, MetricValue] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    curves: list[Curve] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def metric(self, name: str, value, *, confidence=None, normalized=None, reason=None) -> None:
        s = next((m for m in self.info.metrics if m.name == name), None)
        if s is None:
            raise KeyError(f"{self.info.name} does not declare metric {name!r}")
        value = None if value is None or not np.isfinite(value) else float(value)
        if value is None and reason is None:
            reason = "undefined for this signal"
        self.values[name] = MetricValue(
            value=value,
            unit=s.unit,
            kind=s.kind,
            direction=s.direction,
            reason=reason if value is None else None,
            normalized=None if normalized is None else float(normalized),
            confidence=None if confidence is None else float(np.clip(confidence, 0, 1)),
        )

    def finding(
        self, code, start, end, message, *, kind=TECH, severity=Severity.WARNING, value=None
    ) -> None:
        self.findings.append(
            Finding(
                evaluator=self.info.name,
                code=code,
                start=float(start) + self.offset,
                end=float(end) + self.offset,
                severity=severity,
                kind=kind,
                message=message,
                value=None if value is None else float(value),
            )
        )

    def curve(self, name, unit, times, values) -> None:
        self.curves.append(
            Curve(
                name=name,
                unit=unit,
                times=[round(float(t) + self.offset, 4) for t in times],
                values=[float(v) if np.isfinite(v) else None for v in values],
            )
        )


class Evaluator(ABC):
    """Subclass, set `info`, implement `run`, decorate with `@register`."""

    info: EvaluatorInfo
    defaults: dict[str, Any] = {}
    cacheable = True  # False when the result depends on something outside the audio and parameters

    def __init__(self, **params: Any) -> None:
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"{self.info.name}: unknown parameters {sorted(unknown)}")
        self.params = {**self.defaults, **params}

    @abstractmethod
    def run(self, audio: Audio, ctx: Context, out: Output) -> None: ...

    def cache_key(self, ctx: Context) -> str:
        """Extra state that changes results, e.g. the resolved backend."""
        return ""

    def evaluate(self, audio: Audio, ctx: Context) -> EvaluatorResult:
        out = Output(self.info, audio.start)
        self.run(audio, ctx, out)
        return EvaluatorResult(
            evaluator=self.info.name,
            version=self.info.version,
            category=self.info.category,
            start=audio.start,
            end=audio.start + audio.duration,
            metrics=out.values,
            findings=out.findings,
            curves=out.curves,
            details=out.details,
        )


_REGISTRY: dict[str, type[Evaluator]] = {}
_BUILTIN = [
    "quality",
    "rhythm",
    "harmony",
    "structure",
    "transition",
    "masking",
    "novelty",
    "preference",
    "critique",
]
_loaded = False


def register(cls: type[Evaluator]) -> type[Evaluator]:
    name = cls.info.name
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"evaluator {name!r} already registered")
    _REGISTRY[name] = cls
    return cls


def registry() -> dict[str, type[Evaluator]]:
    """Built-in evaluators plus anything exposed under the `autotaste.evaluators` entry point."""
    global _loaded
    if not _loaded:
        for module in _BUILTIN:
            importlib.import_module(f"autotaste.evaluators.{module}")
        for ep in entry_points(group="autotaste.evaluators"):
            ep.load()
        _loaded = True
    return dict(sorted(_REGISTRY.items()))


def metric_specs() -> dict[str, MetricSpec]:
    return {m.name: m for cls in registry().values() for m in cls.info.metrics}
