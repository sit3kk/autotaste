"""Result schemas. Everything the CLI writes to disk is one of these models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Kind(StrEnum):
    TECHNICAL = "technical"  # objective property of the signal
    CONTEXTUAL = "contextual"  # measurable, but good or bad only relative to intent and genre
    PREFERENCE = "preference"  # output of a model trained on human ratings
    EXPERIMENTAL = "experimental"  # no validated link to quality


class Direction(StrEnum):
    LOWER = "lower_is_better"
    HIGHER = "higher_is_better"
    NONE = "descriptive"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MetricSpec(Strict):
    name: str
    unit: str
    kind: Kind
    direction: Direction
    description: str
    range: tuple[float | None, float | None] | None = None


class EvaluatorInfo(Strict):
    name: str
    version: str
    category: str
    metrics: list[MetricSpec]
    requires: list[str] = []
    devices: list[str] = ["cpu"]
    sample_rate: int | None = None
    channels: str = "any"
    min_duration_s: float = 0.0
    max_duration_s: float | None = None
    limitations: list[str] = []
    license: str = "Apache-2.0"
    experimental: bool = False
    whole_track: bool = False  # never run on sub-windows
    optional: bool = False  # run only when selected explicitly


class Finding(Strict):
    """A located observation. Times are seconds in the source file."""

    evaluator: str
    code: str
    start: float
    end: float
    severity: Severity
    kind: Kind
    message: str
    value: float | None = None


class Curve(Strict):
    name: str
    unit: str
    times: list[float]
    values: list[float | None]


class MetricValue(Strict):
    value: float | None
    unit: str
    kind: Kind
    direction: Direction
    normalized: float | None = None
    confidence: float | None = Field(None, ge=0, le=1)
    reason: str | None = None  # why value is None


class EvaluatorResult(Strict):
    evaluator: str
    version: str
    category: str
    start: float
    end: float
    status: str = "ok"  # ok | skipped | error
    message: str | None = None
    metrics: dict[str, MetricValue] = {}
    findings: list[Finding] = []
    curves: list[Curve] = []
    details: dict = {}
    seconds: float = 0.0
    cached: bool = False


class RangeCheck(Strict):
    metric: str
    value: float
    min: float | None = None
    max: float | None = None
    inside: bool
    kind: Kind


class Composite(Strict):
    """User-defined weighted score. Never produced unless weights are configured."""

    value: float | None
    weights: dict[str, float]
    ranges: dict[str, tuple[float, float]]
    missing: list[str] = []


class Report(Strict):
    autotaste_version: str
    audio: str | None
    audio_sha256: str
    sample_rate: int
    channels: int
    duration: float
    profile: str
    genre: str | None = None
    seed: int
    windows: str
    results: list[EvaluatorResult]
    profile_checks: list[RangeCheck] = []
    composite: Composite | None = None
    environment: dict[str, str] = {}

    def metric(self, name: str) -> float | None:
        """Value of a metric over the widest window it was computed on."""
        found = self.metric_value(name)
        return found.value if found else None

    def metric_value(self, name: str) -> MetricValue | None:
        hits = [r for r in self.results if name in r.metrics]
        return max(hits, key=lambda r: r.end - r.start).metrics[name] if hits else None

    @property
    def findings(self) -> list[Finding]:
        return sorted((f for r in self.results for f in r.findings), key=lambda f: f.start)
