"""Evaluation profiles: context for contextual metrics. They never change measurements."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import Field, model_validator

from .evaluator import metric_specs
from .schemas import Kind, RangeCheck, Report, Strict


class Range(Strict):
    min: float | None = None
    max: float | None = None

    def contains(self, v: float) -> bool:
        return (self.min is None or v >= self.min) and (self.max is None or v <= self.max)


class Weight(Strict):
    weight: float = Field(gt=0)
    worst: float
    best: float

    @model_validator(mode="after")
    def _distinct(self):
        if self.worst == self.best:
            raise ValueError("composite: worst and best must differ")
        return self


class Profile(Strict):
    name: str
    description: str = ""
    genre: str | None = None
    ranges: dict[str, Range] = {}
    params: dict[str, dict] = {}
    composite: dict[str, Weight] = {}


def builtin_profiles() -> list[str]:
    root = files("autotaste") / "profile_data"
    return sorted(p.name[:-5] for p in root.iterdir() if p.name.endswith(".yaml"))


def load_profile(name: str | Path) -> Profile:
    path = Path(name)
    if path.suffix in (".yaml", ".yml"):
        text = path.read_text("utf-8")
    elif str(name) in builtin_profiles():
        text = (files("autotaste") / "profile_data" / f"{name}.yaml").read_text("utf-8")
    else:
        raise ValueError(
            f"unknown profile {str(name)!r}; built-in: {', '.join(builtin_profiles())}"
        )
    profile = Profile.model_validate(yaml.safe_load(text))
    unknown = (set(profile.ranges) | set(profile.composite)) - set(metric_specs())
    if unknown:
        raise ValueError(f"profile {profile.name}: unknown metrics {sorted(unknown)}")
    return profile


def check_ranges(profile: Profile, report: Report) -> list[RangeCheck]:
    out = []
    for name, r in profile.ranges.items():
        m = report.metric_value(name)
        if m is not None and m.value is not None:
            out.append(
                RangeCheck(
                    metric=name,
                    value=m.value,
                    min=r.min,
                    max=r.max,
                    inside=r.contains(m.value),
                    kind=Kind(m.kind),
                )
            )
    return out
