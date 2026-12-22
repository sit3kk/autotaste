"""Blind listening tests: plan, storage and analysis."""

from __future__ import annotations

import json
import secrets
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml
from pydantic import Field, model_validator

from ..audio import Audio
from ..dataset import Item, agreement, score_files
from ..dsp import integrated_loudness, true_peak_db
from ..engine import VERSION
from ..schemas import Strict
from ..stats import krippendorff_alpha

SCALES = ("transition_smoothness", "musical_coherence", "overall_quality")


class Pair(Strict):
    id: str
    a: str
    b: str
    genre: str | None = None
    track: str | None = None
    artist: str | None = None
    source: str | None = None


class Study(Strict):
    name: str
    pairs: list[Pair] = Field(min_length=1)
    scales: list[str] = list(SCALES)
    match_loudness: bool = True
    seed: int = 0

    @model_validator(mode="after")
    def _unique(self):
        if len({p.id for p in self.pairs}) != len(self.pairs):
            raise ValueError("pair ids must be unique")
        return self


class Rating(Strict):
    """One answer. `a` and `b` refer to the study file, not to the side the listener saw."""

    study: str
    rater: str  # random per session, not linked to a person
    pair: str
    a_shown_first: bool
    preference: str  # a | b | tie
    scores_a: dict[str, int] = {}
    scores_b: dict[str, int] = {}
    problems_a: list[float] = []
    problems_b: list[float] = []
    created: str


def load_study(path: str | Path) -> Study:
    return Study.model_validate(yaml.safe_load(Path(path).read_text("utf-8")))


def prepare(study: Study, root: Path, out: Path) -> dict[str, Path]:
    """Write every clip as WAV under a random name, at equal loudness within each pair."""
    files = {}
    for p in study.pairs:
        clips = [Audio.load(root / p.a), Audio.load(root / p.b)]
        gains = [0.0, 0.0]
        if study.match_loudness:
            level = [integrated_loudness(c) for c in clips]
            if np.isfinite(level).all():
                target = min(level)
                gains = [target - x for x in level]
        head = max(true_peak_db(c) + g for c, g in zip(clips, gains, strict=True))
        gains = [g - max(0.0, head + 0.5) for g in gains]
        for side, c, g in zip("ab", clips, gains, strict=True):
            token = secrets.token_urlsafe(12)
            files[f"{p.id}/{side}"] = out / f"{token}.wav"
            Audio(c.samples * 10 ** (g / 20), c.sr).save(files[f"{p.id}/{side}"], "PCM_16")
    return files


def order_for(study: Study, rater: str) -> list[tuple[Pair, bool]]:
    """Pair order and side assignment for one rater."""
    rng = np.random.default_rng([study.seed, *rater.encode()])
    return [(study.pairs[i], bool(rng.integers(2))) for i in rng.permutation(len(study.pairs))]


def now() -> str:
    return datetime.now(UTC).replace(minute=0, second=0, microsecond=0).isoformat()


def read_ratings(path: str | Path) -> list[Rating]:
    lines = Path(path).read_text("utf-8").splitlines()
    latest = {}
    for line in lines:
        if line.strip():
            r = Rating.model_validate_json(line)
            latest[(r.study, r.rater, r.pair)] = r  # a corrected answer replaces the earlier one
    return list(latest.values())


def export_parquet(ratings: list[Rating], path: str | Path) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        raise RuntimeError("install with: pip install 'autotaste[parquet]'") from None
    rows = [
        r.model_dump() | {k: json.dumps(getattr(r, k)) for k in ("scores_a", "scores_b")}
        for r in ratings
    ]
    pq.write_table(pa.Table.from_pylist(rows), str(path))


def analyze(
    study: Study,
    ratings: list[Rating],
    root: Path,
    evaluators: list[str] | None = None,
    workers: int = 1,
    **options,
) -> dict:
    """Inter-rater agreement, and agreement between metrics and the pooled judgments."""
    column = {p.id: i for i, p in enumerate(study.pairs)}
    ratings = [r for r in ratings if r.study == study.name and r.pair in column]
    if not ratings:
        raise ValueError(f"no ratings for study {study.name!r}")
    raters = sorted({r.rater for r in ratings})
    vote = {"a": 1.0, "b": -1.0, "tie": 0.0}
    m = np.full((len(raters), len(study.pairs)), np.nan)
    scales = {s: np.full((len(raters), 2 * len(study.pairs)), np.nan) for s in study.scales}
    votes, means = defaultdict(list), defaultdict(list)
    for r in ratings:
        i, j = raters.index(r.rater), column[r.pair]
        m[i, j] = vote[r.preference]
        votes[r.pair].append(vote[r.preference])
        for side, scores in enumerate((r.scores_a, r.scores_b)):
            for s, v in scores.items():
                if s in scales:
                    scales[s][i, 2 * j + side] = v
                    means[(s, r.pair, side)].append(v)
    alpha = {"preference": krippendorff_alpha(m, "nominal")}
    alpha |= {s: krippendorff_alpha(x) for s, x in scales.items()}

    def meta(p):
        return {k: getattr(p, k) for k in ("genre", "track", "artist", "source")}

    pairs = []
    for p in study.pairs:
        if votes[p.id]:
            s = np.sign(sum(votes[p.id]))
            pairs.append(
                Item(
                    audio_a=p.a,
                    audio_b=p.b,
                    **meta(p),
                    preference="a" if s > 0 else "b" if s < 0 else "tie",
                )
            )
    files = [f for x in pairs for f in x.files]
    scores, errors = score_files([str(root / f) for f in files], evaluators, workers, **options)
    lookup = lambda f: scores[str(root / f)]  # noqa: E731
    result = {
        "autotaste_version": VERSION,
        "dataset": study.name,
        "split": "all",
        "items": len(pairs),
        "raters": len(raters),
        "ratings": len(ratings),
        "inter_rater": alpha,
        "errors": {Path(k).name: v for k, v in errors.items()},
        "first_side_preferred": _side_bias(ratings),
        "metrics": agreement(pairs, lookup),
        "scales": {},
    }
    for s in study.scales:
        # Both clips of a pair share content, so they are resampled together.
        rated = [
            Item(
                audio=f,
                rating=float(np.mean(means[(s, p.id, side)])),
                **{**meta(p), "track": p.track or p.id},
            )
            for p in study.pairs
            for side, f in enumerate((p.a, p.b))
            if means[(s, p.id, side)]
        ]
        result["scales"][s] = agreement(rated, lookup)
    return result


def _side_bias(ratings: list[Rating]) -> float | None:
    """Share of decided answers for the clip shown first; far from 0.5 suggests order bias."""
    first = [(r.preference == "a") == r.a_shown_first for r in ratings if r.preference != "tie"]
    return float(np.mean(first)) if first else None
