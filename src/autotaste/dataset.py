"""Agreement between metrics and human ratings on a user-supplied dataset.

A dataset is a folder with `manifest.jsonl`. Each line is one of

    {"audio": "x.wav", "rating": 4.2, ...}
    {"audio_a": "x.wav", "audio_b": "y.wav", "preference": "a" | "b" | "tie", ...}

plus optional `genre`, `track`, `artist` and `source`.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pydantic import model_validator

from .engine import VERSION, Engine
from .evaluator import registry
from .schemas import Direction, Strict
from .stats import bootstrap_ci, connected, grouped_split, pairwise_accuracy, spearman


class Item(Strict):
    audio: str | None = None
    rating: float | None = None
    audio_a: str | None = None
    audio_b: str | None = None
    preference: str | None = None
    genre: str | None = None
    track: str | None = None
    artist: str | None = None
    source: str | None = None
    prompt: str | None = None

    @model_validator(mode="after")
    def _shape(self):
        single = self.audio is not None and self.rating is not None
        pair = None not in (self.audio_a, self.audio_b) and self.preference in ("a", "b", "tie")
        if single == pair:
            raise ValueError("each line needs either audio+rating or audio_a+audio_b+preference")
        return self

    @property
    def files(self) -> list[str]:
        return [self.audio] if self.audio else [self.audio_a, self.audio_b]


def load_manifest(root: str | Path) -> list[Item]:
    path = Path(root) / "manifest.jsonl"
    items = []
    for n, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if line.strip():
            try:
                items.append(Item.model_validate_json(line))
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from None
    if not items:
        raise ValueError(f"{path} is empty")
    return items


def _score(args) -> tuple[str, dict[str, float | None], list[str]]:
    path, evaluators, options = args
    r = Engine(evaluators, **options).analyze(path)
    errors = [f"{x.evaluator}: {x.message}" for x in r.results if x.status == "error"]
    return path, {k: m.value for x in r.results for k, m in x.metrics.items()}, errors


def score_files(
    files: list[str], evaluators: list[str] | None, workers: int = 1, progress=None, **options
) -> tuple[dict[str, dict[str, float | None]], dict[str, list[str]]]:
    jobs = [(f, evaluators, options) for f in dict.fromkeys(files)]
    scores, errors = {}, {}

    def collect(results):
        for i, (path, values, errs) in enumerate(results, 1):
            scores[path] = values
            if errs:
                errors[path] = errs
            if progress:
                progress(i, len(jobs))

    if workers <= 1:
        collect(map(_score, jobs))
    else:
        old = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = "1"
        try:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as p:
                collect(p.map(_score, jobs))
        finally:
            os.environ.pop("OMP_NUM_THREADS")
            if old is not None:
                os.environ["OMP_NUM_THREADS"] = old
    return scores, errors


def _keys(item: Item, *fields: str) -> list[tuple[str, str]]:
    """What ties an item to others: the audio files themselves and the given fields."""
    named = [(f, getattr(item, f)) for f in fields if getattr(item, f)]
    return named + [("file", os.path.normpath(f)) for f in item.files]


def benchmark(
    root: str | Path,
    evaluators: list[str] | None = None,
    split: str = "all",
    seed: int = 0,
    workers: int = 1,
    progress=None,
    **options,
) -> dict:
    root = Path(root)
    items = load_manifest(root)
    if split != "all":
        test = grouped_split([_keys(x, "track", "artist", "source") for x in items], 0.5, seed)
        if test.all() or not test.any():
            raise ValueError("cannot split: all items share a track, artist or source")
        items = [x for x, t in zip(items, test, strict=True) if t == (split == "test")]
    files = [str(root / f) for x in items for f in x.files]
    scores, errors = score_files(files, evaluators, workers, progress, seed=seed, **options)
    return {
        "autotaste_version": VERSION,
        "dataset": root.name,
        "items": len(items),
        "split": split,
        "seed": seed,
        "errors": {Path(k).name: v for k, v in errors.items()},
        "metrics": agreement(items, lambda f: scores[str(root / f)]),
    }


def agreement(items: list[Item], score) -> list[dict]:
    specs = {m.name: m for c in registry().values() for m in c.info.metrics}
    names = [n for n in specs if any(n in score(f) for x in items for f in x.files)]
    # Unit of resampling: items by one artist or with a common track or file are not independent.
    cluster = [str(g) for g in connected([_keys(x, "track", "artist") for x in items])]
    rows = []
    for name in names:
        sign = {Direction.LOWER: -1, Direction.HIGHER: 1, Direction.NONE: 1}[specs[name].direction]
        row = {
            "metric": name,
            "kind": specs[name].kind.value,
            "direction": specs[name].direction.value,
        }
        rated = [
            (sign * score(x.audio)[name], x.rating, cluster[i], x.genre)
            for i, x in enumerate(items)
            if x.audio and score(x.audio).get(name) is not None
        ]
        if len(rated) >= 5:
            v, h, g, genre = map(np.array, zip(*rated, strict=True))
            v, h = v.astype(float), h.astype(float)
            row |= {
                "n_rated": len(v),
                "spearman": spearman(v, h),
                "spearman_ci95": bootstrap_ci(spearman, v, h, groups=g),
                "spearman_by_genre": _by_genre(spearman, v, h, genre),
            }
        pairs = []
        for i, x in enumerate(items):
            if x.preference in ("a", "b"):
                a, b = score(x.audio_a).get(name), score(x.audio_b).get(name)
                if a is not None and b is not None:
                    pairs.append(
                        (sign * (a - b), 1 if x.preference == "a" else -1, cluster[i], x.genre)
                    )
        if len(pairs) >= 5:
            d, h, g, genre = map(np.array, zip(*pairs, strict=True))
            d, h = d.astype(float), h.astype(float)
            row |= {
                "n_pairs": len(d),
                "pairwise_accuracy": pairwise_accuracy(d, h),
                "pairwise_ci95": bootstrap_ci(pairwise_accuracy, d, h, groups=g),
                "pairwise_by_genre": _by_genre(pairwise_accuracy, d, h, genre),
            }
        if "spearman" in row or "pairwise_accuracy" in row:
            rows.append(row)
    return rows


def _by_genre(fn, x, y, genre) -> dict[str, dict]:
    out = {}
    for g in sorted({g for g in genre if g}):
        m = genre == g
        out[g] = {"n": int(m.sum()), "value": fn(x[m], y[m]) if m.sum() >= 5 else None}
    return out


def write_json(path: str | Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n", "utf-8")
