"""Measures how evaluators respond to known modifications of synthetic audio."""

from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context

import numpy as np

from ..engine import VERSION, Engine
from ..evaluator import Context, Placement, registry
from ..stats import bootstrap_ci, spearman
from . import synth
from .mutations import MUTATIONS

CLIP_SECONDS = 26.0


@dataclass(frozen=True)
class Job:
    kind: str  # clip | transition
    style: str
    seed: int
    mutation: str  # "clean" for the reference
    level: float
    evaluators: tuple[str, ...]
    backend: str
    style_b: str = ""


@dataclass(frozen=True)
class TransitionCase:
    levels: tuple[float, ...]
    unit: str
    targets: dict[str, int]
    needs_beat: bool = True


TRANSITIONS = {
    "beat_offset": TransitionCase((20, 50, 100), "ms", {"beat_alignment_error_ms": 1}),
    "tempo_mismatch": TransitionCase((1, 2, 4), "%", {"tempo_mismatch_pct": 1}),
    "phrase_offset": TransitionCase((4, 8), "beats", {"phrase_alignment_error_beats": 1}),
    "key_distance": TransitionCase((1, 3, 6), "fifths", {"harmonic_compatibility": -1}, False),
    "shared_bass": TransitionCase((1,), "", {"bass_overlap_pct": 1, "bass_buildup_db": 1}, False),
    "level_mismatch": TransitionCase((3, 6, 12), "dB", {"loudness_step_lu": 1}, False),
    "hard_cut": TransitionCase((1,), "", {"changeover_s": -1}, False),
    "gap": TransitionCase((0.5, 1, 2), "s", {"cutoff_db": 1, "energy_dip_lu": 1}, False),
}
PAIRS = [
    ("house", "house"),
    ("rock", "house"),
    ("rock", "rock"),
    ("drum_and_bass", "drum_and_bass"),
    ("hip_hop", "hip_hop"),
    ("jazz_waltz", "jazz_waltz"),
    ("acoustic_ballad", "acoustic_ballad"),
    ("rubato_piano", "ambient"),
    ("ambient", "acoustic_ballad"),
]


def owner(metric: str) -> str:
    return next(n for n, c in registry().items() if any(m.name == metric for m in c.info.metrics))


@lru_cache(maxsize=4)
def _fixture(style, seed, duration, bpm=None, root=None):
    return synth.render(style, seed, duration, bpm, root)


@lru_cache(maxsize=2)
def _engine(evaluators, backend):
    return Engine(evaluators, cache=False, beat_backend=backend)


def _mix(job: Job):
    m, v = job.mutation, job.level
    beatless = {job.style, job.style_b} & synth.BEATLESS
    bpm = None if beatless else synth.STYLES[job.style].bpm + job.seed
    root = job.seed * 5 % 12
    length = 55.0 if beatless else max(45.0, 80 * 60 / bpm + 1)
    meter = synth.STYLES[job.style].meter
    a = _fixture(job.style, job.seed, length, bpm, root)
    b = _fixture(
        job.style_b,
        job.seed + 50,
        length,
        bpm * (1 + v / 100) if m == "tempo_mismatch" else bpm,
        (root + 7 * int(v)) % 12 if m == "key_distance" else root,
    )
    if beatless:  # no beat grid to place the transition on
        a.beats = np.arange(0, length, 1.0)
        a.bpm = 60.0
    start, beats = (4 * 4 * meter, 4 * meter) if not beatless else (24, 12)
    return synth.transition(
        a,
        b,
        start,
        beats,
        bass_swap=m != "shared_bass",
        cut=m == "hard_cut",
        offset_ms=v if m == "beat_offset" else 0,
        offset_beats=int(v) if m == "phrase_offset" else 0,
        b_gain_db=v if m == "level_mismatch" else 0,
        gap=v if m == "gap" else 0,
    ), 4 * meter


def _run(job: Job) -> tuple[Job, dict[str, float | None], dict[str, float]]:
    engine = _engine(job.evaluators, job.backend)
    values, seconds = {}, {}
    if job.kind == "clip":
        fx = _fixture(job.style, job.seed, CLIP_SECONDS)
        audio = fx.audio if job.mutation == "clean" else MUTATIONS[job.mutation](fx, job.level)
        report = engine.analyze(audio)
        for r in report.results:
            if r.status == "error":
                raise RuntimeError(f"{r.evaluator} on {job}: {r.message}")
            seconds[r.evaluator] = r.seconds / audio.duration
            values |= {k: m.value for k, m in r.metrics.items()}
        return job, values, seconds
    mix, phrase = _mix(job)
    for mode in ("mix", "tracks"):
        ctx = Context(transition=(mix.start, mix.end))
        if mode == "tracks":
            ctx.track_a = Placement(mix.a.audio, phrase_beats=phrase)
            ctx.track_b = Placement(mix.b.audio, mix_time=mix.b_mix_time)
        e = Engine(
            ["transition"],
            params={"transition": {"phrase_beats": phrase}},
            cache=False,
            beat_backend=job.backend,
        )
        r = e.analyze(mix.audio, context=ctx).results[0]
        if r.status != "ok":
            raise RuntimeError(f"{job}: {r.message}")
        values |= {f"{k}@{mode}": m.value for k, m in r.metrics.items()}
        seconds[f"transition@{mode}"] = r.seconds / mix.audio.duration
    return job, values, seconds


def plan(
    seeds: int,
    backend: str,
    models: tuple[str, ...] = (),
    styles=None,
    suites=("clip", "transition"),
) -> list[Job]:
    styles = list(styles or synth.STYLES)
    default = tuple(
        n
        for n, c in registry().items()
        if not c.info.optional and not c.info.requires and n != "novelty"
    )
    everything = default + models
    jobs = []
    if "clip" in suites:
        for style in styles:
            for seed in range(seeds):
                jobs.append(Job("clip", style, seed, "clean", 0, everything, backend))
                for m in MUTATIONS.values():
                    if m.needs_beat and style in synth.BEATLESS:
                        continue
                    if m.group == "neutral":
                        names = everything
                    else:
                        names = tuple(dict.fromkeys(owner(t) for t in m.targets)) + models
                    jobs += [Job("clip", style, seed, m.name, v, names, backend) for v in m.levels]
    if "transition" in suites:
        for a, b in PAIRS:
            if a not in styles or b not in styles:
                continue
            for seed in range(max(1, seeds // 2)):
                jobs.append(Job("transition", a, seed, "clean", 0, (), backend, b))
                for name, case in TRANSITIONS.items():
                    if case.needs_beat and {a, b} & synth.BEATLESS:
                        continue
                    jobs += [
                        Job("transition", a, seed, name, v, (), backend, b) for v in case.levels
                    ]
    return jobs


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def execute(jobs: list[Job], workers: int, progress=None) -> list:
    if workers <= 1:
        out = []
        for j in jobs:
            out.append(_run(j))
            if progress:
                progress(len(out), len(jobs))
        return out
    threads = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        # Neighbouring jobs share fixtures, whose features are cached per worker.
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init) as p:
            out = []
            for r in p.map(_run, jobs, chunksize=6):
                out.append(r)
                if progress:
                    progress(len(out), len(jobs))
            return out
    finally:
        if threads is None:
            del os.environ["OMP_NUM_THREADS"]
        else:
            os.environ["OMP_NUM_THREADS"] = threads


def summarize(results: list, seeds: int, backend: str, models: tuple[str, ...]) -> dict:
    table = {(j.kind, j.style, j.style_b, j.seed, j.mutation, j.level): v for j, v, _ in results}
    pref = {m.name for n in models for m in registry()[n].info.metrics}
    neutral = [m.name for m in MUTATIONS.values() if m.group == "neutral"]
    rows, response = [], []

    def clean_of(key):
        return table[(*key[:4], "clean", 0)]

    def deltas(kind, mutation, level, metric, sign=1):
        """{(style, seed): signed change}; None where the metric is undefined."""
        out = {}
        for key, v in table.items():
            if key[0] == kind and key[4] == mutation and key[5] == level:
                a, b = clean_of(key).get(metric), v.get(metric)
                name = key[1] if not key[2] else f"{key[1]}>{key[2]}"
                out[(name, key[3])] = None if a is None or b is None else sign * (b - a)
        return out

    def evaluate(kind, mutation, levels, unit, metric, sign, noise, tie=0.0):
        per_level, xs, ys, groups = [], [], [], []
        by_style = defaultdict(list)
        applicable = total = 0
        for rank, level in enumerate(levels, 1):
            d = deltas(kind, mutation, level, metric, sign)
            ok = {k: v for k, v in d.items() if v is not None}
            applicable, total = applicable + len(ok), total + len(d)
            for (style, seed), v in ok.items():
                xs.append(rank)
                ys.append(v)
                groups.append(f"{style}-{seed}")
                by_style[style].append(tie if v == 0 else float(v > 0))
            vals = np.array(list(ok.values()))
            test = np.array([v for (s, seed), v in ok.items() if seed % 2 == 1 or seeds == 1])
            per_level.append(
                {
                    "level": level,
                    "median_change": float(np.median(vals)) if len(vals) else None,
                    "detected": float((test > noise).mean()) if len(test) else None,
                }
            )
        if not ys:
            return None
        acc = [tie if v == 0 else float(v > 0) for v in ys]
        # Severity 0 is the clean file, whose change is zero by definition.
        fixtures = sorted(set(groups))
        rho = spearman(xs + [0] * len(fixtures), ys + [0.0] * len(fixtures))
        ci = bootstrap_ci(lambda a: a.mean(), acc, groups=groups)
        return {
            "suite": kind,
            "mutation": mutation,
            "unit": unit,
            "metric": metric,
            "expected": "increase" if sign > 0 else "decrease",
            "noise_threshold": noise,
            "levels": per_level,
            "direction_accuracy": float(np.mean(acc)),
            "direction_ci95": ci,
            "monotonicity": rho,
            "coverage": applicable / total,
            "n": applicable,
            "by_style": {s: float(np.mean(v)) for s, v in sorted(by_style.items())},
        }

    # Noise floor from neutral edits of even seeds; false positives counted on odd seeds.
    noise_of, neutral_rows = {}, []
    targets = [(t, s) for m in MUTATIONS.values() for t, s in m.targets.items()]
    for metric, sign in targets:
        cal, test = [], []
        for n in neutral:
            for (_, seed), v in deltas("clip", n, MUTATIONS[n].levels[0], metric, sign).items():
                if v is not None:
                    (cal if seed % 2 == 0 else test).append(v)
        noise = max(0.0, float(np.max(cal))) if cal else 0.0
        noise_of[metric] = noise
        if cal:
            neutral_rows.append(
                {
                    "metric": metric,
                    "noise_threshold": noise,
                    "false_positive_rate": float((np.array(test) > noise).mean()) if test else None,
                    "n_test": len(test),
                }
            )
    for m in MUTATIONS.values():
        for metric, sign in m.targets.items():
            row = evaluate("clip", m.name, m.levels, m.unit, metric, sign, noise_of[metric])
            if row:
                rows.append(row | {"group": m.group})
        for metric in sorted(pref):
            row = evaluate("clip", m.name, m.levels, m.unit, metric, -1, 0.0, tie=0.5)
            if row:
                response.append(
                    {
                        "metric": metric,
                        "mutation": m.name,
                        "group": m.group,
                        "prefers_original": row["direction_accuracy"],
                        "ci95": row["direction_ci95"],
                        "by_level": [
                            x["median_change"] and -x["median_change"] for x in row["levels"]
                        ],
                        "by_style": row["by_style"],
                    }
                )
    for name, case in TRANSITIONS.items():
        for metric, sign in case.targets.items():
            for mode in ("mix", "tracks"):
                row = evaluate(
                    "transition", name, case.levels, case.unit, f"{metric}@{mode}", sign, 0.0
                )
                if row:
                    rows.append(row | {"group": "transition"})

    # The clean transitions are aligned by construction, so these values are measurement error.
    accuracy = []
    for metric in ("beat_alignment_error_ms", "tempo_mismatch_pct", "phrase_alignment_error_beats"):
        for mode in ("mix", "tracks"):
            known = {
                "beat_alignment_error_ms": "beat_offset",
                "tempo_mismatch_pct": "tempo_mismatch",
                "phrase_alignment_error_beats": "phrase_offset",
            }[metric]
            err = []
            for key, v in table.items():
                if key[0] == "transition" and key[4] in ("clean", known):
                    x = v.get(f"{metric}@{mode}")
                    if x is not None:
                        truth = key[5]
                        if known == "phrase_offset":
                            n = 4 * synth.STYLES[key[1]].meter
                            truth = min(truth % n, n - truth % n)
                        err.append(abs(x - truth))
            if err:
                accuracy.append(
                    {
                        "metric": f"{metric}@{mode}",
                        "n": len(err),
                        "median_abs_error": float(np.median(err)),
                        "p90_abs_error": float(np.quantile(err, 0.9)),
                    }
                )

    speed = defaultdict(list)
    for _, _, s in results:
        for k, v in s.items():
            speed[k].append(v)
    return {
        "autotaste_version": VERSION,
        "beat_backend": backend,
        "seeds": seeds,
        "styles": sorted({j.style for j, *_ in results}),
        "runs": len(results),
        "sensitivity": rows,
        "neutral": neutral_rows,
        "ground_truth_error": accuracy,
        "preference_response": response,
        "seconds_per_audio_second": {k: float(np.median(v)) for k, v in sorted(speed.items())},
    }


def repeatability(backend: str, names: tuple[str, ...]) -> dict[str, float]:
    """Largest absolute difference between two uncached runs of each evaluator."""
    fx = synth.render("rock", 0, CLIP_SECONDS)
    runs = []
    for _ in range(2):
        audio = type(fx.audio)(fx.audio.samples.copy(), fx.audio.sr)
        runs.append(Engine(names, cache=False, beat_backend=backend).analyze(audio))
    out = {}
    for x, y in zip(runs[0].results, runs[1].results, strict=True):
        d = [abs(m.value - y.metrics[k].value) for k, m in x.metrics.items() if m.value is not None]
        out[x.evaluator] = float(max(d, default=0.0))
    return out


def validate(
    seeds: int = 2,
    backend: str = "auto",
    models: tuple[str, ...] = (),
    styles=None,
    workers: int = 1,
    suites=("clip", "transition"),
    progress=None,
) -> dict:
    from ..beats import resolve_backend

    for given, known in ((suites, ("clip", "transition")), (styles or (), synth.STYLES)):
        if set(given) - set(known):
            raise ValueError(f"unknown {sorted(set(given) - set(known))}; known: {list(known)}")
    if not suites:
        raise ValueError("no suites given")
    backend = resolve_backend(backend)
    jobs = plan(seeds, backend, tuple(models), styles, suites)
    summary = summarize(execute(jobs, workers, progress), seeds, backend, tuple(models))
    if "clip" in suites:
        names = tuple(
            n
            for n, c in registry().items()
            if not c.info.requires and (not c.info.optional or n in models)
        )
        summary["repeatability"] = repeatability(backend, names)
    return summary
