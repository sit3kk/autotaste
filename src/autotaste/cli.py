"""Command line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
import yaml

from .engine import Engine, PairReport, Windows
from .evaluator import Context, Placement, registry
from .html import num
from .schemas import Report, Strict

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    help="Evaluate rendered music.",
)

Evaluators = Annotated[
    str | None,
    typer.Option("--evaluators", "-e", help="Comma-separated names; `+name` adds to the defaults"),
]
Profile = Annotated[str | None, typer.Option(help="Built-in profile or YAML file")]
Config = Annotated[Path | None, typer.Option(help="YAML with engine settings")]
Device = Annotated[str | None, typer.Option(help="auto, cpu, cuda or mps")]
Seed = Annotated[int | None, typer.Option()]
Beats = Annotated[str | None, typer.Option("--beats", help="auto, beat_this or onset")]
NoCache = Annotated[bool, typer.Option("--no-cache")]
Html = Annotated[Path | None, typer.Option("--html", help="Write an HTML report")]
Out = Annotated[Path | None, typer.Option("--out", "-o", help="Write JSON")]
AsJson = Annotated[bool, typer.Option("--json", help="Print JSON to stdout")]
Workers = Annotated[int, typer.Option("--workers", "-j", min=1)]

AUDIO = {".wav", ".flac", ".aif", ".aiff", ".ogg", ".mp3", ".opus"}


class Settings(Strict):
    evaluators: list[str] | None = None
    profile: str = "default"
    params: dict[str, dict] = {}
    windows: str = "full"
    device: str = "auto"
    seed: int = 0
    beat_backend: str = "auto"
    cache: bool = True

    def engine(self) -> Engine:
        return Engine(**self.model_dump(exclude={"windows"}))


def names(text: str | None) -> list[str] | None:
    if text is None:
        return None
    chosen = [n.strip() for n in text.split(",") if n.strip()]
    plus = [n[1:] for n in chosen if n.startswith("+")]
    if not plus:
        return chosen
    base = [n for n, c in registry().items() if not c.info.optional]
    return base + plus + [n for n in chosen if not n.startswith("+")]


def settings(
    config,
    evaluators=None,
    profile=None,
    device=None,
    seed=None,
    beats=None,
    no_cache=False,
    windows=None,
) -> Settings:
    data = yaml.safe_load(config.read_text("utf-8")) or {} if config else {}
    if not isinstance(data, dict):
        raise ValueError(f"{config}: expected a mapping")
    given = {
        "evaluators": names(evaluators),
        "profile": profile,
        "device": device,
        "seed": seed,
        "beat_backend": beats,
        "windows": windows,
        "cache": False if no_cache else None,
    }
    return Settings.model_validate(data | {k: v for k, v in given.items() if v is not None})


def write(path: Path | None, text: str) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
        typer.echo(f"wrote {path}", err=True)


def dumps(x) -> str:
    return json.dumps(x, indent=2) + "\n"


def progress(done: int, total: int) -> None:
    if sys.stderr.isatty() or done == total:
        typer.echo(f"\r{done}/{total}", nl=done == total, err=True)


def show(report: Report) -> None:
    typer.echo(f"{report.audio}  {report.duration:.1f} s  profile {report.profile}")
    outside = {c.metric for c in report.profile_checks if not c.inside}
    for r in report.results:
        if r.end - r.start < report.duration - 0.01:
            continue
        if r.status != "ok":
            typer.echo(f"\n{r.evaluator}: {r.status} ({r.message})")
            continue
        region = r.details.get("region")
        at = f"  {region[0]:.2f}-{region[1]:.2f} s" if region else ""
        typer.echo(f"\n{r.evaluator}{at}")
        for k, m in r.metrics.items():
            text = f"{num(m.value)} {m.unit}" if m.value is not None else f"- ({m.reason})"
            flag = "  outside profile range" if k in outside else ""
            typer.echo(f"  {k:<32}{text:<20}  {m.kind.value}{flag}")
    if report.findings:
        typer.echo("\nfindings")
        for f in report.findings:
            typer.echo(f"  {f.start:7.2f}-{f.end:7.2f}  {f.severity.value:<8}{f.message}")
    if report.composite:
        c = report.composite
        typer.echo(f"\ncomposite {num(c.value)}" + (f" missing {c.missing}" if c.missing else ""))


def expand(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in AUDIO)
        elif p.exists():
            out.append(p)
        else:
            raise ValueError(f"{p} does not exist")
    if not out:
        raise ValueError("no audio files found")
    return out


@app.command()
def analyze(
    audio: Annotated[list[Path], typer.Argument(help="Files or folders")],
    evaluators: Evaluators = None,
    profile: Profile = None,
    windows: Annotated[str | None, typer.Option(help=Windows.parse.__doc__)] = None,
    config: Config = None,
    prompt: Annotated[
        str | None, typer.Option(help="Text prompt the audio was generated from")
    ] = None,
    genre: Annotated[
        str | None, typer.Option(help="Recorded in the report, does not change metrics")
    ] = None,
    reference: Annotated[
        list[Path] | None, typer.Option(help="Reference audio for `novelty`")
    ] = None,
    stem: Annotated[list[str] | None, typer.Option(help="name=path, for `masking`")] = None,
    device: Device = None,
    seed: Seed = None,
    beats: Beats = None,
    no_cache: NoCache = False,
    html: Html = None,
    out: Out = None,
    as_json: AsJson = False,
):
    """Analyze one or more files. JSON is an object for one file and a list for several."""
    from .audio import Audio

    s = settings(config, evaluators, profile, device, seed, beats, no_cache, windows)
    engine = s.engine()
    files = expand(audio)
    stems = dict(x.split("=", 1) for x in stem or [])
    ctx = Context(
        prompt=prompt,
        genre=genre,
        references=[Audio.load(p) for p in reference or []] or None,
        stems={k: Audio.load(v) for k, v in stems.items()} or None,
    )
    reports, unreadable = [], 0
    for p in files:
        try:
            reports.append(engine.analyze(p, s.windows, ctx))
        except (ValueError, RuntimeError, OSError) as e:
            if len(files) == 1:
                raise
            typer.echo(f"error: {p}: {e}", err=True)
            unreadable += 1
            continue
        if not as_json:
            show(reports[-1])
    data = [r.model_dump(mode="json") for r in reports]
    text = dumps(data[0] if len(files) == 1 else data)
    finish(reports, text, html, out, as_json)
    if unreadable:
        raise typer.Exit(1)


def finish(reports, text, html, out, as_json) -> None:
    from .html import render

    if as_json:
        typer.echo(text, nl=False)
    write(out, text)
    if html and reports:
        write(html, render(reports))
    errors = [(x.audio, r) for x in reports for r in x.results if r.status == "error"]
    for name, r in errors:
        typer.echo(f"error: {name}: {r.evaluator}: {r.message}", err=True)
    if errors:
        raise typer.Exit(1)


@app.command()
def compare(
    a: Path,
    b: Path,
    evaluators: Evaluators = None,
    profile: Profile = None,
    config: Config = None,
    device: Device = None,
    seed: Seed = None,
    beats: Beats = None,
    no_cache: NoCache = False,
    html: Html = None,
    out: Out = None,
    as_json: AsJson = False,
):
    """Compare two files metric by metric."""
    pair = (
        settings(config, evaluators, profile, device, seed, beats, no_cache).engine().compare(a, b)
    )
    if not as_json:
        typer.echo(f"{'metric':<32}{'a':>10}{'b':>10}  better")
        for c in pair.comparisons:
            typer.echo(f"{c.metric:<32}{num(c.a):>10}{num(c.b):>10}  {c.better or '-'}")
        for k, v in pair.preference.items():
            typer.echo(f"{k}: P(a preferred) = {v:.2f}")
    finish([pair.a, pair.b], pair.model_dump_json(indent=2) + "\n", html, out, as_json)


@app.command()
def transition(
    mix: Path,
    start: Annotated[float | None, typer.Option(help="Seconds; detected when omitted")] = None,
    end: Annotated[float | None, typer.Option()] = None,
    track_a: Annotated[Path | None, typer.Option(help="Outgoing source track")] = None,
    track_b: Annotated[Path | None, typer.Option(help="Incoming source track")] = None,
    a_at: Annotated[
        str, typer.Option(help="mix_time:track_time[:rate] of the outgoing track")
    ] = "0:0",
    b_at: Annotated[
        str | None, typer.Option(help="mix_time:track_time[:rate]; default: starts at --start")
    ] = None,
    phrase_beats: Annotated[int | None, typer.Option()] = None,
    evaluators: Evaluators = "transition",
    profile: Profile = None,
    config: Config = None,
    device: Device = None,
    seed: Seed = None,
    beats: Beats = None,
    no_cache: NoCache = False,
    html: Html = None,
    out: Out = None,
    as_json: AsJson = False,
):
    """Evaluate a DJ transition from the mix alone or with both source tracks."""
    from .audio import Audio

    if (start is None) != (end is None):
        raise ValueError("give both --start and --end, or neither")
    if (track_a is None) != (track_b is None):
        raise ValueError("give both --track-a and --track-b, or neither")
    if track_a and start is None:
        raise ValueError("source tracks need --start and --end")

    def place(path, at):
        v = [float(x) for x in at.split(":")]
        if not 2 <= len(v) <= 3 or v[-1] <= 0 < len(v) - 2:
            raise ValueError(f"{at!r}: expected mix_time:track_time[:rate]")
        return Placement(Audio.load(path), *v, phrase_beats=phrase_beats)

    ctx = Context()
    if start is not None:
        ctx.transition = (start, end)
    if track_a:
        ctx.track_a, ctx.track_b = place(track_a, a_at), place(track_b, b_at or f"{start}:0")
    s = settings(config, evaluators, profile, device, seed, beats, no_cache)
    if phrase_beats and "transition" in (s.evaluators or []):
        s.params.setdefault("transition", {})["phrase_beats"] = phrase_beats
    report = s.engine().analyze(mix, "transition", ctx)
    if not as_json:
        show(report)
    finish([report], report.model_dump_json(indent=2) + "\n", html, out, as_json)


@app.command()
def benchmark(
    dataset: Annotated[Path, typer.Option(help="Folder with manifest.jsonl")],
    evaluators: Evaluators = None,
    split: Annotated[str, typer.Option(help="all, dev or test")] = "all",
    device: Device = None,
    seed: Annotated[int, typer.Option()] = 0,
    beats: Beats = "auto",
    workers: Workers = 1,
    html: Html = None,
    out: Out = None,
    as_json: AsJson = False,
):
    """Measure agreement between metrics and human ratings."""
    from . import dataset as ds
    from .html import render_benchmark

    if split not in ("all", "dev", "test"):
        raise ValueError("--split must be all, dev or test")
    r = ds.benchmark(
        dataset,
        names(evaluators),
        split,
        seed,
        workers,
        progress,
        device=device or "auto",
        beat_backend=beats,
    )
    if not as_json:
        for m in r["metrics"]:
            line = f"{m['metric']:<32}"
            if m.get("pairwise_accuracy") is not None:
                line += f"pairwise {m['pairwise_accuracy']:.3f} "
                line += f"{interval(m['pairwise_ci95'])} n={m['n_pairs']}  "
            if m.get("spearman") is not None:
                line += (
                    f"spearman {m['spearman']:+.3f} {interval(m['spearman_ci95'])} n={m['n_rated']}"
                )
            typer.echo(line)
    emit(r, out, as_json)
    if html:
        write(html, render_benchmark(r, f"Benchmark: {r['dataset']}"))
    check_errors(r)


def check_errors(result: dict) -> None:
    if result["errors"]:
        typer.echo(f"{len(result['errors'])} files had evaluator errors", err=True)
        raise typer.Exit(1)


def interval(x) -> str:
    return f"[{x[0]:.2f}, {x[1]:.2f}]" if x else ""


def emit(data, out, as_json) -> None:
    if as_json:
        typer.echo(dumps(data), nl=False)
    write(out, dumps(data))


@app.command("validate-evaluators")
def validate_evaluators(
    seeds: Annotated[
        int, typer.Option(min=1, help="Fixtures per style; false-positive rates need 2")
    ] = 2,
    styles: Annotated[str | None, typer.Option(help="Comma-separated subset")] = None,
    suites: Annotated[str, typer.Option()] = "clip,transition",
    models: Annotated[str | None, typer.Option(help="Also run these optional evaluators")] = None,
    beats: Beats = "auto",
    workers: Workers = 1,
    min_accuracy: Annotated[
        float | None, typer.Option(help="Exit 1 if any metric's direction accuracy is lower")
    ] = None,
    html: Html = None,
    out: Out = None,
    as_json: AsJson = False,
):
    """Apply known modifications to synthetic audio and measure how the metrics respond."""
    from .benchmark.validate import validate
    from .html import render_benchmark

    split = lambda t: tuple(x.strip() for x in t.split(",") if x.strip())  # noqa: E731
    r = validate(
        seeds,
        beats,
        split(models or ""),
        split(styles) if styles else None,
        workers,
        split(suites),
        progress,
    )
    if not as_json:
        typer.echo(
            f"{'modification':<17}{'metric':<40}{'direction':>10}{'monotonic':>11}{'coverage':>10}"
        )
        for x in r["sensitivity"]:
            typer.echo(
                f"{x['mutation']:<17}{x['metric']:<40}{x['direction_accuracy']:>10.2f}"
                f"{num(x['monotonicity']):>11}{x['coverage']:>10.2f}"
            )
    emit(r, out, as_json)
    if html:
        write(html, render_benchmark(r, "Evaluator validation"))
    weak = [x for x in r["sensitivity"] if min_accuracy and x["direction_accuracy"] < min_accuracy]
    for x in weak:
        typer.echo(f"below {min_accuracy}: {x['mutation']} / {x['metric']}", err=True)
    if weak:
        raise typer.Exit(1)


@app.command()
def report(
    results: Annotated[Path, typer.Argument(help="JSON file or folder of JSON results")],
    out: Annotated[Path | None, typer.Option("--out", "-o")] = None,
):
    """Build HTML from saved JSON. Several analyses are compared in one page."""
    from .html import render, render_benchmark

    files = sorted(results.glob("*.json")) if results.is_dir() else [results]
    target = out or (results / "report.html" if results.is_dir() else results.with_suffix(".html"))
    reports = []
    for f in files:
        data = json.loads(f.read_text("utf-8"))
        if isinstance(data, dict) and "comparisons" in data:
            pair = PairReport.model_validate(data)
            reports += [pair.a, pair.b]
        elif isinstance(data, dict) and ("sensitivity" in data or "dataset" in data):
            path = f.with_suffix(".html") if len(files) > 1 else target
            write(path, render_benchmark(data, f.stem))
        else:
            reports += [
                Report.model_validate(x) for x in (data if isinstance(data, list) else [data])
            ]
    if reports:
        write(target, render(reports))
    elif not files:
        raise ValueError(f"no JSON files in {results}")


@app.command()
def test(
    specs: Annotated[list[Path], typer.Argument(help="YAML test files")],
    device: Device = None,
    beats: Beats = "auto",
    no_cache: NoCache = False,
    out: Out = None,
    as_json: AsJson = False,
):
    """Run quality regression tests. Audio paths are relative to each YAML file."""
    from .regression import load_tests, run_test

    results = []
    for p in specs:
        for t in load_tests(p):
            results += run_test(
                t, p.parent, device=device or "auto", beat_backend=beats, cache=not no_cache
            )
    bad = [r for r in results if not r.passed]
    if not as_json:
        for r in results:
            bounds = " ".join(
                f"{k} {v:g}" for k, v in (("min", r.min), ("max", r.max)) if v is not None
            )
            typer.echo(
                f"{'PASS' if r.passed else 'FAIL'}  {r.test}  {r.audio}  "
                f"{r.metric} = {num(r.value)}  ({bounds})" + (f"  {r.reason}" if r.reason else "")
            )
        typer.echo(f"{len(results) - len(bad)} passed, {len(bad)} failed")
    emit([r.model_dump() for r in results], out, as_json)
    if bad:
        raise typer.Exit(1)


@app.command()
def calibrate(
    audio: Annotated[list[Path], typer.Argument(help="Files that are already accepted")],
    metrics: Annotated[str, typer.Option(help="Comma-separated")],
    name: Annotated[str, typer.Option()] = "calibrated",
    quantile: Annotated[float, typer.Option(min=0.5, max=1)] = 1.0,
    margin: Annotated[float, typer.Option(min=0)] = 0.1,
    beats: Beats = "auto",
    out: Annotated[Path | None, typer.Option("--out", "-o")] = None,
):
    """Write a regression test whose bounds come from accepted files."""
    from .regression import calibrate as run

    t, counts = run(
        [p.resolve() for p in expand(audio)],
        [m.strip() for m in metrics.split(",")],
        name,
        quantile,
        margin,
        beat_backend=beats,
    )
    text = yaml.safe_dump(t.model_dump(exclude_defaults=True), sort_keys=False)
    if out:
        write(out, text)
    else:
        typer.echo(text, nl=False)
    typer.echo("reference values: " + ", ".join(f"{k} {n}" for k, n in counts.items()), err=True)


@app.command()
def listen(
    study: Annotated[Path, typer.Argument(help="YAML with `name` and `pairs`")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Ratings are appended here")] = Path(
        "ratings.jsonl"
    ),
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
):
    """Serve a blind A/B listening test."""
    from .human.server import serve
    from .human.session import load_study

    def ready(server):
        typer.echo(f"http://{host}:{server.server_address[1]}  (Ctrl+C stops)", err=True)

    serve(load_study(study), study.parent, out, host, port, ready)


@app.command()
def agreement(
    study: Path,
    ratings: Path,
    evaluators: Evaluators = None,
    workers: Workers = 1,
    beats: Beats = "auto",
    html: Html = None,
    out: Out = None,
    parquet: Annotated[Path | None, typer.Option(help="Also export the ratings")] = None,
    as_json: AsJson = False,
):
    """Inter-rater agreement and metric-human agreement for a listening test."""
    from .html import render_benchmark
    from .human.session import analyze as run
    from .human.session import export_parquet, load_study, read_ratings

    rows = read_ratings(ratings)
    if parquet:
        export_parquet(rows, parquet)
    r = run(load_study(study), rows, study.parent, names(evaluators), workers, beat_backend=beats)
    if not as_json:
        typer.echo(f"{r['raters']} raters, {r['ratings']} ratings")
        for k, v in r["inter_rater"].items():
            typer.echo(f"alpha {k:<30}{num(v)}")
        for m in r["metrics"]:
            typer.echo(
                f"{m['metric']:<32}pairwise {num(m['pairwise_accuracy'])} "
                f"{interval(m['pairwise_ci95'])}"
            )
        for s, rows in r["scales"].items():
            for m in rows:
                typer.echo(
                    f"{m['metric']:<32}{s} spearman {num(m['spearman'])} "
                    f"{interval(m['spearman_ci95'])}"
                )
    emit(r, out, as_json)
    if html:
        write(html, render_benchmark(r, f"Listening test: {r['dataset']}"))
    check_errors(r)


@app.command()
def evaluators(as_json: AsJson = False):
    """List evaluators and their metrics."""
    infos = [c.info for c in registry().values()]
    if as_json:
        typer.echo(dumps([i.model_dump(mode="json") for i in infos]), nl=False)
        return
    for i in infos:
        needs = (
            f", needs {', '.join(r for r in i.requires if r != 'audio')}"
            if set(i.requires) - {"audio"}
            else ""
        )
        typer.echo(f"{i.name} {i.version} ({'optional' if i.optional else 'default'}{needs})")
        for m in i.metrics:
            typer.echo(f"  {m.name:<32}{m.unit:<8}{m.kind.value:<14}{m.description}")


@app.command()
def synth(
    out: Path,
    styles: Annotated[str | None, typer.Option(help="Comma-separated; all by default")] = None,
    seconds: Annotated[float, typer.Option(min=5)] = 32,
    seed: Annotated[int, typer.Option()] = 0,
    transition: Annotated[
        str | None, typer.Option(help="styleA:styleB, writes a mix and both tracks")
    ] = None,
    offset_ms: Annotated[float, typer.Option(help="Beat offset of the incoming track")] = 0,
):
    """Write synthetic test audio with known ground truth."""
    from .benchmark import synth as sy

    chosen = transition.split(":") if transition else styles.split(",") if styles else sy.STYLES
    if transition and len(chosen) != 2:
        raise ValueError("--transition needs styleA:styleB")
    unknown = set(chosen) - set(sy.STYLES)
    if unknown:
        raise ValueError(f"unknown styles {sorted(unknown)}; known: {', '.join(sy.STYLES)}")
    out.mkdir(parents=True, exist_ok=True)
    truth = {}
    if transition:
        a, b = chosen
        bpm = sy.STYLES[a].bpm
        length = max(seconds, 80 * 60 / bpm + 1)
        mix = sy.transition(
            sy.render(a, seed, length, bpm),
            sy.render(b, seed + 50, length, bpm),
            offset_ms=offset_ms,
        )
        for name, x in (("mix", mix.audio), ("a", mix.a.audio), ("b", mix.b.audio)):
            x.save(out / f"{name}.wav")
        truth["mix.wav"] = {
            "start": mix.start,
            "end": mix.end,
            "b_mix_time": mix.b_mix_time,
            "offset_ms": offset_ms,
            "bpm": bpm,
        }
    else:
        for s in chosen:
            fx = sy.render(s, seed, seconds)
            fx.audio.save(out / f"{s}.wav")
            truth[f"{s}.wav"] = {"bpm": fx.bpm, "key": fx.key}
    write(out / "truth.json", dumps(truth))


def main() -> None:
    try:
        app()
    except (ValueError, RuntimeError, OSError, yaml.YAMLError) as e:
        if isinstance(e, BrokenPipeError):
            raise
        typer.echo(f"error: {e}", err=True)
        sys.exit(2)
