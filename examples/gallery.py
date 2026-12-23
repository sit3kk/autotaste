"""Build docs/examples.md, docs/metrics.md and their pictures from real runs on synthetic audio.

python examples/gallery.py                    # rebuild the pages
python examples/gallery.py --audio gallery    # only write the audio, to listen and try commands
"""

import argparse
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autotaste import Audio, Context, Engine, Placement
from autotaste.benchmark import synth
from autotaste.benchmark.mutations import MUTATIONS
from autotaste.evaluator import registry
from autotaste.profiles import load_profile

DOCS = Path(__file__).parents[1] / "docs"
W, PAD = 1200, 28
AMBER, PINK, INK, SOFT = "#FFB08A", "#FF4FA3", "#ECEDEF", "#9A9A9A"


@dataclass
class Case:
    name: str
    title: str
    text: str
    metrics: tuple[str, ...]
    clip: tuple[str, str, float] | None = None  # style, mutation, level
    mix: dict = field(default_factory=dict)  # arguments of `mixed`
    view: Callable | None = None  # findings, start, end -> seconds to draw
    lowpass: bool = False
    beats: bool = False  # draw the true beats


def around(seconds):
    def view(found, start, end):
        t = (found[0].start + found[0].end) / 2 if found else (start + end) / 2
        t0 = max(0, t - seconds / 2)
        return t0, t0 + seconds

    return view


CLIPS = [
    Case(
        "clipping",
        "Clipping",
        "The peaks are cut flat 6 dB below their original height.",
        ("clipped_samples_pct",),
        ("house", "clipping", 6),
        view=around(2),
    ),
    Case(
        "click",
        "Click",
        "One damaged sample, as left by a bad edit. Drum attacks are not counted.",
        ("click_count",),
        ("house", "clicks", 1),
        view=around(2),
    ),
    Case(
        "dropout",
        "Dropout",
        "50 ms of silence in the middle of a bar.",
        ("dropout_count",),
        ("house", "dropouts", 1),
        view=around(2),
    ),
    Case(
        "stutter",
        "Repeated buffer",
        "In three places a 120 ms piece plays eight times in a row, as when a renderer hangs. "
        "The picture shows the first one.",
        ("stutter_count",),
        ("house", "stutter", 3),
        view=around(4),
    ),
    Case(
        "level_jump",
        "Level jump",
        "The first half is 12 dB quieter, as when two clips are joined without matching loudness.",
        ("max_level_jump_lu", "loudness_range_lu"),
        ("house", "level_jump", 12),
    ),
    Case(
        "broken_beat",
        "Broken beat",
        "4-second pieces joined in the wrong order, so most joins fall between beats. "
        "Treat this one as a hint: it reported one join out of five, about half a second early.",
        ("beat_break_count",),
        ("rock", "segment_shuffle", 4),
        view=around(4),
    ),
    Case(
        "phase",
        "Channels out of phase",
        "The right channel is an inverted copy of the left. A mono speaker plays silence.",
        ("phase_correlation", "mono_loss_db"),
        ("house", "phase_inversion", 1),
    ),
]
MIXES = [
    Case(
        "beats_apart",
        "Beats do not line up",
        "Track B starts 60 ms late, so every kick is heard twice. White lines are the true beats.",
        ("beat_alignment_error_ms",),
        mix={"offset_ms": 60},
        beats=True,
        view=around(2),
    ),
    Case(
        "tempo",
        "Different tempo",
        "124 BPM into 126 BPM. The beats drift apart during the blend. "
        "White lines are the true beats.",
        ("tempo_mismatch_pct", "beat_alignment_error_ms"),
        mix={"bpm_b": 126},
        beats=True,
        view=lambda f, s, e: (e - 2.5, e - 0.5),
    ),
    Case(
        "two_basses",
        "Two basslines at once",
        "The bass of track A stays in while the bass of track B is already playing. "
        "The picture shows only the sound below 150 Hz. Caught in 7 of 9 style pairs.",
        ("bass_overlap_pct", "bass_buildup_db"),
        mix={"a": "rock", "bass_swap": False},
        view=lambda f, s, e: (s - 2, e + 2),
        lowpass=True,
    ),
    Case(
        "key_clash",
        "Clashing keys",
        "C minor into F sharp minor, the most distant key.",
        ("harmonic_compatibility",),
        mix={"root_b": 6},
    ),
    Case(
        "gap",
        "Hole in the transition",
        "The sound stops for a second halfway through.",
        ("cutoff_db", "energy_dip_lu"),
        mix={"gap": 1.0},
        view=lambda f, s, e: (s - 2, e + 2),
    ),
    Case(
        "quiet_b",
        "Next track too quiet",
        "Track B is 9 dB quieter than it should be.",
        ("loudness_step_lu",),
        mix={"b_gain_db": -9},
        view=lambda f, s, e: (s - 6, e + 6),
    ),
]
MISSES = [
    ("missed_click", "One click in a rock clip", ("rock", "clicks", 1), "click_count"),
    (
        "missed_stutter",
        "One repeated buffer in a house clip",
        ("house", "stutter", 1),
        "stutter_count",
    ),
    ("missed_clipping", "Clipping by 1 dB", ("rock", "clipping", 1), "clipped_samples_pct"),
]


def clip(style, mutation=None, level=0.0) -> Audio:
    fx = synth.render(style, 0, 16 if style == "house" else 24)
    return MUTATIONS[mutation](fx, level) if mutation else fx.audio


def mixed(a="house", b="house", bpm_b=124, root_b=0, **errors) -> synth.Mix:
    return synth.transition(
        synth.render(a, 0, 45, 124, 0), synth.render(b, 50, 45, bpm_b, root_b), **errors
    )


def measure(mix: synth.Mix):
    ctx = Context(
        transition=(mix.start, mix.end),
        track_a=Placement(mix.a.audio),
        track_b=Placement(mix.b.audio, mix_time=mix.b_mix_time),
    )
    return Engine(["transition"], cache=False).analyze(mix.audio, "transition", ctx)


def bars(audio: Audio, left, t0, t1, top, height, colour, found, scale) -> str:
    """Waveform as thin bars. Bars inside a finding are drawn in white."""
    n = (W - PAD - left) // 4
    x = audio.mono()
    edges = (np.linspace(t0, t1, n + 1) * audio.sr).astype(int).clip(0, len(x) - 1)
    plain, marked = [], []
    for i in range(n):
        h = max(1.0, np.abs(x[edges[i] : edges[i + 1] + 1]).max() / scale * height / 2)
        t = [t0 + (t1 - t0) * k / n for k in (i, i + 1)]
        hit = any(f.start < t[1] and f.end >= t[0] and (f.start > t0 or f.end < t1) for f in found)
        mid = top + height / 2
        (marked if hit else plain).append(f"M{left + 4 * i + 1} {mid - h:.1f}V{mid + h:.1f}")
    return "".join(
        f'<path d="{"".join(p)}" stroke="{c}" stroke-width="2.4"/>'
        for p, c in ((plain, colour), (marked, INK))
        if p
    )


def picture(path: Path, title: str, lanes, t0, t1, found, region=None, beats=()) -> None:
    lane = 150 if len(lanes) == 1 else 104
    h = 52 + lane * len(lanes) + 34
    left = 100 if lanes[0][0] else PAD
    at = lambda t: left + (min(max(t, t0), t1) - t0) / (t1 - t0) * (W - PAD - left)  # noqa: E731
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" role="img" '
        f'font-family="-apple-system,BlinkMacSystemFont,Inter,system-ui,sans-serif">'
        f"<title>{title}</title>",
        '<defs><linearGradient id="g" x1="0" y1="0" x2=".2" y2="1"><stop stop-color="#1f1f1f"/>'
        '<stop offset="1" stop-color="#151717"/></linearGradient></defs>',
        f'<rect width="{W}" height="{h}" rx="16" fill="url(#g)"/>',
    ]
    if region:
        a, b = (at(t) for t in region)
        out.append(
            f'<rect x="{a:.1f}" y="44" width="{b - a:.1f}" height="{h - 78}" rx="6" '
            f'fill="{INK}" opacity=".05"/>'
        )
    spans = []
    for f in found:
        if f.end < t0 or f.start > t1 or (f.start <= t0 and f.end >= t1):
            continue
        a, b = at(f.start) - 4, at(f.end) + 4
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(b, spans[-1][1])
        else:
            spans.append([a, b, f.message])
    for a, b, _ in spans:
        out.append(
            f'<rect x="{a:.1f}" y="44" width="{b - a:.1f}" height="{h - 78}" rx="6" '
            f'fill="{PINK}" opacity=".32"/>'
        )
    # A whole mix is drawn at one scale, so that levels can be compared between tracks.
    scale = max(
        np.abs(a.mono()[int(max(t0, 0) * a.sr) : int(t1 * a.sr)]).max() for _, a, _ in lanes
    )
    for i, (label, audio, colour) in enumerate(lanes):
        top = 48 + i * lane
        out.append(bars(audio, left, t0, t1, top, lane - 14, colour, found, scale * 1.05))
        if label:
            out.append(
                f'<text x="{PAD}" y="{top + (lane - 14) / 2 + 5}" font-size="16" '
                f'fill="{SOFT}">{label}</text>'
            )
        if beats:
            lines = "".join(f"M{at(t):.1f} {top}v{lane - 14}" for t in beats[i] if t0 < t < t1)
            out.append(f'<path d="{lines}" stroke="{INK}" stroke-width="2"/>')
    note = found[0].message if found else title
    out.append(
        f'<text x="{PAD}" y="30" font-size="18" font-weight="600" fill="{INK}">{note}</text>'
    )
    for t, anchor in ((t0, "start"), (t1, "end")):
        out.append(
            f'<text x="{at(t):.0f}" y="{h - 12}" font-size="14" text-anchor="{anchor}" '
            f'fill="{SOFT}">{t:.1f} s</text>'
        )
    path.write_text("\n".join([*out, "</svg>"]) + "\n", "utf-8")


def low(audio: Audio) -> Audio:
    from scipy import signal

    sos = signal.butter(6, 150, "lowpass", fs=audio.sr, output="sos")
    return Audio(signal.sosfiltfilt(sos, audio.samples), audio.sr)


def run(name: str):
    """Report before and after the fault. Draws the picture."""
    case = next(c for c in CLIPS + MIXES if c.name == name)
    if case.clip:
        engine = Engine(["defects", "levels", "rhythm", "stereo"], cache=False)
        clean, bad = clip(case.clip[0]), clip(*case.clip)
        before, after = engine.analyze(clean), engine.analyze(bad)
        t0, t1 = 0, bad.duration
        lanes = [("", bad, AMBER)]
        if case.name == "phase":
            left, right = (Audio(c[None], bad.sr) for c in bad.samples)
            lanes = [("left", left, AMBER), ("right", right, AMBER), ("mono", bad, AMBER)]
        region, beats = None, ()
    else:
        styles = {k: case.mix[k] for k in ("a", "b") if k in case.mix}
        mix = mixed(**case.mix)
        before, after = measure(mixed(**styles)), measure(mix)
        region = (mix.start, mix.end)
        beats = (mix.a.beats, mix.b.beats + mix.b_mix_time) if case.beats else ()
        t0, t1 = mix.start - 2, mix.end + 2
        lanes = [("track A", mix.a_rendered, AMBER), ("track B", mix.b_rendered, PINK)]
        if case.name == "gap":
            lanes = [("mix", mix.audio, AMBER)]
        if case.lowpass:
            lanes = [(n, low(a), c) for n, a, c in lanes]
    found = after.findings
    if case.view:
        t0, t1 = case.view(found, *(region or (t0, t1)))
    marks = found if case.beats else [f for f in found if f.end - f.start < 0.9 * (t1 - t0)]
    if case.name != "key_clash":
        picture(DOCS / "img" / f"{case.name}.svg", case.title, lanes, t0, t1, marks, region, beats)
    return before, after, region


def mp3(audio: Audio, name: str) -> None:
    """Write a small file for listening."""
    import soundfile as sf

    path = DOCS / "audio" / f"{name}.mp3"
    sf.write(path, audio.samples.T, audio.sr, format="MP3", compression_level=0.2)


def around_transition(mix: synth.Mix) -> Audio:
    a, b = (int(t * mix.audio.sr) for t in (mix.start - 6, mix.end + 6))
    return Audio(mix.audio.samples[:, a:b], mix.audio.sr)


def write_mp3() -> None:
    (DOCS / "audio").mkdir(exist_ok=True)
    for c in CLIPS:
        mp3(clip(c.clip[0]), clean_name(c))
        mp3(clip(*c.clip), c.name)
    for c in MIXES:
        mp3(around_transition(mixed(a=c.mix.get("a", "house"))), clean_name(c))
        mp3(around_transition(mixed(**c.mix)), c.name)
    for name, _, args, _ in MISSES:
        mp3(clip(*args), name)


def clean_name(c: Case) -> str:
    return f"clean_{c.clip[0]}" if c.clip else f"clean_mix_{c.mix.get('a', 'house')}"


def num(m) -> str:
    if m is None or m.value is None:
        return "not measurable"
    value = f"{m.value:.2f}".rstrip("0").rstrip(".")
    return value if m.unit in ("count", "ratio", "r") else f"{value} {m.unit}"


def section(case: Case, before, after, region) -> str:
    limits = load_profile("club_mix").ranges
    command = (
        f"music-eval analyze gallery/{case.name}.wav"
        if case.clip
        else f"music-eval transition gallery/{case.name}/mix.wav --profile club_mix \\\n"
        f"  --start {region[0]:.2f} --end {region[1]:.2f} \\\n"
        f"  --track-a gallery/{case.name}/a.wav --track-b gallery/{case.name}/b.wav"
    )
    out = [f"### {case.title}", "", case.text, ""]
    out += [
        f"Listen: [clean](audio/{clean_name(case)}.mp3?raw=true) · "
        f"[with the fault](audio/{case.name}.mp3?raw=true)",
        "",
    ]
    if case.name != "key_clash":
        out += [f'<img src="img/{case.name}.svg" alt="{case.title}" width="100%">', ""]
    head = "| Metric | Clean | With the fault |"
    out += [
        head + (" `club_mix` range |" if case.mix else ""),
        "|---|---|---|" + "---|" * bool(case.mix),
    ]
    for name in case.metrics:
        row = (
            f"| `{name}` | {num(before.metric_value(name))} | **{num(after.metric_value(name))}** |"
        )
        if case.mix:
            r = limits.get(name)
            ends = [] if r is None else [(r.min, "at least"), (r.max, "at most")]
            row += (
                " " + (", ".join(f"{t} {v:g}" for v, t in ends if v is not None) or "none") + " |"
            )
        out.append(row)
    if after.findings:
        lines = [
            f"{f.start:7.2f}-{f.end:7.2f}  {f.severity.value:<8}{f.message}" for f in after.findings
        ]
        more = [f"... {len(lines) - 4} more"] if len(lines) > 5 else []
        out += ["", "```", *(lines[:4] if more else lines), *more, "```"]
    else:
        out += ["", "No finding is reported: the number is there, you decide what is too much."]
    return "\n".join([*out, "", "```bash", command, "```", ""])


def miss(row) -> str:
    name, title, args, metric = row
    v = Engine(["defects"], cache=False).analyze(clip(*args)).metric_value(metric)
    if v.value != 0:
        raise ValueError(f"{title}: now detected, choose another example")
    return f"| {title} | `{metric}` | {num(v)} | [listen](audio/{name}.mp3?raw=true) |"


def metrics_page() -> str:
    out = [
        "# Metrics",
        "",
        "<!-- Generated by examples/gallery.py from the evaluator registry. -->",
        "",
        "*Kind* says how to read a value: `technical` is a property of the signal, `contextual`",
        "depends on genre and intent, `preference` comes from a model trained on human ratings,",
        "`experimental` has no validated link to quality. *Better* is empty when no direction is",
        "better in general.",
        "",
        "Evaluators marked *optional* run only when selected, for example `-e +tunejury`.",
        "",
    ]
    builtin = [(n, c) for n, c in registry().items() if c.__module__.startswith("autotaste.")]
    for name, cls in sorted(builtin, key=lambda x: (x[1].info.optional, x[0])):
        i = cls.info
        needs = f" Needs: {', '.join(i.requires)}." if i.requires else ""
        out += [f"## `{name}`" + (" (optional)" if i.optional else ""), ""]
        if needs:
            out += [needs.strip(), ""]
        out += ["| Metric | Unit | Kind | Better | Meaning |", "|---|---|---|---|---|"]
        for m in i.metrics:
            better = {"lower_is_better": "lower", "higher_is_better": "higher"}.get(m.direction, "")
            out.append(f"| `{m.name}` | {m.unit} | {m.kind} | {better} | {m.description} |")
        out += ["", *[f"- {x}" for x in i.limitations], ""]
    return "\n".join(out).rstrip() + "\n"


def write_audio(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    clip("house").save(root / "clean.wav")
    for c in CLIPS:
        clip(*c.clip).save(root / f"{c.name}.wav")
    for c in MIXES:
        mix, folder = mixed(**c.mix), root / c.name
        folder.mkdir(exist_ok=True)
        mix.audio.save(folder / "mix.wav")
        # Track B is trimmed or padded so that it starts where the transition does.
        skip = round((round(mix.start, 2) - mix.b_mix_time) * mix.b.audio.sr)
        b = mix.b.audio.samples
        b = b[:, skip:] if skip >= 0 else np.pad(b, ((0, 0), (-skip, 0)))
        mix.a.audio.save(folder / "a.wav")
        Audio(b, mix.b.audio.sr).save(folder / "b.wav")
        print(f"{folder}: --start {mix.start:.2f} --end {mix.end:.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--audio", type=Path, metavar="DIR")
    p.add_argument("-j", type=int, default=2)
    args = p.parse_args()
    if args.audio:
        return write_audio(args.audio)
    (DOCS / "img").mkdir(exist_ok=True)
    write_mp3()
    (DOCS / "metrics.md").write_text(metrics_page(), "utf-8")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cases = CLIPS + MIXES
    with ProcessPoolExecutor(args.j) as pool:
        misses = pool.map(miss, MISSES)
        parts = [
            section(c, *r)
            for c, r in zip(cases, pool.map(run, [c.name for c in cases]), strict=True)
        ]
        misses = list(misses)
    n = len(CLIPS)
    page = INTRO + "\n".join(parts[:n]) + BETWEEN + "\n".join(parts[n:]) + MISSED
    (DOCS / "examples.md").write_text(page.replace("@MISSES@", "\n".join(misses)), "utf-8")


INTRO = """# What it catches

<!-- Generated by examples/gallery.py. Edit the text there. -->

Synthetic music with one known fault each. The numbers and messages are real output, and the pink
area is what autotaste reported.

The MP3 files are for listening. The numbers come from WAV files, because
[MP3 coding hides some faults](benchmark.md#after-mp3-and-other-lossy-coding). Create them with:

```bash
python examples/gallery.py --audio gallery
```

## In a track

"""
BETWEEN = """
## In a DJ transition

House and rock tracks at 124 BPM, 16 beats of blend. The light area is the transition. All the
commands use both source tracks. [Checking transitions](transitions.md) explains what you get from
the mix alone.

"""
MISSED = """
## What it does not catch

These faults are in the audio and autotaste reports nothing:

| Fault | Metric | Reported | |
|---|---|---|---|
@MISSES@

How often each fault is caught, over all styles: [benchmark](benchmark.md).

It also cannot tell whether music is good. A clean, well-aligned transition between two tracks that
do not fit together gets good numbers.
"""

if __name__ == "__main__":
    main()
