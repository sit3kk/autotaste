"""Render a transition with a 40 ms beat error and measure it."""

from autotaste import Context, Engine, Placement
from autotaste.benchmark import synth

a = synth.render("house", seed=0, duration=40, bpm=124)
b = synth.render("rock", seed=1, duration=40, bpm=124)
mix = synth.transition(a, b, start_beat=32, beats=16, offset_ms=40)

context = Context(
    transition=(mix.start, mix.end),
    track_a=Placement(a.audio),
    track_b=Placement(b.audio, mix_time=mix.b_mix_time),
)
report = Engine(["transition"]).analyze(mix.audio, context=context)
for name, m in report.results[0].metrics.items():
    print(f"{name:<30} {m.value if m.value is None else round(m.value, 3)} {m.unit}")
