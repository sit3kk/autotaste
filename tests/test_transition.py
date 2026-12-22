import numpy as np
import pytest

from autotaste import Audio, Context, Engine, Placement
from autotaste import beats as B
from autotaste.benchmark import synth
from autotaste.evaluators.transition import detect_transition, fit_ramp


def run(mix, tracks=True):
    ctx = Context(transition=(mix.start, mix.end))
    if tracks:
        ctx.track_a = Placement(mix.a.audio)
        ctx.track_b = Placement(mix.b.audio, mix_time=mix.b_mix_time)
    return Engine(["transition"], cache=False, beat_backend="onset").analyze(mix.audio, context=ctx)


def test_beat_offset(mix):
    r = run(mix)
    assert r.metric("beat_alignment_error_ms") == pytest.approx(40, abs=5)
    assert r.metric("tempo_mismatch_pct") < 0.3


def test_beat_offset_from_mix_alone(mix):
    r = run(mix, tracks=False)
    assert r.metric("beat_alignment_error_ms") == pytest.approx(40, abs=8)
    assert r.metric_value("bass_overlap_pct").reason == "needs both source tracks"


def test_cut_and_gap(mix):
    blend = run(mix)
    cut = run(synth.transition(mix.a, mix.b, 32, 16, cut=True))
    gap = run(synth.transition(mix.a, mix.b, 32, 16, gap=1.0))
    assert cut.metric("changeover_s") <= 1 < blend.metric("changeover_s")
    assert gap.metric("cutoff_db") > 2 * blend.metric("cutoff_db")
    assert gap.metric("energy_dip_lu") > blend.metric("energy_dip_lu")


def test_wrong_track_is_flagged(mix):
    other = synth.render("rock", 3, 40)
    ctx = Context(
        transition=(mix.start, mix.end),
        track_a=Placement(other.audio),
        track_b=Placement(other.audio, mix_time=mix.b_mix_time),
    )
    r = Engine(["transition"], cache=False, beat_backend="onset").analyze(mix.audio, context=ctx)
    assert "reference_mismatch" in {f.code for f in r.findings}


def test_ramp_fit():
    t = np.arange(0, 30, 0.5)
    y = np.clip((t - 10) / 8, 0, 1) + np.random.default_rng(0).normal(0, 0.05, len(t))
    centre, length, fit = fit_ramp(t, y)
    assert centre == pytest.approx(14, abs=1) and length == pytest.approx(8, abs=2) and fit > 0.9


def test_detection():
    a = synth.render("rubato_piano", 0, 40)
    b = synth.render("house", 1, 40)
    a.beats, a.bpm = np.arange(0, 40, 1.0), 60.0
    m = synth.transition(a, b, 24, 8)
    r = detect_transition(m.audio)
    assert r.start < m.end and r.end > m.start


@pytest.mark.parametrize("halved", ["a", "b"])
@pytest.mark.parametrize("shift", [0, 4])
def test_phrases_when_one_track_is_counted_at_half_tempo(monkeypatch, halved, shift):
    a, b = synth.render("house", 0, 45, 124, 0), synth.render("house", 50, 45, 124, 0)
    m = synth.transition(a, b, 32, 16, offset_beats=shift)
    half = getattr(m, halved).audio.digest
    fake = {}
    for fx in (m.a, m.b):
        t = fx.beats[::2] if fx.audio.digest == half else fx.beats
        fake[fx.audio.digest] = B.Beats(np.asarray(t), None, 1.0, "onset")
    monkeypatch.setattr(B, "track_beats", lambda audio, *_: fake[audio.digest])
    r = run(m)
    assert r.metric("tempo_mismatch_pct") < 0.3
    assert r.metric("phrase_alignment_error_beats") == pytest.approx(shift, abs=0.5)


@pytest.mark.parametrize("region", [(0, 0.3), (44.7, 45)])
def test_transition_at_the_edge_of_the_file(region):
    fx = synth.render("house", 0, 45, 124, 0)
    ctx = Context(region, track_a=Placement(fx.audio), track_b=Placement(fx.audio))
    r = Engine(["transition"], cache=False, beat_backend="onset").analyze(fx.audio, context=ctx)
    assert r.results[0].status == "ok", r.results[0].message


def test_detection_in_an_excerpt_uses_source_time():
    a, b = synth.render("rubato_piano", 0, 40), synth.render("house", 1, 40)
    a.beats, a.bpm = np.arange(0, 40, 1.0), 60.0
    m = synth.transition(a, b, 24, 8)
    e = Engine(["levels", "transition"], cache=False, beat_backend="onset")
    r = e.analyze(m.audio.slice(4, 60), windows="transition")
    part = next(x for x in r.results if x.evaluator == "levels" and x.end - x.start < 50)
    assert part.start < m.end and part.end > m.start


def test_cut_has_no_window():
    fx = synth.render("house", 0, 30, 124, 0)
    e = Engine(["levels"], cache=False)
    r = e.analyze(fx.audio, windows="transition", context=Context(transition=(20, 20)))
    assert len(r.results) == 1


def test_track_played_at_another_speed(mix):
    import soxr

    source = Audio(soxr.resample(mix.a.audio.samples.T, 44100, 44100 * 1.03).T, 44100)
    ctx = Context(
        transition=(mix.start, mix.end),
        track_a=Placement(source, rate=1.03),
        track_b=Placement(mix.b.audio, mix_time=mix.b_mix_time),
    )
    r = Engine(["transition"], cache=False, beat_backend="onset").analyze(mix.audio, context=ctx)
    assert r.metric("beat_alignment_error_ms") == pytest.approx(40, abs=5)
    assert r.metric("tempo_mismatch_pct") < 0.3
    # Playing 3 % slower lowers the source by 51 cents against track B.
    assert r.metric("tuning_difference_cents") == pytest.approx(49, abs=3)
