import numpy as np
import pytest

from autotaste import Context, Engine, Placement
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
