import numpy as np
import pytest
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from autotaste import Audio, Engine, dsp
from autotaste.benchmark import synth
from autotaste.benchmark.mutations import MUTATIONS
from conftest import SR, fixture, sine


def test_loudness_of_reference_tone():
    # EBU Tech 3341: a stereo 1 kHz tone at -23 dBFS per channel reads -23 LUFS.
    assert dsp.integrated_loudness(sine(1000, 20, 10 ** (-23 / 20))) == pytest.approx(-23, abs=0.1)


@pytest.mark.parametrize("style", ["rock", "ambient"])
def test_loudness_matches_pyloudnorm(style):
    pyln = pytest.importorskip("pyloudnorm")
    a = fixture(style).audio
    assert dsp.integrated_loudness(a) == pytest.approx(
        pyln.Meter(a.sr).integrated_loudness(a.samples.T), abs=0.1
    )


def test_true_peak_sees_between_samples():
    a = sine(SR / 4, 1, amp=1.0, phase=np.pi / 4)
    assert 20 * np.log10(np.abs(a.samples).max()) == pytest.approx(-3.01, abs=0.01)
    assert dsp.true_peak_db(a) == pytest.approx(0, abs=0.3)


def test_digital_silence_has_no_numbers():
    r = Engine(["levels", "defects", "spectrum", "stereo"], cache=False).analyze(
        Audio(np.zeros((2, SR * 5)), SR)
    )
    assert [x.status for x in r.results] == ["ok"] * 4
    assert r.metric("integrated_lufs") is None
    assert r.metric("spectral_tilt_db_oct") is None


def test_clipping_is_located():
    y = fixture("rock").audio.samples.copy()
    a, b = 5 * SR, 6 * SR
    y[:, a:b] = np.clip(y[:, a:b] * 6, -0.8, 0.8)
    r = Engine(["defects"], cache=False).analyze(Audio(y, SR))
    hits = [f for f in r.findings if f.code == "clipping"]
    assert hits and all(4.9 < f.start and f.end < 6.1 for f in hits)


def test_clipping_survives_gain_reduction():
    y = np.clip(fixture("rock").audio.samples * 4, -1, 1) * 0.5
    assert (
        Engine(["defects"], cache=False).analyze(Audio(y, SR)).metric("clipped_samples_pct") > 0.1
    )


def test_gap_and_click_are_located():
    y = fixture("house").audio.samples.copy()
    y[:, 3 * SR : 3 * SR + 2000] = 0
    y[:, 8 * SR] += 0.8
    r = Engine(["defects"], cache=False).analyze(Audio(y, SR))
    at = {f.code: f.start for f in r.findings}
    assert at["dropout"] == pytest.approx(3, abs=0.05)
    assert at["click"] == pytest.approx(8, abs=0.05)


def test_drum_attacks_are_not_clicks():
    rng = np.random.default_rng(0)
    t = np.arange(int(0.2 * SR)) / SR
    hit = 0.8 * np.cos(2 * np.pi * 55 * t) * np.exp(-40 * t)  # starts at full level
    x = 0.01 * np.convolve(rng.normal(size=8 * SR), np.hanning(64) / 32, "same")
    for k in range(1, 15):
        x[k * SR // 2 : k * SR // 2 + len(hit)] += hit
    x[int(4.33 * SR)] += 0.5
    r = Engine(["defects"], cache=False).analyze(Audio(np.stack([x, x]), SR))
    assert r.metric("click_count") == 1
    assert [f.start for f in r.findings if f.code == "click"] == pytest.approx([4.33], abs=0.01)
    assert len(r.results[0].details["ignored_drum_attacks"]) == 14


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_repeats_are_found_despite_file_rounding(seed):
    # Every multiple of the lag fits equally well; rounding must not decide which one is used.
    x = MUTATIONS["stutter"](synth.render("house", seed, 16), 1).samples
    for bits in (16, 24):
        y = np.round(x * 2 ** (bits - 1)) / 2 ** (bits - 1)
        found = dsp.stutters(Audio(y, SR))
        assert len(found) == 1
        assert found[0][2] == pytest.approx(0.12, abs=0.001)


@pytest.mark.parametrize("style", ["house", "rock", "acoustic_ballad", "ambient"])
def test_clean_audio_has_no_defects(style):
    r = Engine(["defects"], cache=False).analyze(fixture(style).audio)
    assert {
        k: r.metric(k)
        for k in ("clipped_samples_pct", "dropout_count", "click_count", "stutter_count")
    } == dict.fromkeys(("clipped_samples_pct", "dropout_count", "click_count", "stutter_count"), 0)


def test_inverted_channel_is_reported():
    y = fixture("rock").audio.samples.copy()
    y[1] *= -1
    r = Engine(["stereo"], cache=False).analyze(Audio(y, SR))
    assert r.metric("phase_correlation") < -0.9
    assert r.metric("mono_loss_db") > 6


@pytest.mark.parametrize("sr", [32000, 48000, 96000])
def test_sample_rates(sr):
    import soxr

    a = fixture("rock").audio
    y = soxr.resample(a.samples.T, a.sr, sr).T
    base = Engine(["levels"], cache=False).analyze(a).metric("integrated_lufs")
    assert Engine(["levels"], cache=False).analyze(Audio(y, sr)).metric(
        "integrated_lufs"
    ) == pytest.approx(base, abs=0.15)


@pytest.mark.parametrize("freq", [55, 440])
def test_clicks_on_a_sustained_tone_are_counted(freq):
    x = 0.3 * np.sin(2 * np.pi * freq * np.arange(8 * SR) / SR)
    x[np.random.default_rng(0).integers(SR, 7 * SR, 10)] += 0.5
    r = Engine(["defects"], cache=False).analyze(Audio(np.stack([x, x]), SR))
    assert r.metric("click_count") == 10


def test_decaying_clicks_are_counted():
    rng = np.random.default_rng(0)
    x = 0.005 * rng.normal(size=8 * SR)
    for i in range(1, 7):
        x[i * SR : i * SR + 132] += 0.8 * np.exp(-np.arange(132) / 22)
    r = Engine(["defects"], cache=False).analyze(Audio(np.stack([x, x]), SR))
    assert r.metric("click_count") == 6


def test_true_peak_across_processing_chunks():
    t = np.arange(45 * SR) / SR
    x = 0.95 * np.sin(2 * np.pi * 83.21 * t) * np.clip(np.minimum(t, 45 - t), 0, 1)
    assert dsp.true_peak_db(Audio(x[None], SR)) == pytest.approx(20 * np.log10(0.95), abs=0.02)


def test_each_rule_for_drum_attacks():
    rng = np.random.default_rng(0)
    t = np.arange(int(0.2 * SR)) / SR
    hum = 0.4 * np.convolve(rng.normal(size=8 * SR), np.hanning(2048) / 40, "same")
    different, same = np.zeros(8 * SR), hum.copy()
    for k in range(1, 8):
        i, decay = k * SR, np.exp(-40 * t)
        different[i : i + len(t)] = 0.8 * np.cos(2 * np.pi * (40 + 31 * k) * t) * decay
        same[i : i + len(t)] = 0.8 * np.cos(2 * np.pi * 90 * t) * decay
    at = [k * 1.0 for k in range(1, 8)]
    assert dsp.drum_attacks(different, SR, at).all()  # louder after the jump
    assert dsp.drum_attacks(same, SR, at, rise_db=99).all()  # the same sound every time


@pytest.mark.parametrize("ms", [0.5, 1, 2])
def test_single_pop_in_a_quiet_part_is_counted(ms):
    x = 0.001 * np.random.default_rng(0).normal(size=4 * SR)
    n = int(6 * ms * SR / 1000)
    x[2 * SR : 2 * SR + n] += 0.5 * np.exp(-np.arange(n) / (ms * SR / 1000))
    r = Engine(["defects"], cache=False).analyze(Audio(np.stack([x, x]), SR))
    assert r.metric("click_count") == 1


@pytest.mark.parametrize("seed", [0, 1])
def test_gaps_survive_mp3(seed):
    fx = fixture("rock", seed)
    engine = Engine(["defects"], cache=False)
    assert engine.analyze(MUTATIONS["mp3"](fx, 0)).metric("dropout_count") == 0
    assert engine.analyze(MUTATIONS["mp3_dropouts"](fx, 3)).metric("dropout_count") == 3


def test_heavy_clipping_is_seen_after_mp3():
    fx = fixture("rock")
    engine = Engine(["defects"], cache=False)
    clean = engine.analyze(MUTATIONS["mp3"](fx, 0))
    clipped = engine.analyze(MUTATIONS["mp3_clipping"](fx, 12))
    assert clean.metric("flat_peaks_pct") < 2
    assert "clipping_before_coding" in {f.code for f in clipped.findings}


def test_flat_peaks_do_not_depend_on_gain():
    x = MUTATIONS["mp3_clipping"](fixture("rock"), 12).samples[0]
    loud = dsp.flat_peaks(x, SR)
    assert dsp.flat_peaks(x * 0.1, SR) == pytest.approx(loud, abs=0.5)
    assert dsp.flat_peaks(x * 1e-4, SR) is None


@pytest.mark.parametrize("seed", [1, 4])
def test_limited_piano_is_not_clipping(seed):
    x = synth.render("rubato_piano", seed, 10).audio.samples
    n = int(0.005 * SR) | 1
    gain = np.minimum(1, np.abs(x).max() / 2 / np.maximum(np.abs(x).max(0), 1e-9))
    limited = x * uniform_filter1d(minimum_filter1d(gain, n), n)
    report = Engine(["defects"], cache=False).analyze(Audio(limited.astype(np.float32), SR))
    assert "clipping_before_coding" not in {f.code for f in report.findings}


def test_one_clipped_run_does_not_hide_clipping_before_coding(monkeypatch):
    fx = MUTATIONS["mp3_clipping"](fixture("rock"), 12)
    monkeypatch.setattr(dsp, "clipped_runs", lambda *_: [(1000, 1003)])
    report = Engine(["defects"], cache=False).analyze(fx)
    assert "clipping_before_coding" in {f.code for f in report.findings}


@pytest.mark.parametrize("attack", [0.02, 0.05])
def test_notes_that_fade_in_are_not_gaps(attack):
    sr = 48000
    envelope = np.interp(np.arange(sr) / sr, [0, attack, 0.585, 0.6, 1], [0, 1, 1, 0, 0])
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(3 * sr) / sr)
    assert dsp.gaps(np.abs(tone * np.tile(envelope, 3)), sr) == []


def test_decaying_notes_are_not_gaps():
    t = np.arange(SR // 2) / SR
    note = np.sin(2 * np.pi * 220 * t) * np.exp(-t * 25) * 0.5
    assert dsp.gaps(np.abs(np.tile(note, 8)), SR) == []


@pytest.mark.parametrize("release", [0.005, 0.01, 0.02])
def test_staccato_notes_are_not_gaps(release):
    t = np.arange(SR // 4) / SR
    note = 0.4 * np.sin(2 * np.pi * 220 * t) * np.exp(-np.maximum(t - 0.15, 0) * 7 / release)
    noise = np.random.default_rng(0).normal(0, 1e-5, 8 * len(note))
    assert dsp.gaps(np.abs(np.tile(note, 8) + noise), SR) == []
