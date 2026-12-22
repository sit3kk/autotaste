import numpy as np
import pytest

import autotaste.evaluator as ev
from autotaste import Audio, Engine, Evaluator, Windows, registry
from autotaste.profiles import builtin_profiles, load_profile
from autotaste.regression import QualityTest, calibrate, load_tests, run_test
from autotaste.schemas import EvaluatorInfo
from conftest import fixture


@pytest.fixture
def custom(monkeypatch):
    registry()
    monkeypatch.setattr(ev, "_REGISTRY", dict(ev._REGISTRY))

    @ev.register
    class Crest(Evaluator):
        info = EvaluatorInfo(
            name="crest",
            version="1",
            category="audio",
            metrics=[ev.spec("crest_db", "dB", ev.TECH, ev.NONE, "Peak over RMS")],
        )
        defaults = {"fail": False}

        def run(self, audio, ctx, out):
            if self.params["fail"]:
                raise RuntimeError("boom")
            y = audio.mono()
            out.metric("crest_db", 20 * np.log10(np.abs(y).max() / np.sqrt((y**2).mean())))

    return Crest


def test_custom_evaluator(custom):
    r = Engine(["crest"], cache=False).analyze(fixture("rock").audio)
    assert r.metric("crest_db") > 6


def test_failure_is_isolated(custom):
    r = Engine(["crest", "levels"], params={"crest": {"fail": True}}).analyze(fixture("rock").audio)
    assert [(x.status, x.message) for x in r.results] == [
        ("error", "RuntimeError: boom"),
        ("ok", None),
    ]


def test_unknown_names_are_rejected():
    with pytest.raises(ValueError, match="unknown evaluators"):
        Engine(["nope"])
    with pytest.raises(ValueError, match="unknown parameters"):
        Engine(["levels"], params={"levels": {"nope": 1}})


def test_cache_and_parameters():
    a = fixture("rock").audio
    first = Engine(["defects"]).analyze(a)
    again = Engine(["defects"]).analyze(Audio(a.samples.copy(), a.sr))
    assert not first.results[0].cached and again.results[0].cached
    assert first.results[0].metrics == again.results[0].metrics
    assert not Engine(["defects"]).analyze(Audio(a.samples * 0.99, a.sr)).results[0].cached


@pytest.mark.parametrize(
    "text,n", [("sliding:5", 2), ("sliding:5:2.5", 4), ("ranges:1-3,4-9", 2), ("full", 0)]
)
def test_windows(text, n):
    r = Engine(["levels"], cache=False).analyze(fixture("rock").audio, text)
    assert len(r.results) == n + 1
    assert str(Windows.parse(text)) == text


@pytest.mark.parametrize("text", ["sliding:0", "ranges:5-2", "nope", "full:3"])
def test_bad_windows(text):
    with pytest.raises(ValueError):
        Windows.parse(text)


def test_beat_windows_follow_the_beat():
    fx = fixture("house")
    r = Engine(["levels"], cache=False, beat_backend="librosa").analyze(fx.audio, "beats:8")
    spans = [x.end - x.start for x in r.results[1:]]
    assert spans and np.allclose(spans, 8 * 60 / fx.bpm, atol=0.05)


def test_findings_in_a_window_use_file_time():
    y = fixture("rock").audio.samples.copy()
    y[:, 44100 * 8 : 44100 * 8 + 4000] = 0
    r = Engine(["defects"], cache=False).analyze(Audio(y, 44100), "ranges:6-11")
    assert [round(f.start) for f in r.findings if f.code == "dropout"] == [8, 8]


@pytest.mark.parametrize("name", builtin_profiles())
def test_profiles_load(name):
    assert load_profile(name).name == name


def test_composite_needs_every_metric(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text(
        "name: mine\ncomposite:\n"
        "  true_peak_dbtp: {weight: 1, worst: 0, best: -1}\n"
        "  integrated_lufs: {weight: 3, worst: -40, best: -10}\n"
    )
    a = fixture("rock").audio
    full = Engine(["levels"], profile=p, cache=False).analyze(a).composite
    assert 0 < full.value <= 1 and full.missing == []
    part = Engine(["stereo"], profile=p, cache=False).analyze(a).composite
    assert part.value is None and len(part.missing) == 2
    assert Engine(["levels"], cache=False).analyze(a).composite is None


def test_compare():
    a = fixture("rock").audio
    bad = Audio(np.clip(a.samples * 4, -1, 1), a.sr)
    rows = {
        c.metric: c.better
        for c in Engine(["levels", "defects"], cache=False).compare(a, bad).comparisons
    }
    assert rows["clipped_samples_pct"] == "a"
    assert rows["integrated_lufs"] is None


def test_yaml_regression(tmp_path):
    a = fixture("rock").audio
    a.save(tmp_path / "ok.wav")
    Audio(np.clip(a.samples * 4, -1, 1), a.sr).save(tmp_path / "bad.wav")
    (tmp_path / "t.yaml").write_text(
        "name: master\naudio: [ok.wav, bad.wav]\nassertions:\n"
        "  - {metric: clipped_samples_pct, max: 0.01}\n"
    )
    out = run_test(load_tests(tmp_path / "t.yaml")[0], tmp_path)
    assert [(o.audio, o.passed) for o in out] == [("ok.wav", True), ("bad.wav", False)]


def test_yaml_regression_missing_value(tmp_path):
    fixture("ambient").audio.save(tmp_path / "x.wav")
    spec = {"name": "t", "audio": "x.wav", "assertions": [{"metric": "tempo_bpm", "min": 1}]}
    assert not run_test(QualityTest.model_validate(spec), tmp_path)[0].passed
    spec["assertions"][0]["allow_missing"] = True
    assert run_test(QualityTest.model_validate(spec), tmp_path)[0].passed


def test_yaml_rejects_unknown_metric():
    with pytest.raises(ValueError, match="unknown metrics"):
        QualityTest.model_validate(
            {"name": "t", "audio": "x", "assertions": [{"metric": "nope", "min": 0}]}
        )


def test_calibrate(tmp_path):
    files = []
    for seed in range(5):
        files.append(tmp_path / f"{seed}.wav")
        fixture("rock", seed, 8.0).audio.save(files[-1])
    t, counts = calibrate(files, ["integrated_lufs", "true_peak_dbtp"], "rock")
    lufs, peak = t.assertions
    assert counts["integrated_lufs"] == 5 and lufs.min < lufs.max
    assert peak.min is None and peak.max is not None
    assert all(o.passed for o in run_test(t))
    with pytest.raises(ValueError, match="at least 5"):
        calibrate(files[:3], ["integrated_lufs"], "rock")
