import numpy as np
import pytest

from autotaste import Engine
from autotaste import beats as B
from autotaste import tonal as T
from conftest import fixture


def test_grid_fit_and_phase():
    t = 0.3 + np.arange(40) * 0.5
    a = B.fit_grid(np.delete(t, [7, 20]) + np.random.default_rng(0).normal(0, 0.002, 38))
    b = B.fit_grid(t + 0.03)
    assert a.bpm == pytest.approx(120, abs=0.1)
    assert B.phase_offset(a, b, 10) == pytest.approx(0.03, abs=0.002)


@pytest.mark.parametrize("a,b,ratio", [(120, 120, 1), (87, 174, 1), (120, 123, 1.025)])
def test_tempo_ratio_ignores_octaves(a, b, ratio):
    r = B.tempo_ratio(a, b)
    assert min(abs(r - ratio), abs(1 / r - ratio)) < 1e-3


@pytest.mark.parametrize("style", ["house", "hip_hop", "rock"])
def test_tempo(style):
    fx = fixture(style)
    r = Engine(["rhythm"], cache=False, beat_backend="librosa").analyze(fx.audio)
    assert B.tempo_ratio(r.metric("tempo_bpm"), fx.bpm) == pytest.approx(1, abs=0.02)


def test_beatless_music_gets_no_tempo():
    r = Engine(["rhythm"], cache=False, beat_backend="librosa").analyze(fixture("ambient").audio)
    m = r.metric_value("tempo_bpm")
    assert m.value is None and m.reason


@pytest.mark.parametrize("style", ["house", "rock", "jazz_waltz", "acoustic_ballad", "ambient"])
def test_key(style):
    fx = fixture(style, seconds=26.0)
    assert T.key_of(fx.audio).name == fx.key


def test_compatibility_falls_with_key_distance():
    c = T.estimate_key(T.MAJOR)
    values = [T.compatibility(c, T.estimate_key(np.roll(T.MAJOR, 7 * k))) for k in (0, 1, 2, 6)]
    assert values == sorted(values, reverse=True) and values[0] == pytest.approx(1)


def test_roughness():
    def pair(ratio):
        f = np.concatenate([261.6 * np.arange(1, 7), 261.6 * ratio * np.arange(1, 7)])
        return T.roughness(f, np.tile(0.8 ** np.arange(6), 2))

    assert pair(16 / 15) > 2 * pair(3 / 2) > 2 * pair(2)
