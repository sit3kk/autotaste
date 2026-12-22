import functools

import numpy as np
import pytest

from autotaste import Audio
from autotaste.benchmark import synth

SR = 44100


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTASTE_CACHE", str(tmp_path / "cache"))


@functools.lru_cache(maxsize=8)
def fixture(style, seed=0, seconds=14.0):
    return synth.render(style, seed, seconds)


def sine(freq, seconds=4.0, amp=0.5, phase=0.0, channels=2):
    y = amp * np.sin(2 * np.pi * freq * np.arange(int(seconds * SR)) / SR + phase)
    return Audio(np.tile(y, (channels, 1)), SR)


@pytest.fixture(scope="session")
def mix():
    """House into house on the beat grid, track B 40 ms late."""
    a = synth.render("house", 0, 40, 124, 0)
    b = synth.render("house", 50, 40, 124, 0)
    return synth.transition(a, b, 32, 16, offset_ms=40)
