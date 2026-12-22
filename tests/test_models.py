"""Run with `pytest -m models` after installing the `models` extra."""

import pytest

from autotaste import Engine
from autotaste import beats as B
from conftest import fixture

pytestmark = pytest.mark.models


@pytest.mark.parametrize(
    "name,module",
    [
        ("tunejury", "open_clip"),
        ("laion_aesthetics", "transformers"),
        ("songeval", "muq"),
        ("muq_eval", "muq"),
        ("audiobox", "audiobox_aesthetics"),
    ],
)
def test_scores(name, module):
    pytest.importorskip(module)
    e = Engine([name], cache=False)
    a, b = (e.analyze(fixture("rock").audio).results[0] for _ in range(2))
    assert a.status == "ok", a.message
    assert all(m.value is not None for m in a.metrics.values())
    assert a.metrics == b.metrics


def test_beat_this():
    pytest.importorskip("beat_this")
    fx = fixture("house")
    r = Engine(["rhythm"], cache=False, beat_backend="beat_this").analyze(fx.audio)
    assert B.tempo_ratio(r.metric("tempo_bpm"), fx.bpm) == pytest.approx(1, abs=0.01)
