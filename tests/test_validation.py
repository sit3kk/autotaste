import numpy as np
import pytest

from autotaste import Engine
from autotaste.benchmark.mutations import MUTATIONS
from autotaste.benchmark.validate import owner, validate
from conftest import fixture

STRONG = [
    (m.name, metric, sign)
    for m in MUTATIONS.values()
    if m.group != "neutral"
    for metric, sign in m.targets.items()
    if m.name not in ("segment_shuffle", "tempo_drift")
]


@pytest.mark.parametrize("mutation,metric,sign", STRONG)
def test_strongest_level_moves_the_metric(mutation, metric, sign):
    fx, m = fixture("rock", seconds=26.0), MUTATIONS[mutation]
    e = Engine([owner(metric)], cache=False, beat_backend="librosa")
    before = e.analyze(fx.audio).metric(metric)
    after = e.analyze(m(fx, m.levels[-1])).metric(metric)
    assert sign * (after - before) > 0


def test_mutations_are_reproducible():
    fx = fixture("rock")
    a, b = (MUTATIONS["dropouts"](fx, 20).samples for _ in range(2))
    assert np.array_equal(a, b)


def test_validation_summary():
    r = validate(1, "librosa", styles=["ambient"], suites=("clip",))
    assert r["styles"] == ["ambient"] and r["runs"] > 10
    clip = next(x for x in r["sensitivity"] if x["metric"] == "clipped_samples_pct")
    assert clip["direction_accuracy"] == 1 and clip["coverage"] == 1
    assert max(r["repeatability"].values()) == 0
