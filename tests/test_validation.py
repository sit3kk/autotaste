import numpy as np
import pytest

from autotaste import Engine
from autotaste.benchmark.mutations import MUTATIONS
from autotaste.benchmark.validate import TRANSITIONS, Job, _run, owner, validate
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
    e = Engine([owner(metric)], cache=False, beat_backend="onset")
    before = e.analyze(fx.audio).metric(metric)
    after = e.analyze(m(fx, m.levels[-1])).metric(metric)
    assert sign * (after - before) > 0


def test_mutations_are_reproducible():
    fx = fixture("rock")
    a, b = (MUTATIONS["dropouts"](fx, 20).samples for _ in range(2))
    assert np.array_equal(a, b)


def test_validation_summary():
    r = validate(1, "onset", styles=["ambient"], suites=("clip",))
    assert r["styles"] == ["ambient"] and r["runs"] > 10
    clip = next(x for x in r["sensitivity"] if x["metric"] == "clipped_samples_pct")
    assert clip["direction_accuracy"] == 1 and clip["coverage"] == 1
    assert max(r["repeatability"].values()) == 0


@pytest.fixture(scope="module")
def jobs():
    done = {}

    def values(mutation, level):
        if (mutation, level) not in done:
            job = Job("transition", "rock", 0, mutation, level, (), "onset", "rock")
            done[mutation, level] = _run(job)[1]
        return done[mutation, level]

    return values


@pytest.mark.parametrize(
    "case,metric",
    [(n, m) for n, c in TRANSITIONS.items() for m in c.targets if n != "phrase_offset"],
)
def test_transition_faults_move_the_metric(jobs, case, metric):
    c = TRANSITIONS[case]
    before, after = (
        jobs("clean", 0)[f"{metric}@tracks"],
        jobs(case, c.levels[-1])[f"{metric}@tracks"],
    )
    assert c.targets[metric] * (after - before) > 0


def test_transition_values(jobs):
    clean = jobs("clean", 0)
    assert jobs("tempo_mismatch", 4)["tempo_mismatch_pct@tracks"] == pytest.approx(4, abs=0.1)
    louder = jobs("level_mismatch", 12)["loudness_step_lu@mix"] - clean["loudness_step_lu@mix"]
    assert louder == pytest.approx(12, abs=1.5)
    assert clean["tuning_difference_cents@tracks"] < 5
    assert 1 < clean["overlap_duration_s@tracks"] <= clean["transition_duration_s@tracks"] + 4
