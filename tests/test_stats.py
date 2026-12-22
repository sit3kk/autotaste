import numpy as np
import pytest

from autotaste.stats import (
    bootstrap_ci,
    grouped_split,
    krippendorff_alpha,
    pairwise_accuracy,
    spearman,
)

NA = np.nan


def test_krippendorff_published_example():
    # Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", example C.
    data = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, NA, NA, NA],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, NA, 3],
        [NA, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, NA],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, NA],
    ]
    assert krippendorff_alpha(data, "nominal") == pytest.approx(0.743, abs=0.001)
    assert krippendorff_alpha(data, "interval") == pytest.approx(0.849, abs=0.001)


def test_pairwise_accuracy_counts_ties_as_half():
    assert pairwise_accuracy([1, -1, 0, 2], [1, 1, 1, 1]) == pytest.approx(0.625)


def test_undefined_correlation():
    assert spearman([1, 1, 1], [1, 2, 3]) is None


def test_bootstrap_resamples_groups():
    rng = np.random.default_rng(0)
    base = rng.normal(size=8)
    x = np.repeat(base, 50)
    free = bootstrap_ci(np.mean, x)
    grouped = bootstrap_ci(np.mean, x, groups=np.repeat(np.arange(8), 50))
    assert np.ptp(grouped) > 3 * np.ptp(free)


def test_split_does_not_leak():
    # Each artist has two tracks; every fifth artist shares a source with the next one.
    keys = [(f"t{i // 4}", f"a{i // 8}", f"s{i // 8 - (i // 8 % 5 == 1)}") for i in range(120)]
    test = grouped_split(keys, 0.5, 0)
    assert 0 < test.sum() < len(keys)
    for col in range(3):
        assert not {k[col] for k, t in zip(keys, test, strict=True) if t} & {
            k[col] for k, t in zip(keys, test, strict=True) if not t
        }


def test_no_interval_when_all_resamples_agree():
    assert bootstrap_ci(np.mean, np.ones(5)) is None


def test_items_that_share_a_file_stay_together():
    from autotaste.dataset import Item, _keys
    from autotaste.stats import connected

    pairs = [("base", "x"), ("y", "base"), ("p", "q")]
    items = [Item(audio_a=a, audio_b=b, preference="a") for a, b in pairs]
    g = connected([_keys(i, "track", "artist") for i in items])
    assert g[0] == g[1] != g[2]
