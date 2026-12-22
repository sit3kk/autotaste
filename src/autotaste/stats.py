"""Statistics for benchmarks and listening tests."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence

import numpy as np
from scipy.stats import spearmanr


def spearman(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def bootstrap_ci(
    fn: Callable[..., float | None],
    *data,
    groups: Sequence[Hashable] | None = None,
    n: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile interval. With `groups`, whole groups are resampled, not single items."""
    arrays = [np.asarray(d) for d in data]
    labels = (
        np.arange(len(arrays[0]))
        if groups is None
        else np.unique(np.asarray(groups, dtype=str), return_inverse=True)[1]
    )
    members = [np.flatnonzero(labels == g) for g in np.unique(labels)]
    if len(members) < 3:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        pick = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        v = fn(*(a[pick] for a in arrays))
        if v is not None and np.isfinite(v):
            values.append(v)
    if len(values) < n / 2:
        return None
    if np.ptp(values) == 0:
        return None  # all resamples agree, e.g. 5 of 5 correct: no basis for an interval
    a = (1 - level) / 2
    return float(np.quantile(values, a)), float(np.quantile(values, 1 - a))


def pairwise_accuracy(difference, human) -> float | None:
    """Share of decided pairs where sign(difference) matches `human` (+1 or -1).

    Pairs that humans tied are left out; a metric tie counts as half.
    """
    d, h = np.asarray(difference, float), np.asarray(human, float)
    keep = (h != 0) & np.isfinite(d)
    if not keep.any():
        return None
    agree = np.sign(d[keep]) * np.sign(h[keep])
    return float(np.mean((agree + 1) / 2))


def krippendorff_alpha(ratings, metric: str = "interval") -> float | None:
    """Agreement for a raters x items matrix with NaN for missing. 1 = perfect, 0 = chance."""
    r = np.asarray(ratings, float)
    items = [c[np.isfinite(c)] for c in r.T]
    items = [c for c in items if len(c) >= 2]
    if not items:
        return None
    pooled = np.concatenate(items)
    n = len(pooled)

    def delta(a, b):
        return (a - b) ** 2 if metric == "interval" else (a != b).astype(float)

    observed = sum(delta(c[:, None], c[None]).sum() / (len(c) - 1) for c in items) / n
    expected = delta(pooled[:, None], pooled[None]).sum() / (n * (n - 1))
    return None if expected == 0 else float(1 - observed / expected)


def connected(keys: Sequence[Sequence[Hashable]]) -> np.ndarray:
    """Group label per item; items that share any key, directly or through others, are together."""
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict = {}
    for i, row in enumerate(keys):
        for k in row:
            parent[find(i)] = find(seen.setdefault(k, i))
    return np.array([find(i) for i in range(len(keys))])


def grouped_split(
    keys: Sequence[Sequence[Hashable]], fraction: float = 0.5, seed: int = 0
) -> np.ndarray:
    """Boolean test mask such that items sharing any key (track, artist, source) stay together."""
    roots = connected(keys)
    groups = np.unique(roots)
    np.random.default_rng(seed).shuffle(groups)
    mask = np.zeros(len(keys), bool)
    for g in groups:
        size = (roots == g).sum()
        if mask.sum() + size / 2 <= fraction * len(keys):
            mask |= roots == g
    return mask
