"""History-only routing geometry and budgeted, grade-aware contexts."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


@dataclass
class Queries:
    """One row per candidate. All rows for a query must be contiguous."""

    X: np.ndarray
    qid: np.ndarray
    y: np.ndarray | None = None

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=np.float32)
        self.qid = np.asarray(self.qid)
        if self.X.ndim != 2 or not self.X.size or not np.isfinite(self.X).all():
            raise ValueError("X must be a nonempty, finite feature matrix")
        if self.qid.shape != (len(self.X),) or self.qid.dtype.kind not in "iuUS":
            raise ValueError("Expected one integer or string query ID per row")
        self.starts = np.r_[0, np.flatnonzero(self.qid[1:] != self.qid[:-1]) + 1]
        self.ids = self.qid[self.starts]
        if len(np.unique(self.ids)) != len(self.ids):
            raise ValueError("Group rows by query before constructing Queries")
        self.sizes = np.diff(np.r_[self.starts, len(self.X)])
        self.owner = np.repeat(np.arange(len(self.ids)), self.sizes)
        if self.y is not None:
            self.y = np.asarray(self.y, dtype=np.float64)
            if (
                self.y.shape != self.qid.shape
                or not np.isfinite(self.y).all()
                or np.any(self.y < 0)
                or np.any(self.y > 30)
                or np.any(self.y != np.floor(self.y))
            ):
                raise ValueError("Expected one integer relevance grade in [0, 30] per row")


class Geometry:
    """Fit the feature transformation once, using only the history."""

    def __init__(self, history: Queries, search: bool):
        self.search = search
        self.width = history.X.shape[1]
        self.keep = slice(None)
        if search:
            ranks = rankdata(history.X, axis=0).astype(np.float32)
            ranks -= ranks.mean(axis=0)
            norms = np.linalg.norm(ranks, axis=0)
            corr_input = ranks / np.where(norms > 0, norms, 1)
            corr = corr_input.T @ corr_input
            self.keep = []
            for j in range(self.width):
                if not np.any(corr[self.keep, j] > 0.95):
                    self.keep.append(j)
        else:
            means = self._means(history)
            self.mean = means.mean(axis=0)
            std = means.std(axis=0)
            self.scale = np.where(std > 1e-8, std, 1)

    def _means(self, queries):
        x = queries.X[:, self.keep]
        if self.search:
            x = np.sign(x) * np.log1p(np.abs(x))
        sums = np.add.reduceat(x, queries.starts, axis=0, dtype=np.float64)
        return sums / queries.sizes[:, None]

    def transform(self, queries: Queries):
        if queries.X.shape[1] != self.width:
            raise ValueError("Query feature width differs from history")
        x = self._means(queries)
        if not self.search:
            x = (x - self.mean) / self.scale
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norms > 0, norms, 1)


def cluster(vectors, count, seed):
    if count == 1:
        return np.zeros(len(vectors), dtype=int), np.zeros((1, vectors.shape[1]))
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=count, n_init=10, random_state=seed).fit(vectors)
    return model.labels_, model.cluster_centers_


def route(vectors, centers):
    """One destination per list, shared by every candidate in that list."""
    return np.linalg.norm(vectors[:, None, :] - centers[None, :, :], axis=2).argmin(axis=1)


def _allocate(sizes, budget, seed):
    # Largest common depth that fits, capped at each list's actual length.
    lo, hi = 2, int(sizes.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.minimum(sizes, mid).sum() <= budget:
            lo = mid
        else:
            hi = mid - 1
    slots = np.minimum(sizes, lo)
    order = np.random.default_rng([seed, 70]).permutation(len(sizes))
    room = order[slots[order] < sizes[order]]
    slots[room[: budget - slots.sum()]] += 1
    return slots


def anchors(grades, slots, rng):
    """Sample without replacement. Keep both extremes when grades differ."""
    if not 2 <= slots <= len(grades):
        raise ValueError("Each retained list needs at least two rows")
    order = rng.permutation(len(grades))
    if slots == len(grades) or np.ptp(grades) == 0:
        return order[:slots]
    top = order[grades[order] == grades.max()]
    lower = order[grades[order] < grades.max()]
    n_top = min(len(top), max(1, slots // 3, slots - len(lower)))
    bottom = lower[grades[lower] == grades.min()][0]
    return np.r_[top[:n_top], bottom, lower[lower != bottom][: slots - n_top - 1]]


def context(history: Queries, vectors, labels, center, index, budget, seed):
    """Return row offsets in the original order, never sorted by grade."""
    if budget < 2 or budget > len(history.X) or np.any(history.sizes < 2):
        raise ValueError("Infeasible budget or singleton historical query")
    if budget == len(history.X):
        return np.arange(budget)
    if budget % 2:
        raise ValueError("Use an even context budget")

    # Borrow nearest outside lists only if the entire cluster is too small.
    order = np.argsort(((vectors - center) ** 2).sum(axis=1), kind="stable")
    eligible = order[labels[order] == index]
    need = budget - history.sizes[eligible].sum()
    if need > 0:
        other = order[labels[order] != index]
        end = np.searchsorted(history.sizes[other].cumsum(), need) + 1
        eligible = np.r_[eligible, other[:end]]
    if len(eligible) > budget // 2:
        priority = np.random.default_rng(seed).permutation(len(history.ids)).argsort()
        eligible = eligible[priority[eligible].argsort()[: budget // 2]]
    eligible.sort()
    slots = _allocate(history.sizes[eligible], budget, seed)
    rng = np.random.default_rng([seed, 102])
    rows = []
    for q, n in zip(eligible, slots):
        start = history.starts[q]
        grades = history.y[start : start + history.sizes[q]]
        rows.extend(start + np.sort(anchors(grades, n, rng)))
    return np.asarray(rows)
