"""Query representations, adaptive clustering, routing, and Anchored Compression."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


@dataclass
class Queries:
    """Container for grouped candidate lists in a ranking split.

    Each row represents one candidate item, and all candidates belonging to the
    same query must appear contiguously.

    Attributes:
        X: Feature matrix of shape ``(n_rows, n_features)`` with finite values.
        qid: 1D array of integer or string query identifiers of length ``n_rows``.
        y: Optional 1D array of integer relevance grades in ``[0, 30]``.
    """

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
    """Query-level feature encoder fitted solely on the historical pool.

    For web and product search (``search=True``), redundant columns with
    pairwise Spearman correlation above 0.95 are removed and a signed log
    transform is applied prior to averaging per query. For recommendation
    (``search=False``), per-query feature means are standardized across
    historical queries. All nonzero query vectors are L2-normalized.
    """

    def __init__(self, history: Queries, search: bool):
        self.search = search
        self.width = history.X.shape[1]
        self.keep = slice(None)
        if search:
            # Remove highly correlated columns in input order using Spearman rank correlation.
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
        """Compute per-query mean candidate features."""
        x = queries.X[:, self.keep]
        if self.search:
            x = np.sign(x) * np.log1p(np.abs(x))
        sums = np.add.reduceat(x, queries.starts, axis=0, dtype=np.float64)
        return sums / queries.sizes[:, None]

    def transform(self, queries: Queries):
        """Project each query's candidate list to a unit-length routing vector."""
        if queries.X.shape[1] != self.width:
            raise ValueError("Query feature width differs from history")
        x = self._means(queries)
        if not self.search:
            x = (x - self.mean) / self.scale
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norms > 0, norms, 1)


def cluster(vectors, count, seed):
    """Partition historical query vectors into ``count`` clusters via k-means.

    Returns cluster assignments and cluster centers (10 random restarts for
    ``count > 1``).
    """
    if count == 1:
        return np.zeros(len(vectors), dtype=int), np.zeros((1, vectors.shape[1]))
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=count, n_init=10, random_state=seed).fit(vectors)
    return model.labels_, model.cluster_centers_


def route(vectors, centers):
    """Route each query vector to its nearest cluster center (Euclidean distance).

    All candidates within an incoming query share the same routed context.
    """
    return np.linalg.norm(vectors[:, None, :] - centers[None, :, :], axis=2).argmin(axis=1)


def _allocate(sizes, budget, seed):
    """Distribute ``budget`` rows across selected lists as evenly as possible.

    Finds the largest common cap ``h`` with ``sum(min(n_q, h)) <= budget`` and
    randomly assigns any leftover single slots to lists with unused candidates.
    """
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
    """Select ``slots`` candidates from a list using Anchored Compression.

    Whenever a list contains at least two distinct grades, both the highest and
    lowest relevance grades are preserved without replacement, guaranteeing the
    full within-query grade range under any quota ``slots >= 2``.
    """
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
    """Construct a compressed ``budget``-row context for cluster ``index``.

    Selects up to ``budget // 2`` historical queries (borrowing nearest queries
    outside the cluster only if the cluster contains fewer than ``budget`` rows),
    allocates balanced per-query quotas, and applies Anchored Compression.
    Returned row indices preserve original input order without grade sorting.
    """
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
