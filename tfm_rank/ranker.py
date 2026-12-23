"""Main TFM-Rank / TFM-Rank Lite estimator and tie-aware NDCG@10 evaluation."""

import numpy as np

from .routing import Geometry, Queries, cluster, context, route


def ndcg10(queries: Queries, scores):
    """Compute tie-aware macro NDCG@10 over queries with positive ideal gain.

    Uses exponential gains ``2^y - 1``, averages gains exactly across tied
    predicted scores, and skips lists whose ideal DCG is zero.
    """
    scores = np.asarray(scores, dtype=float)
    if queries.y is None or scores.shape != queries.y.shape or not np.isfinite(scores).all():
        raise ValueError("Need labeled queries and one finite score per row")
    discount = 1 / np.log2(np.arange(2, 12))
    values = []
    for start, size in zip(queries.starts, queries.sizes):
        sl = slice(start, start + size)
        gain = np.exp2(queries.y[sl]) - 1
        if not gain.any():
            continue
        order = np.argsort(-scores[sl], kind="stable")
        ranks = scores[sl][order]
        first = np.r_[0, np.flatnonzero(ranks[1:] != ranks[:-1]) + 1]
        counts = np.diff(np.r_[first, size])
        means = np.add.reduceat(gain[order], first) / counts
        expected = np.repeat(means, counts)
        w = discount[:size]
        dcg = np.cumsum(expected[:10] * w)[-1]
        ideal = np.cumsum(np.sort(gain)[::-1][:10] * w)[-1]
        values.append(np.clip(dcg / ideal, 0, 1))
    if not values:
        raise ValueError("No query with positive ideal DCG")
    return float(np.mean(values))


class _Outputs:
    """Scatter routed batches back into the input row order."""

    def __init__(self, n):
        self.scores = np.full(n, np.nan)
        self.features = None

    def put(self, predictor, X, rows, embeddings):
        for offset in range(0, len(rows), 1024):
            ix = rows[offset : offset + 1024]
            scores, features = predictor.predict(X[ix], embeddings=embeddings)
            self.scores[ix] = scores
            if embeddings:
                if self.features is None:
                    self.features = np.empty(
                        (len(self.scores), features.shape[1]), dtype=np.float16
                    )
                self.features[ix] = features

    def finish(self):
        if not np.isfinite(self.scores).all():
            raise ValueError("Missing or nonfinite predictions")
        if self.features is not None and not np.isfinite(self.features).all():
            raise ValueError("Nonfinite candidate embeddings")
        return self.scores, self.features


class TFMRank:
    """In-context learning to rank with adaptive query clustering and caching.

    Builds a bank of ``C*`` reusable ``budget``-row contexts via Adaptive Query
    Clustering and Anchored Compression, routes each incoming query to its
    nearest cluster center, and optionally trains a shared pairwise ranking
    adapter on top of the frozen backbone's representations.

    Args:
        backbone: Callable ``(X, y) -> predictor`` implementing
            ``predictor.predict(X, embeddings=bool) -> (scores, features)``.
        budget: Even number of historical candidate rows per cached context.
        search: Use search-oriented routing features (Spearman deduplication and
            signed log transform) when ``True``, or standardized query means for
            recommendation tasks when ``False``.
        seed: Random seed controlling clustering, compression, and optimization.
        lite: When ``True``, run the training-free TFM-Rank Lite variant.
        counts: Candidate cluster counts evaluated on validation data.
        device: Torch device used for adapter optimization and inference.
    """

    def __init__(
        self,
        backbone,
        budget,
        *,
        search=False,
        seed=17,
        lite=False,
        counts=(1, 2, 3, 4),
        device="cpu",
    ):
        self.backbone = backbone
        self.budget = budget
        self.search = search
        self.seed = seed
        self.lite = lite
        self.counts = sorted(set(counts))
        self.device = device

    def fit(self, history: Queries, validation: Queries):
        """Select cluster count ``C*``, cache cluster contexts, and fit adapter."""
        if history.y is None or validation.y is None:
            raise ValueError("Fit needs grades for history and validation")
        if np.intersect1d(history.ids, validation.ids).size:
            raise ValueError("History and validation must have disjoint query IDs")
        if len(history.ids) < 2 or history.sizes.min() < 2:
            raise ValueError("Provide at least two historical lists with at least two rows each")
        if self.budget < 2 or self.budget % 2 or self.budget > len(history.X):
            raise ValueError("Use a positive even budget no larger than the history")
        if not self.counts or self.counts[0] < 1:
            raise ValueError("Provide positive candidate cluster counts")
        self.bank_ = []
        self.adapter_ = None
        self.validation_ = {}
        self.checkpoints_ = {}
        self.geometry_ = Geometry(history, self.search)
        vectors = self.geometry_.transform(history)
        val_vectors = self.geometry_.transform(validation)
        distinct = len(np.unique(vectors, axis=0))

        def fit_rows(rows):
            return self.backbone(history.X[rows], history.y[rows])

        def evaluate(scores):
            return ndcg10(validation, scores)

        # Evaluate one context at a time. Keep only the winning row plan
        # during selection, so the four candidate banks need not coexist.
        best = -np.inf
        for count in self.counts:
            if count > distinct:
                continue
            labels, centers = cluster(vectors, count, self.seed)
            contexts = np.stack(
                [
                    context(history, vectors, labels, center, j, self.budget, self.seed)
                    for j, center in enumerate(centers)
                ]
            )
            dest = route(val_vectors, centers)[validation.owner]
            out = _Outputs(len(validation.X))
            for j, rows in enumerate(contexts):
                targets = np.flatnonzero(dest == j)
                if targets.size:
                    out.put(fit_rows(rows), validation.X, targets, False)
            score = evaluate(out.finish()[0])
            self.validation_[count] = score
            if score > best:  # ascending counts break ties toward fewer clusters
                best = score
                self.count_ = count
                self.centers_ = centers
                self.contexts_ = contexts
                chosen_labels = labels
        if not self.validation_:
            raise ValueError("Too few distinct query vectors for the requested counts")

        self.bank_ = [fit_rows(rows) for rows in self.contexts_]
        if not self.lite:
            from .adapter import train_adapter, training_contexts

            train = _Outputs(len(history.X))
            for j, targets, replacement in training_contexts(
                history, vectors, chosen_labels, self.centers_, self.contexts_, self.seed
            ):
                predictor = self.bank_[j] if replacement is None else fit_rows(replacement)
                train.put(predictor, history.X, targets, True)
                del predictor
            self.adapter_, self.checkpoints_ = train_adapter(
                history,
                train.finish(),
                self._encode(validation, True),
                evaluate,
                self.seed,
                self.device,
            )
        return self

    def _encode(self, data, embeddings):
        vectors = self.geometry_.transform(data)
        dest = route(vectors, self.centers_)[data.owner]
        out = _Outputs(len(data.X))
        for j, predictor in enumerate(self.bank_):
            out.put(predictor, data.X, np.flatnonzero(dest == j), embeddings)
        return out.finish()

    def predict(self, X, qid):
        """Score candidates in input order (rank descending within each query)."""
        if not getattr(self, "bank_", None):
            raise RuntimeError("Call fit before predict")
        base, h = self._encode(Queries(X, qid), self.adapter_ is not None)
        return base if self.adapter_ is None else base + self.adapter_.correction(h)
