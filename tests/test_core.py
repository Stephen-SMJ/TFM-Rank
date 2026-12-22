"""Small CPU checks. No dataset, credentials or model downloads required."""

import unittest

import numpy as np

from run import DemoRidge, example
from tfm_rank import Queries, TFMRank, ndcg10
from tfm_rank.routing import Geometry, anchors, context


class LiteTests(unittest.TestCase):
    def test_anchors_and_variable_depth(self):
        rng = np.random.default_rng(4)
        for y in [np.array([4, 4, 4, 1, 0]), np.ones(6), np.array([0, 1, 2, 3, 4])]:
            for k in range(2, len(y) + 1):
                rows = anchors(y, k, rng)
                self.assertEqual(len(set(rows)), k)
                self.assertEqual(y[rows].max(), y.max())
                self.assertEqual(y[rows].min(), y.min())
        ids = np.repeat(np.arange(4), [2, 4, 10, 12])
        h = Queries(rng.normal(size=(len(ids), 4)), ids, np.arange(len(ids)) % 4)
        x = Geometry(h, True).transform(h)
        for b in range(2, len(ids) + 1, 2):
            # An empty native cluster must borrow from its nearest neighbors.
            ix = context(h, x, np.zeros(4), x[0], 1, b, 17)
            self.assertEqual(len(ix), b)
            self.assertTrue((np.diff(ix) > 0).all())
            self.assertTrue((np.unique(ids[ix], return_counts=True)[1] >= 2).all())

    def test_tie_average_and_zero_gain(self):
        q = Queries(np.ones((4, 1)), [0, 0, 1, 1], [1, 0, 0, 0])
        self.assertAlmostEqual(ndcg10(q, [0, 0, 0, 0]), (1 + 1 / np.log2(3)) / 2)

    def test_disjoint_queries(self):
        h, _, _ = example(17)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            TFMRank(DemoRidge, 32).fit(h, h)
        with self.assertRaisesRegex(ValueError, "Group rows"):
            Queries(np.ones((3, 2)), [1, 2, 1])

    def test_validation_tie_and_online_reuse(self):
        fits = []

        class Constant:
            def __init__(self, x, y):
                fits.append(len(x))

            def predict(self, x, *, embeddings):
                if embeddings:
                    raise AssertionError("Lite should not extract representations")
                return np.zeros(len(x)), None

        h, v, t = example(17)
        ranker = TFMRank(Constant, 32, counts=(4, 1, 3, 2), lite=True).fit(h, v)
        self.assertEqual(ranker.count_, 1)
        before = len(fits)
        ranker.predict(t.X, t.qid)
        ranker.predict(t.X[:8], t.qid[:8])
        self.assertEqual(before, len(fits))
        self.assertEqual(set(fits), {32})


if __name__ == "__main__":
    unittest.main()
