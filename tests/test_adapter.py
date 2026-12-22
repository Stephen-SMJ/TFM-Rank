"""Checks for the training-only path."""

import unittest

import numpy as np
import torch

from run import DemoRidge, example
from tfm_rank import TFMRank, ndcg10
from tfm_rank.adapter import Adapter, ranknet, training_contexts
from tfm_rank.routing import Geometry, cluster, context


class AdapterTests(unittest.TestCase):
    def test_no_query_in_its_own_context(self):
        h, _, _ = example(17)
        x = Geometry(h, False).transform(h)
        labels, centers = cluster(x, 3, 17)
        ctx = np.stack([context(h, x, labels, c, j, 12, 17) for j, c in enumerate(centers)])
        coverage = np.zeros(len(h.y), dtype=int)
        modes = set()
        for j, targets, replacement in training_contexts(h, x, labels, centers, ctx, 17):
            modes.add(replacement is None)
            support = ctx[j] if replacement is None else replacement
            self.assertFalse(set(h.qid[targets]) & set(h.qid[support]))
            coverage[targets] += 1
        np.testing.assert_array_equal(coverage, 1)
        self.assertEqual(modes, {True, False})

    def test_zero_init_and_pair_gradient(self):
        h = torch.randn(3, 1024)
        head = Adapter(h, torch.tensor([2.0, 0.0, 1.0]))
        self.assertEqual(sum(p.numel() for p in head.parameters()), 16400)
        torch.testing.assert_close(head(h), torch.zeros(3))
        scores = torch.zeros(1, 3, requires_grad=True)
        loss = ranknet(scores, torch.tensor([[2.0, 0.0, 4.0]]), torch.tensor([[True, True, False]]))
        self.assertAlmostEqual(loss.item(), np.log(2), places=6)
        loss.mean().backward()
        torch.testing.assert_close(scores.grad, torch.tensor([[-1.5, 1.5, 0.0]]))

    def test_lite_and_full_share_the_selected_contexts(self):
        torch.set_num_threads(2)
        h, v, t = example(17)
        full = TFMRank(DemoRidge, 64).fit(h, v)
        lite = TFMRank(DemoRidge, 64, lite=True).fit(h, v)
        np.testing.assert_array_equal(full.contexts_, lite.contexts_)
        self.assertEqual(full.validation_, lite.validation_)
        self.assertEqual(set(full.checkpoints_), {16, 48, 128})
        self.assertAlmostEqual(ndcg10(v, full.predict(v.X, v.qid)), max(full.checkpoints_.values()))
        self.assertTrue(np.isfinite(full.predict(t.X, t.qid)).all())


if __name__ == "__main__":
    unittest.main()
