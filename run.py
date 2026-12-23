"""Command-line entry point for TFM-Rank and TFM-Rank Lite."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from tfm_rank import Queries, TabPFN35, TFMRank, ndcg10


def example(seed):
    """Generate a synthetic ranking split with disjoint history, val, and test queries."""
    rng = np.random.default_rng(seed)
    qid = np.repeat(np.arange(48), 8)
    X = rng.normal(size=(len(qid), 6))
    X[:, 0] += rng.choice([-2, 2], size=48)[qid]
    utility = X[:, 1] + np.sign(X[:, 0]) * X[:, 2] + 0.4 * X[:, 3] ** 2
    y = utility.reshape(-1, 8).argsort().argsort().ravel() // 2
    return tuple(Queries(X[i], qid[i], y[i]) for i in np.split(np.arange(len(X)), [256, 320]))


class DemoRidge:
    """Lightweight Ridge regression backbone for fast CPU demos and tests."""

    def __init__(self, X, y):
        self.reg = Ridge().fit(X, y)

    def predict(self, X, *, embeddings=False):
        return self.reg.predict(X), X if embeddings else None


def load(path):
    """Load pre-split ``train``, ``val``, and ``test`` arrays from an NPZ archive."""
    with np.load(path, allow_pickle=False) as data:
        return tuple(
            Queries(data[f"X_{s}"], data[f"qid_{s}"], data[f"y_{s}"])
            for s in ("train", "val", "test")
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Prepared NPZ with three disjoint splits")
    source.add_argument("--demo", action="store_true", help="Use generated data")
    parser.add_argument("--checkpoint", type=Path, help="Local TabPFN-3.5 regression weights")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--search", action="store_true", help="Use search routing features")
    parser.add_argument("--lite", action="store_true", help="Skip adapter training")
    parser.add_argument("--save", type=Path, help="Optional output NPZ with scores and ranks")
    args = parser.parse_args()
    if args.data and args.checkpoint is None:
        parser.error("--data requires --checkpoint")
    if args.device == "cpu":
        torch.set_num_threads(2)
    history, val, test = example(args.seed) if args.demo else load(args.data)
    if any(np.intersect1d(split.ids, test.ids).size for split in (history, val)):
        parser.error("Test IDs must be disjoint from history and validation IDs")
    if args.checkpoint:
        backbone = TabPFN35(args.checkpoint, args.device)
        print("Backbone: TabPFN-3.5")
    else:
        backbone = DemoRidge
        print("Backbone: DemoRidge (synthetic CPU demo)")
    model = TFMRank(
        backbone,
        args.budget,
        search=args.search,
        seed=args.seed,
        lite=args.lite,
        device=args.device,
    ).fit(history, val)
    scores = model.predict(test.X, test.qid)
    print("Validation NDCG@10 by C", model.validation_)
    print("Selected C", model.count_)
    if model.checkpoints_:
        print("Validation NDCG@10 by step", model.checkpoints_)
        print("Selected step", max(model.checkpoints_, key=model.checkpoints_.get))
    print(f"Test mean NDCG@10 {ndcg10(test, scores):.6f}")
    if args.save:
        rank = np.empty(len(scores), dtype=int)
        for start, n in zip(test.starts, test.sizes):
            order = np.argsort(-scores[start : start + n], kind="stable")
            rank[start + order] = np.arange(1, n + 1)
        np.savez_compressed(args.save, qid=test.qid, score=scores, rank=rank)


if __name__ == "__main__":
    main()
