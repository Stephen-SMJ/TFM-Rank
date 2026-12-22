"""Query-safe supervision and the shared residual ranking adapter."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .routing import Queries, context, route


def training_contexts(history, vectors, labels, centers, contexts, seed):
    """Yield (destination, target rows, replacement context or None).

    A list that contributed even one row to any context is scored from
    the opposite fold. Untouched lists reuse their deployed predictor.
    Centers stay fixed in both folds.
    """
    dest = route(vectors, centers)[history.owner]
    touched = np.zeros(len(history.ids), dtype=bool)
    touched[history.owner[contexts.ravel()]] = True
    for j in range(len(centers)):
        rows = np.flatnonzero((dest == j) & ~touched[history.owner])
        if rows.size:
            yield j, rows, None

    folds = np.random.default_rng([seed, 88, 162]).permutation(len(touched)) % 2
    for fold in (0, 1):
        keep = folds != fold
        source = np.flatnonzero(keep[history.owner])
        other = Queries(history.X[source], history.qid[source], history.y[source])
        # A small input can have fewer than B rows in the opposite fold.
        budget = min(contexts.shape[1], len(source))
        targets = (touched & ~keep)[history.owner]
        for j, center in enumerate(centers):
            rows = np.flatnonzero((dest == j) & targets)
            if rows.size:
                ids = context(other, vectors[keep], labels[keep], center, j, budget, seed)
                yield j, rows, source[ids]


def ranknet(scores, grades, valid):
    """NDCG@10 swap weights detached from the gradient. One loss per list."""
    with torch.no_grad():
        gains = (torch.exp2(grades) - 1) * valid
        k = torch.arange(scores.size(1), device=scores.device)
        discount = (k < 10) / torch.log2(k.float() + 2)
        ideal = (gains.sort(dim=1, descending=True).values * discount).sum(1)
        order = scores.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
        d = discount[order.argsort(dim=1)]
        pairs = (grades[:, :, None] > grades[:, None, :]) & valid[:, :, None] & valid[:, None, :]
        weight = pairs * (gains[:, :, None] - gains[:, None, :])
        weight = weight * (d[:, :, None] - d[:, None, :]).abs()
        weight = weight / ideal[:, None, None].clamp_min(1e-6)
    loss = F.softplus(3 * (scores[:, None, :] - scores[:, :, None]))
    return (weight * loss).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1e-8)


class Adapter(nn.Module):
    """One bias-free, zero-output bottleneck shared across all contexts."""

    def __init__(self, features, grades):
        super().__init__()
        self.proj = nn.Parameter(nn.Linear(features.shape[1], 16, bias=False).weight.detach().T)
        self.out = nn.Parameter(torch.zeros(16, 1))
        std, mean = torch.std_mean(features.float(), dim=0, unbiased=False)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std.clamp_min(0.015))
        self.register_buffer("scale", grades.std().clamp_min(0.3))

    def forward(self, features):
        h = ((features.float() - self.mean) / self.std).clamp(-6, 6)
        return (F.silu(h @ self.proj) @ self.out).squeeze(-1)

    @torch.no_grad()
    def correction(self, features):
        h = torch.as_tensor(features, device=self.mean.device)
        return (self.scale * self(h)).cpu().numpy()


def train_adapter(history, train, validation, evaluate, seed, device):
    """Select a checkpoint using validation labels only. No test inputs."""
    base, features = train
    val_base, val_features = validation
    hi = np.maximum.reduceat(history.y, history.starts)
    lo = np.minimum.reduceat(history.y, history.starts)
    mixed = hi > lo
    if not mixed.any():
        raise ValueError("Adapter training needs within-query grade differences")
    sizes = history.sizes[mixed]
    offsets = np.arange(sizes.max())[None, :]
    mask = offsets < sizes[:, None]
    rows = np.minimum(history.starts[mixed, None] + offsets, len(base) - 1)
    idx = torch.as_tensor(rows, device=device)
    valid = torch.as_tensor(mask, device=device)
    eligible = idx[valid]
    h = torch.as_tensor(features, device=device)
    y = torch.as_tensor(history.y, dtype=torch.float32, device=device)
    pred = torch.as_tensor(base, dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    head = Adapter(h[eligible], y[eligible]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.0015, weight_decay=0.01)
    checkpoints = (16, 48, 128)
    rng = np.random.default_rng([seed, 308, 162])
    batches = rng.integers(0, len(sizes), size=(checkpoints[-1], 64))
    best, trace = -np.inf, {}
    for step, batch in enumerate(torch.as_tensor(batches, device=device), 1):
        ids, ok = idx[batch], valid[batch]
        residual = head(h[ids])
        z = pred[ids] / head.scale + residual
        penalty = (residual.square() * ok).sum(1) / ok.sum(1)
        loss = ranknet(z, y[ids], ok).mean() + 0.05 * penalty.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step in checkpoints:
            trace[step] = evaluate(val_base + head.correction(val_features))
            if trace[step] > best:
                best = trace[step]
                state = deepcopy(head.state_dict())
    head.load_state_dict(state)
    return head.eval(), trace
