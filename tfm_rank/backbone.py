"""TabPFN-3.5 regression backbone with cached contexts and representation hooks."""

from pathlib import Path

import numpy as np
import torch


class TabPFN35:
    """Callable factory that fits a frozen TabPFN-3.5 regressor on one context.

    Each fitted instance caches its encoded context state on ``device`` so
    incoming queries routed to the same cluster can be scored without repeating
    context encoding.

    Args:
        checkpoint: Path to a local TabPFN-3.5 regression checkpoint file.
        device: Torch device string (for example, ``"cuda"`` or ``"cpu"``).
    """

    def __init__(self, checkpoint, device="cuda"):
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        self.device = device

    def __call__(self, X, y):
        """Fit and cache one TabPFN-3.5 predictor on ``(X, y)``."""
        from tabpfn import TabPFNRegressor

        if np.ptp(y) == 0:
            raise ValueError("TabPFN context has one grade. Increase the row budget.")
        model = TabPFNRegressor(
            model_path=self.checkpoint,
            n_estimators=4,
            auto_scale_n_estimators=False,
            ignore_pretraining_limits=True,
            device=self.device,
            fit_mode="fit_with_cache",
            keep_cache_on_device=True,
            random_state=42,
        ).fit(X, y)
        return _FittedPFN(model)


class _FittedPFN:
    """Wrapper around a cached ``TabPFNRegressor`` with optional embedding capture."""

    def __init__(self, model):
        self.model = model

    def predict(self, X, *, embeddings=False):
        """Score candidates in ``X`` and optionally capture ensemble representations.

        When ``embeddings=True``, attaches a forward pre-hook to the output
        projection head and returns the ensemble-averaged pre-projection
        representations in float16 alongside the native regression predictions.
        """
        if not embeddings:
            return self.model.predict(X), None

        projection = self.model.models_[0].heads.output_projection
        parts = []

        def capture(_module, inputs):
            parts.append(inputs[0].detach())

        handle = projection.register_forward_pre_hook(capture)
        try:
            scores = self.model.predict(X)
        finally:
            handle.remove()
        if not parts:
            raise RuntimeError("No TabPFN embeddings captured. Check the model version.")
        h = torch.cat(parts)
        if h.shape != (4, len(X), projection.in_features):
            raise RuntimeError(f"Unexpected TabPFN ensemble shape {tuple(h.shape)}")
        return scores, h.float().mean(0).half().cpu().numpy()
