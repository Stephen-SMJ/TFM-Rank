"""TabPFN-3.5 regression with a reusable fitted context."""

from pathlib import Path

import numpy as np
import torch


class TabPFN35:
    """Create one independent predictor per context. Weights stay frozen."""

    def __init__(self, checkpoint, device="cuda"):
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        self.device = device

    def __call__(self, X, y):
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
    def __init__(self, model):
        self.model = model

    def predict(self, X, *, embeddings=False):
        """Read the input of the native output projection during prediction."""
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
