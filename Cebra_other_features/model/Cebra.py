"""Wrapper around the official `cebra` package.

CEBRA expects a 2D feature matrix per sample. We flatten each epoch
(n_channels, n_samples) -> (n_channels * n_samples,) before training.
This keeps the model architecture simple ('offset1-model' MLP) and works
out-of-the-box with `conditional='discrete'` using sleep-stage labels.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..utils import get_logger

logger = get_logger(__name__)


DEFAULT_CEBRA_CONFIG: Dict[str, Any] = {
    "model_architecture": "offset1-model",
    "batch_size": 512,
    "learning_rate": 3e-4,
    "output_dimension": 8,
    "max_iterations": 5000,
    "conditional": "discrete",
    "distance": "cosine",
    "temperature": 1.0,
    "device": "cuda_if_available",
    "verbose": True,
}


def _flatten(X: np.ndarray) -> np.ndarray:
    """(N, C, T) -> (N, C*T) float32 contiguous."""
    if X.ndim == 3:
        X = X.reshape(X.shape[0], -1)
    return np.ascontiguousarray(X, dtype=np.float32)


def build_cebra(config: Dict[str, Any] | None = None):
    """Instantiate a CEBRA model from a config dict."""
    from cebra import CEBRA

    cfg = {**DEFAULT_CEBRA_CONFIG, **(config or {})}
    logger.info("[cebra] building model with config: %s", cfg)
    return CEBRA(**cfg)


def train_cebra(model, X: np.ndarray, y: np.ndarray):
    """Fit CEBRA in supervised-discrete mode using stage labels."""
    Xf = _flatten(X)
    logger.info("[cebra] training on X=%s y=%s", Xf.shape, y.shape)
    model.fit(Xf, y)
    return model


def embed(model, X: np.ndarray) -> np.ndarray:
    """Project samples into the CEBRA latent space."""
    Xf = _flatten(X)
    emb = model.transform(Xf)
    logger.info("[cebra] embedded %s -> %s", Xf.shape, emb.shape)
    return np.asarray(emb)


def save_cebra(model, path: str) -> None:
    model.save(path)
    logger.info("[cebra] saved model to %s", path)


def load_cebra(path: str):
    from cebra import CEBRA

    model = CEBRA.load(path)
    logger.info("[cebra] loaded model from %s", path)
    return model
