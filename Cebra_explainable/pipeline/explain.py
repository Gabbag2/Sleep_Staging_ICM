"""Attribution stage: turn a trained xCEBRA encoder into explainability outputs.

Mirrors :mod:`pipeline.classification`: takes the trained model bundle and an
evaluation split, computes the xCEBRA attribution maps, writes the three figures
and an ``attribution.npz`` with the raw arrays.

Only runs for the ``xcebra`` backend (the sklearn ``CEBRA`` estimator has no
Jacobian-regularised encoder to attribute).
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np

import re

from ..explain.attribution import (
    compute_attribution,
    feature_lag_axis,
    lag_offsets,
    per_lag_map,
    per_neuron_map,
    per_stage_map,
    per_stage_map_by_channel,
)
from ..explain.plots import (
    plot_per_neuron_map,
    plot_per_stage_feature_map,
    plot_temporal_lag,
)
from ..model.xcebra import attribution_input
from ..preprocessing.features import N_FEATURES_PER_CHANNEL
from ..utils import get_logger, seed_everything

logger = get_logger(__name__)

# Canonical 5-class AASM order (W, N1, N2, N3, REM).
_CANONICAL_STAGES = (0, 1, 2, 3, 4)


def _subsample(X: np.ndarray, y: np.ndarray, max_samples: int, seed: int):
    n = X.shape[0]
    if max_samples <= 0 or n <= max_samples:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_samples, replace=False)
    idx.sort()
    return X[idx], y[idx]


def run_explain(
    config: Dict[str, Any],
    bundle: Dict[str, Any],
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    out_dir: str,
) -> Dict[str, np.ndarray]:
    """Compute + persist xCEBRA attribution for the evaluation epochs.

    Returns the dict of raw map arrays (also saved to ``attribution.npz``).
    """
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    os.makedirs(out_dir, exist_ok=True)

    attr_cfg = config.get("attribution", {}) or {}
    method = attr_cfg.get("method", "jacobian-based-batched")
    max_samples = int(attr_cfg.get("attribution_max_samples", 2000))
    batch_size = int(attr_cfg.get("attribution_batch_size", 512))

    channels = list(config["channels"])
    context_window = int(config.get("context_window", 0))
    bidirectional = bool(config.get("bidirectional_context", False))
    lags = lag_offsets(context_window, bidirectional)
    n_lags = len(lags)
    n_channels = len(channels)
    n_features = N_FEATURES_PER_CHANNEL

    # Stages actually present, kept in canonical order.
    present = set(int(v) for v in np.unique(y_eval))
    stage_order = [s for s in _CANONICAL_STAGES if s in present]

    X_s, y_s = _subsample(X_eval, y_eval, max_samples, seed)
    logger.info("[explain] attributing %d/%d epochs (method=%s)",
                X_s.shape[0], X_eval.shape[0], method)

    inp = attribution_input(bundle, X_s)
    maps = compute_attribution(
        model=bundle["model"],
        input_data=inp,
        output_dimension=bundle["output_dimension"],
        method=method,
        batch_size=batch_size,
    )
    attr = maps["primary"]  # (N, out, in), already |.|

    # --- aggregate ---------------------------------------------------------
    neuron_map = per_neuron_map(attr)
    stage_map = per_stage_map(attr, y_s, n_channels, n_lags, stage_order, n_features)
    stage_map_by_ch = per_stage_map_by_channel(
        attr, y_s, n_channels, n_lags, stage_order, n_features
    )  # (n_channels, n_stages, n_features)
    lag_profile = per_lag_map(attr, y_s, n_channels, n_lags, stage_order, n_features)
    axis = feature_lag_axis(channels, context_window, bidirectional)

    # --- plots -------------------------------------------------------------
    plot_per_stage_feature_map(
        stage_map, stage_order,
        save_path=os.path.join(out_dir, "attribution_stage_feature.png"),
        normalize="rows",
    )
    # Cross-stage contrast view: collapses uniform-across-stages features to
    # neutral and highlights which stages each feature is relatively more/less
    # important for (the actually stage-discriminative signal).
    plot_per_stage_feature_map(
        stage_map, stage_order,
        save_path=os.path.join(out_dir, "attribution_stage_feature_contrast.png"),
        normalize="contrast",
    )
    # Interaction view: double-centred (removes the per-stage banding AND each
    # feature's overall salience), leaving only genuine stage x feature effects.
    plot_per_stage_feature_map(
        stage_map, stage_order,
        save_path=os.path.join(out_dir, "attribution_stage_feature_interaction.png"),
        normalize="interaction",
    )
    # Per-channel breakdown: the maps above average over channels; these keep
    # each channel (EEG, EEG(sec), ...) separate so you can compare what each
    # derivation contributes. One figure per (channel, normalization).
    for ci, ch in enumerate(channels):
        tag = re.sub(r"[^0-9A-Za-z]+", "_", ch).strip("_")
        for mode in ("rows", "contrast", "interaction"):
            plot_per_stage_feature_map(
                stage_map_by_ch[ci], stage_order,
                save_path=os.path.join(
                    out_dir, f"attribution_stage_feature_{tag}_{mode}.png"
                ),
                normalize=mode,
                title=f"xCEBRA attribution [{ch}] ({mode}): feature x sleep stage",
            )

    plot_per_neuron_map(
        neuron_map,
        save_path=os.path.join(out_dir, "attribution_neuron_feature.png"),
        n_lags=n_lags, lag_offsets=lags, n_features=n_features,
    )
    plot_temporal_lag(
        lag_profile, lags, stage_order,
        save_path=os.path.join(out_dir, "attribution_lag.png"),
    )

    # --- persist raw arrays ------------------------------------------------
    out = {
        "neuron_input_map": neuron_map,
        "stage_feature_map": stage_map,
        "stage_feature_map_by_channel": stage_map_by_ch,  # (n_channels, n_stages, n_features)
        "channels": np.asarray(list(channels), dtype=object),
        "lag_map": lag_profile,
        "stage_order": np.asarray(stage_order),
        "lag_offsets": np.asarray(lags),
        "axis_channel": np.asarray([a[0] for a in axis], dtype=object),
        "axis_lag": np.asarray([a[1] for a in axis]),
        "axis_feature": np.asarray([a[2] for a in axis], dtype=object),
        "method": np.asarray(method),
    }
    np.savez(os.path.join(out_dir, "attribution.npz"), **out)
    logger.info("[explain] wrote attribution.npz + figures to %s", out_dir)
    return out
