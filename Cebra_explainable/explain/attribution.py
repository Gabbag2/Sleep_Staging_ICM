"""xCEBRA attribution engine: Jacobian-based attribution maps + aggregations.

Given a trained xCEBRA encoder (see :mod:`model.xcebra`) this module computes
the per-sample attribution tensor ``A`` of shape ``(N, output_dim, input_dim)``
via :func:`cebra.attribution`, then folds it into the three interpretable views
the pipeline reports:

* **per-neuron map**   ``(output_dim, input_dim)`` — the raw xCEBRA figure.
* **per-stage map**    ``(n_stages, n_features)`` — which of the 32 features drive
  each sleep stage (averaged over latent dims, temporal lags and epochs of a stage).
* **per-lag map**      ``(n_stages, n_lags)`` — how attribution mass distributes
  across temporal context lags ``t-w .. t .. t+w``.

Input-dimension layout (single source of truth, must match
``preprocessing.dataloader._stack_context`` + ``model.xcebra._flatten``):
for each channel, for each lag (ordered ``-w .. 0`` causal, or ``-w .. 0 .. +w``
bidirectional), the 32 ``FEATURE_NAMES`` in order. So
``input_dim = n_channels * n_lags * 32``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..preprocessing.features import FEATURE_NAMES, N_FEATURES_PER_CHANNEL
from ..utils import get_logger

logger = get_logger(__name__)

# The attribution map variant used as the primary xCEBRA result (the
# "Inverted Neuron Gradient" with identifiability guarantees). ``jf`` (the raw
# Jacobian) is also returned for reference.
PRIMARY_KEY = "jf-convabs-inv-svd"
RAW_KEY = "jf"


def lag_offsets(context_window: int, bidirectional: bool) -> List[int]:
    """Temporal lag offsets in the exact order ``_stack_context`` concatenates.

    Bidirectional: ``[-w, ..., -1, 0, +1, ..., +w]`` (length ``2w+1``).
    Causal:        ``[-w, ..., -1, 0]``             (length ``w+1``).
    ``context_window == 0`` -> ``[0]``.
    """
    w = int(context_window)
    if w <= 0:
        return [0]
    if bidirectional:
        return list(range(-w, w + 1))
    return list(range(-w, 1))


def feature_lag_axis(
    channels: Sequence[str],
    context_window: int,
    bidirectional: bool,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> List[Tuple[str, int, str]]:
    """Build the ``input_dim`` -> ``(channel, lag, feature_name)`` label list.

    Order: ``for channel: for lag: for feature``. Length equals
    ``len(channels) * n_lags * len(feature_names)`` and lines up positionally
    with the flattened CEBRA input vector.
    """
    lags = lag_offsets(context_window, bidirectional)
    axis: List[Tuple[str, int, str]] = []
    for ch in channels:
        for lag in lags:
            for fname in feature_names:
                axis.append((ch, lag, fname))
    return axis


def compute_attribution(
    model,
    input_data,
    output_dimension: int,
    method: str = "jacobian-based-batched",
    batch_size: int = 1024,
) -> Dict[str, np.ndarray]:
    """Run cebra attribution and return the per-sample maps we care about.

    Parameters
    ----------
    model : trained torch encoder (``bundle['model']``).
    input_data : ``(N, input_dim, 1)`` float tensor with ``requires_grad=True``
        (use :func:`model.xcebra.attribution_input`).
    output_dimension : embedding width.
    method : a registered cebra attribution name. Batched variants take a
        ``batch_size``; non-batched ignore it.

    Returns
    -------
    dict with ``"primary"`` (N, out, in), ``"raw"`` (N, out, in) and ``"method"``.
    """
    import cebra.attribution

    n = int(input_data.shape[0])
    bs = min(int(batch_size), n)
    meth = cebra.attribution.init(
        name=method,
        model=model,
        input_data=input_data,
        output_dimension=int(output_dimension),
    )
    # cebra's attribution never sets requires_grad; the conv-mixin branch may
    # also re-index input_data, so (re)enable grad on whatever it stored.
    meth.input_data = meth.input_data.detach().requires_grad_(True)

    logger.info("[attr] computing '%s' on N=%d (batch=%d, out=%d, in=%d)",
                method, n, bs, output_dimension, int(input_data.shape[1]))
    if method.endswith("-batched"):
        result = meth.compute_attribution_map(batch_size=bs)
    else:
        result = meth.compute_attribution_map()

    primary = np.abs(np.asarray(result[PRIMARY_KEY]))
    raw = np.abs(np.asarray(result[RAW_KEY]))
    logger.info("[attr] primary map %s, raw map %s", primary.shape, raw.shape)
    return {"primary": primary, "raw": raw, "method": method}


# --------------------------------------------------------------------------- #
# Aggregations
# --------------------------------------------------------------------------- #

def per_neuron_map(attr_per_sample: np.ndarray) -> np.ndarray:
    """(N, out, in) -> (out, in): mean |attribution| over samples."""
    return np.asarray(attr_per_sample).mean(axis=0)


def _input_to_feature_lag(
    n_channels: int, n_lags: int, n_features: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Index arrays mapping each input dim to its (lag_idx, feature_idx)."""
    in_dim = n_channels * n_lags * n_features
    lag_idx = np.empty(in_dim, dtype=np.int64)
    feat_idx = np.empty(in_dim, dtype=np.int64)
    i = 0
    for _ch in range(n_channels):
        for li in range(n_lags):
            for fi in range(n_features):
                lag_idx[i] = li
                feat_idx[i] = fi
                i += 1
    return lag_idx, feat_idx


def per_stage_map(
    attr_per_sample: np.ndarray,
    y: np.ndarray,
    n_channels: int,
    n_lags: int,
    stage_order: Sequence[int],
    n_features: int = N_FEATURES_PER_CHANNEL,
) -> np.ndarray:
    """(N, out, in) + labels -> (n_stages, n_features).

    For each stage we average ``|attribution|`` over that stage's epochs, sum
    over latent dims, and average over channels & temporal lags so the columns
    are the 32 interpretable features.
    """
    A = np.asarray(attr_per_sample)
    y = np.asarray(y)
    per_in = A.sum(axis=1)                      # (N, in): mass over latent dims
    lag_idx, feat_idx = _input_to_feature_lag(n_channels, n_lags, n_features)

    out = np.zeros((len(stage_order), n_features), dtype=np.float64)
    for r, stage in enumerate(stage_order):
        mask = y == stage
        if not np.any(mask):
            continue
        col_mean = per_in[mask].mean(axis=0)    # (in,)
        # average over (channel, lag) for each feature
        acc = np.zeros(n_features, dtype=np.float64)
        cnt = np.zeros(n_features, dtype=np.float64)
        np.add.at(acc, feat_idx, col_mean)
        np.add.at(cnt, feat_idx, 1.0)
        out[r] = acc / np.maximum(cnt, 1.0)
    return out


def per_stage_map_by_channel(
    attr_per_sample: np.ndarray,
    y: np.ndarray,
    n_channels: int,
    n_lags: int,
    stage_order: Sequence[int],
    n_features: int = N_FEATURES_PER_CHANNEL,
) -> np.ndarray:
    """(N, out, in) + labels -> (n_channels, n_stages, n_features).

    Same as :func:`per_stage_map` but keeps channels separate instead of
    averaging over them: for each channel we slice that channel's block of
    input dims (the layout is ``for channel: for lag: for feature``), average
    ``|attribution|`` over the stage's epochs and over that channel's temporal
    lags only. Averaging the result over the channel axis recovers
    :func:`per_stage_map` exactly.
    """
    A = np.asarray(attr_per_sample)
    y = np.asarray(y)
    per_in = A.sum(axis=1)                      # (N, in): mass over latent dims
    block = n_lags * n_features                 # input dims per channel
    out = np.zeros((n_channels, len(stage_order), n_features), dtype=np.float64)
    for c in range(n_channels):
        per_in_c = per_in[:, c * block:(c + 1) * block]   # (N, n_lags*n_features)
        for r, stage in enumerate(stage_order):
            mask = y == stage
            if not np.any(mask):
                continue
            # within-channel layout is (lag, feature) -> average over lags
            col_mean = per_in_c[mask].mean(axis=0).reshape(n_lags, n_features)
            out[c, r] = col_mean.mean(axis=0)
    return out


def per_lag_map(
    attr_per_sample: np.ndarray,
    y: np.ndarray,
    n_channels: int,
    n_lags: int,
    stage_order: Sequence[int],
    n_features: int = N_FEATURES_PER_CHANNEL,
) -> np.ndarray:
    """(N, out, in) + labels -> (n_stages + 1, n_lags).

    Row 0 is the overall (all-epochs) lag profile; rows 1..S are per stage.
    Each entry is mean ``|attribution|`` over latent dims, channels, features
    and the epochs of that group.
    """
    A = np.asarray(attr_per_sample)
    y = np.asarray(y)
    per_in = A.sum(axis=1)                      # (N, in)
    lag_idx, _feat_idx = _input_to_feature_lag(n_channels, n_lags, n_features)

    def lag_profile(rows: np.ndarray) -> np.ndarray:
        col_mean = rows.mean(axis=0)            # (in,)
        acc = np.zeros(n_lags, dtype=np.float64)
        cnt = np.zeros(n_lags, dtype=np.float64)
        np.add.at(acc, lag_idx, col_mean)
        np.add.at(cnt, lag_idx, 1.0)
        return acc / np.maximum(cnt, 1.0)

    out = np.zeros((len(stage_order) + 1, n_lags), dtype=np.float64)
    out[0] = lag_profile(per_in)
    for r, stage in enumerate(stage_order, start=1):
        mask = y == stage
        if np.any(mask):
            out[r] = lag_profile(per_in[mask])
    return out
