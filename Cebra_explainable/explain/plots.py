"""Attribution figures for xCEBRA explainability.

Three plots, styled like :mod:`metrics.visualisation` (matplotlib, dpi=150):

* :func:`plot_per_stage_feature_map`  -> rows = sleep stages, cols = 32 features.
* :func:`plot_per_neuron_map`         -> rows = latent dims, cols = input dims.
* :func:`plot_temporal_lag`           -> attribution mass per temporal lag.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..preprocessing.features import FEATURE_NAMES
from ..utils import INT_TO_STAGE, get_logger

logger = get_logger(__name__)


def _stage_labels(stage_order: Sequence[int]) -> list[str]:
    return [INT_TO_STAGE.get(int(s), str(s)) for s in stage_order]


def plot_per_stage_feature_map(
    stage_feature: np.ndarray,
    stage_order: Sequence[int],
    save_path: str,
    feature_names: Sequence[str] = FEATURE_NAMES,
    title: str | None = None,
    normalize: str = "rows",
) -> None:
    """Heatmap of (n_stages, n_features) attribution.

    ``normalize`` selects how the matrix is rescaled before plotting:

    * ``"rows"`` (default) — divide each stage's row by its max, so colour reads
      as *relative* feature importance **within** a stage. A feature that is
      bright in every row is globally salient but not stage-discriminative.
    * ``"contrast"`` — z-score each feature column **across stages**
      ``(value - mean_over_stages) / std_over_stages``. Uniform-across-stages
      features collapse to ~0 (neutral) and the colour highlights, per feature,
      *which* stages it matters more/less for. Drawn with a diverging colormap
      centred at 0 (red = above the feature's cross-stage average, blue = below).
    * ``"none"`` — raw ``|attribution|``.
    """
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    M = np.asarray(stage_feature, dtype=float)
    if normalize == "rows":
        M = M / (M.max(axis=1, keepdims=True) + 1e-12)
        cmap, cbar_label, imshow_kw = "magma", "relative |attribution|", {}
        default_title = "xCEBRA attribution: feature importance per sleep stage"
    elif normalize == "contrast":
        mu = M.mean(axis=0, keepdims=True)
        sd = M.std(axis=0, keepdims=True)
        M = (M - mu) / (sd + 1e-12)
        vmax = float(np.abs(M).max()) or 1.0
        cmap = "RdBu_r"
        cbar_label = "attribution contrast (z across stages)"
        imshow_kw = {"vmin": -vmax, "vmax": vmax}
        default_title = "xCEBRA attribution: stage-discriminative feature contrast"
    elif normalize == "interaction":
        # Double-centering (two-way ANOVA residual): subtract the per-stage row
        # mean AND the per-feature column mean, add back the grand mean. Removes
        # both the global per-stage magnitude ("banding") and each feature's
        # overall salience, leaving only the genuine stage x feature interaction
        # ("this feature matters for this stage beyond what its salience and the
        # stage's overall magnitude already explain"). Centred at 0.
        grand = M.mean()
        row = M.mean(axis=1, keepdims=True)
        col = M.mean(axis=0, keepdims=True)
        M = M - row - col + grand
        vmax = float(np.abs(M).max()) or 1.0
        cmap = "RdBu_r"
        cbar_label = "stage x feature interaction (double-centred |attr|)"
        imshow_kw = {"vmin": -vmax, "vmax": vmax}
        default_title = "xCEBRA attribution: stage x feature interaction"
    elif normalize == "none":
        cmap, cbar_label, imshow_kw = "magma", "|attribution|", {}
        default_title = "xCEBRA attribution: feature importance per sleep stage"
    else:
        raise ValueError(
            f"normalize must be 'rows', 'contrast', 'interaction' or 'none', got {normalize!r}"
        )

    fig, ax = plt.subplots(figsize=(max(10, len(feature_names) * 0.42), 4.5))
    im = ax.imshow(M, aspect="auto", cmap=cmap, **imshow_kw)
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(stage_order)))
    ax.set_yticklabels(_stage_labels(stage_order))
    ax.set_xlabel("feature")
    ax.set_ylabel("sleep stage")
    ax.set_title(title if title is not None else default_title)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label=cbar_label)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("[attr] wrote %s", save_path)


def plot_per_neuron_map(
    neuron_input: np.ndarray,
    save_path: str,
    n_lags: int = 1,
    lag_offsets: Sequence[int] | None = None,
    n_features: int = len(FEATURE_NAMES),
    title: str = "xCEBRA attribution: latent neuron x input feature",
) -> None:
    """Heatmap of (output_dim, input_dim). Vertical lines delimit lag blocks."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    M = np.asarray(neuron_input, dtype=float)
    out_dim, in_dim = M.shape

    fig, ax = plt.subplots(figsize=(max(10, in_dim * 0.06), max(4, out_dim * 0.35)))
    im = ax.imshow(M, aspect="auto", cmap="viridis")
    ax.set_ylabel("latent neuron")
    ax.set_yticks(range(out_dim))
    ax.set_xlabel("input dimension (grouped by temporal lag)")

    # Delimit and label each lag block on the input axis.
    if n_lags > 1:
        block = n_features  # per channel per lag
        for li in range(1, in_dim // block):
            ax.axvline(li * block - 0.5, color="white", lw=0.4, alpha=0.5)
        if lag_offsets is not None:
            centers = [li * n_features + n_features / 2 for li in range(len(lag_offsets))]
            ax.set_xticks(centers)
            ax.set_xticklabels([f"t{o:+d}" if o else "t" for o in lag_offsets], fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02, label="|attribution|")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("[attr] wrote %s", save_path)


def plot_temporal_lag(
    lag_map: np.ndarray,
    lag_offsets: Sequence[int],
    stage_order: Sequence[int],
    save_path: str,
    title: str = "xCEBRA attribution: temporal lag profile",
) -> None:
    """Grouped view of attribution mass per lag.

    ``lag_map`` is ``(n_stages + 1, n_lags)`` — row 0 = overall, rows 1.. = stages.
    Drawn as a heatmap (stages x lags) plus an overall line on top.
    """
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    M = np.asarray(lag_map, dtype=float)
    overall, per_stage = M[0], M[1:]
    lag_ticks = [f"t{o:+d}" if o else "t" for o in lag_offsets]

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(max(6, len(lag_offsets) * 0.9), 6),
        gridspec_kw={"height_ratios": [1, 2]},
    )
    ax0.plot(range(len(lag_offsets)), overall, marker="o", color="black")
    ax0.set_xticks(range(len(lag_offsets)))
    ax0.set_xticklabels(lag_ticks)
    ax0.set_ylabel("|attribution|")
    ax0.set_title("overall")

    im = ax1.imshow(per_stage, aspect="auto", cmap="magma")
    ax1.set_xticks(range(len(lag_offsets)))
    ax1.set_xticklabels(lag_ticks)
    ax1.set_yticks(range(len(stage_order)))
    ax1.set_yticklabels([INT_TO_STAGE.get(int(s), str(s)) for s in stage_order])
    ax1.set_xlabel("temporal lag")
    ax1.set_ylabel("sleep stage")
    fig.colorbar(im, ax=ax1, fraction=0.025, pad=0.02, label="|attribution|")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("[attr] wrote %s", save_path)
