"""Per-epoch sleep-staging visualisations.

Two plots that operate on the classifier's per-epoch outputs:
- `plot_predicted_proba` — per-stage probability over time (KNN.predict_proba)
- `plot_hypnograms` — stacked true vs predicted hypnogram

Both render the y-axis with sleep-stage names from `INT_TO_STAGE`. The x-axis
is converted to hours via `epoch_seconds * epoch_index / 3600`.

Subjects are concatenated in `subject_ids` order. Pass a single subject's
slice if you want a per-subject hypnogram (otherwise transitions between
subjects appear as discontinuities — see `subject_id` arg below).
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np

from ..utils import INT_TO_STAGE, get_logger

logger = get_logger(__name__)

# Standard sleep-medicine y-axis order, top -> bottom: W, REM, N1, N2, N3.
# After `invert_yaxis` the first entry sits at the top of the panel.
_STAGE_ORDER = [0, 4, 1, 2, 3]


def _stage_name(c: int) -> str:
    return INT_TO_STAGE.get(int(c), str(c))


def plot_predicted_proba(
    proba: np.ndarray,
    classes: Sequence[int],
    save_path: Optional[str] = None,
    title: str = "Predicted sleep-stage probabilities",
    epoch_seconds: int = 30,
    subject_id: Optional[str] = None,
) -> None:
    """Plot per-stage probability over time.

    Parameters
    ----------
    proba : (n_epochs, n_classes) array — typically `KNeighborsClassifier.
        predict_proba(emb_test)`.
    classes : the integer labels matching `proba`'s columns. Pass
        `knn.classes_` so the legend matches the column order.
    save_path : if given, the figure is saved as PNG.
    epoch_seconds : seconds per epoch. Used to convert the x-axis to hours.
    subject_id : if given, appended to the title to identify the recording.
    """
    import matplotlib.pyplot as plt

    if proba.ndim != 2 or proba.shape[1] != len(classes):
        raise ValueError(
            f"proba shape {proba.shape} does not match {len(classes)} classes"
        )

    n_epochs = proba.shape[0]
    x = np.arange(n_epochs) * epoch_seconds / 3600.0

    fig, ax = plt.subplots(figsize=(12, 4))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(classes):
        ax.plot(
            x, proba[:, i],
            lw=1.0, alpha=0.85,
            color=cmap(i),
            label=_stage_name(int(c)),
        )

    full_title = title if subject_id is None else f"{title} — {subject_id}"
    ax.set_title(full_title)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Predicted probability")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(x[0], x[-1])
    ax.legend(loc="upper right", ncol=len(classes), fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("[viz] saved predicted-proba plot to %s", save_path)
    plt.close(fig)


def plot_hypnogram(
    y: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "Hypnogram",
    epoch_seconds: int = 30,
    subject_id: Optional[str] = None,
    color: str = "tab:orange",
) -> None:
    """Single-panel hypnogram for one prediction series.

    Y-axis ticks use sleep-stage names in the standard order (W, REM, N1, N2,
    N3, top-to-bottom). X-axis is in hours. Labels not in `INT_TO_STAGE`
    (e.g. ``-1`` for "below confidence threshold") become NaN, so the step
    trace shows a gap there instead of a stage.
    """
    import matplotlib.pyplot as plt

    pos = {c: i for i, c in enumerate(_STAGE_ORDER)}
    y_pos = np.array([pos.get(int(v), np.nan) for v in y], dtype=float)
    n = len(y)
    x = np.arange(n) * epoch_seconds / 3600.0

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.step(x, y_pos, where="post", lw=1.0, color=color)
    ax.set_yticks(range(len(_STAGE_ORDER)))
    ax.set_yticklabels([_stage_name(c) for c in _STAGE_ORDER])
    ax.invert_yaxis()  # W at top, N3 at bottom
    ax.set_ylabel("Stage")
    ax.grid(True, alpha=0.3)
    if n:
        ax.set_xlim(x[0], x[-1])

    full_title = title if subject_id is None else f"{title} — {subject_id}"
    ax.set_title(full_title)
    ax.set_xlabel("Time (h)")
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("[viz] saved hypnogram plot to %s", save_path)
    plt.close(fig)


def plot_hypnograms(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "Hypnogram: true (top) vs predicted (bottom)",
    epoch_seconds: int = 30,
    subject_id: Optional[str] = None,
) -> None:
    """Stacked plot of true (top) and predicted (bottom) hypnograms.

    Y-axis ticks use sleep-stage names in the standard order
    (W, REM, N1, N2, N3, top-to-bottom). X-axis is in hours. Where a stage
    label is unknown (not in `INT_TO_STAGE`), the corresponding epoch is
    omitted from the step trace.
    """
    import matplotlib.pyplot as plt

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true len={len(y_true)} != y_pred len={len(y_pred)}"
        )

    # Map int label -> y-position. Unknown labels become NaN so the step
    # trace gets a gap there instead of jumping to a wrong row.
    pos = {c: i for i, c in enumerate(_STAGE_ORDER)}

    def _to_y(arr: np.ndarray) -> np.ndarray:
        return np.array(
            [pos.get(int(v), np.nan) for v in arr],
            dtype=float,
        )

    n = len(y_true)
    x = np.arange(n) * epoch_seconds / 3600.0

    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    for ax, arr, label, colour in zip(
        axes, [y_true, y_pred],
        ["True", "Predicted"],
        ["tab:blue", "tab:orange"],
    ):
        ax.step(x, _to_y(arr), where="post", lw=1.0, color=colour)
        ax.set_yticks(range(len(_STAGE_ORDER)))
        ax.set_yticklabels([_stage_name(c) for c in _STAGE_ORDER])
        ax.invert_yaxis()  # W at top, N3 at bottom
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(x[0], x[-1])

    full_title = title if subject_id is None else f"{title} — {subject_id}"
    axes[0].set_title(full_title)
    axes[-1].set_xlabel("Time (h)")
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("[viz] saved hypnogram plot to %s", save_path)
    plt.close(fig)
