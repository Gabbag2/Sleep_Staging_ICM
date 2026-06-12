"""Visualise CEBRA embeddings + confusion matrices.

`plot_embedding_3d` projects the latent space to 3D with UMAP if available,
falling back to PCA so the pipeline doesn't hard-fail on missing deps.
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from ..utils import INT_TO_STAGE, get_logger

logger = get_logger(__name__)


def project_to_3d(emb: np.ndarray, seed: int = 42) -> np.ndarray:
    """Project (N, K) embeddings to (N, 3). Pass-through if already 3D."""
    if emb.shape[1] == 3:
        return emb
    try:
        from sklearn.decomposition import PCA
        logger.warning("PCA for 3D projection")
        return PCA(n_components=3, random_state=seed).fit_transform(emb)

    except ImportError:
        import umap
        logger.warning("umap for 3D projection")
        reducer = umap.UMAP(n_components=3, random_state=seed)
        return reducer.fit_transform(emb)


_to_3d = project_to_3d


def project_to_2d(emb: np.ndarray, seed: int = 42) -> np.ndarray:
    """Project (N, K) embeddings to (N, 2). Pass-through if already 2D.

    Two PCA components on the embedding — the "two neurons" plotted on the
    X and Y axes of the 2D-plus-time 3D scatter. UMAP fallback if
    scikit-learn is missing.
    """
    if emb.ndim == 2 and emb.shape[1] == 2:
        return emb
    try:
        from sklearn.decomposition import PCA
        logger.warning("PCA for 2D projection")
        return PCA(n_components=2, random_state=seed).fit_transform(emb)

    except ImportError:
        import umap
        logger.warning("umap for 2D projection")
        reducer = umap.UMAP(n_components=2, random_state=seed)
        return reducer.fit_transform(emb)


def plot_embedding_2d_time(
    emb_2d: np.ndarray,
    labels: np.ndarray,
    sids: np.ndarray,
    save_path: str | None = None,
    title: str = "CEBRA latent space (2 neurons + time)",
    epoch_seconds: float = 30.0,
    draw_lines: bool = True,
    epoch_stride: int = 1,
) -> None:
    """3D scatter: X = neuron 1, Y = neuron 2, Z = elapsed time within recording.

    Each subject is rendered as its own trajectory: epochs in original
    order, ``z = arange(n_subj_epochs) * epoch_seconds``,
    ``(x, y) = emb_2d``. Subjects overlay on the same Z range —
    concatenating their clocks would be meaningless. Points coloured by
    sleep stage (one legend entry per stage).
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    classes = sorted(set(labels.tolist()))
    cmap = plt.get_cmap("tab10")
    class_to_color = {c: cmap(i) for i, c in enumerate(classes)}

    emb_2d = np.asarray(emb_2d)
    stride = max(int(epoch_stride), 1)
    for sid in np.unique(sids):
        sub_mask = sids == sid
        n_sub = int(sub_mask.sum())
        if n_sub == 0:
            continue
        z = np.arange(n_sub) * epoch_seconds
        sub_xy = emb_2d[sub_mask]
        sub_lbl = labels[sub_mask]
        if stride > 1:
            z = z[::stride]
            sub_xy = sub_xy[::stride]
            sub_lbl = sub_lbl[::stride]
        if draw_lines:
            ax.plot(sub_xy[:, 0], sub_xy[:, 1], z,
                    color="lightgrey", lw=0.5, alpha=0.6, zorder=1)
        colors = [class_to_color[int(c)] for c in sub_lbl]
        ax.scatter(sub_xy[:, 0], sub_xy[:, 1], z,
                   s=6, alpha=0.7, c=colors, zorder=2)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=class_to_color[c], markersize=6,
                   label=INT_TO_STAGE.get(int(c), str(c)))
        for c in classes
    ]
    ax.legend(handles=handles, loc="best", title="stage")
    ax.set_title(title)
    ax.set_xlabel("neuron 1 (PC1)")
    ax.set_ylabel("neuron 2 (PC2)")
    ax.set_zlabel("time within recording (s)")
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("[viz] saved 2D+time 3D embedding plot to %s", save_path)
    plt.close(fig)


def plot_embedding_3d(
    emb: np.ndarray,
    labels: np.ndarray,
    save_path: str | None = None,
    title: str = "CEBRA latent space (3D)",
) -> None:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

    proj = project_to_3d(emb)
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    classes = sorted(set(labels.tolist()))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(classes):
        mask = labels == c
        ax.scatter(
            proj[mask, 0], proj[mask, 1], proj[mask, 2],
            s=4, alpha=0.6, color=cmap(i),
            label=INT_TO_STAGE.get(int(c), str(c)),
        )
    ax.set_title(title)
    ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2"); ax.set_zlabel("dim 3")
    ax.legend(markerscale=2, loc="best")
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("[viz] saved 3D embedding plot to %s", save_path)
    plt.close(fig)


def plot_cebra_loss(model, save_path: str | None = None) -> None:
    """Plot the CEBRA InfoNCE loss curve.

    Reads `model.state_dict_['loss']` (a list/array of per-iteration losses)
    so it works regardless of the official `cebra.plot_loss` helper.
    Saves a PNG and silently no-ops if the loss history is missing.
    """
    import matplotlib.pyplot as plt
    try:
        loss = np.asarray(model.state_dict_["loss"])
    except Exception as e:
        logger.warning("[viz] no CEBRA loss history available (%s)", e)
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(loss, lw=1.0)
    ax.set_xlabel("iteration"); ax.set_ylabel("InfoNCE loss")
    ax.set_title("CEBRA training loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("[viz] saved CEBRA loss curve to %s", save_path)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: Sequence[str],
    save_path: str | None = None,
    title: str = "Confusion matrix",
    normalize: bool = True,
) -> None:
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1e-9)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fmt = ".2f" if normalize else "d"
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("[viz] saved confusion matrix to %s", save_path)
    plt.close(fig)
