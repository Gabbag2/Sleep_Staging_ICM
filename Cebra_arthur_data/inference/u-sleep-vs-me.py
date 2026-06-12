"""Confusion matrix: U-Sleep hypnogram vs this pipeline's predictions.

U-Sleep exports a per-window *soft* hypnogram ``*_hypnogram_raw.npy`` of shape
``(n_windows, 5)`` (softmax over 5 stages) at a finer resolution than our 30 s
epochs. Our inference writes ``*_predictions.csv`` with one row per 30 s epoch.

This standalone script:
  1. reads both files,
  2. downsamples U-Sleep to 30 s epochs (averages the soft probabilities over
     the windows that fall inside each epoch, then argmax),
  3. aligns the two label series to the same length,
  4. plots their confusion matrix and reports overall agreement + Cohen's kappa.

Neither scorer is ground truth — the matrix shows where the two AGREE / disagree
(U-Sleep on the rows, our model on the columns).

The file name has a hyphen, so it is not importable as a module; run it directly:

    python "Cebra_arthur_data/inference/u-sleep-vs-me.py"
    python "Cebra_arthur_data/inference/u-sleep-vs-me.py" \
        --npy  ".../ALC_..._hypnogram_raw.npy" \
        --pred ".../ALC_..._predictions.csv" \
        --output ".../usleep_vs_me_confusion.png"
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")  # render to file, no display needed

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

# Integer label -> stage name, shared by both axes.
INT_TO_STAGE = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
N_CLASSES = 5

# Which stage each COLUMN of *_hypnogram_raw.npy represents. Default assumes
# U-Sleep's standard order [W, N1, N2, N3, REM]. If U-Sleep's per-class counts
# (printed at runtime) look wrong (e.g. almost no REM), edit this so column j
# maps to the right stage, e.g. USLEEP_COL_TO_INT = [0, 1, 2, 3, 4].
USLEEP_COL_TO_INT = [0, 1, 2, 3, 4]

# Candidate column names in the predictions CSV holding our integer label.
_PRED_COLS = ("pred_int", "stage_int")

_BASE = r"C:\Users\gabri\Desktop\a supp\arthur"
_DEFAULT_NPY = os.path.join(_BASE, "ALC_2026-06-01_Fp1-Fp2_edf_hypnogram_raw.npy")
_DEFAULT_PRED = os.path.join(_BASE, "ALC_2026-06-01_Fp1-Fp2_edf_predictions.csv")
_DEFAULT_OUT = os.path.join(_BASE, "usleep_vs_me_confusion.png")


def load_my_labels(pred_csv: str) -> np.ndarray:
    """Read our per-epoch integer labels from the predictions CSV."""
    with open(pred_csv, newline="") as f:
        reader = csv.DictReader(f)
        col = next((c for c in _PRED_COLS if c in reader.fieldnames), None)
        if col is None:
            raise ValueError(
                f"None of {_PRED_COLS} found in {pred_csv} "
                f"(columns: {reader.fieldnames})"
            )
        return np.array([int(row[col]) for row in reader], dtype=int)


def load_usleep_labels(npy_path: str, n_epochs: int) -> np.ndarray:
    """Soft U-Sleep hypnogram -> one hard label per 30 s epoch.

    Averages the ``windows_per_epoch`` soft-probability rows that fall inside
    each epoch, remaps columns to our stage integers, then argmaxes.
    """
    probs = np.load(npy_path, allow_pickle=True).astype(np.float64)
    if probs.ndim != 2 or probs.shape[1] != N_CLASSES:
        raise ValueError(f"expected (n_windows, {N_CLASSES}) probs, got {probs.shape}")

    # Reorder columns so column index == our stage integer.
    probs = probs[:, np.argsort(USLEEP_COL_TO_INT)]

    n_win = probs.shape[0]
    wpe = max(1, round(n_win / n_epochs))   # windows per 30 s epoch (≈5)
    usable = (n_win // wpe) * wpe
    probs = probs[:usable].reshape(-1, wpe, N_CLASSES).mean(axis=1)
    print(f"[usleep] {n_win} windows, {wpe} per epoch -> {probs.shape[0]} epochs")
    return probs.argmax(axis=1).astype(int)


def plot_confusion(cm: np.ndarray, out_path: str, acc: float, kappa: float) -> None:
    """Row-normalised confusion matrix with raw counts annotated."""
    import matplotlib.pyplot as plt

    names = [INT_TO_STAGE[i] for i in range(N_CLASSES)]
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1e-9)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES)); ax.set_xticklabels(names)
    ax.set_yticks(range(N_CLASSES)); ax.set_yticklabels(names)
    ax.set_xlabel("CEBRA (this pipeline)")
    ax.set_ylabel("U-Sleep")
    ax.set_title(
        f"U-Sleep vs CEBRA — agreement {acc:.3f}, Cohen's $\\kappa$ {kappa:.3f}"
    )
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(
                j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})",
                ha="center", va="center", fontsize=8,
                color="white" if norm[i, j] > 0.5 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[out] saved confusion matrix -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npy", default=_DEFAULT_NPY, help="U-Sleep *_hypnogram_raw.npy")
    p.add_argument("--pred", default=_DEFAULT_PRED, help="our *_predictions.csv")
    p.add_argument("--output", default=_DEFAULT_OUT, help="confusion matrix PNG")
    args = p.parse_args()

    y_me = load_my_labels(args.pred)
    y_us = load_usleep_labels(args.npy, n_epochs=len(y_me))

    n = min(len(y_me), len(y_us))
    if len(y_me) != len(y_us):
        print(f"[align] lengths differ (me={len(y_me)}, usleep={len(y_us)}); "
              f"truncating to {n}")
    y_me, y_us = y_me[:n], y_us[:n]

    labels = list(range(N_CLASSES))
    print("[counts] U-Sleep:", np.bincount(y_us, minlength=N_CLASSES).tolist())
    print("[counts] CEBRA  :", np.bincount(y_me, minlength=N_CLASSES).tolist())

    cm = confusion_matrix(y_us, y_me, labels=labels)   # rows=U-Sleep, cols=me
    acc = accuracy_score(y_us, y_me)                   # overall agreement
    kappa = cohen_kappa_score(y_us, y_me, labels=labels)
    print(f"[agreement] overall {acc:.4f} | Cohen's kappa {kappa:.4f}")

    plot_confusion(cm, args.output, acc, kappa)


if __name__ == "__main__":
    main()
