"""KNN classifier on CEBRA embeddings.

We use cosine distance because CEBRA is trained with `distance='cosine'`,
so similarity in the latent space is angular. `k` defaults to 15 — robust
for sleep staging — but can be cross-validated via `pick_k`.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from ..utils import get_logger

logger = get_logger(__name__)


def fit_knn(
    emb_train: np.ndarray,
    y_train: np.ndarray,
    k: int = 15,
    metric: str = "cosine",
) -> KNeighborsClassifier:
    logger.info("[knn] fitting k=%d metric=%s on %s", k, metric, emb_train.shape)
    knn = KNeighborsClassifier(n_neighbors=k, metric=metric, n_jobs=-1)
    knn.fit(emb_train, y_train)
    return knn


def predict_knn(knn: KNeighborsClassifier, emb_test: np.ndarray) -> np.ndarray:
    return knn.predict(emb_test)


def pick_k(
    emb: np.ndarray,
    y: np.ndarray,
    candidates: Sequence[int] = (5, 11, 15, 25, 51),
    n_splits: int = 3,
    metric: str = "cosine",
    seed: int = 42,
    groups: Optional[np.ndarray] = None,
    emb_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> int:
    """Pick the best k by balanced-accuracy on a validation set.

    Three modes, in decreasing order of honesty:

    1. **Held-out val** (recommended): pass `emb_val` and `y_val` produced
       by a CEBRA model that was NOT trained on those samples (see
       `latent_space.run_latent_space` with `val_size>0`). This is the only
       mode whose CV score reliably tracks the final held-out test score.
    2. **Group-CV**: pass `groups` (subject IDs). KNN folds never share a
       subject, but CEBRA was already trained on all groups -> still
       optimistic by ~0.10-0.20 vs. truly unseen subjects.
    3. **Stratified-CV** (default fallback): epoch-wise folds, leaky.
       Heavily inflated, kept only as a baseline.
    """
    from sklearn.metrics import balanced_accuracy_score

    if emb_val is not None and y_val is not None:
        cv_label = f"holdout-val (n={len(y_val)})"
        logger.info("[knn] pick_k using %s", cv_label)
        best_k, best_score = candidates[0], -np.inf
        for k in candidates:
            knn = KNeighborsClassifier(n_neighbors=k, metric=metric, n_jobs=-1)
            knn.fit(emb, y)
            score = float(balanced_accuracy_score(y_val, knn.predict(emb_val)))
            logger.info("[knn] k=%d  val_balanced_acc=%.4f", k, score)
            if score > best_score:
                best_k, best_score = k, score
        logger.info("[knn] selected k=%d (val_balanced_acc=%.4f)", best_k, best_score)
        return best_k

    if groups is not None:
        n_groups = len(np.unique(groups))
        n_splits = min(n_splits, n_groups)
        splitter = GroupKFold(n_splits=n_splits)
        split_kwargs = {"groups": groups}
        cv_label = f"group-{n_splits}fold (CEBRA-leaky)"
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_kwargs = {}
        cv_label = f"stratified-{n_splits}fold (LEAKY)"

    logger.info("[knn] pick_k using CV = %s", cv_label)
    best_k, best_score = candidates[0], -np.inf
    for k in candidates:
        scores = []
        for tr, va in splitter.split(emb, y, **split_kwargs):
            knn = KNeighborsClassifier(n_neighbors=k, metric=metric, n_jobs=-1)
            knn.fit(emb[tr], y[tr])
            scores.append(balanced_accuracy_score(y[va], knn.predict(emb[va])))
        mean = float(np.mean(scores))
        logger.info("[knn] k=%d  cv_balanced_acc=%.4f", k, mean)
        if mean > best_score:
            best_k, best_score = k, mean
    logger.info("[knn] selected k=%d (cv_balanced_acc=%.4f)", best_k, best_score)
    return best_k
