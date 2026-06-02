"""Logistic regression on CEBRA embeddings.

Multinomial LR is the canonical "linear probe" for contrastive embeddings:
fast, calibrated probabilities, and `class_weight='balanced'` directly
addresses the N1 = 0% pathology by reweighting the loss inversely with
class frequency.

Same fit / predict / pick_<param> shape as `knn.py` so `classification.py`
can dispatch uniformly.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold

from ..utils import get_logger

logger = get_logger(__name__)


def fit_logreg(
    emb_train: np.ndarray,
    y_train: np.ndarray,
    C: float = 1.0,
    class_weight: Optional[str] = "balanced",
    max_iter: int = 1000,
    seed: int = 42,
) -> LogisticRegression:
    logger.info(
        "[logreg] fitting C=%.4g class_weight=%s max_iter=%d on %s",
        C, class_weight, max_iter, emb_train.shape,
    )
    clf = LogisticRegression(
        C=C,
        class_weight=class_weight,
        max_iter=max_iter,
        solver="lbfgs",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(emb_train, y_train)
    return clf


def predict_logreg(clf: LogisticRegression, emb_test: np.ndarray) -> np.ndarray:
    return clf.predict(emb_test)


def pick_C(
    emb: np.ndarray,
    y: np.ndarray,
    candidates: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
    n_splits: int = 3,
    class_weight: Optional[str] = "balanced",
    max_iter: int = 1000,
    seed: int = 42,
    groups: Optional[np.ndarray] = None,
    emb_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> float:
    """Pick the best regularisation strength C by val balanced accuracy.

    Mirrors `knn.pick_k`: held-out val (best) -> GroupKFold (CEBRA-leaky) ->
    StratifiedKFold (fully leaky).
    """
    from sklearn.metrics import balanced_accuracy_score

    def _fit_and_score(emb_tr, y_tr, emb_va, y_va, C):
        clf = LogisticRegression(
            C=C, class_weight=class_weight, max_iter=max_iter,
            solver="lbfgs", random_state=seed, n_jobs=-1,
        )
        clf.fit(emb_tr, y_tr)
        return float(balanced_accuracy_score(y_va, clf.predict(emb_va)))

    if emb_val is not None and y_val is not None:
        logger.info("[logreg] pick_C using holdout-val (n=%d)", len(y_val))
        best_C, best_score = candidates[0], -np.inf
        for C in candidates:
            score = _fit_and_score(emb, y, emb_val, y_val, C)
            logger.info("[logreg] C=%.4g  val_balanced_acc=%.4f", C, score)
            if score > best_score:
                best_C, best_score = C, score
        logger.info("[logreg] selected C=%.4g (val_balanced_acc=%.4f)", best_C, best_score)
        return float(best_C)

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

    logger.info("[logreg] pick_C using CV = %s", cv_label)
    best_C, best_score = candidates[0], -np.inf
    for C in candidates:
        scores = [
            _fit_and_score(emb[tr], y[tr], emb[va], y[va], C)
            for tr, va in splitter.split(emb, y, **split_kwargs)
        ]
        mean = float(np.mean(scores))
        logger.info("[logreg] C=%.4g  cv_balanced_acc=%.4f", C, mean)
        if mean > best_score:
            best_C, best_score = C, mean
    logger.info("[logreg] selected C=%.4g (cv_balanced_acc=%.4f)", best_C, best_score)
    return float(best_C)
