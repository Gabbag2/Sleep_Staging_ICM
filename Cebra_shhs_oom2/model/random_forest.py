"""Random forest on CEBRA embeddings.

Robust non-linear baseline. `class_weight='balanced'` reweights via the
inverse class-frequency, which is the simplest fix for the N1 = 0% issue.
RF is generally insensitive to its hyperparameters, so the tuner here
sweeps `max_depth` only (n_estimators stays at a sane default).

Same fit / predict / pick_<param> shape as `knn.py`.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold

from ..utils import get_logger

logger = get_logger(__name__)


def fit_rf(
    emb_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    class_weight: Optional[str] = "balanced",
    seed: int = 42,
) -> RandomForestClassifier:
    logger.info(
        "[rf] fitting n_estimators=%d max_depth=%s class_weight=%s on %s",
        n_estimators, max_depth, class_weight, emb_train.shape,
    )
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(emb_train, y_train)
    return clf


def predict_rf(clf: RandomForestClassifier, emb_test: np.ndarray) -> np.ndarray:
    return clf.predict(emb_test)


def pick_rf(
    emb: np.ndarray,
    y: np.ndarray,
    candidates: Sequence[Optional[int]] = (None, 8, 16, 32),
    n_estimators: int = 300,
    n_splits: int = 3,
    class_weight: Optional[str] = "balanced",
    seed: int = 42,
    groups: Optional[np.ndarray] = None,
    emb_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Optional[int]:
    """Pick the best `max_depth` by val balanced accuracy.

    `candidates` may include `None` (unlimited depth). Same three-mode
    selection as `knn.pick_k`.
    """
    from sklearn.metrics import balanced_accuracy_score

    def _fit_and_score(emb_tr, y_tr, emb_va, y_va, max_depth):
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(emb_tr, y_tr)
        return float(balanced_accuracy_score(y_va, clf.predict(emb_va)))

    if emb_val is not None and y_val is not None:
        logger.info("[rf] pick_rf using holdout-val (n=%d)", len(y_val))
        best_d, best_score = candidates[0], -np.inf
        for d in candidates:
            score = _fit_and_score(emb, y, emb_val, y_val, d)
            logger.info("[rf] max_depth=%s  val_balanced_acc=%.4f", d, score)
            if score > best_score:
                best_d, best_score = d, score
        logger.info("[rf] selected max_depth=%s (val_balanced_acc=%.4f)", best_d, best_score)
        return best_d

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

    logger.info("[rf] pick_rf using CV = %s", cv_label)
    best_d, best_score = candidates[0], -np.inf
    for d in candidates:
        scores = [
            _fit_and_score(emb[tr], y[tr], emb[va], y[va], d)
            for tr, va in splitter.split(emb, y, **split_kwargs)
        ]
        mean = float(np.mean(scores))
        logger.info("[rf] max_depth=%s  cv_balanced_acc=%.4f", d, mean)
        if mean > best_score:
            best_d, best_score = d, mean
    logger.info("[rf] selected max_depth=%s (cv_balanced_acc=%.4f)", best_d, best_score)
    return best_d
