"""XGBoost on CEBRA embeddings.

Strong gradient-boosting baseline. xgboost has no `class_weight` arg, so
class balance is enforced via per-sample weights computed with
`sklearn.utils.class_weight.compute_sample_weight('balanced', y)`.

Same fit / predict / pick_<param> shape as `knn.py`. The tuner sweeps
`max_depth` (the most impactful hyperparameter) at a fixed n_estimators.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
    _XGB_OK = True
except ImportError:  # pragma: no cover - graceful fallback message at use site
    XGBClassifier = None  # type: ignore[assignment]
    _XGB_OK = False

from ..utils import get_logger

logger = get_logger(__name__)


def _require_xgb() -> None:
    if not _XGB_OK:
        raise ImportError(
            "xgboost is not installed. Run `pip install xgboost` or pick a "
            "different `config['classifier']` value."
        )


def fit_xgb(
    emb_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    class_weight: Optional[str] = "balanced",
    seed: int = 42,
):
    _require_xgb()
    sample_weight = (
        compute_sample_weight(class_weight, y_train)
        if class_weight is not None
        else None
    )
    logger.info(
        "[xgb] fitting n_estimators=%d max_depth=%d lr=%.3g class_weight=%s on %s",
        n_estimators, max_depth, learning_rate, class_weight, emb_train.shape,
    )
    clf = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
        eval_metric="mlogloss",
    )
    clf.fit(emb_train, y_train, sample_weight=sample_weight)
    return clf


def predict_xgb(clf, emb_test: np.ndarray) -> np.ndarray:
    return clf.predict(emb_test)


def pick_xgb(
    emb: np.ndarray,
    y: np.ndarray,
    candidates: Sequence[int] = (3, 6, 9),
    n_estimators: int = 300,
    learning_rate: float = 0.1,
    n_splits: int = 3,
    class_weight: Optional[str] = "balanced",
    seed: int = 42,
    groups: Optional[np.ndarray] = None,
    emb_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> int:
    """Pick the best `max_depth` by val balanced accuracy."""
    _require_xgb()
    from sklearn.metrics import balanced_accuracy_score

    def _fit_and_score(emb_tr, y_tr, emb_va, y_va, max_depth):
        sw = (
            compute_sample_weight(class_weight, y_tr)
            if class_weight is not None
            else None
        )
        clf = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            eval_metric="mlogloss",
        )
        clf.fit(emb_tr, y_tr, sample_weight=sw)
        return float(balanced_accuracy_score(y_va, clf.predict(emb_va)))

    if emb_val is not None and y_val is not None:
        logger.info("[xgb] pick_xgb using holdout-val (n=%d)", len(y_val))
        best_d, best_score = candidates[0], -np.inf
        for d in candidates:
            score = _fit_and_score(emb, y, emb_val, y_val, d)
            logger.info("[xgb] max_depth=%d  val_balanced_acc=%.4f", d, score)
            if score > best_score:
                best_d, best_score = d, score
        logger.info("[xgb] selected max_depth=%d (val_balanced_acc=%.4f)", best_d, best_score)
        return int(best_d)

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

    logger.info("[xgb] pick_xgb using CV = %s", cv_label)
    best_d, best_score = candidates[0], -np.inf
    for d in candidates:
        scores = [
            _fit_and_score(emb[tr], y[tr], emb[va], y[va], d)
            for tr, va in splitter.split(emb, y, **split_kwargs)
        ]
        mean = float(np.mean(scores))
        logger.info("[xgb] max_depth=%d  cv_balanced_acc=%.4f", d, mean)
        if mean > best_score:
            best_d, best_score = d, mean
    logger.info("[xgb] selected max_depth=%d (cv_balanced_acc=%.4f)", best_d, best_score)
    return int(best_d)
