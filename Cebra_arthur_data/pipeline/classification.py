"""Classification on top of CEBRA embeddings.

Dispatches to one of four classifiers based on `config['classifier']`:

  - "knn"    -> sklearn KNeighborsClassifier (cosine)
  - "logreg" -> sklearn LogisticRegression (multinomial, balanced)
  - "rf"     -> sklearn RandomForestClassifier (balanced)
  - "xgb"    -> xgboost.XGBClassifier (balanced via sample_weight)

Each classifier module exposes `fit_<name>`, `predict_<name>`, and a tuner
(`pick_k`, `pick_C`, `pick_rf`, `pick_xgb`) using the same three-mode CV
strategy: held-out val (best) -> GroupKFold (CEBRA-leaky) -> StratifiedKFold
(fully leaky).

Downstream code (metrics, confusion matrix, val per-subject plots) is
generic — any sklearn-compatible classifier exposes `predict_proba` and
`classes_`.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np

from ..metrics.hypnogram import plot_hypnograms, plot_predicted_proba
from ..metrics.metrics import (
    compute_all_metrics,
    compute_confidence_metrics,
    print_metrics,
)
from ..metrics.visualisation import plot_confusion_matrix
from ..model.knn import fit_knn, pick_k
from ..model.logistic_regression import fit_logreg, pick_C
from ..model.random_forest import fit_rf, pick_rf
from ..model.Xg_boost import fit_xgb, pick_xgb
from ..utils import INT_TO_STAGE, get_logger

logger = get_logger(__name__)


def _build_classifier(
    name: str,
    config: Dict[str, Any],
    emb_train: np.ndarray,
    y_train: np.ndarray,
    sids_train: Optional[np.ndarray],
    emb_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
) -> Tuple[Any, str]:
    """Tune (if enabled) + fit the selected classifier.

    Returns
    -------
    clf : fitted classifier (sklearn-compatible: predict, predict_proba, classes_).
    descr : short string used in plot titles ("knn k=15", "logreg C=1.0", ...).
    """
    seed = config.get("seed", 42)
    n_splits = config.get("knn", {}).get("cv_splits", 3)  # shared default

    if name == "knn":
        cfg = config.get("knn", {})
        metric = cfg.get("metric", "cosine")
        if cfg.get("tune_k", True):
            k = pick_k(
                emb_train, y_train,
                candidates=cfg.get("k_candidates", (5, 11, 15, 25, 51)),
                n_splits=cfg.get("cv_splits", n_splits),
                metric=metric,
                seed=seed,
                groups=sids_train,
                emb_val=emb_val, y_val=y_val,
            )
        else:
            k = cfg.get("k", 15)
        clf = fit_knn(emb_train, y_train, k=k, metric=metric)
        return clf, f"knn k={k}"

    if name == "logreg":
        cfg = config.get("logreg", {})
        class_weight = cfg.get("class_weight", "balanced")
        max_iter = cfg.get("max_iter", 1000)
        if cfg.get("tune", True):
            C = pick_C(
                emb_train, y_train,
                candidates=cfg.get("C_candidates", (0.01, 0.1, 1.0, 10.0, 100.0)),
                n_splits=cfg.get("cv_splits", n_splits),
                class_weight=class_weight,
                max_iter=max_iter,
                seed=seed,
                groups=sids_train,
                emb_val=emb_val, y_val=y_val,
            )
        else:
            C = cfg.get("C", 1.0)
        clf = fit_logreg(
            emb_train, y_train,
            C=C, class_weight=class_weight, max_iter=max_iter, seed=seed,
        )
        return clf, f"logreg C={C:g}"

    if name == "rf":
        cfg = config.get("rf", {})
        n_estimators = cfg.get("n_estimators", 300)
        class_weight = cfg.get("class_weight", "balanced")
        if cfg.get("tune", False):
            max_depth = pick_rf(
                emb_train, y_train,
                candidates=cfg.get("max_depth_candidates", (None, 8, 16, 32)),
                n_estimators=n_estimators,
                n_splits=cfg.get("cv_splits", n_splits),
                class_weight=class_weight,
                seed=seed,
                groups=sids_train,
                emb_val=emb_val, y_val=y_val,
            )
        else:
            max_depth = cfg.get("max_depth", None)
        clf = fit_rf(
            emb_train, y_train,
            n_estimators=n_estimators, max_depth=max_depth,
            class_weight=class_weight, seed=seed,
        )
        return clf, f"rf n_est={n_estimators} max_depth={max_depth}"

    if name == "xgb":
        cfg = config.get("xgb", {})
        n_estimators = cfg.get("n_estimators", 300)
        learning_rate = cfg.get("learning_rate", 0.1)
        class_weight = cfg.get("class_weight", "balanced")
        if cfg.get("tune", False):
            max_depth = pick_xgb(
                emb_train, y_train,
                candidates=cfg.get("max_depth_candidates", (3, 6, 9)),
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                n_splits=cfg.get("cv_splits", n_splits),
                class_weight=class_weight,
                seed=seed,
                groups=sids_train,
                emb_val=emb_val, y_val=y_val,
            )
        else:
            max_depth = cfg.get("max_depth", 6)
        clf = fit_xgb(
            emb_train, y_train,
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, class_weight=class_weight, seed=seed,
        )
        return clf, f"xgb n_est={n_estimators} max_depth={max_depth} lr={learning_rate}"

    raise ValueError(
        f"Unknown classifier: {name!r}. "
        "Choose one of 'knn', 'logreg', 'rf', 'xgb'."
    )


def run_classification(
    emb_train: np.ndarray,
    y_train: np.ndarray,
    emb_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any],
    sids_train: Optional[np.ndarray] = None,
    emb_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    sids_val: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    out_dir = config["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    name = config.get("classifier", "knn")
    logger.info("[classification] using classifier = %s", name)

    # ---- 1. tune + fit ------------------------------------------------------
    clf, descr = _build_classifier(
        name, config, emb_train, y_train, sids_train, emb_val, y_val,
    )

    # Persist the fitted 2nd-stage model so inference can load it directly
    # (CEBRA is the 1st model in cebra_model.pt; this is the classifier on top).
    joblib.dump(clf, os.path.join(out_dir, "classifier.joblib"))
    logger.info("[classification] classifier saved to %s/classifier.joblib", out_dir)

    # ---- 2. predict on test -------------------------------------------------
    y_pred = clf.predict(emb_test)
    proba_test = clf.predict_proba(emb_test)

    # ---- 3. metrics ---------------------------------------------------------
    metrics = compute_all_metrics(y_test, y_pred)
    metrics["confidence_thresholded"] = compute_confidence_metrics(
        y_test, y_pred, proba_test,
        float(config.get("confidence_threshold", 0.0)),
    )
    metrics["classifier"] = descr
    print_metrics(metrics)

    # ---- 4. persist ---------------------------------------------------------
    cm = np.array(metrics["confusion_matrix"])
    classes = [INT_TO_STAGE.get(int(c), str(c)) for c in metrics["labels"]]
    plot_confusion_matrix(
        cm, classes,
        save_path=os.path.join(out_dir, "confusion_matrix.png"),
        title=f"Confusion matrix ({descr})",
    )

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("[classification] metrics saved to %s/metrics.json", out_dir)

    # ---- 5. per-subject plots for held-out val (CEBRA never saw them) ------
    # SHHS has hundreds of val subjects — rendering one hypnogram + proba per
    # subject blows up the output dir. Pick a random subset (seeded for
    # reproducibility).
    if emb_val is not None and y_val is not None and sids_val is not None:
        proba_val = clf.predict_proba(emb_val)
        pred_val = clf.predict(emb_val)
        unique_sids = np.unique(sids_val)
        max_plots = int(config.get("val_plot_max_subjects", 5))
        if max_plots > 0 and len(unique_sids) > max_plots:
            rng = np.random.default_rng(int(config.get("seed", 42)))
            sample_sids = rng.choice(unique_sids, size=max_plots, replace=False)
        else:
            sample_sids = unique_sids
        for sid in sample_sids:
            mask = sids_val == sid
            sid_str = str(sid)
            plot_predicted_proba(
                proba_val[mask], list(clf.classes_),
                save_path=os.path.join(out_dir, f"val_{sid_str}_proba.png"),
                title=f"Predicted sleep-stage probabilities (val, unseen) — {descr}",
                subject_id=sid_str,
            )
            plot_hypnograms(
                y_val[mask], pred_val[mask],
                save_path=os.path.join(out_dir, f"val_{sid_str}_hypnogram.png"),
                title=f"Hypnogram (val, unseen): true vs predicted — {descr}",
                subject_id=sid_str,
            )
        logger.info(
            "[classification] saved val per-subject plots for %d of %d subjects",
            len(sample_sids), len(unique_sids),
        )

    return metrics
