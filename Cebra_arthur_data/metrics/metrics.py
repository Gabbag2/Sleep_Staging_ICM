"""Sleep-staging metric panel.

Returns a single dict so it can be logged, JSON-dumped, or fed straight to
`visualisation.plot_confusion_matrix`. Cohen's kappa is the gold-standard
sleep-staging metric (alongside balanced accuracy) because the class
distribution is heavily imbalanced (W and N2 dominate).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from ..utils import INT_TO_STAGE, get_logger

logger = get_logger(__name__)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    target_names = [INT_TO_STAGE.get(int(c), str(c)) for c in labels]

    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class_f1": {n: float(s) for n, s in zip(target_names, per_class_f1)},
        "per_class_precision": {n: float(s) for n, s in zip(target_names, per_class_precision)},
        "per_class_recall": {n: float(s) for n, s in zip(target_names, per_class_recall)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
        "label_names": target_names,
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=target_names,
            digits=3, zero_division=0,
        ),
    }
    return metrics


def print_metrics(metrics: Dict[str, Any]) -> None:
    """Pretty-print the headline numbers + classification report."""
    print("=" * 60)
    print(f"  accuracy           : {metrics['accuracy']:.4f}")
    print(f"  balanced accuracy  : {metrics['balanced_accuracy']:.4f}")
    print(f"  macro F1           : {metrics['macro_f1']:.4f}")
    print(f"  weighted F1        : {metrics['weighted_f1']:.4f}")
    print(f"  Cohen's kappa      : {metrics['cohen_kappa']:.4f}")
    print("-" * 60)
    print(metrics["classification_report"])
    print("=" * 60)
