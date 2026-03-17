"""
Evaluation metrics for sentiment classification.
Uses sklearn for stateless, reliable metric computation.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from typing import Optional


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    probabilities: Optional[np.ndarray] = None,
) -> dict:
    """
    Compute Accuracy, Precision, Recall, F1 (macro), and optionally AUC.

    Args:
        predictions: predicted class indices, shape (N,)
        labels: ground truth class indices, shape (N,)
        probabilities: predicted probabilities for positive class, shape (N,)
                       Required for AUC computation.

    Returns:
        dict with keys: accuracy, precision, recall, f1, auc (if probabilities given)
    """
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }

    if probabilities is not None:
        try:
            auc = roc_auc_score(labels, probabilities)
            metrics["auc"] = float(auc)
        except ValueError:
            metrics["auc"] = 0.0

    return metrics


def get_classification_report(
    predictions: np.ndarray,
    labels: np.ndarray,
    target_names: list = None,
) -> str:
    """Return sklearn classification report string."""
    if target_names is None:
        target_names = ["Negative", "Positive"]
    return classification_report(labels, predictions, target_names=target_names)


def get_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    normalize: bool = True,
) -> np.ndarray:
    """
    Return confusion matrix.

    Args:
        normalize: If True, normalize by true class counts (shows rates, not counts).
    """
    cm = confusion_matrix(labels, predictions)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    return cm


def format_metrics_table(metrics: dict, model_name: str) -> str:
    """Pretty-print a metrics dict as a formatted string for logging."""
    lines = [
        f"\n{'=' * 45}",
        f"  {model_name} — Evaluation Results",
        f"{'=' * 45}",
        f"  Accuracy : {metrics.get('accuracy', 0):.4f}",
        f"  Precision: {metrics.get('precision', 0):.4f}",
        f"  Recall   : {metrics.get('recall', 0):.4f}",
        f"  F1 (macro): {metrics.get('f1', 0):.4f}",
    ]
    if "auc" in metrics:
        lines.append(f"  AUC      : {metrics.get('auc', 0):.4f}")
    lines.append(f"{'=' * 45}\n")
    return "\n".join(lines)
