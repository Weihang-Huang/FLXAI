"""Evaluation metrics used across experiments."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .data import CATEGORIES


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    labels = list(range(len(CATEGORIES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {}
    for index, name in enumerate(CATEGORIES):
        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
    binary_true = (np.asarray(y_true) != 0).astype(int)
    binary_pred = (np.asarray(y_pred) != 0).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "attack_recall": float(np.mean(recall[1:])),
        "binary_attack_recall": float((binary_pred[binary_true == 1] == 1).mean()) if (binary_true == 1).any() else 0.0,
        "binary_normal_recall": float((binary_pred[binary_true == 0] == 0).mean()) if (binary_true == 0).any() else 0.0,
        "binary_accuracy": float(accuracy_score(binary_true, binary_pred)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, original_labels: np.ndarray) -> Dict[str, object]:
    labels = [0, 1]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        "Normal": {
            "precision": float(precision[0]),
            "recall": float(recall[0]),
            "f1": float(f1[0]),
            "support": int(support[0]),
        },
        "Attack": {
            "precision": float(precision[1]),
            "recall": float(recall[1]),
            "f1": float(f1[1]),
            "support": int(support[1]),
        },
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "attack_recall": float(recall[1]),
        "binary_attack_recall": float(recall[1]),
        "binary_normal_recall": float(recall[0]),
        "binary_accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": per_class,
        "flag_rates": category_flag_rates(original_labels, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def category_flag_rates(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rates = {}
    for index, name in enumerate(CATEGORIES):
        mask = np.asarray(y_true) == index
        rates[name] = float((np.asarray(y_pred)[mask] != 0).mean()) if mask.any() else 0.0
    return rates


def mean_std(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()) if len(array) else 0.0,
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "n": int(len(array)),
    }


def paired_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    a_array = np.asarray(a, dtype=float)
    b_array = np.asarray(b, dtype=float)
    if len(a_array) != len(b_array) or len(a_array) < 2:
        return {"t": float("nan"), "p": float("nan"), "difference": float("nan")}
    result = stats.ttest_rel(a_array, b_array)
    return {
        "t": float(result.statistic),
        "p": float(result.pvalue),
        "difference": float(np.mean(a_array - b_array)),
    }
